"""Score how well a FRST map alone separates annotated microbleeds from clutter.

For each subject the FRST map yields one score per annotated lesion (its peak
response) and a set of background peaks (local maxima away from every lesion).
Scores are only compared within a subject, so the metrics do not depend on the
absolute scale of a variant's FRST values.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label
from skimage.feature import peak_local_max


@dataclass(frozen=True)
class SubjectScores:
    """Lesion scores and background peak values for one subject.

    ``map_max`` is the largest FRST value inside the brain, the scale a person
    looking at the map sees. It is NaN when unknown.
    """

    lesion_scores: np.ndarray
    background_peaks: np.ndarray
    map_max: float = float("nan")


def subject_scores(
    frst_map: np.ndarray,
    lesion_mask: np.ndarray,
    brain_mask: np.ndarray,
    *,
    lesion_margin: int,
    exclusion_radius: int,
    peak_min_distance: int,
) -> SubjectScores:
    """Score every lesion and collect the background peaks of one subject.

    ``lesion_margin`` widens each lesion before taking its peak, which absorbs
    small misalignments. Background peaks must lie in the brain and more than
    ``exclusion_radius`` voxels from any lesion, at least ``peak_min_distance``
    voxels apart.
    """
    values = np.asarray(frst_map, dtype=np.float64)
    lesions = np.asarray(lesion_mask) > 0
    labeled, _ = cast(
        tuple[np.ndarray, int], label(lesions, structure=np.ones((3, 3, 3)))
    )
    boxes = cast(list[tuple[slice, ...] | None], find_objects(labeled))
    lesion_scores = []
    for index, box in enumerate(boxes, start=1):
        if box is None:
            continue
        window = tuple(
            slice(max(axis.start - lesion_margin, 0), axis.stop + lesion_margin)
            for axis in box
        )
        region = np.asarray(labeled[window] == index, dtype=bool)
        if lesion_margin > 0:
            region = np.asarray(
                binary_dilation(region, iterations=lesion_margin), dtype=bool
            )
        peak = np.max(values[window], where=region, initial=-np.inf)
        lesion_scores.append(float(peak))

    eligible = np.asarray(brain_mask) > 0
    map_max = float(values[eligible].max()) if eligible.any() else float(values.max())
    if lesions.any():
        eligible &= np.asarray(distance_transform_edt(~lesions)) > exclusion_radius
    peaks = np.asarray(
        peak_local_max(
            values,
            min_distance=peak_min_distance,
            threshold_abs=float(np.finfo(np.float32).tiny),
            labels=eligible.astype(np.uint8),
            exclude_border=False,
        ),
        dtype=np.intp,
    )
    return SubjectScores(
        np.asarray(lesion_scores, dtype=np.float64),
        values[peaks[:, 0], peaks[:, 1], peaks[:, 2]],
        map_max,
    )


def peaks_above(scores: SubjectScores, fraction: float) -> int:
    """Count the background peaks that reach ``fraction`` of the map maximum.

    This is the clutter that stands out when the map is shown on a linear grey
    scale. Every faint ripple is a local maximum too, so the raw number of
    background peaks says little about it.
    """
    return int((scores.background_peaks >= fraction * scores.map_max).sum())


def clutter_summary(
    subjects: list[SubjectScores], fractions: tuple[float, ...]
) -> dict[str, float]:
    """Pool how visible the lesions are and how much clutter stands out.

    * ``outranked_by``: the median, over lesions, of how many background peaks of
      the lesion's subject match or exceed its score. Lower is better, and 0
      means the lesion is the strongest thing in its subject.
    * ``lesion_vs_max``: the median, over lesions, of the lesion's score as a
      share of its subject's map maximum. This is how bright a lesion is when
      the map is shown on a linear grey scale up to its maximum, as in the
      paper's figures. Higher is better.
    * ``lesions<P%``: the share of lesions below P percent of their subject's
      map maximum, which are close to invisible on such a picture.
    * ``peaks>P%``: the mean, over subjects, of how many background peaks reach
      P percent of the subject's map maximum.
    """
    outranking = [
        int((subject.background_peaks >= score).sum())
        for subject in subjects
        for score in subject.lesion_scores
    ]
    strength = np.array(
        [
            score / subject.map_max
            for subject in subjects
            if subject.map_max > 0
            for score in subject.lesion_scores
        ]
    )
    nan = float("nan")
    summary = {
        "outranked_by": float(np.median(outranking)) if outranking else nan,
        "lesion_vs_max": float(np.median(strength)) if strength.size else nan,
    }
    for fraction in fractions:
        summary[lesions_label(fraction)] = (
            float(np.mean(strength < fraction)) if strength.size else nan
        )
    for fraction in fractions:
        counts = [
            peaks_above(subject, fraction)
            for subject in subjects
            if not np.isnan(subject.map_max)
        ]
        summary[peaks_label(fraction)] = float(np.mean(counts)) if counts else nan
    return summary


def peaks_label(fraction: float) -> str:
    """Name the column of the peaks reaching ``fraction`` of the maximum."""
    return f"peaks>{fraction * 100:g}%"


def lesions_label(fraction: float) -> str:
    """Name the column of the lesions below ``fraction`` of the maximum."""
    return f"lesions<{fraction * 100:g}%"


def summarize(
    subjects: list[SubjectScores], recall_at: tuple[int, ...]
) -> dict[str, float]:
    """Pool lesions across subjects into the metrics used to rank variants.

    * ``mean_auc``: for each lesion, the share of its subject's background peaks
      that score lower (ties count half), averaged over lesions.
    * ``recall@K``: share of lesions that fewer than K background peaks of their
      subject match or exceed.
    """
    aucs: list[float] = []
    found = dict.fromkeys(recall_at, 0)
    for subject in subjects:
        peaks = np.sort(subject.background_peaks)
        for score in subject.lesion_scores:
            below = int(np.searchsorted(peaks, score, side="left"))
            tied = int(np.searchsorted(peaks, score, side="right")) - below
            aucs.append((below + tied / 2) / len(peaks) if len(peaks) else 1.0)
            at_or_above = len(peaks) - below
            for count in recall_at:
                found[count] += at_or_above < count

    lesions = len(aucs)
    summary = {"lesions": float(lesions)}
    summary["mean_auc"] = float(np.mean(aucs)) if lesions else float("nan")
    for count in recall_at:
        summary[f"recall@{count}"] = found[count] / lesions if lesions else float("nan")
    return summary
