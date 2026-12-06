"""Save a subject's FRST maps as images, to compare with the paper's figures.

uv run python -m experiments.frst.maps --config experiments/frst/config.toml \\
    --variants pipeline "pre_blur_sigma=1.0,mode=slice"

Each variant is computed on one subject and drawn as a row: the input slice, the
FRST map on a linear grey scale, and the same map with the annotated lesions
ringed in red. Every map is scaled by its own maximum inside the brain, like the
maps in Figure 2 of the paper, so faint clutter shows up as dark grey and a
strong response as white. The numbers behind each map are printed too.
"""

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, distance_transform_edt

from microbleednet.core import io
from microbleednet.orchestration.layouts import DatasetLayout
from microbleednet.orchestration.manifests import (
    PreprocessedDatasetManifest,
    PreprocessedSubject,
)

from . import scoring, variants
from .config import ExperimentConfig, expand_variants, load_config
from .run import load_subject, select_subjects

# A ring from 2 to 3 voxels around each lesion keeps the lesion itself visible.
RING_INNER = 2
RING_OUTER = 3
LESION_COLOR = (255, 40, 40)
GAP = 4
LABEL_HEIGHT = 20
MOST_LESIONS_SHOWN = 10


def masked_subjects(config: ExperimentConfig) -> list[PreprocessedSubject]:
    """Return every subject of the dataset that has a lesion mask."""
    manifest = PreprocessedDatasetManifest.read(
        DatasetLayout(dataset_dir=config.dataset_dir).preprocessed_manifest_path()
    )
    return select_subjects(manifest.subjects, None, config.seed)


def choose_slice(lesions: np.ndarray) -> int:
    """Return the axial slice with the most lesion voxels, or the middle one."""
    counts = (np.asarray(lesions) > 0).sum(axis=(0, 1))
    return int(counts.argmax()) if counts.any() else lesions.shape[2] // 2


def to_grey(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map ``values`` linearly from ``[low, high]`` to 0 to 255, clipping outside."""
    span = high - low
    scaled = (values - low) / span if span > 0 else np.zeros(values.shape)
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8)


def file_name(name: str) -> str:
    """Make a variant name safe to use in a file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def render_row(
    volume: np.ndarray,
    frst_map: np.ndarray,
    brain: np.ndarray,
    lesions: np.ndarray,
    z: int,
    *,
    clip_percentile: float,
    scale: int,
    label: str,
) -> Image.Image:
    """Draw the input, the FRST map and the map with ringed lesions for slice ``z``."""
    inside = np.asarray(brain) > 0
    in_slice = (
        inside[:, :, z] if inside[:, :, z].any() else np.ones_like(inside[:, :, z])
    )
    image = volume[:, :, z]
    low, high = np.percentile(image[in_slice], [0.5, 99.5])
    high_frst = float(np.percentile(frst_map[inside], clip_percentile))

    frst_grey = to_grey(frst_map[:, :, z] * inside[:, :, z], 0, high_frst)
    lesion_slice = np.asarray(lesions[:, :, z]) > 0
    ring = binary_dilation(lesion_slice, iterations=RING_OUTER) & ~binary_dilation(
        lesion_slice, iterations=RING_INNER
    )
    overlay = np.stack([frst_grey] * 3, axis=-1)
    overlay[ring] = LESION_COLOR

    panels = [
        _picture(to_grey(image * in_slice, low, high), scale),
        _picture(frst_grey, scale),
        _picture(overlay, scale),
    ]
    width, height = panels[0].size
    row = Image.new("RGB", (3 * width + 2 * GAP, LABEL_HEIGHT + height))
    for index, panel in enumerate(panels):
        row.paste(panel.convert("RGB"), (index * (width + GAP), LABEL_HEIGHT))
    ImageDraw.Draw(row).text(
        (4, 3), label, fill=(255, 255, 255), font=ImageFont.load_default(size=14)
    )
    return row


def stack_rows(rows: Sequence[Image.Image]) -> Image.Image:
    """Put the rows below each other."""
    sheet = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)))
    top = 0
    for row in rows:
        sheet.paste(row, (0, top))
        top += row.height
    return sheet


@dataclass(frozen=True)
class Maximum:
    """The strongest FRST response inside the brain and what surrounds it."""

    position: tuple[int, int, int]
    value: float
    edge_distance: float
    lesion_distance: float | None
    percentile_share: float


def locate_maximum(
    frst_map: np.ndarray, lesions: np.ndarray, brain: np.ndarray
) -> Maximum:
    """Find the map's maximum inside the brain, which sets the scale of a picture.

    ``edge_distance`` is the in-plane distance, in voxels, to the brain boundary,
    and ``lesion_distance`` the distance in voxels to the nearest lesion voxel
    (0 inside a lesion, None without lesions). ``percentile_share`` is the 99.9th
    percentile of the brain's values as a share of the maximum: close to 1 means
    many voxels are about as strong, and a small value means a few outliers
    stretch the scale.
    """
    inside = np.asarray(brain) > 0
    if not inside.any():
        inside = np.ones(inside.shape, dtype=bool)
    masked = np.where(inside, frst_map, -np.inf)
    x, y, z = (int(index) for index in np.unravel_index(masked.argmax(), masked.shape))
    value = float(masked[x, y, z])
    edge = float(distance_transform_edt(inside[:, :, z])[x, y])
    lesion_voxels = np.argwhere(np.asarray(lesions) > 0)
    lesion_distance = (
        float(np.sqrt(((lesion_voxels - (x, y, z)) ** 2).sum(axis=1)).min())
        if len(lesion_voxels)
        else None
    )
    share = float(np.percentile(frst_map[inside], 99.9)) / value if value > 0 else 0.0
    return Maximum((x, y, z), value, edge, lesion_distance, share)


def describe_maximum(maximum: Maximum, slices: int) -> str:
    """Say where the maximum is, to tell what stretches a picture's scale."""
    x, y, z = maximum.position
    if maximum.lesion_distance is None:
        lesion = "the subject has no lesions"
    elif maximum.lesion_distance < 1:
        lesion = "inside a lesion"
    else:
        lesion = f"{maximum.lesion_distance:.0f} voxels from the nearest lesion"
    return (
        f"maximum {maximum.value:.3g} at voxel ({x}, {y}, {z}), slice {z} of "
        f"{slices}: {maximum.edge_distance:.0f} voxels from the brain edge, {lesion}; "
        f"the 99.9th percentile is {maximum.percentile_share:.1%} of it"
    )


def describe(scores: scoring.SubjectScores, fractions: Sequence[float]) -> str:
    """Summarize one map: its maximum, its peaks, and how strong the lesions are."""
    clutter = ", ".join(
        f"{scoring.peaks_label(fraction)} {scoring.peaks_above(scores, fraction)}"
        for fraction in fractions
    )
    ranked = sorted(scores.lesion_scores / scores.map_max, reverse=True)
    shown = ", ".join(f"{value:.0%}" for value in ranked[:MOST_LESIONS_SHOWN])
    more = "" if len(ranked) <= MOST_LESIONS_SHOWN else ", ..."
    return (
        f"max {scores.map_max:.3g}, {len(scores.background_peaks)} background peaks "
        f"({clutter}); lesions reach {shown or 'n/a'}{more} of the maximum"
    )


def make_maps(
    config: ExperimentConfig,
    names: Sequence[str],
    subject_id: str | None,
    slice_index: int | None,
    *,
    scale: int,
    clip_percentile: float,
    nifti: bool,
    log=print,
) -> Path:
    """Compute the named variants on one subject and save the comparison image."""
    available = dict(expand_variants(config))
    by_id = {subject.subject_id: subject for subject in masked_subjects(config)}
    chosen = by_id[subject_id] if subject_id else next(iter(by_id.values()))

    volume, lesions, brain, spacing = load_subject(chosen)
    affine = io.load_volume(chosen.variants[0].volume_path).affine
    z = slice_index if slice_index is not None else choose_slice(lesions)
    directory = config.output_dir / "maps" / chosen.subject_id
    directory.mkdir(parents=True, exist_ok=True)
    log(
        f"subject {chosen.subject_id}: shape {volume.shape}, "
        f"{int((lesions > 0).sum())} lesion voxels; showing axial slice {z}"
    )
    if nifti:
        nib.save(
            nib.Nifti1Image(volume.astype(np.float32), affine),
            _path(directory, "volume"),
        )
        nib.save(
            nib.Nifti1Image((lesions > 0).astype(np.uint8), affine),
            _path(directory, "lesions"),
        )

    rows = []
    for name in names:
        frst_map = variants.apply(volume, brain, spacing, available[name])
        scores = scoring.subject_scores(
            frst_map,
            lesions,
            brain,
            lesion_margin=config.lesion_margin,
            exclusion_radius=config.exclusion_radius,
            peak_min_distance=config.peak_min_distance,
        )
        log(f"{name}: {describe(scores, config.clutter_fractions)}")
        maximum = locate_maximum(frst_map, lesions, brain)
        log(f"  {describe_maximum(maximum, volume.shape[2])}")
        rows.append(
            render_row(
                volume,
                frst_map,
                brain,
                lesions,
                z,
                clip_percentile=clip_percentile,
                scale=scale,
                label=f"{name}   (max {scores.map_max:.3g})",
            )
        )
        if nifti:
            nib.save(
                nib.Nifti1Image(frst_map.astype(np.float32), affine),
                _path(directory, file_name(name)),
            )

    picture = directory / f"comparison_z{z}.png"
    stack_rows(rows).save(picture)
    log(f"wrote {picture}")
    return picture


def main(argv: Sequence[str] | None = None) -> int:
    """Save the FRST maps of the named variants for one subject."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        required=True,
        metavar="NAME",
        help="Variant names, as listed by `run --dry-run` and in results.csv. "
        "Quote names that contain spaces.",
    )
    parser.add_argument(
        "--subject",
        help="Subject ID; defaults to the first subject with a lesion mask.",
    )
    parser.add_argument(
        "--slice",
        type=int,
        dest="slice_index",
        help="Axial slice to draw; defaults to the one with the most lesion voxels.",
    )
    parser.add_argument("--scale", type=int, default=2, help="Pixel enlargement.")
    parser.add_argument(
        "--clip-percentile",
        type=float,
        default=100.0,
        help="Percentile of the brain's FRST values shown as white; 100 is the "
        "maximum, as in the paper.",
    )
    parser.add_argument(
        "--nifti",
        action="store_true",
        help="Also save the volume, the lesions and each map as NIfTI files "
        "(large: one float volume per variant).",
    )
    arguments = parser.parse_args(argv)

    config = load_config(arguments.config)
    available = dict(expand_variants(config))
    unknown = [name for name in arguments.variants if name not in available]
    if unknown:
        parser.error(f"unknown variants {unknown}; choose from {list(available)}")
    if not 0 < arguments.clip_percentile <= 100 or arguments.scale < 1:
        parser.error("--clip-percentile must be in (0, 100] and --scale at least 1")

    ids = [subject.subject_id for subject in masked_subjects(config)]
    if not ids:
        parser.error("no subjects with lesion masks in the dataset")
    if arguments.subject and arguments.subject not in ids:
        parser.error(f"unknown subject {arguments.subject!r}; choose from {ids}")

    make_maps(
        config,
        arguments.variants,
        arguments.subject,
        arguments.slice_index,
        scale=arguments.scale,
        clip_percentile=arguments.clip_percentile,
        nifti=arguments.nifti,
    )
    return 0


def _picture(array: np.ndarray, scale: int) -> Image.Image:
    """Turn a slice into an upright picture, enlarged without smoothing."""
    picture = Image.fromarray(np.ascontiguousarray(np.rot90(array)))
    if scale > 1:
        picture = picture.resize(
            (picture.width * scale, picture.height * scale), Image.Resampling.NEAREST
        )
    return picture


def _path(directory: Path, name: str) -> Path:
    return directory / f"{name}.nii.gz"


if __name__ == "__main__":
    raise SystemExit(main())
