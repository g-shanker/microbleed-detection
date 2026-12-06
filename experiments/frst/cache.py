"""Scores saved per subject and variant, so that an interrupted run can resume.

Every variant's scores on one subject are written to disk as soon as they are
computed. A rerun loads the entries it finds and only computes the missing
ones, so it also picks up variants added to the configuration later.

An entry is only reused when everything that determines it is unchanged: the
variant's exact settings, the scoring settings, and the subject's input files
(path, size and modification time). An entry written before a stored value was
added (such as ``map_max``) is unreadable and simply computed again. The cache
does not notice other edits to the code, so delete the cache directory after
changing ``variants.py`` or ``scoring.py``.
"""

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from microbleednet.orchestration.manifests import PreprocessedSubject

from .scoring import SubjectScores
from .variants import FrstSpec


@dataclass(frozen=True)
class CachedScores:
    """A variant's scores on one subject and the seconds it took to compute them."""

    scores: SubjectScores
    seconds: float


class ScoreCache:
    """Files below ``directory``, one per subject and variant.

    ``settings`` are the scoring settings that change the scores. They are part
    of every entry's key, but ``recall_at`` is not needed because it is only
    applied when the scores are summarized.
    """

    def __init__(self, directory: Path, settings: dict[str, int]) -> None:
        self.directory = directory
        self.settings = settings

    def load(self, subject: PreprocessedSubject, spec: FrstSpec) -> CachedScores | None:
        """Read an entry, or None if it is missing, stale or unreadable."""
        try:
            with np.load(self._path(subject, spec)) as stored:
                return CachedScores(
                    SubjectScores(
                        stored["lesion_scores"],
                        stored["background_peaks"],
                        float(stored["map_max"]),
                    ),
                    float(stored["seconds"]),
                )
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            return None

    def store(
        self,
        subject: PreprocessedSubject,
        spec: FrstSpec,
        scores: SubjectScores,
        seconds: float,
    ) -> None:
        """Write an entry so that readers never see a partly written one."""
        path = self._path(subject, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".partial.npz")
        np.savez(
            temporary,
            lesion_scores=scores.lesion_scores,
            background_peaks=scores.background_peaks,
            map_max=scores.map_max,
            seconds=seconds,
        )
        temporary.replace(path)

    def _path(self, subject: PreprocessedSubject, spec: FrstSpec) -> Path:
        key = json.dumps(
            {
                "inputs": _inputs(subject),
                "spec": spec.model_dump(mode="json"),
                "settings": self.settings,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(key.encode()).hexdigest()[:20]
        return self.directory / subject.subject_id / f"{digest}.npz"


def _inputs(subject: PreprocessedSubject) -> list[list[object]]:
    """Identify the files a subject's scores are computed from."""
    variant = subject.variants[0]
    assert variant.mask_path is not None
    paths = [variant.volume_path, variant.mask_path, subject.brain_mask_path]
    stats = [(path, Path(path).stat()) for path in paths]
    return [[path, stat.st_size, stat.st_mtime_ns] for path, stat in stats]
