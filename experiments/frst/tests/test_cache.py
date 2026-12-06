from pathlib import Path

import numpy as np

from experiments.frst.cache import ScoreCache
from experiments.frst.scoring import SubjectScores
from experiments.frst.tests.support import make_subject
from experiments.frst.variants import FrstSpec

SETTINGS = {"lesion_margin": 1, "exclusion_radius": 4, "peak_min_distance": 3}
SCORES = SubjectScores(np.array([0.5, 0.75]), np.array([0.1, 0.2, 0.3]), 0.9)


def stored_cache(tmp_path: Path):
    subject = make_subject(tmp_path, "a")
    cache = ScoreCache(tmp_path / "cache", SETTINGS)
    cache.store(subject, FrstSpec(), SCORES, 1.5)
    return cache, subject


def test_stored_scores_round_trip(tmp_path: Path) -> None:
    cache, subject = stored_cache(tmp_path)

    loaded = cache.load(subject, FrstSpec())

    assert loaded is not None
    np.testing.assert_array_equal(loaded.scores.lesion_scores, SCORES.lesion_scores)
    np.testing.assert_array_equal(
        loaded.scores.background_peaks, SCORES.background_peaks
    )
    assert loaded.seconds == 1.5
    assert loaded.scores.map_max == 0.9
    assert [path.name for path in (tmp_path / "cache" / "a").iterdir()] == [
        next((tmp_path / "cache" / "a").glob("*.npz")).name
    ]


def test_scores_are_only_reused_for_the_same_variant_and_settings(
    tmp_path: Path,
) -> None:
    cache, subject = stored_cache(tmp_path)

    assert cache.load(subject, FrstSpec(alpha=3)) is None
    assert cache.load(subject, FrstSpec(pre_blur_sigma=1.0)) is None
    other_settings = ScoreCache(tmp_path / "cache", {**SETTINGS, "exclusion_radius": 6})
    assert other_settings.load(subject, FrstSpec()) is None


def test_scores_are_not_reused_after_the_subject_files_change(tmp_path: Path) -> None:
    cache, subject = stored_cache(tmp_path)
    mask = Path(subject.variants[0].mask_path or "")

    mask.write_bytes(mask.read_bytes() + b"\0")

    assert cache.load(subject, FrstSpec()) is None


def test_entries_written_before_map_max_was_stored_are_recomputed(
    tmp_path: Path,
) -> None:
    cache, subject = stored_cache(tmp_path)

    for path in (tmp_path / "cache").rglob("*.npz"):
        np.savez(
            path,
            lesion_scores=SCORES.lesion_scores,
            background_peaks=SCORES.background_peaks,
            seconds=1.5,
        )

    assert cache.load(subject, FrstSpec()) is None


def test_unreadable_entries_count_as_missing(tmp_path: Path) -> None:
    cache, subject = stored_cache(tmp_path)

    for path in (tmp_path / "cache").rglob("*.npz"):
        path.write_bytes(b"not an npz file")

    assert cache.load(subject, FrstSpec()) is None
