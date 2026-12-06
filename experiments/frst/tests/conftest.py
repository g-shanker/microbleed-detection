from pathlib import Path

import pytest

from experiments.frst.tests.support import make_subject
from microbleednet.orchestration.layouts import DatasetLayout
from microbleednet.orchestration.manifests import (
    ManifestStatus,
    PreprocessedDatasetManifest,
)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A preprocessed dataset with two masked subjects and one without a mask."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    subjects = [
        make_subject(tmp_path, "a"),
        make_subject(tmp_path, "b"),
        make_subject(tmp_path, "unmasked", with_mask=False),
    ]
    PreprocessedDatasetManifest(
        status=ManifestStatus.COMPLETE,
        subjects=subjects,
        bias_field_correction="fast",
        raw_manifest_fingerprint="raw",
    ).write(DatasetLayout(dataset_dir=dataset_dir).preprocessed_manifest_path())
    return dataset_dir
