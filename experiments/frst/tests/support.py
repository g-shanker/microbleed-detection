"""Tiny preprocessed subjects shared by the FRST experiment tests."""

from pathlib import Path

import nibabel as nib
import numpy as np

from microbleednet.orchestration.manifests import (
    PreprocessedSubject,
    PreprocessedVariant,
)

SHAPE = (24, 24, 4)


def save(path: Path, array: np.ndarray) -> str:
    nib.save(nib.Nifti1Image(array, np.eye(4)), path)
    return str(path)


def write_config(tmp_path: Path, dataset: Path, extra: str = "") -> Path:
    """Write a small experiment configuration; ``extra`` is appended as TOML."""
    path = tmp_path / "config.toml"
    path.write_text(
        f'dataset_dir = "{dataset.as_posix()}"\n'
        f'output_dir = "{(tmp_path / "results").as_posix()}"\n'
        "peak_min_distance = 2\nrecall_at = [1]\n" + extra
    )
    return path


def make_subject(
    directory: Path, subject_id: str, *, with_mask: bool = True
) -> PreprocessedSubject:
    """A bright disc with one annotated lesion voxel column in its centre."""
    x, y = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
    disc = ((x - 12) ** 2 + (y - 12) ** 2 <= 9).astype(np.float32)
    volume = np.broadcast_to(disc[:, :, None], SHAPE).astype(np.float32)
    lesion = np.zeros(SHAPE, dtype=np.uint8)
    lesion[12, 12, :] = 1
    volume_path = save(directory / f"{subject_id}-volume.nii.gz", volume)
    return PreprocessedSubject(
        subject_id=subject_id,
        original_volume_path=volume_path,
        brain_mask_path=save(
            directory / f"{subject_id}-brain.nii.gz", np.ones(SHAPE, dtype=np.uint8)
        ),
        bounding_box=((0, 1), (0, 1), (0, 1)),
        variants=[
            PreprocessedVariant(
                volume_path=volume_path,
                mask_path=(
                    save(directory / f"{subject_id}-mask.nii.gz", lesion)
                    if with_mask
                    else None
                ),
                frst_path=volume_path,
            )
        ],
    )
