from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from experiments.frst import maps
from experiments.frst.scoring import SubjectScores
from experiments.frst.tests.support import write_config


def test_the_slice_with_the_most_lesion_voxels_is_chosen() -> None:
    lesions = np.zeros((6, 6, 5), dtype=np.uint8)
    lesions[1, 1, 3] = 1
    lesions[2, 2, 3] = 1
    lesions[1, 1, 1] = 1

    assert maps.choose_slice(lesions) == 3


def test_the_middle_slice_is_chosen_without_lesions() -> None:
    assert maps.choose_slice(np.zeros((6, 6, 5))) == 2


def test_grey_levels_scale_linearly_and_clip() -> None:
    grey = maps.to_grey(np.array([-1.0, 0.0, 0.5, 1.0, 3.0]), 0.0, 1.0)

    assert grey.tolist() == [0, 0, 127, 255, 255]


def test_grey_levels_of_a_flat_range_are_black() -> None:
    assert not maps.to_grey(np.array([2.0, 2.0]), 2.0, 2.0).any()


def test_variant_names_become_safe_file_names() -> None:
    assert maps.file_name("pre_blur_sigma=1.0,mode=slice") == (
        "pre_blur_sigma_1.0_mode_slice"
    )
    assert maps.file_name("radii=[2, 3]") == "radii_2_3_"


def maximum_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A map with its maximum in slice 2, 3 voxels from the brain edge."""
    brain = np.zeros((20, 20, 5), dtype=bool)
    brain[2:18, 2:18] = True
    frst_map = np.where(brain, 0.1, 0.0)
    frst_map[5, 9, 2] = 1.0
    lesions = np.zeros(brain.shape, dtype=np.uint8)
    lesions[5, 13, 2] = 1
    return frst_map, lesions, brain


def test_the_maximum_is_located_inside_the_brain_with_its_surroundings() -> None:
    frst_map, lesions, brain = maximum_scene()
    frst_map[0, 0, 0] = 5.0  # outside the brain, so it must be ignored

    maximum = maps.locate_maximum(frst_map, lesions, brain)

    assert maximum.position == (5, 9, 2)
    assert maximum.value == 1.0
    assert maximum.edge_distance == 4.0
    assert maximum.lesion_distance == 4.0
    assert 0 < maximum.percentile_share <= 1


def test_the_maximum_next_to_no_lesions_or_inside_one_is_described() -> None:
    frst_map, lesions, brain = maximum_scene()

    without = maps.locate_maximum(frst_map, np.zeros_like(lesions), brain)
    inside = maps.locate_maximum(frst_map, lesions | (frst_map == 1), brain)

    assert maps.describe_maximum(without, 5).count("no lesions") == 1
    text = maps.describe_maximum(inside, 5)
    assert "slice 2 of 5" in text and "inside a lesion" in text


def test_description_gives_the_maximum_peaks_and_lesion_strength() -> None:
    scores = SubjectScores(np.array([0.5, 1.0]), np.array([0.05, 0.2, 0.9]), 1.0)

    text = maps.describe(scores, (0.1,))

    assert "max 1" in text and "3 background peaks" in text
    assert "peaks>10% 2" in text
    assert "lesions reach 100%, 50%" in text


def test_main_saves_a_comparison_picture_with_a_row_per_variant(
    tmp_path: Path, dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n")

    code = maps.main(
        ["--config", str(config), "--variants", "pipeline", "alpha=3", "--scale", "1"]
    )

    assert code == 0
    directory = tmp_path / "results" / "maps" / "a"
    picture = Image.open(directory / "comparison_z0.png")
    # Three 24 x 24 panels and two gaps wide; two rows of a label band and a panel.
    assert picture.size == (3 * 24 + 2 * maps.GAP, 2 * (maps.LABEL_HEIGHT + 24))
    assert not list(directory.glob("*.nii.gz"))
    output = capsys.readouterr().out
    assert "subject a" in output and "pipeline:" in output and "alpha=3:" in output
    assert output.count("maximum ") >= 2 and "the 99.9th percentile is" in output


def test_main_saves_nifti_files_on_request(tmp_path: Path, dataset: Path) -> None:
    config = write_config(tmp_path, dataset)

    maps.main(
        ["--config", str(config), "--variants", "pipeline", "--subject", "b", "--nifti"]
    )

    directory = tmp_path / "results" / "maps" / "b"
    assert sorted(path.name for path in directory.glob("*.nii.gz")) == [
        "lesions.nii.gz",
        "pipeline.nii.gz",
        "volume.nii.gz",
    ]
    assert nib.load(directory / "pipeline.nii.gz").shape == (24, 24, 4)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--variants", "nope"],
        ["--variants", "pipeline", "--subject", "unmasked"],
        ["--variants", "pipeline", "--clip-percentile", "0"],
    ],
)
def test_main_rejects_unknown_names_and_bad_values(
    tmp_path: Path, dataset: Path, arguments: list[str]
) -> None:
    config = write_config(tmp_path, dataset)

    with pytest.raises(SystemExit) as stopped:
        maps.main(["--config", str(config), *arguments])

    assert stopped.value.code == 2
