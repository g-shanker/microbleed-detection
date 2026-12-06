from pathlib import Path

from experiments import evaluate_mip
from experiments.evaluate_mip import ExperimentResult
from microbleednet.core.datamodels import EvaluationAggregate


def aggregate(detected: int) -> EvaluationAggregate:
    return EvaluationAggregate(
        detected_reference_clusters=detected,
        overlapping_prediction_clusters=detected,
        false_positive=1,
        false_negative=0,
        cluster_tpr=1.0,
        cluster_precision=0.5,
        false_positives_per_subject=0.1,
        dice_score=0.5,
    )


def result(name: str, at_zero: int, at_half: int) -> ExperimentResult:
    return ExperimentResult(name, 4, {0.0: aggregate(at_zero), 0.5: aggregate(at_half)})


def test_find_experiments_matches_name_substring_on_directories(tmp_path: Path):
    for name in ("run-mIP-a", "mIP_b", "run-other"):
        (tmp_path / name).mkdir()
    (tmp_path / "mIP_file.txt").write_text("x")

    found = evaluate_mip.find_experiments(tmp_path, "mIP")

    assert [path.name for path in found] == ["mIP_b", "run-mIP-a"]


def test_top_experiments_ranks_per_threshold_and_keeps_ties():
    results = [result("a", 10, 3), result("b", 8, 7), result("c", 10, 2)]

    assert [r.name for r in evaluate_mip.top_experiments(results, 0.0)] == ["a", "c"]
    assert [r.name for r in evaluate_mip.top_experiments(results, 0.5)] == ["b"]


def test_drop_unsupported_fields_removes_nested_keys():
    payload = {
        "point_annotation_radius_mm": 1.0,
        "sources": [{"source_id": "a", "point_annotation_radius_mm": 2.0}],
    }

    assert evaluate_mip.drop_unsupported_fields(payload) == {
        "sources": [{"source_id": "a"}]
    }


def test_format_report_names_winner_for_each_threshold():
    report = evaluate_mip.format_report(
        [result("a", 10, 3), result("b", 8, 7)], [0.0, 0.5]
    )

    assert "student threshold 0: a (10)" in report
    assert "student threshold 0.5: b (7)" in report
