import csv
import json
from pathlib import Path

import pytest

from experiments.frst import run
from experiments.frst.tests.support import make_subject, write_config
from microbleednet.orchestration.layouts import DatasetLayout
from microbleednet.orchestration.manifests import (
    ManifestStatus,
    PreprocessedDatasetManifest,
)


def test_select_subjects_skips_unmasked_subjects(dataset: Path) -> None:
    manifest = PreprocessedDatasetManifest.read(
        DatasetLayout(dataset_dir=dataset).preprocessed_manifest_path()
    )

    selected = run.select_subjects(manifest.subjects, None, seed=0)

    assert [subject.subject_id for subject in selected] == ["a", "b"]


def test_select_subjects_takes_a_seeded_subset(dataset: Path) -> None:
    manifest = PreprocessedDatasetManifest.read(
        DatasetLayout(dataset_dir=dataset).preprocessed_manifest_path()
    )

    first = run.select_subjects(manifest.subjects, 1, seed=3)
    second = run.select_subjects(manifest.subjects, 1, seed=3)

    assert len(first) == 1
    assert first == second


def test_main_writes_ranked_results_and_variant_specs(
    tmp_path: Path, dataset: Path, capsys
) -> None:
    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n")

    assert run.main(["--config", str(config)]) == 0

    with (tmp_path / "results" / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert {row["name"] for row in rows} == {"pipeline", "original", "alpha=3"}
    assert all(row["subjects"] == "2" and row["lesions"] == "2.0" for row in rows)
    assert float(rows[0]["mean_auc"]) >= float(rows[1]["mean_auc"])
    specs = json.loads((tmp_path / "results" / "variants.json").read_text())
    assert specs["alpha=3"]["alpha"] == 3
    assert "mean_auc" in capsys.readouterr().out


def test_main_logs_every_subject_and_variant_and_mirrors_to_run_log(
    tmp_path: Path, dataset: Path, capsys
) -> None:
    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n")

    assert run.main(["--config", str(config)]) == 0

    log = (tmp_path / "results" / "run.log").read_text()
    for expected in (
        "variants: 3; subjects: 2",
        "[1/2] a",
        "[2/2] b",
        "[1/3] pipeline:",
        "[2/3] original:",
        "[3/3] alpha=3:",
        "subject done in",
        "left",
    ):
        assert expected in log
    assert log.count("[1/3] pipeline:") == 2
    log_path = tmp_path / "results" / "run.log"
    assert capsys.readouterr().out.strip().endswith(f"log: {log_path}")


def test_main_logs_the_traceback_when_the_run_fails(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(run.variants, "apply", fail)
    config = write_config(tmp_path, dataset)

    with pytest.raises(RuntimeError, match="boom"):
        run.main(["--config", str(config)])

    log = (tmp_path / "results" / "run.log").read_text()
    assert "FAILED" in log and "RuntimeError: boom" in log


@pytest.fixture
def frst_calls(monkeypatch: pytest.MonkeyPatch) -> list[run.variants.FrstSpec]:
    """Record the spec of every FRST that is actually computed."""
    calls: list[run.variants.FrstSpec] = []
    original = run.variants.apply

    def counting(volume, brain, spacing, spec):
        calls.append(spec)
        return original(volume, brain, spacing, spec)

    monkeypatch.setattr(run.variants, "apply", counting)
    return calls


def test_a_rerun_loads_every_score_from_the_cache(
    tmp_path: Path, dataset: Path, frst_calls: list
) -> None:
    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n")
    run.main(["--config", str(config)])
    first = (tmp_path / "results" / "results.csv").read_text()
    assert len(frst_calls) == 6

    frst_calls.clear()
    assert run.main(["--config", str(config)]) == 0

    assert frst_calls == []
    assert (tmp_path / "results" / "results.csv").read_text() == first
    log = (tmp_path / "results" / "run.log").read_text()
    assert "cache: 6 of 6 scores already computed; 0 of 2 subjects need work" in log
    assert "all 3 variants cached" in log


def test_an_interrupted_run_resumes_where_it_stopped(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch, frst_calls: list
) -> None:
    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n")
    computing = run.variants.apply

    def interrupt_on_third_call(volume, brain, spacing, spec):
        if len(frst_calls) == 3:
            raise KeyboardInterrupt
        return computing(volume, brain, spacing, spec)

    monkeypatch.setattr(run.variants, "apply", interrupt_on_third_call)
    with pytest.raises(KeyboardInterrupt):
        run.main(["--config", str(config)])
    assert not (tmp_path / "results" / "results.csv").exists()
    assert "INTERRUPTED" in (tmp_path / "results" / "run.log").read_text()

    monkeypatch.setattr(run.variants, "apply", computing)
    frst_calls.clear()
    assert run.main(["--config", str(config)]) == 0

    # Subject "a" was finished before the interruption; only "b" is computed.
    assert len(frst_calls) == 3
    with (tmp_path / "results" / "results.csv").open() as file:
        assert all(row["subjects"] == "2" for row in csv.DictReader(file))


def test_a_variant_added_later_is_the_only_one_computed(
    tmp_path: Path, dataset: Path, frst_calls: list
) -> None:
    run.main(
        ["--config", str(write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n"))]
    )
    frst_calls.clear()

    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3, 4]\n")
    assert run.main(["--config", str(config)]) == 0

    assert [spec.alpha for spec in frst_calls] == [4, 4]
    log = (tmp_path / "results" / "run.log").read_text()
    assert "alpha=3: 1 lesions, " in log and "cached, originally" in log


def test_changed_scoring_settings_do_not_reuse_cached_scores(
    tmp_path: Path, dataset: Path, frst_calls: list
) -> None:
    run.main(["--config", str(write_config(tmp_path, dataset))])
    frst_calls.clear()

    config = write_config(tmp_path, dataset, "exclusion_radius = 6\n")
    assert run.main(["--config", str(config)]) == 0

    assert len(frst_calls) == 4


def test_main_reports_the_clutter_that_stands_out(
    tmp_path: Path, dataset: Path
) -> None:
    config = write_config(tmp_path, dataset, "clutter_fractions = [0.1]\n")

    assert run.main(["--config", str(config)]) == 0

    with (tmp_path / "results" / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert "outranked_by" in rows[0] and "peaks>10%" in rows[0]
    assert "lesion_vs_max" in rows[0] and "lesions<10%" in rows[0]
    assert "peaks>5%" not in rows[0] and "lesions<5%" not in rows[0]
    log = (tmp_path / "results" / "run.log").read_text()
    assert "background peaks (peaks>10% " in log
    assert "outranked_by" in log and "peaks>10%" in log.split("variant")[-1]


def test_dry_run_lists_variants_without_computing(
    tmp_path: Path, dataset: Path, capsys
) -> None:
    config = write_config(tmp_path, dataset, "[sweep]\nalpha = [3]\n")

    assert run.main(["--config", str(config), "--dry-run"]) == 0

    output = capsys.readouterr().out
    assert "pipeline" in output and "alpha=3" in output
    assert not (tmp_path / "results").exists()


def test_main_fails_when_no_subject_has_a_mask(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    PreprocessedDatasetManifest(
        status=ManifestStatus.COMPLETE,
        subjects=[make_subject(tmp_path, "x", with_mask=False)],
        bias_field_correction="fast",
        raw_manifest_fingerprint="raw",
    ).write(DatasetLayout(dataset_dir=dataset_dir).preprocessed_manifest_path())

    assert run.main(["--config", str(write_config(tmp_path, dataset_dir))]) == 1
