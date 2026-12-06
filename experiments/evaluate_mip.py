"""Compare every "mIP" experiment on its held-out test split.

uv run python -m experiments.evaluate_mip --experiments-root /path/to/experiments

For each experiment directory whose name contains the filter (default "mIP"),
the detector runs once per test subject and the student's candidate filter is
applied at each requested threshold. The experiments' own inference and
evaluation artifacts are never modified.
"""

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from microbleednet.constants import (
    DETECTOR_STAGE,
    DETECTOR_THRESHOLD,
    DISCRIMINATOR_PATCH_SIZE,
    MAXIMUM_ELLIPTICITY,
    MINIMUM_BRAIN_DISTANCE_MM,
    MINIMUM_VOLUME_MM3,
    STUDENT_STAGE,
    VARIANT_INDEX,
)
from microbleednet.core import io as core_io
from microbleednet.core.common.metrics import aggregate_metrics, score_masks
from microbleednet.core.datamodels import EvaluationAggregate, EvaluationMetrics
from microbleednet.core.engines import inference as core_inference
from microbleednet.core.engines import processor as core_processor
from microbleednet.orchestration.layouts import DatasetLayout, ExperimentLayout
from microbleednet.orchestration.manifests import (
    Manifest,
    ManifestStatus,
    PreprocessedDatasetManifest,
    PreprocessedSubject,
    RawDatasetManifest,
    SplitManifest,
    TrainManifest,
)
from microbleednet.orchestration.pipes.infer import load_inference_models
from microbleednet.orchestration.utils import release_gpu_memory, resolve_subjects

logger = logging.getLogger("evaluate_mip")

DEFAULT_THRESHOLDS = (0.0, 0.5)
# Fields that manifests from other branches (e.g. postprocess) carry but this
# branch's schemas reject. Ignoring them drops that provenance, nothing else.
UNSUPPORTED_MANIFEST_FIELDS = frozenset({"point_annotation_radius_mm"})


def drop_unsupported_fields(payload: Any) -> Any:
    """Recursively remove unsupported keys from parsed manifest JSON."""
    if isinstance(payload, dict):
        return {
            key: drop_unsupported_fields(value)
            for key, value in payload.items()
            if key not in UNSUPPORTED_MANIFEST_FIELDS
        }
    if isinstance(payload, list):
        return [drop_unsupported_fields(item) for item in payload]
    return payload


def read_manifest[ManifestType: Manifest](
    manifest_type: type[ManifestType], path: Path
) -> ManifestType:
    """Validate a manifest after dropping fields this schema does not define."""
    return manifest_type.model_validate(
        drop_unsupported_fields(core_io.read_json(path))
    )


@dataclass(frozen=True)
class ExperimentResult:
    """Pooled test-split metrics for one experiment at each student threshold."""

    name: str
    subject_count: int
    by_threshold: dict[float, EvaluationAggregate]


def find_experiments(root: Path, name_filter: str) -> list[Path]:
    """Return sorted immediate subdirectories whose name contains the filter."""
    return sorted(
        path for path in root.iterdir() if path.is_dir() and name_filter in path.name
    )


def check_experiment_ready(layout: ExperimentLayout) -> str | None:
    """Return why the experiment cannot be evaluated, or None when it can."""
    for label, path in (
        ("train manifest", layout.train_manifest_path()),
        ("split manifest", layout.split_manifest_path()),
        ("detector checkpoint", layout.best_checkpoint_path(DETECTOR_STAGE)),
        ("student checkpoint", layout.best_checkpoint_path(STUDENT_STAGE)),
    ):
        if not path.is_file():
            return f"missing {label}: {path}"
    if read_manifest(TrainManifest, layout.train_manifest_path()).status is not (
        ManifestStatus.COMPLETE
    ):
        return "training is not complete"
    return None


def predict_test_masks(
    subject: PreprocessedSubject,
    detector: torch.nn.Module,
    student: torch.nn.Module,
    thresholds: Sequence[float],
    use_amp: bool,
) -> dict[float, np.ndarray]:
    """Return source-space binary detections for each student threshold."""
    variant = subject.variants[VARIANT_INDEX]
    volume_image = core_io.load_volume(variant.volume_path)
    volume = core_io.nifti_to_numpy(volume_image)
    frst = core_io.nifti_to_numpy(core_io.load_volume(variant.frst_path))
    brain_mask = core_io.nifti_to_numpy(core_io.load_volume(subject.brain_mask_path))
    voxel_sizes = core_io.voxel_sizes(volume_image)
    original_volume = core_io.load_volume(subject.original_volume_path)

    detector_probability = core_inference.infer_detector(
        detector, volume, frst, use_amp
    )
    masks = {}
    for threshold in thresholds:
        retained = core_inference.infer_discriminator(
            student,
            volume,
            frst,
            detector_probability,
            DETECTOR_THRESHOLD,
            DISCRIMINATOR_PATCH_SIZE,
            threshold,
            use_amp,
        )
        final_mask = core_processor.postprocess(
            retained,
            brain_mask,
            voxel_sizes,
            MINIMUM_VOLUME_MM3,
            MAXIMUM_ELLIPTICITY,
            MINIMUM_BRAIN_DISTANCE_MM,
        )
        restored = core_processor.volume_ops.restore_cropped_volume(
            final_mask, subject.bounding_box, original_volume
        )
        masks[threshold] = core_io.nifti_to_numpy(restored)
    return masks


def evaluate_experiment(
    experiment_dir: Path,
    thresholds: Sequence[float],
    device_name: str,
    use_amp: bool,
    dataset_dir_override: Path | None,
) -> ExperimentResult:
    """Score one experiment's held-out test subjects at every threshold."""
    layout = ExperimentLayout(experiment_dir=experiment_dir)
    split = read_manifest(SplitManifest, layout.split_manifest_path())
    dataset_layout = DatasetLayout(
        dataset_dir=dataset_dir_override or Path(split.dataset_dir)
    )
    preprocessed = read_manifest(
        PreprocessedDatasetManifest, dataset_layout.preprocessed_manifest_path()
    )
    raw = read_manifest(RawDatasetManifest, dataset_layout.raw_manifest_path())
    mask_paths = {subject.subject_id: subject.mask_path for subject in raw.subjects}
    subjects = resolve_subjects(preprocessed.subjects, split.test_subject_ids)

    detector, student = load_inference_models(
        device_name,
        layout.best_checkpoint_path(DETECTOR_STAGE),
        layout.best_checkpoint_path(STUDENT_STAGE),
    )
    metrics: dict[float, list[EvaluationMetrics]] = {t: [] for t in thresholds}
    try:
        for index, subject in enumerate(subjects, start=1):
            mask_path = mask_paths[subject.subject_id]
            if mask_path is None:
                raise ValueError(
                    f"Subject '{subject.subject_id}' has no reference mask"
                )
            logger.info(
                "[%s] subject %d/%d: %s",
                experiment_dir.name,
                index,
                len(subjects),
                subject.subject_id,
            )
            reference = core_io.nifti_to_numpy(core_io.load_volume(mask_path))
            predictions = predict_test_masks(
                subject, detector, student, thresholds, use_amp
            )
            for threshold, prediction in predictions.items():
                metrics[threshold].append(score_masks(prediction, reference))
    finally:
        del detector
        del student
        release_gpu_memory()

    return ExperimentResult(
        name=experiment_dir.name,
        subject_count=len(subjects),
        by_threshold={t: aggregate_metrics(m) for t, m in metrics.items()},
    )


def top_experiments(
    results: Sequence[ExperimentResult], threshold: float
) -> list[ExperimentResult]:
    """Return every experiment tied for the most detected lesions."""
    if not results:
        return []
    best = max(r.by_threshold[threshold].detected_reference_clusters for r in results)
    return [
        r
        for r in results
        if r.by_threshold[threshold].detected_reference_clusters == best
    ]


def format_report(
    results: Sequence[ExperimentResult], thresholds: Sequence[float]
) -> str:
    """Render a per-experiment table and the winner at each threshold."""
    width = max([len("experiment"), *(len(r.name) for r in results)])
    header = f"{'experiment':<{width}}  {'test subjects':>13}"
    for threshold in thresholds:
        header += f"  {f'detected@{threshold:g}':>14}  {f'FP@{threshold:g}':>8}"
    lines = [header, "-" * len(header)]
    for result in results:
        line = f"{result.name:<{width}}  {result.subject_count:>13}"
        for threshold in thresholds:
            aggregate = result.by_threshold[threshold]
            line += (
                f"  {aggregate.detected_reference_clusters:>14}"
                f"  {aggregate.false_positive:>8}"
            )
        lines.append(line)
    lines.append("")
    for threshold in thresholds:
        winners = top_experiments(results, threshold)
        count = winners[0].by_threshold[threshold].detected_reference_clusters
        names = ", ".join(w.name for w in winners)
        lines.append(
            f"Most lesions detected at student threshold {threshold:g}: "
            f"{names} ({count})"
        )
    return "\n".join(lines)


def write_csv(
    path: Path, results: Sequence[ExperimentResult], thresholds: Sequence[float]
) -> None:
    """Write one row per experiment and threshold with the pooled metrics."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "experiment",
                "student_threshold",
                "test_subjects",
                "detected_clusters",
                "false_positive",
                "false_negative",
                "cluster_tpr",
                "cluster_precision",
            ]
        )
        for result in results:
            for threshold in thresholds:
                aggregate = result.by_threshold[threshold]
                writer.writerow(
                    [
                        result.name,
                        threshold,
                        result.subject_count,
                        aggregate.detected_reference_clusters,
                        aggregate.false_positive,
                        aggregate.false_negative,
                        f"{aggregate.cluster_tpr:.4f}",
                        f"{aggregate.cluster_precision:.4f}",
                    ]
                )


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--experiments-root",
        type=Path,
        required=True,
        help="Directory containing the experiment directories.",
    )
    parser.add_argument(
        "--name-filter",
        default="mIP",
        help="Evaluate experiments whose directory name contains this text.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Student thresholds to evaluate.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override the dataset path recorded in each split manifest.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable bfloat16 autocast (it is only used on CUDA).",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    thresholds = list(dict.fromkeys(args.thresholds))
    use_amp = args.device.startswith("cuda") and not args.no_amp

    experiments = find_experiments(args.experiments_root, args.name_filter)
    if not experiments:
        logger.error(
            "No experiment directories containing '%s' under %s",
            args.name_filter,
            args.experiments_root,
        )
        return 1
    logger.info(
        "Found %d experiments: %s", len(experiments), [e.name for e in experiments]
    )

    results: list[ExperimentResult] = []
    failures: list[tuple[str, str]] = []
    for experiment_dir in experiments:
        reason = check_experiment_ready(ExperimentLayout(experiment_dir=experiment_dir))
        if reason is None:
            try:
                results.append(
                    evaluate_experiment(
                        experiment_dir,
                        thresholds,
                        args.device,
                        use_amp,
                        args.dataset_dir,
                    )
                )
                continue
            except Exception as error:
                logger.exception("Evaluation failed for %s", experiment_dir.name)
                reason = f"{type(error).__name__}: {error}"
        failures.append((experiment_dir.name, reason))

    if results:
        print()
        print(format_report(results, thresholds))
        if args.csv:
            write_csv(args.csv, results, thresholds)
            print(f"\nWrote {args.csv}")
    for name, reason in failures:
        print(f"SKIPPED {name}: {reason}", file=sys.stderr)
    return 0 if results and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
