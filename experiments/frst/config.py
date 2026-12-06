"""Experiment configuration and expansion of the FRST variants to evaluate."""

import itertools
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .variants import PIPELINE, FrstSpec

PIPELINE_NAME = "pipeline"
ORIGINAL_NAME = "original"


class ExperimentConfig(BaseModel):
    """Settings of one FRST experiment run (see ``config.example.toml``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_dir: Path = Field(description="Preprocessed dataset to evaluate on.")
    output_dir: Path = Field(
        default=Path("experiments/frst/results"),
        description="Directory that receives results.csv and variants.json.",
    )
    max_subjects: int | None = Field(
        default=None, gt=0, description="Random subset size; omit to use all subjects."
    )
    seed: int = Field(default=0, description="Seed of the subject subset.")
    lesion_margin: int = Field(
        default=1, ge=0, description="Voxels a lesion is widened by before scoring."
    )
    exclusion_radius: int = Field(
        default=4, ge=0, description="Voxels around lesions with no background peaks."
    )
    peak_min_distance: int = Field(
        default=3, ge=1, description="Minimum voxel distance between background peaks."
    )
    recall_at: tuple[int, ...] = Field(
        default=(5, 20), min_length=1, description="K values of the recall@K metric."
    )
    clutter_fractions: tuple[float, ...] = Field(
        default=(0.05, 0.1),
        min_length=1,
        description=(
            "Fractions of a subject's map maximum for the peaks>P% columns, which "
            "count the background peaks that stand out on a linear grey scale."
        ),
    )
    sweep_mode: Literal["one_at_a_time", "grid"] = Field(
        default="one_at_a_time",
        description=(
            "'one_at_a_time' varies each swept field from the base on its own; "
            "'grid' evaluates every combination of the swept values."
        ),
    )
    base: dict[str, Any] = Field(
        default_factory=dict,
        description="FrstSpec overrides every swept variant starts from.",
    )
    sweep: dict[str, list[Any]] = Field(
        default_factory=dict, description="FrstSpec fields mapped to values to try."
    )
    variants: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Extra hand-written variants; an optional 'name' key names one.",
    )

    @field_validator("clutter_fractions")
    @classmethod
    def valid_fractions(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        """Require fractions above 0 and at most 1."""
        if any(not 0 < value <= 1 for value in values):
            raise ValueError("clutter_fractions must be above 0 and at most 1")
        return values


def load_config(path: Path) -> ExperimentConfig:
    """Read and validate an experiment TOML file."""
    with path.open("rb") as file:
        return ExperimentConfig.model_validate(tomllib.load(file))


def expand_variants(config: ExperimentConfig) -> list[tuple[str, FrstSpec]]:
    """Return the named, de-duplicated variants of ``config``.

    The reference variants come first: ``pipeline`` is the FRST the pipeline
    computes now and ``original`` the one it computed before the winner of an
    earlier experiment was ported. A variant with the same settings as an earlier
    one is dropped, so each distinct FRST is computed once.
    """
    variants: list[tuple[str, FrstSpec]] = []
    seen: set[FrstSpec] = set()
    for name, spec in _named_specs(config):
        if spec not in seen:
            seen.add(spec)
            variants.append((name, spec))
    return variants


def variant_lookup(config: ExperimentConfig) -> dict[str, FrstSpec]:
    """Map every variant name to its settings, including names of dropped variants.

    Use it to find a variant by the name it was given in the configuration, even
    when another variant with the same settings is the one that is computed.
    """
    return dict(_named_specs(config))


def _named_specs(config: ExperimentConfig) -> list[tuple[str, FrstSpec]]:
    """Validate every candidate variant and reject a name used for two settings."""
    candidates: list[tuple[str, dict[str, Any]]] = [
        (PIPELINE_NAME, PIPELINE.model_dump()),
        (ORIGINAL_NAME, {}),
    ]
    if config.base:
        candidates.append(("base", dict(config.base)))

    if config.sweep_mode == "grid":
        keys = list(config.sweep)
        for values in itertools.product(*(config.sweep[key] for key in keys)):
            overrides = dict(zip(keys, values))
            candidates.append((_label(overrides), {**config.base, **overrides}))
    else:
        for key, values in config.sweep.items():
            for value in values:
                candidates.append((_label({key: value}), {**config.base, key: value}))

    for index, custom in enumerate(config.variants, start=1):
        overrides = dict(custom)
        name = str(overrides.pop("name", f"custom-{index}"))
        candidates.append((name, {**config.base, **overrides}))

    named: dict[str, FrstSpec] = {}
    for name, overrides in candidates:
        spec = FrstSpec.model_validate(overrides)
        if named.setdefault(name, spec) != spec:
            raise ValueError(f"Duplicate variant name: {name}")
    return list(named.items())


def _label(overrides: dict[str, Any]) -> str:
    """Name a swept variant after the values it changes."""
    return ",".join(f"{key}={value}" for key, value in overrides.items())
