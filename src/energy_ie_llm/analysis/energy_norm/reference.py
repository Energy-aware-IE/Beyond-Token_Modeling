"""The reference loaded-idle ("static") power ``P_static_ref`` and its ``p_static_ref.json`` artifact.

``P_static_ref`` characterises the "median GPU" of the reference study (B0): one per-GPU value for
the whole workflow, so every study's device-corrected energy ``E_norm`` uses the same idle term. It
holds for one GPU type, partition and idle protocol; another GPU type needs its own reference. How
the value is taken from the reference study's per-(run, GPU) idle readings is a
:class:`StaticPowerReference` strategy, selected via Hydra ``_target_`` in the workflow config.
"""

from __future__ import annotations

import json
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd
from hydra.utils import instantiate

from energy_ie_llm.analysis.energy_norm.columns import GPU_POWER_COLUMN, UUID_COLUMN
from energy_ie_llm.analysis.energy_norm.records import IdleRecords

P_STATIC_REF_SCHEMA_VERSION = 1
# JSON field of the per-GPU reference (the per-run table column sums it over the run's GPUs).
P_STATIC_REF_GPU_FIELD = "p_static_ref_gpu_w"


class StaticPowerReference(ABC):
    """Strategy: one per-GPU reference idle power from a study's per-(run, GPU) readings."""

    @abstractmethod
    def estimate(self, gpus: pd.DataFrame) -> float:
        """Return the reference idle power of one GPU, in W.

        Args:
            gpus: Per-(run, GPU) readings with ``uuid`` and ``p_gpu_w``.
        """


@dataclass(frozen=True)
class MedianGpuReference(StaticPowerReference):
    """The median GPU: the median over GPUs of each GPU's median ``P_idle``.

    Taking each GPU's median first gives every GPU one vote, whatever its run count; a
    two-GPU run contributes one reading per GPU.

    Attributes:
        min_gpus: Fewest distinct GPUs a reference may rest on.
    """

    min_gpus: int = 2

    def __post_init__(self) -> None:
        """A median over GPUs needs more than one GPU."""
        assert self.min_gpus >= 2, f"min_gpus must be at least 2, got {self.min_gpus}"

    def estimate(self, gpus: pd.DataFrame) -> float:
        """Return the median over GPUs of the per-GPU median reading."""
        per_gpu = gpus.groupby(UUID_COLUMN)[GPU_POWER_COLUMN].median()
        assert len(per_gpu) >= self.min_gpus, (
            f"reference needs {self.min_gpus} GPUs, the study has {len(per_gpu)}"
        )
        value = float(per_gpu.median())
        assert math.isfinite(value) and value > 0.0, (
            f"reference idle power must be finite and positive: {value}"
        )
        return value


@dataclass(frozen=True)
class PStaticRef:
    """The universal static-power reference with its provenance (the ``p_static_ref.json`` payload).

    Attributes:
        p_static_ref_gpu_w: Reference idle power of one GPU, W.
        reference_study: Study whose idle readings set it.
        n_runs: Runs of the reference study the readings came from.
        n_gpus: Distinct GPUs among them.
        estimator: Hydra config of the :class:`StaticPowerReference` that produced it (provenance).
    """

    p_static_ref_gpu_w: float
    reference_study: str
    n_runs: int
    n_gpus: int
    estimator: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Reject a reference no analysis could use."""
        assert math.isfinite(self.p_static_ref_gpu_w) and self.p_static_ref_gpu_w > 0.0, (
            "P_static_ref must be finite and positive"
        )
        assert self.n_runs > 0 and self.n_gpus > 0, "a reference needs runs and GPUs"
        assert "_target_" in self.estimator, "the estimator provenance needs a _target_"

    def to_json(self) -> dict[str, Any]:
        """Return the ``p_static_ref.json`` payload."""
        return {
            "schema_version": P_STATIC_REF_SCHEMA_VERSION,
            P_STATIC_REF_GPU_FIELD: self.p_static_ref_gpu_w,
            "reference_study": self.reference_study,
            "n_runs": self.n_runs,
            "n_gpus": self.n_gpus,
            "estimator": dict(self.estimator),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> PStaticRef:
        """Build from a ``p_static_ref.json`` payload; the schema must be the current one."""
        assert payload.get("schema_version") == P_STATIC_REF_SCHEMA_VERSION, (
            f"p_static_ref.json schema {payload.get('schema_version')!r} is not {P_STATIC_REF_SCHEMA_VERSION}"
        )
        return cls(
            p_static_ref_gpu_w=float(payload[P_STATIC_REF_GPU_FIELD]),
            reference_study=str(payload["reference_study"]),
            n_runs=int(payload["n_runs"]),
            n_gpus=int(payload["n_gpus"]),
            estimator=MappingProxyType(dict(payload["estimator"])),
        )


def build_reference(config: Mapping[str, Any]) -> StaticPowerReference:
    """Instantiate the strategy from its Hydra ``_target_`` config and check its base class."""
    estimator = instantiate(dict(config), _convert_="all")
    assert isinstance(estimator, StaticPowerReference), (
        f"estimator must be a StaticPowerReference, got {estimator!r}"
    )
    return estimator


def estimate_reference(
    records: IdleRecords, study: str, estimator_config: Mapping[str, Any]
) -> PStaticRef:
    """Estimate ``P_static_ref`` from a study's idle records with the configured strategy.

    Args:
        records: Every ``idle_power.json`` of the reference study.
        study: Name of the reference study (provenance).
        estimator_config: Hydra config of the :class:`StaticPowerReference`.
    """
    estimator = build_reference(estimator_config)
    return PStaticRef(
        p_static_ref_gpu_w=estimator.estimate(records.gpus),
        reference_study=study,
        n_runs=len(records.runs),
        n_gpus=records.n_gpus,
        estimator=MappingProxyType(dict(estimator_config)),
    )


def write_p_static_ref(reference: PStaticRef, output: Path) -> None:
    """Write ``p_static_ref.json`` atomically (temporary file, then rename)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(reference.to_json(), indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def read_p_static_ref(path: Path) -> PStaticRef:
    """Read ``p_static_ref.json``."""
    return PStaticRef.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
