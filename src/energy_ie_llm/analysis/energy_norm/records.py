"""Read the ``idle_power.json`` records of a study: per-run energy split and per-GPU idle power."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_norm.columns import (
    DURATION_COLUMN,
    DYNAMIC_ENERGY_COLUMN,
    GPU_POWER_COLUMN,
    P_IDLE_COLUMN,
    RUN_ID_COLUMN,
    UUID_COLUMN,
)
from energy_ie_llm.analysis.idle_power.run import SCHEMA_VERSION as IDLE_POWER_SCHEMA_VERSION

# The record's prompt-averaged corrected energy, kept only to check it against the run table.
RECORD_ENERGY_COLUMN = "energy_record_j"
# Relative tolerance of ``P_idle_run`` against the sum of its per-GPU readings.
RTOL = 1e-9


@dataclass(frozen=True)
class IdleRun:
    """One run's idle power and prompt-averaged energy split, from its ``idle_power.json``.

    Field names are the table columns (``energy_norm.columns``).
    """

    run_id: str
    p_idle_w: float
    energy_record_j: float
    duration_s: float
    energy_dynamic_j: float


@dataclass(frozen=True)
class GpuReading:
    """Idle power of one GPU (by UUID) in one run."""

    run_id: str
    uuid: str
    p_gpu_w: float


@dataclass(frozen=True)
class IdleRecords:
    """Every ``idle_power.json`` of a study, in two tables.

    Attributes:
        runs: One row per run (:class:`IdleRun` fields).
        gpus: One row per (run, GPU) (:class:`GpuReading` fields).
    """

    runs: pd.DataFrame
    gpus: pd.DataFrame

    def __post_init__(self) -> None:
        """Reject empty, duplicated, non-positive or internally inconsistent records."""
        assert len(self.runs) > 0, "no idle-power records"
        assert self.runs[RUN_ID_COLUMN].is_unique, "two idle_power.json files name the same run"
        assert set(self.gpus[RUN_ID_COLUMN]) == set(self.runs[RUN_ID_COLUMN]), (
            "GPU readings and runs disagree"
        )
        assert (self.gpus[GPU_POWER_COLUMN] > 0).all(), "non-positive per-GPU idle power"
        assert (self.runs[P_IDLE_COLUMN] > 0).all() and (self.runs[DURATION_COLUMN] > 0).all(), (
            "non-positive run idle power or duration"
        )
        # E_norm swaps P_idle_run for n_gpus x the per-GPU reference: P_idle_run must be the per-GPU sum.
        summed = (
            self.gpus.groupby(RUN_ID_COLUMN)[GPU_POWER_COLUMN]
            .sum()
            .reindex(self.runs[RUN_ID_COLUMN])
        )
        assert np.allclose(summed.to_numpy(), self.runs[P_IDLE_COLUMN].to_numpy(), rtol=RTOL), (
            "a run's P_idle is not the sum of its per-GPU readings"
        )

    @property
    def n_gpus(self) -> int:
        """Distinct GPUs (UUIDs) the runs landed on."""
        return int(self.gpus[UUID_COLUMN].nunique())


def read_idle_record(path: Path) -> tuple[IdleRun, tuple[GpuReading, ...]]:
    """Read one ``<run_id>/idle_power.json`` into its run and its per-GPU readings.

    The record must carry the current ``idle_power`` schema and name the run of its directory.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    assert payload.get("schema_version") == IDLE_POWER_SCHEMA_VERSION, (
        f"{path}: idle_power schema {payload.get('schema_version')!r} is not {IDLE_POWER_SCHEMA_VERSION}"
    )
    assert payload["run_id"] == Path(path).parent.name, f"{path} names run {payload['run_id']}"
    prompts, devices = payload["prompts"], payload["gpus"]
    assert prompts and devices, f"{path}: no prompts or GPUs"
    run = IdleRun(
        run_id=payload["run_id"],
        p_idle_w=float(payload[P_IDLE_COLUMN]),
        energy_record_j=float(np.mean([prompt["energy_corrected_j"] for prompt in prompts])),
        duration_s=float(np.mean([prompt["latency_corrected_s"] for prompt in prompts])),
        energy_dynamic_j=float(payload[DYNAMIC_ENERGY_COLUMN]),
    )
    assert math.isfinite(run.energy_record_j) and math.isfinite(run.duration_s), (
        f"{path}: non-finite energy or duration"
    )
    gpus = tuple(
        GpuReading(run.run_id, str(device[UUID_COLUMN]), float(device[P_IDLE_COLUMN]))
        for device in devices
    )
    return run, gpus


def read_idle_records(paths: Iterable[Path]) -> IdleRecords:
    """Read every ``idle_power.json`` of a study.

    Args:
        paths: The records, one per run, each at ``<run_id>/idle_power.json``.

    Returns:
        The per-run and per-GPU tables.
    """
    records = [read_idle_record(Path(path)) for path in paths]
    runs = pd.DataFrame([asdict(run) for run, _ in records])
    gpus = pd.DataFrame([asdict(gpu) for _, readings in records for gpu in readings])
    return IdleRecords(runs=runs, gpus=gpus)
