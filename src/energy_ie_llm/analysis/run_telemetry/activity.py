"""What the GPUs were doing, read from the run's 100 ms DCGM CSV.

``DCGM_FI_DEV_GPU_UTIL`` only says that a kernel was resident, so it pins near 100 %
whether decode is bandwidth-bound or prefill is compute-bound. The profiling fields
(SM, tensor-pipe and DRAM activity) and the clocks that give their cycle ratios a time
base are what tells the two apart; they exist from ``gpu_metrics.csv`` schema 3 on and
read as NaN for older runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from energy_ie_llm.telemetry.dcgm import GpuMetricsCsvSchema, read_gpu_metrics_csv_schema

UTILISATION = "gpu_util"
POWER_VIOLATION = "power_violation"
SM_ACTIVE = "sm_active"
DRAM_ACTIVE = "dram_active"
TENSOR_ACTIVE = "tensor_active"
SM_CLOCK = "sm_clock"
MEM_CLOCK = "mem_clock"
# Cumulative energy counter in mJ (schema 1 on); the sample timeline weights intervals by it.
ENERGY = "energy_consumption"
# Columns averaged over the window; absent from older schemas, then all NaN.
ACTIVITY_COLUMNS: tuple[str, ...] = (SM_ACTIVE, DRAM_ACTIVE, TENSOR_ACTIVE, SM_CLOCK, MEM_CLOCK)
READ_COLUMNS: tuple[str, ...] = ("timestamp", "gpu", UTILISATION, POWER_VIOLATION, ENERGY, *ACTIVITY_COLUMNS)
RATIO_COLUMNS: tuple[str, ...] = (SM_ACTIVE, DRAM_ACTIVE, TENSOR_ACTIVE)
CLOCK_COLUMNS: tuple[str, ...] = (SM_CLOCK, MEM_CLOCK)


@dataclass(frozen=True)
class GpuActivity:
    """Per-GPU DCGM samples of one run, indexed by naive local timestamp.

    Attributes:
        frame: One row per GPU and scrape with ``gpu`` and the ``READ_COLUMNS`` values.
        schema: The ``gpu_metrics.csv`` layout the file was written with.
    """

    frame: pd.DataFrame
    schema: GpuMetricsCsvSchema

    @property
    def collects_activity(self) -> bool:
        """Return whether the file's schema has the activity columns at all."""
        return self.schema.has(SM_ACTIVE)

    @property
    def prof_available(self) -> bool:
        """Return whether the run collected the profiling activity fields."""
        return self.schema.has(SM_ACTIVE) and bool(self.frame[SM_ACTIVE].notna().any())

    @property
    def clocks_available(self) -> bool:
        """Return whether the run collected the SM and memory clocks."""
        return self.schema.has(SM_CLOCK) and bool(self.frame[SM_CLOCK].notna().any())

    def utilisation(self) -> pd.Series:
        """Return DCGM utilisation in percent, averaged over the GPUs of the run."""
        return self.frame.groupby(level=0)[UTILISATION].mean().sort_index()

    def between(self, start: datetime, end: datetime) -> pd.DataFrame:
        """Return every per-GPU sample inside ``[start, end]``."""
        return self.frame.loc[start:end]  # type: ignore[misc]


def read_gpu_activity(path: Path) -> GpuActivity:
    """Read the DCGM CSV columns the serving description uses.

    Values are taken as written: this reader serves an analysis of finished runs, and
    the scraper already rejected out-of-domain required values when it wrote them.

    Args:
        path: ``<run>/artifacts/gpu_metrics.csv``.

    Returns:
        The run's per-GPU activity, NaN in every column the file's schema predates.
    """
    assert path.exists(), f"GPU metrics CSV not found: {path}"
    schema = read_gpu_metrics_csv_schema(path)
    present = [column for column in READ_COLUMNS if schema.has(column)]
    frame = pd.read_csv(path, usecols=present, parse_dates=["timestamp"])
    for column in READ_COLUMNS[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") if column in present else float("nan")
    assert_activity_domains(frame, path)
    return GpuActivity(frame=frame.set_index("timestamp").sort_index(), schema=schema)


def assert_activity_domains(frame: pd.DataFrame, path: Path) -> None:
    """Reject activity values the scraper's domains would have refused.

    Missing values stay allowed (older schemas, or a blank optional cell); a present
    ratio outside ``[0, 1]`` or a non-positive clock means the file is corrupt, and a
    mean over it would be silently wrong.

    Args:
        frame: Per-GPU samples with numeric activity columns.
        path: File they were read from, for the message.
    """
    for column in RATIO_COLUMNS:
        present = frame[column].dropna()
        assert present.between(0.0, 1.0).all(), f"{path}: {column} outside [0, 1]: {present[~present.between(0.0, 1.0)].iloc[0]}"
    for column in CLOCK_COLUMNS:
        present = frame[column].dropna()
        assert (present > 0.0).all(), f"{path}: non-positive {column}"
