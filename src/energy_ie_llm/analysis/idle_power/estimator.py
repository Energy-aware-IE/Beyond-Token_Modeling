"""Per-GPU idle power from the long-format DCGM samples inside the idle windows.

``power_usage`` is ``DCGM_FI_DEV_POWER_USAGE``, which NVML reports as a 1 s moving
average on Hopper; at 100 ms sampling, ten consecutive samples carry about one
independent reading. The median of a steady idle level is unaffected, but sample
counts overstate the evidence, so ``min_samples`` is sized in seconds of idle time.
``energy_corrected`` comes from the energy counter instead, so the estimate is
cross-checked against the counter's slope over the same windows.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from energy_ie_llm.analysis.idle_power.windows import IdleWindow, strategy_target

GPU_METRICS_FILE = "gpu_metrics.csv"
# Columns of gpu_metrics.csv the estimate needs (telemetry.dcgm.GPU_METRICS_LONG_COLUMNS).
SAMPLE_COLUMNS = ("timestamp", "gpu", "uuid", "gpu_util", "power_usage", "energy_consumption", "temperature")
# Column samples_within adds: index of the idle window a sample falls into.
WINDOW_COLUMN = "idle_window"
# DCGM reports the energy counter in millijoules.
MJ_PER_J = 1000.0


@dataclass(frozen=True)
class GpuIdlePower:
    """Idle power of one GPU and the evidence behind it.

    Attributes:
        gpu: DCGM GPU index as recorded in the CSV.
        uuid: GPU UUID, which identifies the physical device across runs.
        p_idle_w: Idle power estimate in watts.
        q25_w: Lower quartile of the idle samples in watts.
        q75_w: Upper quartile of the idle samples in watts.
        n_samples: Idle samples the estimate used.
        temperature_c: Median GPU temperature over the idle samples.
        p_idle_counter_w: Energy-counter slope over the idle windows in watts,
            the cross-check against the power gauge.
    """

    gpu: str
    uuid: str
    p_idle_w: float
    q25_w: float
    q75_w: float
    n_samples: int
    temperature_c: float
    p_idle_counter_w: float

    @property
    def iqr_w(self) -> float:
        """Interquartile range of the idle samples in watts."""
        return self.q75_w - self.q25_w

    @property
    def counter_gap(self) -> float:
        """Relative difference of the counter slope from the gauge median."""
        return (self.p_idle_counter_w - self.p_idle_w) / self.p_idle_w


class IdlePowerEstimator(ABC):
    """Strategy reducing idle-window samples to one idle power value per GPU."""

    @abstractmethod
    def estimate(self, samples: pd.DataFrame) -> tuple[GpuIdlePower, ...]:
        """Return the idle power of every GPU in ``samples``.

        Args:
            samples: Long-format rows (one per GPU per timestamp) restricted to the
                idle windows, with the ``SAMPLE_COLUMNS`` columns and ``WINDOW_COLUMN``.

        Returns:
            One estimate per GPU, ordered by GPU index.
        """

    @abstractmethod
    def settings(self) -> dict[str, Any]:
        """Return ``{"_target_": ..., **parameters}``, which re-instantiates this strategy."""


@dataclass(frozen=True)
class MedianIdlePowerEstimator(IdlePowerEstimator):
    """Median power of the zero-utilisation samples, gated on count, spread, and the counter.

    Attributes:
        min_samples: Fewest zero-utilisation samples per GPU. 100 is 10 s at 100 ms,
            about ten independent 1 s power averages; runs of G2/G3/Q0/E0 have >= 291.
        max_iqr_w: Largest accepted interquartile range; a wider spread means the
            windows still contain power transients (observed IQR on B0: 0.3-6.1 W).
        max_counter_gap: Largest accepted relative difference between the counter
            slope and the gauge median (observed on G2/G3/Q0/E0: -1.4 % to +1.8 %).
    """

    min_samples: int = 100
    max_iqr_w: float = 10.0
    max_counter_gap: float = 0.05

    def __post_init__(self) -> None:
        """Reject thresholds that would accept no estimate or every estimate."""
        assert self.min_samples >= 1, "min_samples must be positive"
        assert math.isfinite(self.max_iqr_w) and self.max_iqr_w > 0.0, "max_iqr_w must be finite and positive"
        assert 0.0 < self.max_counter_gap < 1.0, "max_counter_gap must be in (0, 1)"

    def estimate(self, samples: pd.DataFrame) -> tuple[GpuIdlePower, ...]:
        """Return the gated median idle power of every GPU."""
        assert not samples.empty, "no telemetry samples fall inside the idle windows"
        gpus = sorted(samples["gpu"].astype(str).unique(), key=int)
        return tuple(self._gpu(gpu, samples[samples["gpu"].astype(str) == gpu]) for gpu in gpus)

    def settings(self) -> dict[str, Any]:
        """Return the target and gates of this estimator."""
        return {"_target_": strategy_target(self), **asdict(self)}

    def _gpu(self, gpu: str, window_rows: pd.DataFrame) -> GpuIdlePower:
        """Return the gated estimate of one GPU from its idle-window samples."""
        rows = window_rows[window_rows["gpu_util"] == 0.0]
        assert len(rows) >= self.min_samples, (
            f"GPU {gpu}: {len(rows)} zero-utilisation idle samples, need at least {self.min_samples}"
        )
        uuids = rows["uuid"].unique()
        assert len(uuids) == 1, f"GPU index {gpu} maps to several UUIDs: {list(uuids)}"
        power = rows["power_usage"]
        estimate = GpuIdlePower(
            gpu=gpu,
            uuid=str(uuids[0]),
            p_idle_w=float(power.median()),
            q25_w=float(power.quantile(0.25)),
            q75_w=float(power.quantile(0.75)),
            n_samples=int(len(rows)),
            temperature_c=float(rows["temperature"].median()),
            p_idle_counter_w=counter_slope_w(gpu, window_rows),
        )
        assert estimate.p_idle_w > 0.0, f"GPU {gpu}: non-positive idle power {estimate.p_idle_w}"
        assert estimate.iqr_w <= self.max_iqr_w, (
            f"GPU {gpu}: idle power IQR {estimate.iqr_w:.2f} W exceeds {self.max_iqr_w} W; "
            "the idle windows still contain transients"
        )
        assert abs(estimate.counter_gap) <= self.max_counter_gap, (
            f"GPU {gpu}: energy-counter idle power {estimate.p_idle_counter_w:.1f} W differs from the "
            f"gauge median {estimate.p_idle_w:.1f} W by more than {self.max_counter_gap:.0%}"
        )
        return estimate


def read_gpu_samples(artifacts_dir: Path) -> pd.DataFrame:
    """Read the columns of ``gpu_metrics.csv`` the idle estimate needs.

    Args:
        artifacts_dir: ``<run>/artifacts``.

    Returns:
        Long-format samples with parsed (naive local) timestamps, sorted by time.
    """
    path = artifacts_dir / GPU_METRICS_FILE
    assert path.is_file(), f"GPU telemetry is missing: {path}"
    frame = pd.read_csv(path, usecols=list(SAMPLE_COLUMNS), dtype={"gpu": str, "uuid": str})
    assert not frame.empty, f"GPU telemetry is empty: {path}"
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601")
    # Unparseable values would silently drop out of the median; fail instead.
    for column in ("gpu_util", "power_usage", "energy_consumption", "temperature"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    assert frame["timestamp"].notna().all(), f"unparseable timestamps in {path}"
    # NaN never equals zero, so a missing utilisation would silently drop the sample.
    for column in ("gpu_util", "power_usage", "energy_consumption"):
        assert frame[column].notna().all(), f"missing {column} samples in {path}"
    return frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def samples_within(samples: pd.DataFrame, windows: Sequence[IdleWindow]) -> pd.DataFrame:
    """Return the samples that fall inside any of the windows (bounds inclusive).

    Args:
        samples: Long-format samples with a ``timestamp`` column.
        windows: Disjoint idle windows of the run.

    Returns:
        The matching rows in time order, tagged with their window index in ``WINDOW_COLUMN``.
    """
    assert windows, "no idle windows to restrict the samples to"
    timestamps = samples["timestamp"]
    parts = [
        samples[timestamps.between(pd.Timestamp(window.start), pd.Timestamp(window.end))].assign(
            **{WINDOW_COLUMN: index}
        )
        for index, window in enumerate(windows)
    ]
    tagged = pd.concat(parts)
    assert not tagged.index.duplicated().any(), "idle windows overlap"
    return tagged


def counter_slope_w(gpu: str, window_rows: pd.DataFrame) -> float:
    """Return one GPU's energy-counter slope over its idle windows, in watts.

    Args:
        gpu: GPU index, for messages.
        window_rows: The GPU's samples inside the idle windows, tagged with ``WINDOW_COLUMN``.

    Returns:
        Summed counter increase over summed sampled duration of the windows.
    """
    grouped = window_rows.sort_values("timestamp", kind="mergesort").groupby(WINDOW_COLUMN)
    energy_j = (grouped["energy_consumption"].last() - grouped["energy_consumption"].first()) / MJ_PER_J
    seconds = (grouped["timestamp"].last() - grouped["timestamp"].first()).dt.total_seconds()
    assert (energy_j >= 0.0).all(), f"GPU {gpu}: the energy counter decreased inside an idle window"
    assert seconds.sum() > 0.0, f"GPU {gpu}: idle windows hold no sampled duration"
    return float(energy_j.sum() / seconds.sum())


def total_idle_power(gpus: Sequence[GpuIdlePower]) -> float:
    """Return the idle power summed over GPUs, the way the corrected energy sums them."""
    assert gpus, "cannot sum the idle power of zero GPUs"
    return sum(gpu.p_idle_w for gpu in gpus)
