"""Compare each window's DCGM energy with the BMC power of the same GPUs integrated over the same window."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.node_power.channels import GpuChannelMapping
from energy_ie_llm.analysis.node_power.runs import RUN_KEY, local_epoch

# Columns of one cached run file written by scripts/fetch_node_power.py (site-specific, not included).
CACHE_COLUMNS = ["metric", "t", "value"]
GPU_METRIC = "hpc.cluster.{node}.gpu{channel}.power"


def cache_path(cache_dir: Path, study: str, cell: str, repetition: int) -> Path:
    """Return the cache file of one run (same layout the fetch script writes)."""
    return cache_dir / study / cell / f"rep{int(repetition)}.csv"


class PowerSeriesStore(ABC):
    """Source of downloaded power series (W over POSIX seconds) per run and metric."""

    @abstractmethod
    def series(self, study: str, cell: str, repetition: int, metric: str) -> pd.Series:
        """Return one metric of one run, indexed by POSIX seconds, sorted."""


@dataclass(frozen=True)
class CsvSeriesStore(PowerSeriesStore):
    """Reads the CSV cache of ``scripts/fetch_node_power.py (site-specific, not included)``.

    Attributes:
        cache_dir: Root of the cache (``<cache_dir>/<study>/<cell>/rep<k>.csv``).
    """

    cache_dir: Path

    def series(self, study: str, cell: str, repetition: int, metric: str) -> pd.Series:
        """Return the cached series; fail if the run or the metric was not downloaded."""
        path = cache_path(Path(self.cache_dir), study, cell, repetition)
        assert path.is_file(), f"run not in the BMC telemetry cache: {path}"
        table = pd.read_csv(path)
        assert list(table.columns) == CACHE_COLUMNS, f"{path}: columns {list(table.columns)}"
        rows = table[table["metric"] == metric]
        assert len(rows), f"{path}: no samples of {metric}"
        return rows.set_index("t")["value"].sort_index()


def integrate(series: pd.Series, start: float, end: float) -> float:
    """Energy (J) of a power series over [start, end]: trapezoid over the samples, linear at the edges."""
    assert end > start, f"empty window {start}..{end}"
    t = series.index.to_numpy(dtype=float)
    assert t[0] <= start and t[-1] >= end, f"series {t[0]:.0f}..{t[-1]:.0f} does not cover {start:.0f}..{end:.0f}"
    inside = (t > start) & (t < end)
    grid = np.concatenate([[start], t[inside], [end]])
    power = np.interp(grid, t, series.to_numpy(dtype=float))
    return float(np.trapezoid(power, grid))


@dataclass(frozen=True)
class WindowComparison:
    """DCGM vs BMC energy of one window.

    Attributes:
        dcgm_j: The window's energy in the energy-model table (DCGM).
        bmc_j: BMC power of the run's GPUs integrated over the window, shifted by the BMC lag.
        duration_s: Window length.
        ratio: ``bmc_j / dcgm_j``.
    """

    dcgm_j: float
    bmc_j: float
    duration_s: float
    ratio: float


def compare_run(windows: pd.DataFrame, run: pd.Series, store: PowerSeriesStore, mapping: GpuChannelMapping,
                lag_s: float) -> pd.DataFrame:
    """Compare every window of one planned run; BMC timestamps are moved back by ``lag_s`` before integrating."""
    channels = [mapping.channel(bus) for bus in str(run["pci_bus_ids"]).split(",")]
    assert len(set(channels)) == len(channels), f"two GPUs of {run['run_dir']} map to one BMC channel"
    gpu_series = []
    for channel in channels:
        series = store.series(run["study"], run["cell"], run["repetition"], GPU_METRIC.format(node=run["node"], channel=channel))
        gpu_series.append(pd.Series(series.to_numpy(), index=series.index - lag_s))
    starts, ends = local_epoch(windows["active_start"]), local_epoch(windows["active_end"])
    rows = []
    for (_, window), start, end in zip(windows.iterrows(), starts, ends, strict=True):
        bmc = sum(integrate(series, start, end) for series in gpu_series)
        rows.append(WindowComparison(dcgm_j=float(window["energy_j"]), bmc_j=bmc, duration_s=end - start,
                                     ratio=bmc / float(window["energy_j"])).__dict__)
    return pd.concat([windows.reset_index(drop=True), pd.DataFrame(rows)], axis=1).assign(bmc_channels=",".join(map(str, channels)))


def covered(run: pd.Series, store: PowerSeriesStore, mapping: GpuChannelMapping, lag_s: float) -> bool:
    """Whether every GPU channel of the run has samples spanning all its windows (BMC telemetry has gaps, e.g. c134 in
    Sep-Oct 2026, where it holds a single stale sample)."""
    for bus in str(run["pci_bus_ids"]).split(","):
        metric = GPU_METRIC.format(node=run["node"], channel=mapping.channel(bus))
        index = store.series(run["study"], run["cell"], run["repetition"], metric).index - lag_s
        if not (index.min() <= run["t0"] and index.max() >= run["t1"]):
            return False
    return True


@dataclass(frozen=True)
class Comparison:
    """Window table of the covered runs and the planned runs BMC telemetry does not cover.

    Attributes:
        windows: One row per window of a covered run (``WindowComparison`` columns added).
        uncovered: Plan rows of runs left out because a GPU channel has no samples over their windows.
    """

    windows: pd.DataFrame
    uncovered: pd.DataFrame


def compare_all(windows: pd.DataFrame, plan: pd.DataFrame, store: PowerSeriesStore, mapping: GpuChannelMapping,
                lag_s: float) -> Comparison:
    """Window comparison over every planned run BMC telemetry covers; every window must belong to a planned run."""
    keyed = windows.groupby(RUN_KEY)
    assert len(keyed) == len(plan), f"{len(keyed)} runs in the windows but {len(plan)} planned"
    mask = plan.apply(lambda run: covered(run, store, mapping, lag_s), axis=1).astype(bool)
    parts = [compare_run(keyed.get_group(tuple(run[RUN_KEY])), run, store, mapping, lag_s)
             for _, run in plan[mask].iterrows()]
    assert parts, "no planned run is covered by BMC telemetry"
    table = pd.concat(parts, ignore_index=True)
    assert (table["dcgm_j"] > 0).all() and (table["bmc_j"] > 0).all(), "non-positive window energy"
    return Comparison(windows=table, uncovered=plan[~mask].reset_index(drop=True))


def summarise(table: pd.DataFrame, by: list[str], duration_bins: list[float]) -> pd.DataFrame:
    """Ratio statistics per group and window-length bin: median, 5/95 % quantiles, pooled ratio sum(BMC)/sum(DCGM)."""
    assert duration_bins == sorted(duration_bins) and len(duration_bins) >= 2, "duration_bins must be ascending"
    bins = pd.cut(table["duration_s"], duration_bins, right=False)
    binned = table.assign(duration_from_s=bins.map(lambda b: b.left).astype(float),
                          duration_to_s=bins.map(lambda b: b.right).astype(float))
    grouped = binned.groupby([*by, "duration_from_s", "duration_to_s"], observed=True, sort=True)
    out = grouped.agg(n_windows=("ratio", "size"), median_ratio=("ratio", "median"),
                      p05_ratio=("ratio", lambda r: r.quantile(0.05)), p95_ratio=("ratio", lambda r: r.quantile(0.95)),
                      bmc_j=("bmc_j", "sum"), dcgm_j=("dcgm_j", "sum")).reset_index()
    return out.assign(pooled_ratio=out["bmc_j"] / out["dcgm_j"]).drop(columns=["bmc_j", "dcgm_j"])
