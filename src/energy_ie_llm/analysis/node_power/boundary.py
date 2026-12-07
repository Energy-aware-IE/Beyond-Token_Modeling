"""Measurement boundary of window energy: the job's GPUs (DCGM), the job's allocation, the whole node.

ICS 2027 validation plan items P1.2 (boundary sensitivity), P2.7 (equation at the node boundary) and P2.8
(allocation granularity). Whole-node runs (X0) give, per window, BMC telemetry node power next to the DCGM energy
of the job's GPUs. A node power model fitted on them,

    P_node = base_w + gpu_factor * (P_job_gpus + n_idle * idle_gpu_w),

carries every other window (shared nodes, DCGM only) to the allocation or node boundary:

    node:        E = base_w * t + gpu_factor * (E_dcgm + n_idle * idle_gpu_w * t)
    allocation:  E = (n_gpus / 4) * base_w * t + gpu_factor * E_dcgm

``gpu_factor`` maps GPU board power to the node's input power (conversion losses, GPU-side components that
scale with GPU power); ``base_w`` is the host power not explained by GPU load (CPU side and the constant part of
the GPU side). Which physical parts these hold is not documented by the site. The job's GPUs enter
with DCGM power, idle GPUs with BMC power: the two sensors agree within ~1 % on windows of a minute and more
(plan P1.1), which the measurement asserts per study. The BMC lag measured on the GPU channels is applied to
the node-level IPMI series too (an assumption; not cross-checked).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.node_power.channels import GpuChannelMapping
from energy_ie_llm.analysis.node_power.compare import GPU_METRIC, PowerSeriesStore, integrate
from energy_ie_llm.analysis.node_power.runs import RUN_KEY, local_epoch

NODE_GPUS = 4
NODE_METRIC = "hpc.cluster.{node}.{suffix}"
# Node-level series of one window: (BMC telemetry suffix, output column in J).
NODE_SERIES = (("power", "node_j"), ("cpu.power.acc", "cpu_side_j"), ("gpu.power.acc", "gpu_side_j"))
SOCKETS = ("cpu0.power", "cpu1.power")
ENERGY_J, TIME_S, N_GPUS = "energy_j", "time_s", "n_gpus"
GPU_ENERGY_J = "energy_gpu_j"
# Pooled DCGM / BMC energy of a study's own GPUs must lie in this band (P1.1: 0.99-1.01 on long windows); a wrong
# channel mapping (own and idle swapped) falls far outside it.
DCGM_BMC_BAND = (0.95, 1.05)


@dataclass(frozen=True)
class RunSeries:
    """BMC telemetry series of one whole-node run, timestamps moved back by the BMC lag.

    Attributes:
        node: Node-level series by output column (``NODE_SERIES``).
        sockets: The two CPU-socket series.
        own: BMC series of the job's GPUs.
        idle: BMC series of the node's other GPUs.
    """

    node: tuple[tuple[str, pd.Series], ...]
    sockets: tuple[pd.Series, ...]
    own: tuple[pd.Series, ...]
    idle: tuple[pd.Series, ...]


def load_run_series(run: pd.Series, store: PowerSeriesStore, mapping: GpuChannelMapping, lag_s: float) -> RunSeries:
    """Read every series a whole-node run needs from the cache."""
    def shifted(metric: str) -> pd.Series:
        series = store.series(run["study"], run["cell"], run["repetition"], metric)
        return pd.Series(series.to_numpy(), index=series.index - lag_s)

    node = run["node"]
    own = {mapping.channel(bus) for bus in str(run["pci_bus_ids"]).split(",")}
    gpu = {channel: shifted(GPU_METRIC.format(node=node, channel=channel)) for channel in range(NODE_GPUS)}
    return RunSeries(
        node=tuple((column, shifted(NODE_METRIC.format(node=node, suffix=suffix))) for suffix, column in NODE_SERIES),
        sockets=tuple(shifted(NODE_METRIC.format(node=node, suffix=suffix)) for suffix in SOCKETS),
        own=tuple(gpu[c] for c in sorted(own)), idle=tuple(gpu[c] for c in sorted(set(gpu) - own)))


@dataclass(frozen=True)
class NodeWindowEnergy:
    """BMC telemetry energies (J) of one window of a whole-node run.

    Attributes:
        node_j, cpu_side_j, gpu_side_j: Node power and its two sides.
        sockets_j: The two CPU sockets.
        own_bmc_j, idle_bmc_j: BMC power of the job's GPUs and of the node's other GPUs.
        duration_s: Window length (active span).
        n_idle: GPUs of the node the job does not use.
    """

    node_j: float
    cpu_side_j: float
    gpu_side_j: float
    sockets_j: float
    own_bmc_j: float
    idle_bmc_j: float
    duration_s: float
    n_idle: int


def window_energy(series: RunSeries, start: float, end: float) -> NodeWindowEnergy:
    """Integrate every series of a run over one window."""
    node = {column: integrate(s, start, end) for column, s in series.node}
    return NodeWindowEnergy(**node, sockets_j=sum(integrate(s, start, end) for s in series.sockets),
                            own_bmc_j=sum(integrate(s, start, end) for s in series.own),
                            idle_bmc_j=sum(integrate(s, start, end) for s in series.idle),
                            duration_s=end - start, n_idle=len(series.idle))


def measure_run(windows: pd.DataFrame, run: pd.Series, store: PowerSeriesStore, mapping: GpuChannelMapping,
                lag_s: float) -> pd.DataFrame:
    """Node, CPU-side, socket and per-GPU (own / idle) BMC energy of every window of one whole-node run."""
    assert windows[N_GPUS].nunique() == 1, f"{run['run_dir']}: windows with different GPU counts"
    series = load_run_series(run, store, mapping, lag_s)
    assert len(series.own) == int(windows[N_GPUS].iloc[0]), f"{run['run_dir']}: GPU channels vs n_gpus"
    starts, ends = local_epoch(windows["active_start"]), local_epoch(windows["active_end"])
    rows = [asdict(window_energy(series, start, end)) for start, end in zip(starts, ends, strict=True)]
    table = pd.concat([windows.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    # The model is applied with time_s; it must be the span the energies are integrated over.
    assert np.allclose(table[TIME_S], table["duration_s"], rtol=1e-3), f"{run['run_dir']}: time_s != active span"
    return table


def measure_windows(windows: pd.DataFrame, plan: pd.DataFrame, store: PowerSeriesStore, mapping: GpuChannelMapping,
                    lag_s: float) -> pd.DataFrame:
    """Node-boundary measurements of every window of every planned whole-node run."""
    keyed = windows.groupby(RUN_KEY)
    assert len(keyed) == len(plan), f"{len(keyed)} runs in the windows but {len(plan)} planned"
    table = pd.concat([measure_run(keyed.get_group(tuple(run[RUN_KEY])), run, store, mapping, lag_s)
                       for _, run in plan.iterrows()], ignore_index=True)
    # The node's two sides add up to the node power (BMC telemetry invariant).
    sides = (table["gpu_side_j"] + table["cpu_side_j"]) / table["node_j"]
    assert sides.between(0.99, 1.01).all(), f"gpu + cpu side != node power: {sides.min():.4f}..{sides.max():.4f}"
    # Own channels really are the job's GPUs: DCGM and BMC agree on them (a swapped mapping would not).
    pooled = table[ENERGY_J].sum() / table["own_bmc_j"].sum()
    assert DCGM_BMC_BAND[0] <= pooled <= DCGM_BMC_BAND[1], f"DCGM / BMC of the own GPUs {pooled:.3f}"
    return table


@dataclass(frozen=True)
class NodePowerModel:
    """``P_node = base_w + gpu_factor * (P_job_gpus + n_idle * idle_gpu_w)``, fitted on whole-node windows.

    Attributes:
        base_w: Node power not explained by GPU board power (W).
        gpu_factor: Node power per W of GPU board power (>= 1: conversion losses cannot be negative).
        idle_gpu_w: Board power of one GPU no job uses (BMC, W).
        n_windows: Windows the model was fitted on.
        r2: Coefficient of determination of the fit (node power per window).
        rmse_w: Root-mean-square residual of the fit (W).
        fitted_n_gpus: Job GPU counts present in the fit; other counts would be an extrapolation.
    """

    base_w: float
    gpu_factor: float
    idle_gpu_w: float
    n_windows: int
    r2: float
    rmse_w: float
    fitted_n_gpus: tuple[int, ...]

    def __post_init__(self) -> None:
        """Fail on a physically meaningless fit."""
        assert self.base_w > 0 and self.idle_gpu_w > 0, f"invalid node power model {self}"
        assert self.gpu_factor >= 1, f"gpu_factor {self.gpu_factor:.3f} < 1: node power below GPU board power"
        assert self.fitted_n_gpus and all(0 < n < NODE_GPUS for n in self.fitted_n_gpus), "invalid fitted_n_gpus"

    def _check(self, n_gpus: pd.Series) -> None:
        """Assert the GPU counts are covered by the fit."""
        unseen = sorted(set(n_gpus.astype(int)) - set(self.fitted_n_gpus))
        assert not unseen, f"GPU counts {unseen} not in the fit {self.fitted_n_gpus}"

    def node_j(self, gpu_j: pd.Series, time_s: pd.Series, n_gpus: pd.Series) -> pd.Series:
        """Whole-node energy of windows with GPU energy ``gpu_j`` on ``n_gpus`` of the node's GPUs."""
        self._check(n_gpus)
        return self.base_w * time_s + self.gpu_factor * (gpu_j + (NODE_GPUS - n_gpus) * self.idle_gpu_w * time_s)

    def allocation_j(self, gpu_j: pd.Series, time_s: pd.Series, n_gpus: pd.Series) -> pd.Series:
        """The job's share of the node: its GPUs plus base power split by GPU count."""
        self._check(n_gpus)
        return n_gpus / NODE_GPUS * self.base_w * time_s + self.gpu_factor * gpu_j

    def write(self, path: Path) -> None:
        """Write the model as JSON."""
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> NodePowerModel:
        """Read a model written by ``write``."""
        values = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{**values, "fitted_n_gpus": tuple(values["fitted_n_gpus"])})


class NodePowerFit(ABC):
    """Strategy fitting a ``NodePowerModel`` on node-boundary window measurements."""

    @abstractmethod
    def fit(self, measured: pd.DataFrame) -> NodePowerModel:
        """Fit on the measured windows (columns of ``measure_windows``)."""


@dataclass(frozen=True)
class LeastSquaresNodePowerFit(NodePowerFit):
    """Ordinary least squares of node power on GPU board power, on windows of at least ``min_duration_s``.

    The idle-GPU power is the median BMC power per idle GPU; the job's GPUs enter with their DCGM energy, the
    quantity every other study has. Short windows are left out: the 1 Hz BMC and its lag dominate there (P1.1).

    Attributes:
        min_duration_s: Shortest window used.
        min_r2: Smallest acceptable coefficient of determination.
    """

    min_duration_s: float
    min_r2: float

    def fit(self, measured: pd.DataFrame) -> NodePowerModel:
        """Return the fitted model."""
        long = measured[measured["duration_s"] >= self.min_duration_s]
        assert len(long) >= 10, f"only {len(long)} windows of at least {self.min_duration_s} s"
        assert (long["n_idle"] > 0).all(), "a window without idle GPUs: idle_gpu_w is not identified"
        idle_gpu_w = float((long["idle_bmc_j"] / long["n_idle"] / long["duration_s"]).median())
        x = (long[ENERGY_J] + long["n_idle"] * idle_gpu_w * long["duration_s"]) / long["duration_s"]
        y = long["node_j"] / long["duration_s"]
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (intercept + slope * x)
        r2 = 1 - float((residual ** 2).sum() / ((y - y.mean()) ** 2).sum())
        assert r2 >= self.min_r2, f"node power fit R2 {r2:.3f} < {self.min_r2}"
        return NodePowerModel(base_w=float(intercept), gpu_factor=float(slope), idle_gpu_w=idle_gpu_w,
                              n_windows=len(long), r2=r2, rmse_w=float(np.sqrt((residual ** 2).mean())),
                              fitted_n_gpus=tuple(sorted(int(n) for n in long[N_GPUS].unique())))


def leave_one_group_out(measured: pd.DataFrame, fit: NodePowerFit, group: list[str]) -> pd.DataFrame:
    """Node energy of each group's windows predicted by a model fitted without that group, vs measured."""
    assert measured[group].notna().all().all(), f"missing values in the hold-out key {group}"
    parts = []
    for key, held in measured.groupby(group):
        model = fit.fit(measured.drop(held.index))
        predicted = model.node_j(held[ENERGY_J], held["duration_s"], held[N_GPUS])
        parts.append(held.assign(predicted_node_j=predicted, held_out=str(key),
                                 node_error=predicted / held["node_j"] - 1))
    return pd.concat(parts)


def holdout_summary(scored: pd.DataFrame, duration_bins: list[float]) -> pd.DataFrame:
    """Absolute hold-out error of node energy per window-length bin (count, mean, median, p95, max)."""
    assert duration_bins == sorted(duration_bins) and len(duration_bins) >= 2, "duration_bins must be ascending"
    error = scored.assign(abs_error=scored["node_error"].abs(),
                          duration_from_s=pd.cut(scored["duration_s"], duration_bins, right=False)
                          .map(lambda b: b.left).astype(float))
    return error.groupby("duration_from_s")["abs_error"].describe(percentiles=[0.5, 0.95]).reset_index()


class MeasurementBoundary(ABC):
    """Strategy giving each window's energy at one measurement boundary."""

    name: ClassVar[str]

    @abstractmethod
    def energy(self, energy_j: pd.Series, time_s: pd.Series, n_gpus: pd.Series) -> pd.Series:
        """Energy (J) at this boundary of windows with DCGM energy ``energy_j`` over ``time_s`` on ``n_gpus``."""


@dataclass(frozen=True)
class GpuBoundary(MeasurementBoundary):
    """The job's GPUs as measured by DCGM (the boundary of every result so far); ``model`` is unused."""

    model: NodePowerModel
    name: ClassVar[str] = "gpu"

    def energy(self, energy_j: pd.Series, time_s: pd.Series, n_gpus: pd.Series) -> pd.Series:
        """Return the DCGM energy unchanged."""
        return energy_j


@dataclass(frozen=True)
class AllocationBoundary(MeasurementBoundary):
    """The job's GPUs plus its GPU-count share of the node's base power (a shared node)."""

    model: NodePowerModel
    name: ClassVar[str] = "allocation"

    def energy(self, energy_j: pd.Series, time_s: pd.Series, n_gpus: pd.Series) -> pd.Series:
        """Return the allocation energy."""
        return self.model.allocation_j(energy_j, time_s, n_gpus)


@dataclass(frozen=True)
class NodeBoundary(MeasurementBoundary):
    """The whole node, idle GPUs included (an exclusive node)."""

    model: NodePowerModel
    name: ClassVar[str] = "node"

    def energy(self, energy_j: pd.Series, time_s: pd.Series, n_gpus: pd.Series) -> pd.Series:
        """Return the node energy."""
        return self.model.node_j(energy_j, time_s, n_gpus)


def at_boundary(windows: pd.DataFrame, boundary: MeasurementBoundary) -> pd.DataFrame:
    """Window table with ``energy_j`` at ``boundary``; the DCGM energy is kept in ``energy_gpu_j``.

    ``e_static_j`` (loaded-idle GPU power x time) is not moved: ``energy-model`` recomputes it from ``p_idle_w``
    on every load, so static shares of a moved table stay GPU-only (``scripts/allocation_granularity.py`` gives
    the idle floor at each boundary).
    """
    assert GPU_ENERGY_J not in windows.columns, "windows are already at a non-GPU boundary"
    assert (windows[N_GPUS] >= 1).all() and (windows[TIME_S] > 0).all(), "invalid GPU count or time"
    energy = boundary.energy(windows[ENERGY_J], windows[TIME_S], windows[N_GPUS])
    assert (energy >= windows[ENERGY_J] * (1 - 1e-12)).all(), f"{boundary.name}: energy below the GPU energy"
    return windows.assign(**{GPU_ENERGY_J: windows[ENERGY_J], ENERGY_J: energy})
