"""Comparison of each run with the other repetitions of its configuration.

A cell is one ``logical_config_id``: the repetitions of a single configuration, which
should differ only by measurement noise. Two views are computed per run:

- **Leave-one-out deltas** against the median of the *other* repetitions, for energy and
  its ``P × T`` decomposition, tokens and utilisation. With three or more peers the median
  keeps one anomalous peer from shifting the reference; with two it is their mean. This
  is the per-outlier comparison of work item #14.
- **Energy z**: the externally studentised ``log E`` residual of a cell-means OLS model
  fitted per pooling group. The residual scale is pooled over the group's cells *without*
  the run itself, and the leverage ``1/r`` of an ``r``-repetition cell is corrected for.
  An internally standardised residual would let the outlier inflate its own scale and
  cap ``|z|`` at ``sqrt(dof (1 - 1/r))`` (2.27 for a lone 7-repetition cell), so a fixed
  ``outlier_z`` would mean different things in pools of different size.

Pooling the scale assumes equal within-cell variance across a pool's cells; the cell
means already absorb every between-cell difference. Each row therefore carries its
pool's Brown-Forsythe (median-centred Levene) p-value, so a pool that breaks the
assumption is visible next to its z scores.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# Scale (log units) below which a residual RMS is treated as zero (identical runs).
ZERO_SCALE = 1e-12
# Run-level quantities compared with the cell's other repetitions.
RATIO_QUANTITIES = ("energy_j", "filled_energy_j", "active_s", "power_w", "generation_tokens")
POINT_QUANTITIES = ("gpu_util",)


@dataclass(frozen=True)
class CellMember:
    """The quantities of one run that enter the cell comparison.

    Attributes:
        run_id: Manifest identifier of the repetition.
        cell: Cell key (``logical_config_id``).
        pool: Key of the group the residual scale is pooled over.
        values: Run-level quantities, keyed by :data:`RATIO_QUANTITIES` and
            :data:`POINT_QUANTITIES`.
    """

    run_id: str
    cell: str
    pool: str
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        """Reject members missing a compared quantity or carrying a non-positive ratio base."""
        missing = [name for name in (*RATIO_QUANTITIES, *POINT_QUANTITIES) if name not in self.values]
        assert not missing, f"run {self.run_id} lacks cell quantities {missing}"
        assert all(math.isfinite(value) for value in self.values.values()), f"run {self.run_id} has non-finite quantities"
        assert self.values["energy_j"] > 0.0, f"run {self.run_id} has non-positive energy"


@dataclass(frozen=True)
class CellComparison:
    """How one run differs from the other repetitions of its cell.

    Ratio deltas are fractions (``x / median(peers) - 1``); ``d_gpu_util_pts`` is a
    difference in percentage points. Every delta is NaN when the cell has too few peers.

    Attributes:
        n_peers: Other repetitions the run was compared with.
        d_energy: Relative energy difference.
        d_filled_energy: Relative difference of the edge-filled energy; evidence only, no
            rule reads it (a class-A run's gap should shrink here).
        d_active_s: Relative active-time difference.
        d_power: Relative power difference.
        d_tokens: Relative difference in generated tokens.
        d_gpu_util_pts: Utilisation difference in percentage points.
        energy_z: Externally studentised ``log E`` residual from the cell mean.
        pool_dof: Residual degrees of freedom of the pool (``n_runs - n_cells``).
        pool_levene_p: Brown-Forsythe p-value for equal ``log E`` variance across the
            pool's cells with at least two runs; NaN with fewer than two such cells.
    """

    n_peers: int
    d_energy: float
    d_filled_energy: float
    d_active_s: float
    d_power: float
    d_tokens: float
    d_gpu_util_pts: float
    energy_z: float
    pool_dof: int
    pool_levene_p: float


def compare_cells(members: Sequence[CellMember], min_peers: int) -> dict[str, CellComparison]:
    """Compare every run with the other repetitions of its cell.

    Args:
        members: One entry per run of the study.
        min_peers: Fewest other repetitions a leave-one-out median is computed from.

    Returns:
        Comparison per ``run_id``.
    """
    assert members, "no runs to compare"
    assert min_peers >= 1, "min_peers must be positive"
    frame = _frame(members)
    z = energy_z(frame)
    pools = {key: _pool_check(pool) for key, pool in frame.groupby("pool", sort=False)}
    comparisons: dict[str, CellComparison] = {}
    # Each cell is compared on its own; the residual scale is the only pooled quantity.
    for _, cell in frame.groupby("cell", sort=False):
        pool = pools[cell["pool"].iloc[0]]
        for run_id in cell.index:
            comparisons[run_id] = _compare(cell, run_id, min_peers, float(z[run_id]), pool)
    assert len(comparisons) == len(members), "every run must receive exactly one comparison"
    return comparisons


def energy_z(frame: pd.DataFrame) -> pd.Series:
    """Return each run's externally studentised ``log E`` residual.

    With ``e`` the residual from the cell mean, ``r`` the cell size, ``h = 1/r`` the
    leverage, ``SS`` the pooled sum of squared residuals and ``dof = n_runs - n_cells`` of
    the pooling group, the scale without run ``i`` is
    ``s_(i)² = (SS - e_i² / (1 - h)) / (dof - 1)`` and ``t_i = e_i / (s_(i) sqrt(1 - h))``.
    Runs alone in their cell (``h = 1``) and pools with ``dof < 2`` get NaN.

    Args:
        frame: Indexed by ``run_id``, with ``cell``, ``pool`` and ``energy_j`` columns.

    Returns:
        t per ``run_id``.
    """
    log_energy = np.log(frame["energy_j"])
    residual = log_energy - log_energy.groupby(frame["cell"]).transform("mean")
    keep = 1.0 - 1.0 / frame.groupby("cell")["cell"].transform("size")
    pool = frame.groupby("pool")
    dof = pool["cell"].transform("size") - pool["cell"].transform("nunique")
    squares = residual.pow(2).groupby(frame["pool"]).transform("sum")
    deleted = (squares - residual.pow(2) / keep.where(keep > 0)) / (dof - 1).where(dof > 1)
    # Clip rounding noise below zero; a pool of identical runs carries no evidence either way.
    scale = np.sqrt(deleted.clip(lower=0.0) * keep)
    return (residual / scale.where(scale > ZERO_SCALE)).astype(float)


def _frame(members: Sequence[CellMember]) -> pd.DataFrame:
    """Tabulate the members, one row per ``run_id``."""
    frame = pd.DataFrame(
        [{"run_id": member.run_id, "cell": member.cell, "pool": member.pool, **member.values} for member in members]
    ).set_index("run_id")
    assert frame.index.is_unique, "run_ids must be unique"
    # A cell spanning two pooling groups would make its residual scale ambiguous.
    assert (frame.groupby("cell")["pool"].nunique() == 1).all(), "a cell spans more than one pooling group"
    return frame


@dataclass(frozen=True)
class PoolCheck:
    """Residual degrees of freedom and equal-variance evidence of one pooling group."""

    dof: int
    levene_p: float


def _pool_check(pool: pd.DataFrame) -> PoolCheck:
    """Return the pool's residual dof and its Brown-Forsythe test across cells."""
    samples = [np.log(cell["energy_j"].to_numpy()) for _, cell in pool.groupby("cell") if len(cell) >= 2]
    # Identical samples make the test statistic 0/0; there is no variance to compare then.
    testable = len(samples) >= 2 and any(np.ptp(sample) > 0 for sample in samples)
    levene_p = float(stats.levene(*samples, center="median").pvalue) if testable else math.nan
    return PoolCheck(dof=len(pool) - pool["cell"].nunique(), levene_p=levene_p)


def _compare(cell: pd.DataFrame, run_id: str, min_peers: int, z: float, pool: PoolCheck) -> CellComparison:
    """Compare one run with the median of the other repetitions of its cell."""
    peers = cell.drop(index=run_id)
    if len(peers) < min_peers:
        return CellComparison(
            len(peers), *([math.nan] * 6), energy_z=z, pool_dof=pool.dof, pool_levene_p=pool.levene_p
        )
    own = cell.loc[run_id]
    reference = peers.median(numeric_only=True)
    # A zero or non-finite reference would turn a delta into a silent inf or NaN.
    assert all(math.isfinite(reference[name]) and reference[name] > 0 for name in RATIO_QUANTITIES), (
        f"run {run_id}: cell peers have a non-positive reference {reference[list(RATIO_QUANTITIES)].to_dict()}"
    )
    ratio = {name: float(own[name] / reference[name] - 1.0) for name in RATIO_QUANTITIES}
    return CellComparison(
        n_peers=len(peers),
        d_energy=ratio["energy_j"],
        d_filled_energy=ratio["filled_energy_j"],
        d_active_s=ratio["active_s"],
        d_power=ratio["power_w"],
        d_tokens=ratio["generation_tokens"],
        d_gpu_util_pts=float(own["gpu_util"] - reference["gpu_util"]),
        energy_z=z,
        pool_dof=pool.dof,
        pool_levene_p=pool.levene_p,
    )
