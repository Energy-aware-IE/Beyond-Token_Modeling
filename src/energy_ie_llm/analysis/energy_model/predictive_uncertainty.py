"""Uncertainty of the predictive (A5) errors: bootstrap intervals over cells and the spread over pilot draws.

Two sources (decisions register 2026-11-28, user: report both and say so in the paper):

- **Which cells were measured.** ``CellBootstrap`` resamples the held-out cells of one evaluation (with replacement)
  and recomputes the mean cell error of a scenario and its difference to a reference scenario (the descriptive model,
  measured inputs) on the same resample (paired). ``ClusterBootstrap`` resamples whole LLM × task clusters instead:
  cells of one LLM and task share coefficients and inputs, so this interval is the conservative one.
- **Which 50 requests the pilot drew.** Every pilot-based scenario is scored on several pilot draws (seeds);
  ``draw_summary`` gives the mean over draws with its range.

Intervals are percentile intervals at 90 % (statistics rules: 90 % intervals).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.report import CELL_APE
from energy_ie_llm.analysis.energy_model.schema import CELL, MODEL, STUDY, TASK

CONFIDENCE = 0.90
CELL_KEY = (MODEL, TASK, STUDY, CELL)
SCORE_COLUMNS = ("mean_cell_ape", "median_cell_ape", "max_cell_ape")


class Resampler(ABC):
    """Interface: index draws over the cells of one evaluation."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the resampling unit."""

    @abstractmethod
    def draws(self, cells: pd.DataFrame, n: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Return ``n`` arrays of row positions into ``cells`` (one bootstrap sample each)."""


@dataclass(frozen=True)
class CellBootstrap(Resampler):
    """Resample cells with replacement."""

    @property
    def name(self) -> str:
        """Return the unit."""
        return "cell"

    def draws(self, cells: pd.DataFrame, n: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Return ``n`` resamples of all cells."""
        return [rng.integers(0, len(cells), len(cells)) for _ in range(n)]


@dataclass(frozen=True)
class ClusterBootstrap(Resampler):
    """Resample whole LLM × task clusters with replacement (all their cells come along)."""

    @property
    def name(self) -> str:
        """Return the unit."""
        return "LLM x task"

    def draws(self, cells: pd.DataFrame, n: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Return ``n`` resamples of the clusters' row positions."""
        groups = [np.asarray(rows) for rows in cells.reset_index(drop=True).groupby([MODEL, TASK]).indices.values()]
        assert len(groups) >= 2, "a cluster bootstrap needs at least two clusters"
        return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


@dataclass(frozen=True)
class Interval:
    """Mean cell error of a scenario and its difference to the reference, with bootstrap intervals [%, points]."""

    evaluation: str
    scenario: str
    unit: str
    n_cells: int
    mean_cell_ape: float
    low: float
    high: float
    reference: str
    delta: float
    delta_low: float
    delta_high: float


def _aligned(cells: pd.DataFrame, scenario: str, reference: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return the cell errors of the scenario and of the reference on the same cells (asserted identical cell sets)."""
    def one(label: str) -> pd.DataFrame:
        part = cells[cells["scenario"] == label].set_index(list(CELL_KEY)).sort_index()
        assert len(part) and part.index.is_unique, f"no or duplicate cells for {label!r}"
        return part
    left, right = one(scenario), one(reference)
    assert left.index.equals(right.index), f"{scenario!r} and {reference!r} are scored on different cells"
    return left[CELL_APE].to_numpy(float), right[CELL_APE].to_numpy(float), left.reset_index()


def intervals(cells: pd.DataFrame, reference: str, resampler: Resampler, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Return per evaluation × scenario the mean cell error with its interval and the paired difference to ``reference``."""
    assert n >= 100, "too few bootstrap draws"
    rows = []
    tail = (1 - CONFIDENCE) / 2
    for evaluation, part in cells.groupby("evaluation", sort=False):
        rng = np.random.default_rng(seed)
        # Resample positions in the sorted cell order every scenario is aligned to (``_aligned``).
        index = resampler.draws(_aligned(part, reference, reference)[2], n, rng)
        for scenario in part["scenario"].unique():
            errors, base, _ = _aligned(part, scenario, reference)
            means = np.array([errors[i].mean() for i in index])
            deltas = np.array([errors[i].mean() - base[i].mean() for i in index])
            rows.append(Interval(
                evaluation=str(evaluation), scenario=str(scenario), unit=resampler.name, n_cells=len(errors),
                mean_cell_ape=float(errors.mean()), low=float(np.quantile(means, tail)),
                high=float(np.quantile(means, 1 - tail)), reference=reference, delta=float(errors.mean() - base.mean()),
                delta_low=float(np.quantile(deltas, tail)), delta_high=float(np.quantile(deltas, 1 - tail)),
            ))
    return pd.DataFrame([asdict(row) for row in rows])


def draw_mean_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Return per evaluation × scenario × cell the cell error averaged over the pilot draws.

    Every draw scores the same cells, so the mean over cells of these averages equals the mean over draws of the mean
    cell error (the headline number); resampling them gives that number's interval over cells, with the pilot-draw
    spread reported beside it (``draw_summary``).
    """
    assert "pilot_seed" in cells.columns and cells["pilot_seed"].nunique() >= 2, "need at least two pilot draws"
    key = ["evaluation", "scenario", *CELL_KEY]
    counts = cells.groupby(key)["pilot_seed"].nunique()
    assert counts.nunique() == 1, "pilot draws scored different cells"
    return cells.groupby(key, as_index=False)[CELL_APE].mean()


def draw_summary(draws: pd.DataFrame, columns: Sequence[str] = SCORE_COLUMNS) -> pd.DataFrame:
    """Return per evaluation × scenario the mean, minimum and maximum of each score over the pilot draws."""
    assert "pilot_seed" in draws.columns and draws["pilot_seed"].nunique() >= 2, "need at least two pilot draws"
    grouped = draws.groupby(["evaluation", "scenario"], sort=False)
    table = grouped[list(columns)].agg(["mean", "min", "max"])
    table.columns = [f"{column}_{statistic}" for column, statistic in table.columns]
    return table.join(grouped["pilot_seed"].nunique().rename("n_draws")).reset_index()
