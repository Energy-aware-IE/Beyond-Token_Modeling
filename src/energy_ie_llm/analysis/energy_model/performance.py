"""RQ3: does choosing the serving cell for energy agree with choosing it for latency or throughput?

Per key (LLM x task x format x backend x study, as the H4 table in ``mechanism.py``) every serving cell
gets one value per metric: the equal-weight mean over the strata (request group x prompt style) that
every cell of the key shares, each stratum averaged over repetitions first, so a different window mix
cannot move a cell. Per key and metric ``M`` (``performance_choice.csv``):

* the cell best by energy and the cell best by ``M``, and whether they coincide;
* the energy cost of choosing by ``M`` (``energy_penalty_pct``) and the ``M`` cost of choosing by energy
  (``metric_penalty_pct``), both >= 0 by construction;
* Spearman's rank correlation of energy and ``M`` over the cells, signed so that +1 means the two
  orderings agree (``rank_agreement``);
* the number of cells on the energy-``M`` Pareto front.

``performance_cells.csv`` also holds, per cell, the median and the bad-side 10 % tail of each metric over its
windows (``_window_tail``: 90th percentile where lower is better, 10th where higher is better). These pool the windows
of the shared strata unweighted, so unlike the means they mix stratum differences with repetition noise. The
energy metric is a separate config node (``performance.energy``), compared with every one of
``performance.metrics``. The latency metrics are vLLM's server-side request histograms averaged per window (sum / count
deltas), so these percentiles are over **windows** (request groups x repetitions), not over requests:
request-level percentiles are not recorded. Under the offline batch load all requests arrive at once,
so TTFT and end-to-end latency are dominated by queueing.

    uv run energy-model-performance --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \
        --output-dir data/energy_model/<date>_performance
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from energy_ie_llm.analysis.energy_model.cli import (
    instantiate_spec,
    ladder_windows,
    reused_windows,
    serving_grid_windows,
    usable_windows,
)
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.mechanism import (
    LEVEL,
    STRATUM,
    STYLE,
    ServingCellFactor,
    multi_level_keys,
    prompt_style,
    shared_strata,
    split_key,
)
from energy_ie_llm.analysis.energy_model.schema import N_GEN_TOKENS, PROMPT, STUDY, TASK, TIME_S
from energy_ie_llm.env import load_environment

# Share of windows in the bad-side tail column of each metric.
TAIL = 0.1


class PerformanceMetric(ABC):
    """Interface: one per-window value of a performance measure and its direction."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the metric name used as a column and in the tables."""

    @property
    @abstractmethod
    def higher_is_better(self) -> bool:
        """Return whether larger values are better (throughput) or worse (energy, latency)."""

    @abstractmethod
    def values(self, windows: pd.DataFrame) -> pd.Series:
        """Return the metric of every window (positive, finite)."""


@dataclass(frozen=True)
class ColumnMetric(PerformanceMetric):
    """A window column taken as is (energy, run time, TTFT, TPOT, end-to-end latency); lower is better."""

    metric: str
    column: str

    @property
    def name(self) -> str:
        """Return the metric name."""
        return self.metric

    @property
    def higher_is_better(self) -> bool:
        """Lower is better for every column metric."""
        return False

    def values(self, windows: pd.DataFrame) -> pd.Series:
        """Return the column."""
        assert self.column in windows.columns, f"{self.metric}: no column {self.column}"
        return windows[self.column].astype(float)


@dataclass(frozen=True)
class OutputThroughput(PerformanceMetric):
    """Generated tokens per second of the measurement window; higher is better."""

    metric: str = "throughput_tok_s"

    @property
    def name(self) -> str:
        """Return the metric name."""
        return self.metric

    @property
    def higher_is_better(self) -> bool:
        """Higher throughput is better."""
        return True

    def values(self, windows: pd.DataFrame) -> pd.Series:
        """Return ``N_out / T`` per window."""
        assert {N_GEN_TOKENS, TIME_S} <= set(windows.columns), f"{self.metric}: missing token or time column"
        return windows[N_GEN_TOKENS].astype(float) / windows[TIME_S].astype(float)


def _check_values(name: str, series: pd.Series, windows: pd.DataFrame) -> None:
    """Fail on non-positive or missing values, naming the studies and window counts affected."""
    bad = ~(np.isfinite(series) & (series > 0))
    counts = windows.loc[bad, STUDY].value_counts().to_dict() if STUDY in windows.columns else int(bad.sum())
    assert not bad.any(), f"{name}: non-positive or missing values in windows of {counts}"


def metric_frame(windows: pd.DataFrame, metrics: Sequence[PerformanceMetric]) -> pd.DataFrame:
    """Return the windows with one column per metric and the prompt style; fail on bad values."""
    names = [metric.name for metric in metrics]
    assert len(set(names)) == len(names), f"duplicate metric names: {names}"
    values = {metric.name: metric.values(windows) for metric in metrics}
    for name, series in values.items():
        _check_values(name, series, windows)
    return windows.assign(**values, **{STYLE: prompt_style(windows[PROMPT])})


def _tails(grouped: pd.core.groupby.DataFrameGroupBy, metrics: Sequence[PerformanceMetric]) -> pd.DataFrame:
    """Return per group the bad-side tail of each metric (90th percentile, or 10th where higher is better)."""
    return pd.concat(
        {f"{metric.name}_window_tail": grouped[metric.name].quantile(TAIL if metric.higher_is_better else 1 - TAIL)
         for metric in metrics}, axis=1)


def cell_table(windows: pd.DataFrame, factor: ServingCellFactor, energy: PerformanceMetric,
               metrics: Sequence[PerformanceMetric]) -> pd.DataFrame:
    """Return per key x cell the equal-weight stratum mean, the window median and the window tail of each metric.

    Keys measured at one cell only offer no choice and are left out.
    """
    every = [energy, *metrics]
    names = [metric.name for metric in every]
    frame = metric_frame(windows, every).assign(**{LEVEL: factor.labels(windows)})
    key = list(factor.key)
    # Stratum means over repetitions; keep only strata every cell of the key shares.
    strata = frame.groupby([*key, LEVEL, *STRATUM], sort=True)[names].mean().reset_index()
    shared = shared_strata(strata, key)
    means = shared.groupby([*key, LEVEL], sort=True)[names].mean()
    # Window-level spread on the same shared strata (unweighted over strata).
    kept = frame.merge(shared[[*key, *STRATUM]].drop_duplicates(), on=[*key, *STRATUM])
    grouped = kept.groupby([*key, LEVEL], sort=True)
    spread = grouped[names].median().add_suffix("_window_median").join(_tails(grouped, every))
    table = means.join(spread).join(grouped.size().rename("n_windows")).reset_index()
    return multi_level_keys(table, key)


@dataclass(frozen=True)
class MetricChoice:
    """Energy-best vs metric-best serving cell of one key and what each choice costs on the other measure.

    Penalties are ``chosen / best - 1`` for lower-is-better metrics and ``best / chosen - 1`` for
    higher-is-better ones (for throughput: the extra time per token, not the share of throughput lost).
    ``rank_agreement`` is Spearman's rho on lower-is-better values (+1 = same ordering), NaN below three
    cells. On ties the first cell wins, so ``same_cell`` can be False at a 0 % penalty; ``n_pareto`` counts
    tied points as non-dominated.
    """

    key: str
    metric: str
    n_cells: int
    energy_best_cell: str
    metric_best_cell: str
    same_cell: bool
    energy_penalty_pct: float
    metric_penalty_pct: float
    rank_agreement: float
    n_pareto: int


def _oriented(values: pd.Series, metric: PerformanceMetric) -> pd.Series:
    """Return the values turned so that lower is better."""
    return -values if metric.higher_is_better else values


def _penalty_pct(chosen: float, best: float, metric: PerformanceMetric) -> float:
    """Return how much worse ``chosen`` is than ``best`` in percent (>= 0)."""
    worse = best / chosen - 1 if metric.higher_is_better else chosen / best - 1
    assert worse >= -1e-12, f"{metric.name}: the best cell is not the best"
    return 100 * max(worse, 0.0)


def pareto_count(first: pd.Series, second: pd.Series) -> int:
    """Return the number of points no other point beats on both lower-is-better measures."""
    points = np.column_stack([first.to_numpy(), second.to_numpy()])
    dominated = [
        bool(np.any(np.all(points <= point, axis=1) & np.any(points < point, axis=1))) for point in points
    ]
    return int(len(points) - sum(dominated))


def _choice(key: str, part: pd.DataFrame, energy: PerformanceMetric, metric: PerformanceMetric) -> MetricChoice:
    """Return the energy-best and metric-best cell of one key and the cost of each choice."""
    energy_values = _oriented(part[energy.name], energy)
    metric_values = _oriented(part[metric.name], metric)
    by_energy, by_metric = part.loc[energy_values.idxmin()], part.loc[metric_values.idxmin()]
    rho = spearmanr(energy_values, metric_values).statistic if len(part) >= 3 else np.nan
    return MetricChoice(
        key=key, metric=metric.name, n_cells=len(part), energy_best_cell=str(by_energy[LEVEL]),
        metric_best_cell=str(by_metric[LEVEL]), same_cell=by_energy[LEVEL] == by_metric[LEVEL],
        energy_penalty_pct=_penalty_pct(float(by_metric[energy.name]), float(by_energy[energy.name]), energy),
        metric_penalty_pct=_penalty_pct(float(by_energy[metric.name]), float(by_metric[metric.name]), metric),
        rank_agreement=float(rho), n_pareto=pareto_count(energy_values, metric_values),
    )


def choice_table(cells: pd.DataFrame, factor: ServingCellFactor, energy: PerformanceMetric,
                 metrics: Sequence[PerformanceMetric]) -> pd.DataFrame:
    """Return per key x metric the energy-vs-metric choice (:class:`MetricChoice`)."""
    assert metrics, "no metric to compare energy with"
    rows = [
        _choice("|".join(map(str, values)), part, energy, metric)
        for values, part in cells.groupby(list(factor.key), sort=True)
        for metric in metrics
    ]
    return split_key(pd.DataFrame([asdict(row) for row in rows]), factor.key)


def choice_summary(choices: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Return per ``by`` the share of keys with one best cell, median / max penalties and median rank agreement."""
    grouped = choices.groupby(list(by), sort=True)
    return grouped.agg(
        n_keys=("same_cell", "size"), same_cell_share=("same_cell", "mean"),
        energy_penalty_median=("energy_penalty_pct", "median"), energy_penalty_max=("energy_penalty_pct", "max"),
        metric_penalty_median=("metric_penalty_pct", "median"), metric_penalty_max=("metric_penalty_pct", "max"),
        rank_agreement_median=("rank_agreement", "median"), n_pareto_median=("n_pareto", "median"),
        n_cells_median=("n_cells", "median"),
    ).reset_index()


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-override", dest="config_overrides", type=Path, action="append", default=[])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of an energy-model run")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-cell metric table, the per-key choices and their summaries."""
    load_environment()
    args = parse_args(argv)
    config = load_config(args.config, args.config_overrides)
    factor = instantiate_spec(config.mechanism["serving"], ServingCellFactor)
    assert TASK in factor.key, f"serving key {factor.key} has no {TASK}: the per-task summary needs it"
    assert config.performance and {"energy", "metrics"} <= set(config.performance), "config needs performance.energy and .metrics"
    energy = instantiate_spec(config.performance["energy"], PerformanceMetric)
    metrics = [instantiate_spec(spec, PerformanceMetric) for spec in config.performance["metrics"]]
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = serving_grid_windows(ladder_windows(usable_windows(reused_windows(args.windows_from, config, keep)), config))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells = cell_table(windows, factor, energy, metrics)
    cells.to_csv(args.output_dir / "performance_cells.csv", index=False)
    choices = choice_table(cells, factor, energy, metrics)
    choices.to_csv(args.output_dir / "performance_choice.csv", index=False)
    choice_summary(choices, ["metric"]).to_csv(args.output_dir / "performance_summary.csv", index=False)
    choice_summary(choices, ["metric", TASK]).to_csv(args.output_dir / "performance_summary_by_task.csv", index=False)
    print(f"energy-model-performance: {len(cells)} cells, {len(choices)} key x metric choices -> {args.output_dir}")


if __name__ == "__main__":
    main()
