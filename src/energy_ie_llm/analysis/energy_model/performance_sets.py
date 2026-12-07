"""RQ3 with best sets: is the energy-best serving cell also the best for latency / throughput, with intervals?

Follows the statistics rules taken from dev/quantization (``docs/handoff/ics2027_statistics_rules.md``): the unit is
the repetition (run), repetitions are independent, comparisons are Welch-t on log values, and "the best cell" is a
confidence set (Gupta's subset in the Welch / Bonferroni form of ``serving_optimum.selection.WelchGuptaSubset``,
P* = 0.95), not an argmin. Per key (the ``mechanism.serving`` key: LLM x task x format x backend x study) and per
measure, every serving cell gets one value per run:

* energy, by a ``RunEnergy`` strategy: ``WindowEnergy`` (sum of the run's energy-model windows, DCGM, every run) or
  ``RunTableEnergy`` (the maintainer's per-run ``energy_norm`` / ``energy_corrected`` with the shared exclusion of
  ``edge_undercount`` runs);
* run time (sum of window times), output throughput (generated tokens / run time; minimised as its inverse),
  and TPOT, TTFT, end-to-end latency (request-weighted means over the run's windows).

Per key x energy x metric (``performance_sets.csv``):

* ``energy_set`` / ``metric_set``: the confidence sets for the best cell; ``sets_disjoint`` = no cell can be best for
  both (a trade-off the run-to-run noise does not explain);
* the energy cost of the metric's sample-best cell ``m*``: point excess over the best other cell and its MCB upper
  bound (Hsu's constrained MCB, simultaneous at P*, valid for a cell chosen from the data), and whether ``m*`` is in
  the energy set; and the same for the metric cost of the energy's sample-best cell.

``performance_sets_summary.csv`` gives per energy x metric (and task) the share of keys with disjoint sets, the
shares of sample-best cells inside the other set, and medians of the point excesses and their upper bounds. Cells
with fewer than two usable runs of a measure are left out of that measure (listed in ``dropped_cells.csv``).

    uv run python -m energy_ie_llm.analysis.energy_model.performance_sets \
        --windows-from data/energy_model/2026-11-14_ladder2/windows.csv --output-dir <dir>
"""

from __future__ import annotations

import argparse
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from hydra.utils import instantiate

from energy_ie_llm.analysis.energy_model.cli import (
    instantiate_spec,
    ladder_windows,
    reused_windows,
    serving_grid_windows,
    usable_windows,
)
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.mechanism import ServingCellFactor
from energy_ie_llm.analysis.energy_model.schema import CELL, REPETITION, STUDY, TASK
from energy_ie_llm.analysis.serving_optimum.selection import BestSubsetRule
from energy_ie_llm.env import load_environment, read_data_root_from_env

LEVEL = "level"
RUN = [STUDY, CELL, REPETITION]
# Latency metrics: request-weighted means of the per-window vLLM histogram means.
LATENCIES = {"tpot_s": "tpot_s", "ttft_s": "ttft_mean_s", "e2e_s": "e2e_latency_mean_s"}
METRICS = ("run_time_s", "throughput_tok_s", *LATENCIES)
HIGHER_IS_BETTER = {"throughput_tok_s"}


class RunEnergy(ABC):
    """Strategy giving one energy value per run (and which runs it leaves out)."""

    name: str

    @abstractmethod
    def values(self, windows: pd.DataFrame) -> pd.Series:
        """Energy (J) per run, indexed by (study, cell, repetition); excluded runs are absent."""


@dataclass(frozen=True)
class WindowEnergy(RunEnergy):
    """Sum of the run's energy-model windows (DCGM over each window's active span); every run kept."""

    name: str = "window_energy"

    def values(self, windows: pd.DataFrame) -> pd.Series:
        """Return the per-run window energy."""
        return windows.groupby(RUN)["energy_j"].sum()


@dataclass(frozen=True)
class RunTableEnergy(RunEnergy):
    """A column of the maintainer's per-run energy table, after the shared ``edge_undercount`` exclusion.

    Attributes:
        name: Output label.
        column: ``energy_norm`` (device-corrected) or ``energy_corrected``.
        roots: Study -> analysis root relative to ``$MAIN_DATA_ROOT`` holding ``<study>/energy_norm/runs.parquet``.
    """

    name: str
    column: str
    roots: Mapping[str, str]

    def values(self, windows: pd.DataFrame) -> pd.Series:
        """Return the per-run energy of the studies in ``windows`` (fails for a study without a root)."""
        studies = sorted(windows[STUDY].unique())
        missing = sorted(set(studies) - set(self.roots))
        assert not missing, f"{self.name}: no run-table root for {missing}"
        parts = [self._study(study) for study in studies]
        return pd.concat(parts).sort_index()

    def _study(self, study: str) -> pd.Series:
        """One study's runs, edge undercounts removed (shared energy exclusion rule)."""
        path = read_data_root_from_env() / self.roots[study] / study / "energy_norm" / "runs.parquet"
        table = pd.read_parquet(path, columns=["run_id", "repetition", "edge_undercount", self.column])
        kept = table[~table["edge_undercount"].astype(bool)]
        cell = kept["run_id"].str.replace(r"__rep\d+$", "", regex=True)
        assert (cell + "__rep" + kept["repetition"].astype(str) == kept["run_id"]).all(), f"{study}: run_id format"
        index = pd.MultiIndex.from_arrays([[study] * len(kept), cell, kept["repetition"].astype(int)], names=RUN)
        return pd.Series(kept[self.column].to_numpy(dtype=float), index=index)


def run_metrics(windows: pd.DataFrame) -> pd.DataFrame:
    """Run time, output throughput and request-weighted latencies per run."""
    weighted = windows.assign(**{f"w_{name}": windows[col] * windows["n_requests"] for name, col in LATENCIES.items()})
    sums = weighted.groupby(RUN)[["time_s", "n_gen_tokens", "n_requests", *[f"w_{n}" for n in LATENCIES]]].sum()
    table = pd.DataFrame({"run_time_s": sums["time_s"], "throughput_tok_s": sums["n_gen_tokens"] / sums["time_s"]})
    for name in LATENCIES:
        table[name] = sums[f"w_{name}"] / sums["n_requests"]
    assert (table > 0).all().all(), "non-positive run metric"
    return table


def run_table(windows: pd.DataFrame, factor: ServingCellFactor, energies: Sequence[RunEnergy]) -> pd.DataFrame:
    """One row per run: key columns, serving level, every metric and every energy (NaN where excluded)."""
    labelled = windows.assign(**{LEVEL: factor.labels(windows)})
    keys = labelled.groupby(RUN)[[*[c for c in factor.key if c not in RUN], LEVEL]].first()
    assert labelled.groupby(RUN)[LEVEL].nunique().eq(1).all(), "a run spans two serving cells"
    table = keys.join(run_metrics(windows))
    for energy in energies:
        table[energy.name] = energy.values(windows).reindex(table.index)
    assert table[energies[0].name].notna().any(), "no run has energy"
    return table.reset_index()


@dataclass(frozen=True)
class SetChoice:
    """Best sets of energy and one metric in one key, and what each sample-best cell costs on the other measure.

    Excesses are in % of the best other cell (geometric means); ``*_upper_pct`` are MCB upper bounds at P*.
    """

    key: str
    energy: str
    metric: str
    n_cells: int
    energy_set: str
    metric_set: str
    sets_disjoint: bool
    metric_best_cell: str
    energy_excess_of_metric_best_pct: float
    energy_excess_of_metric_best_upper_pct: float
    metric_best_in_energy_set: bool
    energy_best_cell: str
    metric_excess_of_energy_best_pct: float
    metric_excess_of_energy_best_upper_pct: float
    energy_best_in_metric_set: bool


def _log_samples(part: pd.DataFrame, column: str) -> dict[str, np.ndarray]:
    """Log values per cell (negated for higher-is-better metrics, so lower is always better); cells < 2 runs dropped."""
    sign = -1.0 if column in HIGHER_IS_BETTER else 1.0
    samples = {cell: sign * np.log(values.dropna().to_numpy(dtype=float)) for cell, values in part.groupby(LEVEL)[column]}
    return {cell: values for cell, values in samples.items() if values.size >= 2}


def _excess_pct(samples: Mapping[str, np.ndarray], cell: str) -> float:
    """Point excess (%) of ``cell`` over the best other cell (lower-is-better log scale)."""
    own = samples[cell].mean()
    best_other = min(values.mean() for key, values in samples.items() if key != cell)
    return 100 * (math.exp(max(own - best_other, 0.0)) - 1)


def _best(samples: Mapping[str, np.ndarray]) -> str:
    """Sample-best cell (lowest mean log value)."""
    return min(samples, key=lambda cell: samples[cell].mean())


def choose(key: str, part: pd.DataFrame, energy: str, metric: str, rule: BestSubsetRule) -> SetChoice | None:
    """Best sets and cross-costs of one key; None when fewer than two cells have two runs of both measures."""
    e_samples, m_samples = _log_samples(part, energy), _log_samples(part, metric)
    shared = sorted(set(e_samples) & set(m_samples))
    if len(shared) < 2:
        return None
    e_samples = {cell: e_samples[cell] for cell in shared}
    m_samples = {cell: m_samples[cell] for cell in shared}
    e_set = {cell for cell, member in rule.select(e_samples).items() if member.in_set}
    m_set = {cell for cell, member in rule.select(m_samples).items() if member.in_set}
    e_upper, m_upper = rule.excess_bounds(e_samples), rule.excess_bounds(m_samples)
    m_best, e_best = _best(m_samples), _best(e_samples)
    return SetChoice(
        key=key, energy=energy, metric=metric, n_cells=len(shared), energy_set=",".join(sorted(e_set)),
        metric_set=",".join(sorted(m_set)), sets_disjoint=not (e_set & m_set), metric_best_cell=m_best,
        energy_excess_of_metric_best_pct=_excess_pct(e_samples, m_best),
        energy_excess_of_metric_best_upper_pct=100 * (math.exp(e_upper[m_best]) - 1),
        metric_best_in_energy_set=m_best in e_set, energy_best_cell=e_best,
        metric_excess_of_energy_best_pct=_excess_pct(m_samples, e_best),
        metric_excess_of_energy_best_upper_pct=100 * (math.exp(m_upper[e_best]) - 1),
        energy_best_in_metric_set=e_best in m_set)


def choice_table(runs: pd.DataFrame, factor: ServingCellFactor, energies: Sequence[str], rule: BestSubsetRule) -> pd.DataFrame:
    """Every key x energy x metric choice."""
    rows = []
    for values, part in runs.groupby(list(factor.key), sort=True):
        key = "|".join(map(str, values))
        rows += [asdict(choice) for energy in energies for metric in METRICS
                 if (choice := choose(key, part, energy, metric, rule)) is not None]
    table = pd.DataFrame(rows)
    split = table["key"].str.split("|", expand=True)
    split.columns = list(factor.key)
    return pd.concat([split, table], axis=1)


def summary(choices: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Shares and medians per ``by``."""
    return choices.groupby(list(by), sort=True).agg(
        n_keys=("sets_disjoint", "size"), disjoint_share=("sets_disjoint", "mean"),
        metric_best_in_energy_set_share=("metric_best_in_energy_set", "mean"),
        energy_excess_median=("energy_excess_of_metric_best_pct", "median"),
        energy_excess_upper_median=("energy_excess_of_metric_best_upper_pct", "median"),
        energy_excess_upper_max=("energy_excess_of_metric_best_upper_pct", "max"),
        energy_best_in_metric_set_share=("energy_best_in_metric_set", "mean"),
        metric_excess_median=("metric_excess_of_energy_best_pct", "median"),
        metric_excess_upper_median=("metric_excess_of_energy_best_upper_pct", "median"),
    ).reset_index()


def dropped_cells(runs: pd.DataFrame, factor: ServingCellFactor, columns: Sequence[str]) -> pd.DataFrame:
    """Cells with fewer than two usable runs of a measure."""
    counts = runs.groupby([*factor.key, LEVEL])[list(columns)].count().reset_index()
    long = counts.melt(id_vars=[*factor.key, LEVEL], var_name="measure", value_name="n_runs")
    return long[long["n_runs"] < 2]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-override", dest="config_overrides", type=Path, action="append", default=[])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of an energy-model run")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the run table, the per-key choices and their summaries."""
    load_environment()
    args = parse_args(argv)
    config = load_config(args.config, args.config_overrides)
    factor = instantiate_spec(config.mechanism["serving"], ServingCellFactor)
    assert TASK in factor.key, f"serving key {factor.key} has no {TASK}"
    assert config.performance_sets, "config needs performance_sets (rule, energies)"
    rule = instantiate(config.performance_sets["rule"])
    assert isinstance(rule, BestSubsetRule), "performance_sets.rule must be a BestSubsetRule"
    energies = [instantiate(spec, _convert_="all") for spec in config.performance_sets["energies"]]
    assert all(isinstance(e, RunEnergy) for e in energies), "performance_sets.energies must be RunEnergy strategies"
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = serving_grid_windows(ladder_windows(usable_windows(reused_windows(args.windows_from, config, keep)), config))
    runs = run_table(windows, factor, energies)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "runs.csv", index=False)
    names = [e.name for e in energies]
    dropped_cells(runs, factor, [*names, *METRICS]).to_csv(args.output_dir / "dropped_cells.csv", index=False)
    choices = choice_table(runs, factor, names, rule)
    choices.to_csv(args.output_dir / "performance_sets.csv", index=False)
    overall = summary(choices, ["energy", "metric"])
    overall.to_csv(args.output_dir / "performance_sets_summary.csv", index=False)
    summary(choices, ["energy", "metric", TASK]).to_csv(args.output_dir / "performance_sets_summary_by_task.csv", index=False)
    print(rule.describe())
    print(overall.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
