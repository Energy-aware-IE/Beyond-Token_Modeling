"""Run-cluster bootstrap of the ladder (plan item A9): intervals of held-out errors, rung changes, thresholds.

Windows of one repetition share the run's state (node, warm-up, thermal state), so the resampling unit
is the repetition, not the window. Each resample draws, within every configuration (``study`` x
``cell``), as many repetitions as it has, with replacement; a repetition drawn twice enters twice under
distinct labels. Every resample is scored exactly as the ladder (``report.ladder_results`` on the four
evaluations, same folds and seed), so the intervals cover the repetition-to-repetition noise of the
measured energy and of the fitted coefficients. They do not cover the choice of tasks, LLMs or serving
cells (four tasks stay four folds).

Outputs (``<output-dir>``):

* ``bootstrap_scores.csv``: per resample x evaluation x rung the ladder scores (resample 0 = the data);
* ``bootstrap_changes.csv``: per resample the rung-vs-parent changes and verdicts (``report.rung_changes``);
* ``bootstrap_intervals.csv``: point value and percentile interval of mean / median / max cell APE, and
  the share of resamples meeting the thresholds;
* ``bootstrap_change_intervals.csv``: point value and interval of each change of the mean cell APE,
  the share of resamples with a decrease and with the verdict ``stays``.

    uv run energy-model-bootstrap --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \
        --output-dir data/energy_model/<date>_bootstrap --resamples 200
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.cli import (
    evaluations,
    instantiate_spec,
    ladder_windows,
    reused_windows,
    usable_windows,
)
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, ServingReference
from energy_ie_llm.analysis.energy_model.report import Thresholds, ladder_results, rung_changes
from energy_ie_llm.analysis.energy_model.schema import CELL, REPETITION, STUDY
from energy_ie_llm.env import load_environment

RESAMPLE = "resample"
SCORES = ("mean_cell_ape", "median_cell_ape", "max_cell_ape")


class Resampler(ABC):
    """Interface: draw one bootstrap resample of the window table."""

    @abstractmethod
    def draw(self, windows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """Return a resampled copy of ``windows`` (fresh index)."""


@dataclass(frozen=True)
class RepetitionResampler(Resampler):
    """Draw repetitions with replacement within every configuration (``study`` x ``cell``)."""

    def draw(self, windows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """Return the windows of the drawn repetitions, a repeated draw relabelled ``<rep>#<k>``."""
        runs = windows[[STUDY, CELL, REPETITION]].drop_duplicates()
        drawn = []
        # Same number of repetitions per configuration as measured.
        for _, reps in runs.groupby([STUDY, CELL], sort=True):
            picks = reps.iloc[rng.integers(0, len(reps), len(reps))]
            drawn.append(picks.assign(draw=np.arange(len(picks))))
        chosen = pd.concat(drawn, ignore_index=True)
        merged = chosen.merge(windows, on=[STUDY, CELL, REPETITION], how="inner")
        assert len(merged) > 0, "empty resample"
        merged[REPETITION] = merged[REPETITION].astype(str) + "#" + merged["draw"].astype(str)
        return merged.drop(columns="draw")


@dataclass(frozen=True)
class BootstrapSetup:
    """Everything one worker needs to score resamples (picklable)."""

    windows: pd.DataFrame
    rungs: tuple[Rung, ...]
    estimator: Estimator
    resampler: Resampler
    reference: ServingReference
    folds: int
    seed: int


def score_resample(setup: BootstrapSetup, index: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the ladder scores and rung changes of resample ``index`` (0: the data as measured)."""
    windows = setup.windows if index == 0 else setup.resampler.draw(setup.windows, np.random.default_rng([setup.seed, index]))
    scored = evaluations(windows, setup.reference, setup.folds, setup.seed)
    results, _ = ladder_results(scored, setup.rungs, (setup.estimator,))
    changes = rung_changes(results, setup.rungs)
    return results.assign(**{RESAMPLE: index}), changes.assign(**{RESAMPLE: index})


def score_chunk(setup: BootstrapSetup, indices: Sequence[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the concatenated scores and changes of several resamples (one worker task)."""
    parts = [score_resample(setup, index) for index in indices]
    return pd.concat([part[0] for part in parts]), pd.concat([part[1] for part in parts])


def _percentiles(values: pd.Series, level: float) -> dict[str, float]:
    """Return the lower and upper percentile of the bootstrap values."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return {"low": float(low), "high": float(high)}


def score_intervals(scores: pd.DataFrame, thresholds: Thresholds, level: float) -> pd.DataFrame:
    """Return per evaluation x rung the point value and interval of each score and the threshold pass share."""
    rows = []
    for (evaluation, rung), group in scores.groupby(["evaluation", "rung"], sort=False):
        point = group[group[RESAMPLE] == 0].iloc[0]
        resampled = group[group[RESAMPLE] > 0]
        assert len(resampled) > 0, "no resamples"
        row: dict[str, object] = {"evaluation": evaluation, "rung": rung, "resamples": len(resampled)}
        for score in SCORES:
            bounds = _percentiles(resampled[score], level)
            row |= {score: float(point[score]), f"{score}_low": bounds["low"], f"{score}_high": bounds["high"]}
        passes = (resampled["median_cell_ape"] <= thresholds.median_cell_ape) & (resampled["max_cell_ape"] <= thresholds.max_cell_ape)
        row["threshold_pass_share"] = float(passes.mean()) if evaluation in thresholds.evaluations else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def change_intervals(changes: pd.DataFrame, level: float) -> pd.DataFrame:
    """Return per evaluation x rung the point change of the mean cell APE, its interval and stability shares."""
    rows = []
    for (evaluation, rung, parent), group in changes.groupby(["evaluation", "rung", "parent"], sort=False):
        point = group[group[RESAMPLE] == 0].iloc[0]
        resampled = group[group[RESAMPLE] > 0]
        bounds = _percentiles(resampled["delta_mean_cell_ape"], level)
        rows.append({
            "evaluation": evaluation, "rung": rung, "parent": parent, "judged": bool(point["judged"]),
            "delta_mean_cell_ape": float(point["delta_mean_cell_ape"]),
            "delta_low": bounds["low"], "delta_high": bounds["high"],
            "decrease_share": float((resampled["delta_mean_cell_ape"] < 0).mean()),
            "verdict": point["verdict"], "stays_share": float((resampled["verdict"] == "stays").mean()),
        })
    return pd.DataFrame(rows)


def selected_rungs(rungs: Sequence[Rung], names: Sequence[str] | None) -> tuple[Rung, ...]:
    """Return the named rungs (default: every rung scored on held-out data) with their parents."""
    by_name = {rung.name: rung for rung in rungs}
    if not names:
        return tuple(rung for rung in rungs if rung.family != "explanatory")
    missing = [name for name in names if name not in by_name]
    assert not missing, f"unknown rungs {missing}"
    # A change needs its parent in the same resample.
    wanted = set(names) | {by_name[name].parent for name in names if by_name[name].parent in by_name}
    return tuple(rung for rung in rungs if rung.name in wanted)


def chunks(count: int, parts: int) -> list[list[int]]:
    """Return the resample indices 0..count split into ``parts`` interleaved lists (resample 0 included)."""
    indices = list(range(count + 1))
    return [indices[start::parts] for start in range(parts) if indices[start::parts]]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-override", dest="config_overrides", type=Path, action="append", default=[])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of an energy-model run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rungs", nargs="*", help="rung names (default: all scored rungs); parents are added")
    parser.add_argument("--resamples", type=int, default=200)
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-seqs", type=int, default=512)
    parser.add_argument("--baseline-batched", type=int, default=16384)
    return parser.parse_args(argv)


def build_setup(args: argparse.Namespace) -> tuple[BootstrapSetup, Thresholds]:
    """Return the worker setup and the thresholds from the configuration and the window table."""
    config = load_config(args.config, args.config_overrides)
    keep = instantiate_spec(config.filter, WindowFilter)
    rungs = selected_rungs(instantiate_spec(config.ladder, Ladder).rungs, args.rungs)
    windows = ladder_windows(usable_windows(reused_windows(args.windows_from, config, keep)), config)
    setup = BootstrapSetup(windows, rungs, instantiate_spec(config.estimator, Estimator), RepetitionResampler(),
                           ServingReference(args.baseline_seqs, args.baseline_batched), args.folds, args.seed)
    return setup, Thresholds(**config.thresholds)


def main(argv: Sequence[str] | None = None) -> None:
    """Score the resamples in parallel and write the interval tables."""
    load_environment()
    args = parse_args(argv)
    assert args.resamples >= 1 and 0 < args.level < 1, "need at least one resample and a level in (0, 1)"
    setup, thresholds = build_setup(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = chunks(args.resamples, args.workers)
    with ProcessPoolExecutor(max_workers=len(work), mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(score_chunk, [setup] * len(work), work))
    scores = pd.concat([part[0] for part in parts], ignore_index=True)
    changes = pd.concat([part[1] for part in parts], ignore_index=True)
    assert scores[RESAMPLE].nunique() == args.resamples + 1, "a resample is missing"
    scores.to_csv(args.output_dir / "bootstrap_scores.csv", index=False)
    changes.to_csv(args.output_dir / "bootstrap_changes.csv", index=False)
    score_intervals(scores, thresholds, args.level).to_csv(args.output_dir / "bootstrap_intervals.csv", index=False)
    change_intervals(changes, args.level).to_csv(args.output_dir / "bootstrap_change_intervals.csv", index=False)
    print(f"energy-model-bootstrap: {args.resamples} resamples of {len(setup.rungs)} rungs -> {args.output_dir}")


if __name__ == "__main__":
    main()
