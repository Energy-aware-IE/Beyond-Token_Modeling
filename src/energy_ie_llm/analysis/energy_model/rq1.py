"""RQ1 tables of the final rung: held-out error per LLM x task, and the task-weight sensitivity.

``energy-model-rq1`` reads the outputs of an ``energy-model`` run (``windows.csv`` and ``cell_errors.csv``) and
the configured ``final_rung`` (decisions register 2026-11-17: L4c-a) with the rungs it is compared with, and
writes:

    per_task_errors.csv        per evaluation x rung x LLM x task (main estimator): cells, mean / median / max cell
                               APE and the worst cell, from ``cell_errors.csv``.
    weight_sensitivity.csv     per weighting x evaluation x LLM x task: the same errors of the final rung refitted
                               with each configured ``RowWeighting`` (relative error = the main fit, task-balanced).
    weight_summary.csv         per weighting x evaluation: mean / max cell APE over all cells and, on the threshold
                               evaluations, the LLM x task pairs passing the pre-set thresholds.
    weight_coefficients.csv    per weighting x LLM: the final rung's coefficients fitted on all windows.

The main fit is unweighted per task (relative error per window); task weights are a sensitivity analysis only
(decisions register 2026-11-13). The relative-error refit must reproduce ``cell_errors.csv`` (asserted), so the
two tables describe the same windows and folds.

    uv run energy-model-rq1 --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \\
        --cells data/energy_model/2026-11-14_ladder2/cell_errors.csv --output-dir data/energy_model/<date>_rq1
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from energy_ie_llm.analysis.energy_model.config import (
    DEFAULT_CONFIG,
    EnergyModelConfig,
    load_config,
)
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.evaluation import (
    RelativeErrorWeighting,
    RowWeighting,
    cross_validate,
)
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, ServingReference
from energy_ie_llm.analysis.energy_model.report import (
    CELL_APE,
    Evaluation,
    Thresholds,
    cell_errors,
    threshold_report,
)
from energy_ie_llm.analysis.energy_model.schema import CELL, ENERGY_J, MODEL, TASK
from energy_ie_llm.env import load_environment

GROUP = ["evaluation", "rung", MODEL, TASK]


@dataclass(frozen=True)
class Rq1Setup:
    """The final rung, the rungs it is compared with, the main estimator and the weightings."""

    final: Rung
    compared: tuple[str, ...]
    estimator: Estimator
    weightings: tuple[RowWeighting, ...]

    def __post_init__(self) -> None:
        """The first weighting must be the main fit, and names must be unique."""
        names = [weighting.name for weighting in self.weightings]
        assert names and isinstance(self.weightings[0], RelativeErrorWeighting), "the first weighting must be the main fit"
        assert len(set(names)) == len(names), f"weighting names must differ: {names}"


def final_rung(rungs: Sequence[Rung], name: str | None) -> Rung:
    """Return the configured final rung, failing when it is missing from the ladder."""
    assert name, "config has no final_rung"
    chosen = [rung for rung in rungs if rung.name == name]
    assert len(chosen) == 1, f"final_rung {name!r} is not a rung of the ladder"
    return chosen[0]


def build_setup(config: EnergyModelConfig) -> Rq1Setup:
    """Return the RQ1 setup of a configuration (checked before any data is read)."""
    assert config.rq1 is not None, "config has no rq1 node"
    rungs = instantiate_spec(config.ladder, Ladder).rungs
    names = {rung.name for rung in rungs}
    compared = config.rq1.compare_rungs
    assert set(compared) <= names, f"rq1.compare_rungs not in the ladder: {sorted(set(compared) - names)}"
    weightings = tuple(instantiate_spec(node, RowWeighting) for node in config.rq1.weightings)
    return Rq1Setup(final_rung(rungs, config.final_rung), compared, instantiate_spec(config.estimator, Estimator), weightings)


def _errors(cells: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return per key the cell count, mean / median / max cell APE and the worst cell."""
    worst = cells.loc[cells.groupby(keys, sort=True)[CELL_APE].idxmax(), keys + [CELL]].set_index(keys)[CELL]
    stats = cells.groupby(keys, sort=True)[CELL_APE].agg(n_cells="size", mean_cell_ape="mean",
                                                         median_cell_ape="median", max_cell_ape="max")
    return stats.join(worst.rename("worst_cell")).reset_index()


def per_task_errors(cells: pd.DataFrame, setup: Rq1Setup) -> pd.DataFrame:
    """Return per evaluation x rung x LLM x task the held-out cell errors of the final and compared rungs."""
    rungs = (setup.final.name, *setup.compared)
    chosen = cells[cells["rung"].isin(rungs) & (cells["estimator"] == type(setup.estimator).__name__)]
    assert set(chosen["rung"]) == set(rungs), f"cell_errors.csv lacks rungs {sorted(set(rungs) - set(chosen['rung']))}"
    return _errors(chosen, GROUP)


def refit_cells(scored: Sequence[Evaluation], setup: Rq1Setup, weighting: RowWeighting) -> pd.DataFrame:
    """Return the cell table of the final rung refitted with ``weighting`` on every evaluation it is scored on."""
    parts = []
    for evaluation in scored:
        if not evaluation.scores(setup.final):
            continue
        predicted = cross_validate(evaluation.windows, setup.final, setup.estimator, evaluation.splitter, weighting=weighting)
        assert not predicted.attrs["skipped_models"], f"{evaluation.name}: LLMs skipped {predicted.attrs['skipped_models']}"
        parts.append(cell_errors(predicted).assign(evaluation=evaluation.name, rung=setup.final.name,
                                                   estimator=type(setup.estimator).__name__))
    return pd.concat(parts, ignore_index=True)


def assert_reproduces(refit: pd.DataFrame, cells: pd.DataFrame, setup: Rq1Setup) -> None:
    """Assert that the main-fit refit gives the cell errors of ``cell_errors.csv`` (same windows and folds)."""
    keys = ["evaluation", MODEL, TASK, "study", CELL]
    stored = cells[(cells["rung"] == setup.final.name) & (cells["estimator"] == type(setup.estimator).__name__)]
    # Keys as text: a CSV can parse a name as a number, the in-memory table keeps strings.
    as_text = {key: str for key in keys}
    joined = refit.astype(as_text).merge(stored.astype(as_text), on=keys, suffixes=("", "_stored"), validate="one_to_one")
    assert len(joined) == len(refit) == len(stored), "the refit and cell_errors.csv hold different cells"
    assert np.allclose(joined[CELL_APE], joined[f"{CELL_APE}_stored"], rtol=1e-6, atol=1e-6), "refit differs from cell_errors.csv"


def threshold_passes(cells: pd.DataFrame, thresholds: Thresholds) -> pd.Series:
    """Return per threshold evaluation ``"<passing>/<pairs>"`` of the LLM x task checks (empty without one)."""
    if not cells["evaluation"].isin(thresholds.evaluations).any():
        return pd.Series(dtype=str)
    # No LLM is skipped (asserted in refit_cells), so no "not evaluated" rows are needed.
    empty = pd.DataFrame(columns=["evaluation", "rung", "estimator", "skipped_models"])
    counts = threshold_report(cells, empty, thresholds).groupby("evaluation")["passes"].agg(["sum", "size"])
    return counts["sum"].astype(int).astype(str) + "/" + counts["size"].astype(str)


def weight_summary(refits: Mapping[str, pd.DataFrame], thresholds: Thresholds) -> pd.DataFrame:
    """Return per weighting x evaluation the mean / max cell APE and the threshold passes (threshold evaluations)."""
    rows = []
    for name, cells in refits.items():
        passes = threshold_passes(cells, thresholds)
        for evaluation, part in cells.groupby("evaluation", sort=True):
            rows.append({"weighting": name, "evaluation": evaluation, "n_cells": len(part),
                         "mean_cell_ape": float(part[CELL_APE].mean()), "max_cell_ape": float(part[CELL_APE].max()),
                         "threshold_passes": passes.get(evaluation, "")})
    return pd.DataFrame(rows)


def weight_coefficients(windows: pd.DataFrame, setup: Rq1Setup) -> pd.DataFrame:
    """Return per weighting x LLM x term the final rung's coefficient fitted on all windows."""
    rows = []
    for weighting in setup.weightings:
        for model, part in windows.groupby(MODEL, sort=True):
            fitted = setup.estimator.fit(setup.final.design(part), part[ENERGY_J], weighting.weight_by(part))
            rows.extend({"weighting": weighting.name, MODEL: model, "term": term, "coefficient": float(value)}
                        for term, value in fitted.coefficients.items())
    return pd.DataFrame(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(prog="energy-model-rq1", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-override", type=Path, action="append", default=[], dest="config_overrides")
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of the energy-model run")
    parser.add_argument("--cells", type=Path, required=True, help="cell_errors.csv of the same run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=10, help="as the energy-model run (default 10)")
    parser.add_argument("--seed", type=int, default=0, help="as the energy-model run (default 0)")
    parser.add_argument("--baseline-seqs", type=int, default=512)
    parser.add_argument("--baseline-batched", type=int, default=16384)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> Path:
    """Write the RQ1 tables and return the output directory."""
    config = load_config(args.config, args.config_overrides)
    setup = build_setup(config)
    keep = instantiate_spec(config.filter, WindowFilter)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(args.cells)
    per_task_errors(cells, setup).to_csv(args.output_dir / "per_task_errors.csv", index=False)

    # Refit the final rung per weighting on the same windows and folds as the energy-model run.
    windows = ladder_windows(usable_windows(reused_windows(args.windows_from, config, keep)), config)
    scored = evaluations(windows, ServingReference(args.baseline_seqs, args.baseline_batched), args.folds, args.seed)
    refits = {weighting.name: refit_cells(scored, setup, weighting) for weighting in setup.weightings}
    assert_reproduces(refits[setup.weightings[0].name], cells, setup)
    table = pd.concat([_errors(part, GROUP).assign(weighting=name) for name, part in refits.items()], ignore_index=True)
    table.to_csv(args.output_dir / "weight_sensitivity.csv", index=False)
    weight_summary(refits, Thresholds(**config.thresholds)).to_csv(args.output_dir / "weight_summary.csv", index=False)
    weight_coefficients(windows, setup).to_csv(args.output_dir / "weight_coefficients.csv", index=False)
    return args.output_dir


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    load_environment()
    print(f"energy-model-rq1: wrote {run(parse_args(argv))}")
