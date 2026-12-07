"""Was the equation's form chosen on the data its accuracy is reported on? Two checks (a colleague's question, 2026-12-03).

The ladder kept a term only if it lowered the held-out error, and the paper reports its accuracy on the same held-out
splits (B0). Two checks separate the choice from the test:

- **Nested selection** (``NestedSelection``): for every held-out task, the terms are chosen again with the same rule,
  but only on the three training tasks (inner leave-one-task-out). Starting at the root of the ladder, the selection
  moves to the child rung with the lowest inner mean cell error as long as that error is lower than the current rung's;
  the chosen rung is then scored on the outer task, which never influenced the choice.
- **Untouched data** (``frozen_test``): the final rung, its coefficients fitted on all B0 windows of an LLM, predicts the
  windows of a study that played no part in choosing the terms (F0_format_order, collected after the final rung was
  fixed on 2026-11-17).

Both report the mean cell error with a 90 % LLM × task cluster interval. Measured inputs (the explaining use).

    uv run python -m energy_ie_llm.analysis.energy_model.selection_checks \\
        --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \\
        --untouched-windows data/energy_model/2026-11-27_f0/windows.csv \\
        --untouched-config-override config/analysis/energy_model_f0.yaml --output-dir data/energy_model/2026-12-03_selection
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.cli import instantiate_spec, reused_windows, usable_windows
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.evaluation import (
    PREDICTION,
    UNFITTED,
    RelativeErrorWeighting,
    cross_validate,
)
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, rung_named
from energy_ie_llm.analysis.energy_model.predictive_uncertainty import (
    CELL_KEY,
    ClusterBootstrap,
    intervals,
)
from energy_ie_llm.analysis.energy_model.report import CELL_APE, cell_errors
from energy_ie_llm.analysis.energy_model.schema import ENERGY_J, MODEL, TASK
from energy_ie_llm.analysis.energy_model.splits import LeaveOneGroupOut
from energy_ie_llm.env import load_environment

# Rungs that compete for the equation (the literature baselines and diagnostic / explanatory rungs never do).
CANDIDATE_FAMILY = "ladder"


@dataclass(frozen=True)
class Step:
    """One decision of the nested selection: the outer task, the rung compared and its inner error."""

    outer_task: str
    current: str
    candidate: str
    inner_error: float
    current_error: float
    accepted: bool


def mean_cell_error(windows: pd.DataFrame, rung: Rung, estimator: Estimator) -> float:
    """Return the pooled mean cell error of ``rung`` under leave-one-task-out on ``windows`` (one fit per LLM)."""
    predicted = cross_validate(windows, rung, estimator, LeaveOneGroupOut((TASK,)))
    return float(cell_errors(predicted)[CELL_APE].mean())


@dataclass(frozen=True)
class NestedSelection:
    """Choose the ladder's terms on the training tasks of every outer fold, score the choice on the outer task."""

    rungs: tuple[Rung, ...]
    root: str

    def children(self, name: str) -> list[Rung]:
        """Return the candidate rungs that extend ``name``."""
        return [rung for rung in self.rungs if rung.parent == name and rung.family == CANDIDATE_FAMILY]

    def choose(self, inner: pd.DataFrame, estimator: Estimator, outer_task: str) -> tuple[Rung, list[Step]]:
        """Return the rung the rule selects on the inner windows and the decisions taken on the way."""
        current = rung_named(self.rungs, self.root)
        error = mean_cell_error(inner, current, estimator)
        steps = []
        while children := self.children(current.name):
            scored = [(mean_cell_error(inner, child, estimator), child) for child in children]
            best_error, best = min(scored, key=lambda pair: pair[0])
            # The rule: move to the best child only if it lowers the inner held-out error.
            accept = best_error < error
            steps += [Step(outer_task, current.name, child.name, score, error, accept and child is best)
                      for score, child in scored]
            if not accept:
                break
            current, error = best, best_error
        return current, steps

    def run(self, windows: pd.DataFrame, estimator: Estimator) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the outer cell errors of the chosen rungs and every inner decision."""
        cells, steps = [], []
        for task in sorted(windows[TASK].unique()):
            inner = windows[windows[TASK] != task]
            chosen, decisions = self.choose(inner, estimator, task)
            steps += decisions
            predicted = fit_and_predict(inner, windows[windows[TASK] == task], chosen, estimator)
            cells.append(cell_errors(predicted).assign(outer_task=task, chosen=chosen.name))
        return pd.concat(cells, ignore_index=True), pd.DataFrame([step.__dict__ for step in steps])


def fit_and_predict(train: pd.DataFrame, test: pd.DataFrame, rung: Rung, estimator: Estimator) -> pd.DataFrame:
    """Return ``test`` with predictions of a per-LLM fit on ``train`` (measured inputs)."""
    parts = []
    for model, held_out in test.groupby(MODEL, sort=True):
        fit_rows = train[train[MODEL] == model]
        assert len(fit_rows), f"no training windows for {model}"
        # Design columns depend on the rows present: build them on the LLM's training and held-out rows together.
        frame = pd.concat([fit_rows, held_out], ignore_index=True)
        design = rung.design(frame)
        train_index, test_index = frame.index[:len(fit_rows)], frame.index[len(fit_rows):]
        fit_frame = frame.loc[train_index]
        fitted = estimator.fit(design.loc[train_index], fit_frame[ENERGY_J], RelativeErrorWeighting().weight_by(fit_frame))
        test_design = design.loc[test_index]
        unfitted = (test_design[list(fitted.unfitted)] != 0).any(axis=1).to_numpy() if fitted.unfitted else False
        parts.append(held_out.assign(**{PREDICTION: np.asarray(fitted.predict(test_design)), UNFITTED: unfitted}))
    return pd.concat(parts)


def interval(cells: pd.DataFrame, evaluation: str) -> pd.DataFrame:
    """Return the mean cell error of ``cells`` with its 90 % LLM × task cluster interval."""
    frame = cells[[*CELL_KEY, CELL_APE]].assign(evaluation=evaluation, scenario=evaluation)
    return intervals(frame, evaluation, ClusterBootstrap())


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of the B0 ladder")
    parser.add_argument("--untouched-windows", type=Path, required=True, help="windows.csv of a study not used to choose")
    parser.add_argument("--untouched-config-override", type=Path, required=True, help="override declaring that study")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/analysis/energy_model.yaml"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the nested selection and the untouched-data test."""
    load_environment()
    args = parse_args(argv)
    config = load_config(args.config, [])
    rungs = tuple(instantiate_spec(config.ladder, Ladder).rungs)
    final = rung_named(rungs, config.final_rung)
    estimator = instantiate_spec(config.estimator, Estimator)
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = usable_windows(reused_windows(args.windows_from, config, keep))
    roots = [rung.name for rung in rungs if rung.family == CANDIDATE_FAMILY and rung.parent is None]
    assert len(roots) == 1, f"expected one root of the ladder, got {roots}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Nested selection on B0, against the final rung scored on the same outer folds.
    nested_cells, steps = NestedSelection(rungs, roots[0]).run(windows, estimator)
    fixed = cross_validate(windows, final, estimator, LeaveOneGroupOut((TASK,)))
    fixed_cells = cell_errors(fixed)
    nested_cells.to_csv(args.output_dir / "nested_cells.csv", index=False)
    steps.to_csv(args.output_dir / "nested_steps.csv", index=False)

    # Untouched study: final rung, coefficients from all B0 windows of the LLM.
    untouched_config = load_config(args.config, [args.untouched_config_override])
    untouched = usable_windows(reused_windows(args.untouched_windows, untouched_config, keep))
    untouched_cells = cell_errors(fit_and_predict(windows, untouched, final, estimator))
    untouched_cells.to_csv(args.output_dir / "untouched_cells.csv", index=False)

    table = pd.concat([interval(nested_cells, "held-out task, nested selection"),
                       interval(fixed_cells, f"held-out task, fixed {final.name}"),
                       interval(untouched_cells, f"untouched study, fixed {final.name}")], ignore_index=True)
    table.to_csv(args.output_dir / "selection_checks.csv", index=False)
    chosen = nested_cells.groupby("outer_task")["chosen"].first()
    print("chosen per outer task:\n" + chosen.to_string())
    print(table[["evaluation", "n_cells", "mean_cell_ape", "low", "high"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
