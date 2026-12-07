"""How few measured runs does the equation need? Before-run prediction with coefficients fitted on a small set of runs.

The paper's before-run errors fit every LLM's coefficients on all its training windows (469–665 runs of other tasks; 126–189 counted only the plain-JSON grid runs).
An operator rarely has that many. Each ``TrainingSelection`` strategy picks, per LLM and held-out group, the runs the
coefficients are fitted on; the held-out windows get the inputs an operator has before the run (``InputEstimate``
scenarios of ``predictive.py``), and the error is the mean cell error over the held-out plain-JSON cells (the real short
pilots exist only in plain JSON). Situations of ``docs/handoff/ics2027_prediction_scenarios.md``:

- ``OtherTaskRuns(k)`` — situation 2 (known LLM, new task): fit on ``k`` random runs of the LLM's other tasks (at least
  two distinct ``max_num_seqs`` when ``k >= 2``); ``k = 0`` means all of them (the paper's fit).
- ``OtherTaskPartialRuns(k, groups)`` — situation 2 with measured runs that are parts of jobs: as ``OtherTaskRuns``,
  but each of the ``k`` runs keeps only ``groups`` random languages (all prompt styles; EE and RE have one).
- ``OwnTaskCells(cells, repetitions)`` — situations 1 / 3 (new LLM), extended pilot: fit on ``cells`` serving cells of
  the task itself with ``repetitions`` repetitions each; predict the task's other cells.
- ``OwnTaskPartialRuns(groups)`` — situations 1 / 3 with a part of the job: two measured runs of the task at two
  ``max_num_seqs``, of which only ``groups`` languages (all prompt styles) are used; predict the task's other cells.
- ``PilotRuns`` — situations 1 / 3, one short pilot: fit on the real short pilot runs of the task (P1_short_pilot,
  baseline cell, 50 requests per window key) and predict every cell of the task.

Every selection is drawn ``draws`` times (seeds 0, 1, ...); the pilot draw of the output length cycles with it. Cell
errors are averaged over the draws in which a cell was held out, and each selection × scenario gets a 90 % LLM × task
cluster interval of that mean.

    uv run python -m energy_ie_llm.analysis.energy_model.few_runs \
        --config-override config/analysis/energy_model_short_pilot.yaml \
        --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \
        --pilot-windows data/energy_model/2026-12-03_p1_windows/windows.csv \
        --pilot-config-override config/analysis/energy_model_p1.yaml \
        --inputs-dir data/energy_model/2026-12-03_short_pilot_share --output-dir data/energy_model/2026-12-03_few_runs
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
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
    _estimated_design,
)
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, rung_named
from energy_ie_llm.analysis.energy_model.predictive import (
    CapacityParallelism,
    CapacityPreemptions,
    Combined,
    DonorCachedShare,
    InputEstimate,
    Measured,
    PilotOutputLength,
    PredictiveInputs,
    PredictiveSettings,
    ShortPilotCachedShare,
    TemplateCachedShare,
    build_inputs,
)
from energy_ie_llm.analysis.energy_model.predictive_uncertainty import (
    CELL_KEY,
    ClusterBootstrap,
    intervals,
)
from energy_ie_llm.analysis.energy_model.report import CELL_APE, cell_errors
from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    DECODING,
    ENERGY_J,
    FILE_TYPE,
    GROUP,
    MAX_NUM_SEQS,
    MODEL,
    N_REQUESTS,
    REPETITION,
    RUNNING_MEAN,
    STUDY,
    TASK,
)
from energy_ie_llm.env import load_environment

RUN = (STUDY, CELL, REPETITION)
# Studies of the serving grid: the cells an operator would choose between (the baseline twins and B1 are not grid cells).
GRID_STUDIES = ("B0_serving_sweep", "B0_serving_sweep_ner_postfix", "B0_serving_sweep_ee_postfix")
MAX_RESAMPLES = 200


@dataclass(frozen=True)
class Split:
    """One fit of one LLM: the windows the coefficients are fitted on and the held-out windows they predict."""

    train: pd.DataFrame
    test: pd.DataFrame
    used_share: float = 1.0  # share of the measured runs' requests the fit uses (a part of the job, e.g. some languages)


def plain(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the plain-JSON windows without constrained decoding."""
    return windows[(windows[FILE_TYPE] == "json") & (windows[DECODING] == "none")]


def _runs(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the distinct runs of a window table with their ``max_num_seqs``."""
    return windows[[*RUN, MAX_NUM_SEQS]].drop_duplicates(list(RUN)).reset_index(drop=True)


def _spread(chosen: pd.DataFrame, size: int) -> bool:
    """Return whether a choice of ``size`` units covers two ``max_num_seqs`` values (always true for one unit)."""
    return size < 2 or chosen[MAX_NUM_SEQS].nunique() >= 2


def _choose(units: pd.DataFrame, size: int, rng: np.random.Generator) -> pd.DataFrame:
    """Return ``size`` random units spanning two ``max_num_seqs`` values when ``size >= 2`` (asserted possible)."""
    assert len(units) >= size, f"only {len(units)} units for a choice of {size}"
    for _ in range(MAX_RESAMPLES):
        chosen = units.iloc[rng.choice(len(units), size, replace=False)]
        if _spread(chosen, size):
            return chosen
    raise AssertionError(f"no choice of {size} units spans two max_num_seqs values")


def _select(windows: pd.DataFrame, units: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return the windows whose ``columns`` match one of the chosen units."""
    keys = pd.MultiIndex.from_frame(units[list(columns)].astype(str))
    return windows[pd.MultiIndex.from_frame(windows[list(columns)].astype(str)).isin(keys)]


class TrainingSelection(ABC):
    """Interface: per LLM and draw, the splits (training runs, held-out windows) of one experiment."""

    @property
    @abstractmethod
    def label(self) -> str:
        """Return the selection's name for tables."""

    @abstractmethod
    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield the splits of one LLM for one draw."""

    @property
    def random(self) -> bool:
        """Return whether the selection depends on the draw (a deterministic one is evaluated once)."""
        return True


@dataclass(frozen=True)
class OtherTaskRuns(TrainingSelection):
    """Situation 2: fit on ``k`` runs of the LLM's other tasks (``k = 0``: all), predict the held-out task."""

    k: int

    @property
    def label(self) -> str:
        """Return e.g. ``other tasks, 3 runs``."""
        return "other tasks, all runs" if self.k == 0 else f"other tasks, {self.k} runs"

    @property
    def random(self) -> bool:
        """Return False for all runs."""
        return self.k > 0

    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield one split per task of the LLM."""
        for task in sorted(model_windows[TASK].unique()):
            others = model_windows[model_windows[TASK] != task]
            train = others if self.k == 0 else _select(others, _choose(_runs(others), self.k, rng), RUN)
            yield Split(train, plain(model_windows[model_windows[TASK] == task]))


@dataclass(frozen=True)
class OtherTaskPartialRuns(TrainingSelection):
    """Situation 2: fit on parts (``groups`` languages) of ``k`` runs of the LLM's other tasks, predict the held-out task."""

    k: int
    groups: int = 3

    @property
    def label(self) -> str:
        """Return e.g. ``other tasks, 5 partial runs``."""
        return f"other tasks, {self.k} partial runs"

    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield one split per task; every chosen run keeps the windows of its chosen languages only."""
        for split in OtherTaskRuns(self.k).splits(model_windows, pilot_windows, rng):
            parts = []
            for _, run in split.train.groupby(list(RUN), sort=True):
                groups = np.sort(run[GROUP].unique())
                kept = rng.choice(groups, min(self.groups, len(groups)), replace=False)
                parts.append(run[run[GROUP].isin(kept)])
            train = pd.concat(parts)
            yield Split(train, split.test, float(train[N_REQUESTS].sum() / split.train[N_REQUESTS].sum()))


@dataclass(frozen=True)
class OwnTaskCells(TrainingSelection):
    """Situations 1 / 3: fit on ``cells`` grid cells of the task with ``repetitions`` repetitions each."""

    cells: int
    repetitions: int

    @property
    def label(self) -> str:
        """Return e.g. ``own task, 2 settings x 1 rep``."""
        return f"own task, {self.cells} settings x {self.repetitions} rep"

    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield one split per task: chosen cells (and repetitions) train, the task's other grid cells are held out."""
        grid = plain(model_windows[model_windows[STUDY].isin(GRID_STUDIES)])
        for task in sorted(grid[TASK].unique()):
            part = grid[grid[TASK] == task]
            cells = part[[STUDY, CELL, MAX_NUM_SEQS]].drop_duplicates([STUDY, CELL]).reset_index(drop=True)
            chosen = _choose(cells, self.cells, rng)
            chosen_windows = _select(part, chosen, (STUDY, CELL))
            runs = [run.iloc[rng.choice(len(run), min(self.repetitions, len(run)), replace=False)]
                    for _, run in _runs(chosen_windows).groupby([STUDY, CELL])]
            train = _select(chosen_windows, pd.concat(runs), RUN)
            yield Split(train, part[~part.index.isin(chosen_windows.index)])


@dataclass(frozen=True)
class OwnTaskPartialRuns(TrainingSelection):
    """Situations 1 / 3: two measured runs of the task at two ``max_num_seqs``, using only ``groups`` languages of them.

    The same random languages are kept in both runs (all their prompt styles), so the fit sees a part of the job as an
    operator would run it; a task with fewer languages (EE, RE: one) uses its whole runs.
    """

    groups: int

    @property
    def label(self) -> str:
        """Return e.g. ``own task, 2 settings, 3 languages``."""
        return f"own task, 2 settings, {self.groups} languages"

    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield one split per task: the chosen languages of two runs train, the task's other grid cells are held out."""
        whole = OwnTaskCells(cells=2, repetitions=1)
        for split in whole.splits(model_windows, pilot_windows, rng):
            groups = np.sort(split.train[GROUP].unique())
            kept = rng.choice(groups, min(self.groups, len(groups)), replace=False)
            train = split.train[split.train[GROUP].isin(kept)]
            share = float(train[N_REQUESTS].sum() / split.train[N_REQUESTS].sum())
            yield Split(train, split.test, share)


@dataclass(frozen=True)
class HistoryPlusOwnPartialRuns(TrainingSelection):
    """Known LLM, new task that can be measured: history of other tasks plus two measured parts of the task.

    Per task, both the history split (``OtherTaskRuns`` for ``k = 0``, else ``OtherTaskPartialRuns(k)``) and the own
    split (``OwnTaskPartialRuns(groups)``) are always drawn, in this order, so that the three ``fit`` variants of one
    draw consume the random generator identically and predict the same held-out cells (the task's grid cells that the
    two measured runs do not cover): ``history`` fits on the history only, ``own`` on the two parts only (the paper's
    5.1 % reference), ``both`` on their union.
    """

    k: int
    fit: str
    groups: int = 3

    def __post_init__(self) -> None:
        """Assert a known fit variant."""
        assert self.fit in ("history", "own", "both"), f"unknown fit variant {self.fit}"

    @property
    def label(self) -> str:
        """Return e.g. ``known LLM, new task: all other-task runs + 2 own parts``."""
        history = "all other-task runs" if self.k == 0 else f"{self.k} partial other-task runs"
        # The own-only fit carries its pair's history label, so the two pairs (k = 0, k = 10) never merge.
        fitted = {"history": history, "own": f"2 own parts (pair of {history})", "both": f"{history} + 2 own parts"}[self.fit]
        return f"known LLM, new task: {fitted}"

    @property
    def random(self) -> bool:
        """Return True: the own parts are always drawn."""
        return True

    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield one split per task with the chosen training windows and the own split's held-out cells."""
        history_selection = OtherTaskRuns(0) if self.k == 0 else OtherTaskPartialRuns(self.k, self.groups)
        own_selection = OwnTaskPartialRuns(self.groups)
        # Draw order fixed (history first, then own) so that every fit variant sees the same random choices.
        history = {split.test[TASK].iloc[0]: split for split in history_selection.splits(model_windows, pilot_windows, rng)}
        own = {split.test[TASK].iloc[0]: split for split in own_selection.splits(model_windows, pilot_windows, rng)}
        assert set(own) <= set(history), "every grid task must also have a history split"
        for task in sorted(own):
            parts = {"history": [history[task].train], "own": [own[task].train],
                     "both": [history[task].train, own[task].train]}[self.fit]
            yield Split(pd.concat(parts), own[task].test, own[task].used_share)


@dataclass(frozen=True)
class PilotRuns(TrainingSelection):
    """Situations 1 / 3: fit on the task's real short pilot runs only, predict every grid cell of the task."""

    @property
    def label(self) -> str:
        """Return the label."""
        return "own task, short pilot only"

    @property
    def random(self) -> bool:
        """Return False: the pilot runs are fixed."""
        return False

    def splits(self, model_windows: pd.DataFrame, pilot_windows: pd.DataFrame, rng: np.random.Generator) -> Iterator[Split]:
        """Yield one split per task with pilot windows of this LLM."""
        grid = plain(model_windows[model_windows[STUDY].isin(GRID_STUDIES)])
        model = model_windows[MODEL].iloc[0]
        pilots = pilot_windows[pilot_windows[MODEL] == model]
        for task in sorted(set(grid[TASK]) & set(pilots[TASK])):
            yield Split(pilots[pilots[TASK] == task], grid[grid[TASK] == task])


def estimable(split: Split, rung: Rung) -> bool:
    """Return whether the training windows outnumber the terms they activate (else the fit is underdetermined)."""
    design = rung.design(split.train)
    return int((design != 0).any().sum()) < len(split.train)


def fit_predict(split: Split, rung: Rung, estimator: Estimator, estimate: InputEstimate,
                inputs: PredictiveInputs) -> pd.DataFrame:
    """Return the held-out windows with predictions of a fit on the split's training windows only."""
    assert split.train[MODEL].nunique() == 1 and len(split.test), "a split is one LLM with held-out windows"
    # One frame with fresh labels: the pilot and the grid windows come from different tables.
    frame = pd.concat([split.train, split.test], ignore_index=True)
    train, test = frame.iloc[:len(split.train)], frame.iloc[len(split.train):]
    design = rung.design(frame)
    fitted = estimator.fit(design.loc[train.index], train[ENERGY_J], RelativeErrorWeighting().weight_by(train))
    estimated = estimate.apply(train, test, inputs)
    assert estimated.index.equals(test.index), "the estimate changed the held-out windows"
    test_design = _estimated_design(rung, frame, estimated)
    unfitted = (test_design[list(fitted.unfitted)] != 0).any(axis=1) if fitted.unfitted else False
    return test.assign(**{PREDICTION: fitted.predict(test_design), UNFITTED: unfitted})


def scenarios() -> dict[str, InputEstimate]:
    """Return the input scenarios: measured inputs and the before-run inputs of the prediction table."""
    capacity = (CapacityPreemptions(), CapacityParallelism(calibrated=True))
    return {
        "measured inputs": Measured(),
        "pilot, corrected cache share": Combined((ShortPilotCachedShare(first_request=True), PilotOutputLength(), *capacity)),
        "pilot, template cache share": Combined((TemplateCachedShare(calibrated=True), PilotOutputLength(), *capacity)),
        "own runs' cache share": Combined((DonorCachedShare(), PilotOutputLength(), *capacity)),
    }


@dataclass(frozen=True)
class Experiment:
    """A selection with the input scenarios that fit its situation."""

    selection: TrainingSelection
    scenarios: tuple[str, ...]


def experiments() -> list[Experiment]:
    """Return the experiments of the three checks (situation 2; situations 1 / 3 with an extended or a short pilot)."""
    situation2 = ("measured inputs", "pilot, corrected cache share", "pilot, template cache share")
    own = ("measured inputs", "own runs' cache share")
    return ([Experiment(OtherTaskRuns(k), situation2) for k in (0, 2, 3, 5, 10)]
            + [Experiment(OtherTaskPartialRuns(k), situation2) for k in (3, 5, 10)]
            + [Experiment(OwnTaskCells(cells, reps), own) for cells in (1, 2, 3) for reps in (1, 3)]
            + [Experiment(OwnTaskPartialRuns(groups), own) for groups in (1, 2, 3, 5)]
            + [Experiment(PilotRuns(), ("measured inputs", "pilot, corrected cache share"))])


def history_experiments() -> list[Experiment]:
    """Return the paired check: known LLM and a new task that can be measured (history, own parts, both)."""
    chosen = ("measured inputs", "pilot, corrected cache share")
    return [Experiment(HistoryPlusOwnPartialRuns(k, fit), chosen) for k in (0, 10) for fit in ("history", "own", "both")]


EXPERIMENT_SETS = {"paper": experiments, "history": history_experiments}


def run_experiment(experiment: Experiment, windows: pd.DataFrame, pilot_windows: pd.DataFrame, rung: Rung,
                   estimator: Estimator, by_seed: dict[int, PredictiveInputs], draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per draw × scenario the cell errors of the held-out plain-JSON cells, and the splits too small to fit.

    A split whose training windows do not outnumber the terms they activate cannot be fitted (e.g. one EE run: three
    windows for five coefficients); it is recorded, not scored.
    """
    table, seeds = scenarios(), sorted(by_seed)
    rows, skipped = [], []
    for draw in range(draws if experiment.selection.random else 1):
        rng, inputs = np.random.default_rng(draw), by_seed[seeds[draw % len(seeds)]]
        for model, model_windows in windows.groupby(MODEL, sort=True):
            for split in experiment.selection.splits(model_windows, pilot_windows, rng):
                if not estimable(split, rung):
                    skipped.append({MODEL: model, TASK: split.test[TASK].iloc[0], "draw": draw,
                                    "train_windows": len(split.train)})
                    continue
                for name in experiment.scenarios:
                    predicted = fit_predict(split, rung, estimator, table[name], inputs)
                    rows.append(cell_errors(predicted).assign(scenario=name, draw=draw, used_share=split.used_share))
    label = experiment.selection.label
    assert rows, f"{label}: no split could be fitted"
    return (pd.concat(rows, ignore_index=True).assign(evaluation=label),
            pd.DataFrame(skipped, columns=[MODEL, TASK, "draw", "train_windows"]).assign(evaluation=label))


def summary(cells: pd.DataFrame, skipped: pd.DataFrame) -> pd.DataFrame:
    """Return per selection × scenario the mean cell error (cells averaged over draws) with its cluster interval and the
    number of LLM × task splits per draw that were too small to fit."""
    averaged = cells.groupby(["evaluation", "scenario", *CELL_KEY], as_index=False)[CELL_APE].mean()
    parts = [intervals(part, scenario, ClusterBootstrap()) for scenario, part in averaged.groupby("scenario")]
    counts = cells.groupby(["evaluation", "scenario"]).agg(draws=("draw", "nunique"),
                                                          used_share=("used_share", "mean")).reset_index()
    table = pd.concat(parts, ignore_index=True).merge(counts, on=["evaluation", "scenario"])
    too_small = skipped.groupby("evaluation").size().rename("skipped_splits")
    return table.join(too_small, on="evaluation").fillna({"skipped_splits": 0})


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of the B0 ladder")
    parser.add_argument("--pilot-windows", type=Path, required=True, help="windows.csv of P1_short_pilot")
    parser.add_argument("--pilot-config-override", type=Path, required=True,
                        help="override that declares P1_short_pilot (energy_model_p1.yaml)")
    parser.add_argument("--inputs-dir", type=Path, required=True, help="predictive output with pilot / KV tables")
    parser.add_argument("--runs-root", type=Path, help="run root the cached input tables were built from")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/analysis/energy_model.yaml"))
    parser.add_argument("--config-override", type=Path, action="append", default=[])
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--experiment-set", choices=sorted(EXPERIMENT_SETS), default="paper",
                        help="paper: the checks of the prediction table; history: history plus own parts (paired)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the cell errors and the summary of every experiment."""
    load_environment()
    args = parse_args(argv)
    config = load_config(args.config, args.config_override)
    settings = PredictiveSettings.of(config.predictive)
    rung = rung_named(instantiate_spec(config.ladder, Ladder).rungs, settings.rung)
    estimator = instantiate_spec(config.estimator, Estimator)
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = usable_windows(reused_windows(args.windows_from, config, keep))
    pilot_config = load_config(args.config, [*args.config_override, args.pilot_config_override])
    pilot_windows = usable_windows(reused_windows(args.pilot_windows, pilot_config, keep))
    # Windows of about a second can end before vLLM's counters record a running request; they cannot be fitted.
    running = pilot_windows[RUNNING_MEAN] > 0
    print(f"few-runs: {int((~running).sum())} pilot windows without a recorded running request dropped")
    pilot_windows = pilot_windows[running]
    by_seed = build_inputs(windows, settings, argparse.Namespace(output_dir=args.inputs_dir, runs_root=args.runs_root,
                                                                 workers=args.workers))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [run_experiment(experiment, windows, pilot_windows, rung, estimator, by_seed, args.draws)
               for experiment in EXPERIMENT_SETS[args.experiment_set]()]
    cells = pd.concat([cells for cells, _ in results], ignore_index=True)
    skipped = pd.concat([skipped for _, skipped in results], ignore_index=True)
    cells.to_csv(args.output_dir / "few_runs_cells.csv", index=False)
    skipped.to_csv(args.output_dir / "few_runs_skipped.csv", index=False)
    table = summary(cells, skipped)
    table.to_csv(args.output_dir / "few_runs_summary.csv", index=False)
    print(table[["evaluation", "scenario", "n_cells", "mean_cell_ape", "low", "high", "draws", "used_share", "skipped_splits"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
