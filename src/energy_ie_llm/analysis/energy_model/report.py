"""Ladder report: held-out errors on cell means, threshold checks and per-rung error changes.

Every rung is fitted per LLM and scored on several evaluations (window set x held-out split). A
window's prediction comes from a fit that did not see its group. Errors are reported per window and
on **cell means** (a cell = one LLM x task x format x backend x serving configuration; its mean
measured and mean predicted energy over its windows give one APE), because the thresholds of the
decisions register (2026-11-14) are defined on cell means, per LLM x held-out task.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.evaluation import (
    PREDICTION,
    UNFITTED,
    Score,
    cross_validate,
)
from energy_ie_llm.analysis.energy_model.features import EXPLANATORY, Rung
from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    ENERGY_J,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    N_PREEMPTIONS,
    STUDY,
    TASK,
)
from energy_ie_llm.analysis.energy_model.splits import Splitter

CELL_APE = "cell_ape_pct"


@dataclass(frozen=True)
class Evaluation:
    """One scored setting: a window set, how it is split, and whether it holds one serving cell."""

    name: str
    windows: pd.DataFrame
    splitter: Splitter
    single_serving_cell: bool = False

    def __post_init__(self) -> None:
        """Check that a single-serving-cell evaluation really holds one serving cell."""
        assert not self.windows.empty, f"{self.name}: no windows"
        if self.single_serving_cell:
            pairs = self.windows[[MAX_NUM_SEQS, MAX_BATCHED_TOKENS]].drop_duplicates()
            assert len(pairs) == 1, f"{self.name}: expected one serving cell, found {len(pairs)}"

    def scores(self, rung: Rung) -> bool:
        """Return whether ``rung`` is scored here.

        Serving shifts need several serving cells; explanatory rungs (measured time as a regressor)
        would read the held-out windows' own outcome and are never scored.
        """
        return rung.family != EXPLANATORY and not (self.single_serving_cell and rung.serving_grid_only)


@dataclass(frozen=True)
class Thresholds:
    """Pass criteria on cell means per LLM x held-out task (fixed before the results, 2026-11-14)."""

    median_cell_ape: float = 10.0
    max_cell_ape: float = 20.0
    evaluations: tuple[str, ...] = ("held-out task", "held-out task (baseline cell)")

    def __post_init__(self) -> None:
        """Store the evaluations as a tuple and check the limits."""
        object.__setattr__(self, "evaluations", tuple(self.evaluations))
        assert self.evaluations, "thresholds need at least one evaluation"
        assert 0 < self.median_cell_ape <= self.max_cell_ape, "need 0 < median limit <= max limit"


@dataclass(frozen=True)
class RungResult:
    """Window-level and cell-level held-out errors of one rung x estimator x evaluation."""

    evaluation: str
    rung: str
    family: str
    estimator: str
    n_windows: int
    mape: float
    median_ape: float
    r2: float
    n_negative: int
    n_unfitted: int
    mape_preempted: float
    n_preempted: int
    n_cells: int
    mean_cell_ape: float
    median_cell_ape: float
    max_cell_ape: float
    skipped_models: str


def cell_errors(predicted: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM x task x study x cell the mean measured and predicted energy and their APE [%].

    The study is part of the cell key: the MasakhaNER/RE baseline cells carry the same directory name in
    the pre-fix ``B0_serving_sweep`` and the post-fix baseline study, and their windows must not be
    averaged together (folds still group them by configuration, so neither trains on its twin).
    """
    cells = predicted.groupby([MODEL, TASK, STUDY, CELL], sort=True).agg(
        measured_j=(ENERGY_J, "mean"), predicted_j=(PREDICTION, "mean"), n_windows=(ENERGY_J, "size"),
        preempted_share=(N_PREEMPTIONS, lambda values: float((values > 0).mean())), unfitted=(UNFITTED, "any"),
    )
    cells[CELL_APE] = 100 * (cells["predicted_j"] - cells["measured_j"]).abs() / cells["measured_j"]
    return cells.reset_index()


def _preempted_mape(predicted: pd.DataFrame) -> tuple[float, int]:
    """Return the MAPE [%] of windows with preemptions and their count (NaN when there are none)."""
    preempted = predicted[predicted[N_PREEMPTIONS] > 0]
    if preempted.empty:
        return float("nan"), 0
    error = (preempted[PREDICTION] - preempted[ENERGY_J]).abs() / preempted[ENERGY_J]
    return float(100 * error.mean()), len(preempted)


def rung_result(evaluation: Evaluation, rung: Rung, estimator: Estimator) -> tuple[RungResult, pd.DataFrame]:
    """Return the scores of one rung x estimator on one evaluation and its cell table."""
    predicted = cross_validate(evaluation.windows, rung, estimator, evaluation.splitter)
    score = Score.of(predicted[ENERGY_J].to_numpy(), predicted[PREDICTION].to_numpy())
    cells = cell_errors(predicted)
    mape_preempted, n_preempted = _preempted_mape(predicted)
    result = RungResult(
        evaluation.name, rung.name, rung.family, type(estimator).__name__, score.n, score.mape, score.median_ape,
        score.r2, score.n_negative, int(predicted[UNFITTED].sum()), mape_preempted, n_preempted, len(cells),
        float(cells[CELL_APE].mean()), float(cells[CELL_APE].median()), float(cells[CELL_APE].max()),
        ";".join(predicted.attrs["skipped_models"]),
    )
    tagged = cells.assign(evaluation=evaluation.name, rung=rung.name, estimator=type(estimator).__name__)
    return result, tagged


def ladder_results(
    evaluations: Sequence[Evaluation], rungs: Sequence[Rung], estimators: Sequence[Estimator]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the rung results and the cell table of every evaluation x rung x estimator."""
    results, cells = [], []
    for evaluation in evaluations:
        for rung in rungs:
            if not evaluation.scores(rung):
                continue
            for estimator in estimators:
                result, table = rung_result(evaluation, rung, estimator)
                results.append(asdict(result))
                cells.append(table)
    assert results, "nothing was scored"
    return pd.DataFrame(results), pd.concat(cells, ignore_index=True)


@dataclass(frozen=True)
class ThresholdRow:
    """Threshold check of one evaluation x rung x estimator x LLM x held-out task."""

    evaluation: str
    rung: str
    estimator: str
    model: str
    task: str
    status: str
    n_cells: int
    n_unfitted_cells: int
    median_cell_ape: float
    max_cell_ape: float
    worst_cell: str
    passes: bool


def _threshold_row(key: tuple[str, ...], part: pd.DataFrame, thresholds: Thresholds) -> ThresholdRow:
    """Return the check of one LLM x task: median and max cell APE against the limits."""
    worst = part.loc[part[CELL_APE].idxmax()]
    median, largest = float(part[CELL_APE].median()), float(worst[CELL_APE])
    passes = median <= thresholds.median_cell_ape and largest <= thresholds.max_cell_ape
    return ThresholdRow(*key, status="evaluated", n_cells=len(part), n_unfitted_cells=int(part["unfitted"].sum()),
                        median_cell_ape=median, max_cell_ape=largest, worst_cell=str(worst[CELL]), passes=passes)


def _skipped_rows(results: pd.DataFrame, thresholds: Thresholds) -> list[ThresholdRow]:
    """Return a failing "not evaluated" row for every LLM a threshold evaluation could not hold out."""
    scope = results[results["evaluation"].isin(thresholds.evaluations)]
    return [
        ThresholdRow(row.evaluation, row.rung, row.estimator, model, "*", "not evaluated", 0, 0,
                     float("nan"), float("nan"), "", False)
        for row in scope.itertuples(index=False)
        for model in filter(None, str(row.skipped_models).split(";"))
    ]


def threshold_report(cells: pd.DataFrame, results: pd.DataFrame, thresholds: Thresholds) -> pd.DataFrame:
    """Return per evaluation x rung x estimator x LLM x held-out task: median / max cell APE and pass.

    A rung passes an LLM x task when its median cell APE is at most ``median_cell_ape`` and its
    largest at most ``max_cell_ape``; the worst cell is named, cells predicted without a term's
    training data are counted (``n_unfitted_cells``), and an LLM the split could not hold out gets a
    failing "not evaluated" row, so a table where every row passes covers every LLM.
    """
    scope = cells[cells["evaluation"].isin(thresholds.evaluations)]
    assert not scope.empty, f"no cells of the threshold evaluations {thresholds.evaluations}"
    keys = ["evaluation", "rung", "estimator", MODEL, TASK]
    rows = [_threshold_row(tuple(map(str, key)), part, thresholds) for key, part in scope.groupby(keys, sort=True)]
    return pd.DataFrame([asdict(row) for row in rows + _skipped_rows(results, thresholds)])


@dataclass(frozen=True)
class RungChange:
    """Change of the held-out error of a rung against its parent on one evaluation."""

    evaluation: str
    rung: str
    parent: str
    estimator: str
    delta_mean_cell_ape: float
    delta_mape_preempted: float
    judged: bool
    exploratory: bool


def _verdicts(changes: pd.DataFrame, rungs: Sequence[Rung], estimators: Sequence[str]) -> pd.DataFrame:
    """Return per rung x estimator ``stays`` / ``dropped`` / ``not judged``.

    A judged rung must have a change on every evaluation it is judged on; its term stays when the
    mean cell APE falls on all of them (any decrease; a tie does not count).
    """
    rows = []
    for rung in rungs:
        for estimator in estimators:
            if not rung.judged_on or rung.parent is None:
                rows.append({"rung": rung.name, "estimator": estimator, "verdict": "not judged"})
                continue
            judged = changes[(changes["rung"] == rung.name) & (changes["estimator"] == estimator) & changes["judged"]]
            assert sorted(judged["evaluation"]) == sorted(rung.judged_on), (
                f"{rung.name} / {estimator}: changes on {sorted(judged['evaluation'])}, judged on {sorted(rung.judged_on)}"
            )
            falls = bool((judged["delta_mean_cell_ape"] < 0).all())
            rows.append({"rung": rung.name, "estimator": estimator, "verdict": "stays" if falls else "dropped"})
    return pd.DataFrame(rows)


def rung_changes(results: pd.DataFrame, rungs: Sequence[Rung]) -> pd.DataFrame:
    """Return per rung with a parent the change of held-out error against the parent, with a verdict.

    The error is the mean cell APE of the evaluation (and, for reference, the MAPE of preempted
    windows); see ``_verdicts`` for when an added term stays (decisions register 2026-11-14).
    Changes on a rung's ``explored_on`` evaluations are flagged ``exploratory`` and never enter the verdict.
    """
    by_name = {rung.name: rung for rung in rungs}
    indexed = results.set_index(["evaluation", "rung", "estimator"])
    assert indexed.index.is_unique, "one result per evaluation x rung x estimator expected (estimator names must differ)"
    rows = []
    for (evaluation, name, estimator), row in indexed.iterrows():
        rung = by_name[name]
        if rung.parent is None or (evaluation, rung.parent, estimator) not in indexed.index:
            continue
        parent = indexed.loc[(evaluation, rung.parent, estimator)]
        rows.append(RungChange(evaluation, name, rung.parent, estimator,
                               float(row["mean_cell_ape"] - parent["mean_cell_ape"]),
                               float(row["mape_preempted"] - parent["mape_preempted"]), evaluation in rung.judged_on,
                               evaluation in rung.explored_on))
    changes = pd.DataFrame([asdict(row) for row in rows], columns=[field.name for field in fields(RungChange)])
    verdicts = _verdicts(changes, rungs, sorted(results["estimator"].unique()))
    return changes.merge(verdicts, on=["rung", "estimator"], how="left")


def coefficient_table(windows: pd.DataFrame, rungs: Sequence[Rung], estimators: Sequence[Estimator]) -> pd.DataFrame:
    """Return the coefficients of every rung x estimator x LLM fitted on all windows (long format)."""
    rows = []
    for rung in rungs:
        for estimator in estimators:
            for model, part in windows.groupby(MODEL, sort=True):
                fitted = estimator.fit(rung.design(part), part[ENERGY_J])
                rows.extend(
                    {"rung": rung.name, "estimator": type(estimator).__name__, MODEL: model, "term": term,
                     "coefficient": float(value), "unfitted": term in fitted.unfitted}
                    for term, value in fitted.coefficients.items()
                )
    return pd.DataFrame(rows).replace({"coefficient": {np.inf: np.nan}})
