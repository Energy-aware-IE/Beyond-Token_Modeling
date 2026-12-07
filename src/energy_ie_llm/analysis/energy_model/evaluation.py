"""Cross-validated predictions per model (LLM), scores, the ladder table and full-data coefficients.

Every LLM gets its own coefficients: hardware, GPU count and architecture differ between models, so
a pooled fit would mix them. Held-out windows are predicted by a fit on the other folds of the same
LLM. A held-out window whose feature column had no training data (e.g. the only task with YAML is
held out) is predicted without that term and is counted as ``n_unfitted``, so a rung that adds
nothing measurable on a split is visible in the table.

An optional ``TestInputs`` hook replaces the held-out windows' inputs per fold (the predictive
version, ``predictive.py``): the fit always uses the training windows' measured inputs, the hook sees
the training and the held-out windows of the fold, and columns it adds are carried into the result.

An optional ``RowWeighting`` sets each training window's weight (default: relative error, ``1 / E``);
``TaskBalancedWeighting`` gives every task the same total weight (sensitivity analysis of RQ1,
decisions register 2026-11-13: main fit unweighted, task-weighted only as sensitivity).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import Rung
from energy_ie_llm.analysis.energy_model.schema import ENERGY_J, MODEL, TASK
from energy_ie_llm.analysis.energy_model.splits import Splitter

PREDICTION = "predicted_j"
FOLD = "fold"
UNFITTED = "unfitted"
# (training windows, held-out windows) -> held-out windows with estimated inputs, same index.
TestInputs = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


class RowWeighting(ABC):
    """Interface: the ``weight_by`` value of every training window (row weight ``1 / weight_by``)."""

    name: str

    @abstractmethod
    def weight_by(self, training: pd.DataFrame) -> pd.Series:
        """Return one positive value per training window; ``Estimator.fit`` weights rows by its inverse."""


@dataclass(frozen=True)
class RelativeErrorWeighting(RowWeighting):
    """Every window by its relative error: ``weight_by = E`` (the main fit)."""

    name: str = "relative error"

    def weight_by(self, training: pd.DataFrame) -> pd.Series:
        """Return the measured energy."""
        return training[ENERGY_J]


@dataclass(frozen=True)
class TaskBalancedWeighting(RowWeighting):
    """Relative error with every task of the training windows carrying the same total weight.

    The fit minimises ``sum (w_i r_i)^2`` with ``r_i`` the relative residual; ``w_i^2 = N / (K n_task)``
    gives each of the ``K`` tasks the same sum of squared row weights, ``N / K``, so the overall scale
    is unchanged. 92 % of the B0 windows are NER and MasakhaNER, so the main fit is dominated by them.
    The balance is over windows: within a task, cells with more windows still weigh more.
    """

    name: str = "task-balanced"

    def weight_by(self, training: pd.DataFrame) -> pd.Series:
        """Return ``E * sqrt(K n_task / N)`` (row weight ``sqrt(N / (K n_task)) / E``)."""
        counts = training.groupby(TASK)[ENERGY_J].transform("size").astype(float)
        tasks = training[TASK].nunique()
        assert tasks >= 1 and (counts > 0).all(), "every training window needs a task"
        balanced = training[ENERGY_J] * np.sqrt(tasks * counts / len(training))
        # Each task's squared row weights sum to N / K (relative residuals of equal size).
        squares = (training[ENERGY_J] / balanced) ** 2
        assert np.allclose(squares.groupby(training[TASK]).sum(), len(training) / tasks), "task weights do not balance"
        return balanced


def r_squared(measured: np.ndarray, predicted: np.ndarray) -> float:
    """Return ``1 - SSE / SST``."""
    total = ((measured - measured.mean()) ** 2).sum()
    assert total > 0, "constant measurements: R^2 undefined"
    return float(1 - ((measured - predicted) ** 2).sum() / total)


@dataclass(frozen=True)
class Score:
    """Accuracy of predictions against measured energy."""

    n: int
    mape: float
    median_ape: float
    r2: float
    r2_log: float
    n_negative: int

    @classmethod
    def of(cls, measured: np.ndarray, predicted: np.ndarray) -> Score:
        """Return MAPE and median APE (%), R^2 on joules and on log joules (non-positive predictions clipped)."""
        assert len(measured) == len(predicted) and len(measured) > 1, "need paired predictions"
        assert (measured > 0).all(), "non-positive measured energy"
        relative = np.abs(predicted - measured) / measured
        return cls(
            n=len(measured),
            mape=float(100 * relative.mean()),
            median_ape=float(100 * np.median(relative)),
            r2=r_squared(measured, predicted),
            r2_log=r_squared(np.log(measured), np.log(np.clip(predicted, 1e-9, None))),
            n_negative=int((predicted <= 0).sum()),
        )


def _test_windows(model_windows: pd.DataFrame, held_out: pd.Series, test_inputs: TestInputs | None) -> pd.DataFrame:
    """Return the held-out windows of a fold, with estimated inputs when a hook is given."""
    test = model_windows[held_out]
    if test_inputs is None:
        return test
    estimated = test_inputs(model_windows[~held_out], test)
    assert estimated.index.equals(test.index), "the input hook changed the held-out windows"
    return estimated


def _estimated_design(rung: Rung, model_windows: pd.DataFrame, estimated: pd.DataFrame) -> pd.DataFrame:
    """Return the design rows of the held-out windows built with their estimated inputs."""
    columns = list(estimated.columns.intersection(model_windows.columns))
    # Estimates are floats where the measured column may be integer.
    replaced = model_windows.astype({column: estimated[column].dtype for column in columns})
    replaced.loc[estimated.index, columns] = estimated[columns]
    return rung.design(replaced).loc[estimated.index]


def _model_predictions(model_windows: pd.DataFrame, rung: Rung, estimator: Estimator, folds: pd.Series,
                       test_inputs: TestInputs | None = None, weighting: RowWeighting | None = None) -> pd.DataFrame:
    """Return out-of-fold predictions, the unfitted-term flag and the hook's added columns of one LLM."""
    design = rung.design(model_windows)
    weighting = weighting or RelativeErrorWeighting()
    parts = []
    # Fit on all other folds (measured inputs, weights from the training windows only), predict the held-out one.
    for fold in sorted(folds.unique()):
        held_out = folds == fold
        training = model_windows[~held_out]
        fitted = estimator.fit(design[~held_out], training[ENERGY_J], weighting.weight_by(training))
        windows = _test_windows(model_windows, held_out, test_inputs)
        # Level and dummy columns depend on the rows present: build the design on all of the LLM's rows.
        test = design[held_out] if test_inputs is None else _estimated_design(rung, model_windows, windows)
        unfitted = (test[list(fitted.unfitted)] != 0).any(axis=1) if fitted.unfitted else pd.Series(False, index=test.index)
        added = windows[windows.columns.difference(model_windows.columns)]
        parts.append(pd.DataFrame({PREDICTION: fitted.predict(test), UNFITTED: unfitted}, index=test.index).join(added))
    return pd.concat(parts)


def cross_validate(windows: pd.DataFrame, rung: Rung, estimator: Estimator, splitter: Splitter,
                   test_inputs: TestInputs | None = None, weighting: RowWeighting | None = None) -> pd.DataFrame:
    """Return the windows of eligible LLMs with an out-of-fold prediction, fitted per LLM.

    An LLM whose windows form fewer than two groups under ``splitter`` cannot be held out and is
    left out (named in the ``skipped_models`` attribute of the result).

    Args:
        windows: Window table (``collect_windows``).
        rung: Model to fit.
        estimator: Fitting strategy.
        splitter: Held-out strategy, applied within each LLM.
        test_inputs: Optional per-fold replacement of the held-out windows' inputs.
        weighting: Row weights of the fit (default ``RelativeErrorWeighting``, the main fit).

    Returns:
        Copy of the eligible windows with ``fold``, ``predicted_j`` and ``unfitted``.
    """
    parts, skipped = [], []
    for model, model_windows in windows.groupby(MODEL, sort=True):
        if splitter.group_keys(model_windows).nunique() < 2:
            skipped.append(str(model))
            continue
        folds = splitter.folds(model_windows)
        predictions = _model_predictions(model_windows, rung, estimator, folds, test_inputs, weighting)
        parts.append(model_windows.assign(**{FOLD: folds}).join(predictions))
    assert parts, f"{splitter.label}: no LLM has two groups"
    result = pd.concat(parts)
    assert result[PREDICTION].notna().all(), "a window was never held out"
    result.attrs["skipped_models"] = tuple(skipped)
    return result
