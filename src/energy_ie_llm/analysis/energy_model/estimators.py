"""Fitting strategies: least squares on relative error, with an optional non-negativity constraint.

Energies span three orders of magnitude across tasks, so plain least squares would fit only the
largest windows. Both estimators minimise ``sum ((E - E_hat) / E)^2``: every row is divided by its
measured energy (weighted least squares with weight ``1 / E^2``). Columns are scaled to unit maximum
before solving for conditioning.

A column that is all zero in the training windows (a level absent from the training folds) cannot
be estimated; both estimators return coefficient 0 for it and list it in ``FittedModel.unfitted``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls


@dataclass(frozen=True)
class FittedModel:
    """Coefficients by feature column (joules per unit) and the columns that had no training data."""

    coefficients: pd.Series
    unfitted: tuple[str, ...] = ()

    def predict(self, design: pd.DataFrame) -> np.ndarray:
        """Return predicted energies for a design matrix with the same columns."""
        assert list(design.columns) == list(self.coefficients.index), "design columns differ from the fit"
        return design.to_numpy(float) @ self.coefficients.to_numpy(float)


class Estimator(ABC):
    """Interface: fit coefficients of an additive energy model."""

    @abstractmethod
    def solve(self, system: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Return coefficients of the scaled, weighted system (only estimable columns)."""

    def fit(self, design: pd.DataFrame, energy: pd.Series, weight_by: pd.Series | None = None) -> FittedModel:
        """Fit the estimable columns, return 0 for the all-zero ones.

        Rows are weighted by ``1 / weight_by`` (default: ``1 / energy``, relative error). Passing the
        total energy as ``weight_by`` while fitting a part of it (e.g. its static part) gives that part
        the same weights as the total, so the parts of a coefficient add up (exactly for an
        unconstrained estimator).
        """
        assert len(design) == len(energy), "design and energy differ in length"
        values = design.to_numpy(float)
        target = energy.to_numpy(float)
        assert np.isfinite(values).all() and (target > 0).all(), "non-finite design or non-positive energy"
        scale_by = target if weight_by is None else weight_by.to_numpy(float)
        assert len(scale_by) == len(target) and (scale_by > 0).all(), "weights need one positive value per row"
        # Columns without any non-zero training value carry no information.
        estimable = np.abs(values).max(axis=0) > 0
        assert estimable.sum() < len(design), "too few windows for the design"
        scale = np.abs(values[:, estimable]).max(axis=0)
        weight = 1.0 / scale_by
        beta = np.zeros(values.shape[1])
        beta[estimable] = self.solve((values[:, estimable] / scale) * weight[:, None], target * weight) / scale
        unfitted = tuple(str(name) for name, ok in zip(design.columns, estimable, strict=True) if not ok)
        return FittedModel(pd.Series(beta, index=design.columns), unfitted)


@dataclass(frozen=True)
class RelativeLeastSquares(Estimator):
    """Unconstrained least squares on relative error."""

    def solve(self, system: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Solve with ``lstsq``."""
        beta, *_ = np.linalg.lstsq(system, target, rcond=None)
        return beta


@dataclass(frozen=True)
class NonNegativeRelativeLeastSquares(Estimator):
    """Least squares on relative error with every coefficient >= 0 (physical costs), Lawson-Hanson."""

    def solve(self, system: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Solve with ``scipy.optimize.nnls`` on the QR-reduced system.

        ``||A b - y||² = ||R b - Qᵀ y||² + const`` for ``A = Q R``, so the reduced square system has the
        same non-negative minimiser; scipy's nnls is slow on tall systems (~1 s for 60k rows), the
        reduction makes the bootstrap feasible.
        """
        assert system.shape[0] >= system.shape[1], "NNLS needs at least as many rows as columns"
        q, r = np.linalg.qr(system, mode="reduced")
        beta, _ = nnls(r, q.T @ target)
        return beta
