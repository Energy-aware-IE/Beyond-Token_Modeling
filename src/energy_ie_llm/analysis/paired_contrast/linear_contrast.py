"""Linear contrasts of several cells' means: ``sum_i c_i mean_i`` with an interval, per metric.

The two-cell estimators of :mod:`.cell_difference` compare one cell with one reference. A
linear contrast with coefficients summing to zero covers that case (``+1, -1``) and the
difference of two such differences (``+1, -1, -1, +1``): the interaction contrast that asks
whether a factor's effect changes between two levels of another factor. Two estimators, the
k-cell forms of the two-cell rules:

    LogLinearWelchEstimator     ``100 * (exp(sum c_i mean(log x_i)) - 1)`` in %: the Welch-t
                                interval of a linear combination of independent means of logged
                                repetitions, back-transformed (energy; for ``+1, -1`` the ratio of
                                geometric means, for the interaction a ratio of ratios).
    PropagatedLinearEstimator   ``scale * sum c_i mean_i`` with a t interval whose variance adds
                                the bootstrap variance of the same combination of the paired
                                units-only draws (documents) to the Welch parts of every cell's
                                repetition mean (runs); Welch-Satterthwaite df (F1 in pp).

Every cell's repetitions are independent of every other cell's, so the repetition variance of
the contrast is ``sum c_i^2 s_i^2 / R_i``; the draws share one unit resample, so their variance
is taken on the combined per-draw values, not summed per cell.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from energy_ie_llm.analysis.paired_contrast.cell_difference import (
    MAX_DRAW_CENTRE_SE,
    CellDifference,
    CellSamples,
    draw_shape,
    require_repetitions,
    satterthwaite_dof,
    two_sided_p,
)


class LinearContrastEstimator(ABC):
    """Interface estimating ``sum_i c_i mean_i`` over several cells with a two-sided interval."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the interval method (a contrast-table column value)."""

    @property
    @abstractmethod
    def unit(self) -> str:
        """Return the reporting unit of the contrast."""

    @property
    @abstractmethod
    def uses_draws(self) -> bool:
        """Return whether the estimator needs the cells' test-set bootstrap draws."""

    @abstractmethod
    def estimate(
        self, cells: Sequence[CellSamples], coefficients: Sequence[float], alpha: float
    ) -> CellDifference:
        """Estimate the contrast with a two-sided ``1 - alpha`` interval.

        The result must carry ``se`` and ``dof`` (the interval is ``estimate +- t_dof se`` in the
        reporting unit; for a log-scale estimator ``se`` is ``100 x`` the log-scale SE, ~ %), since
        the analyses derive the minimum detectable effects from them.
        """

    def repetition_sd(self, cell: CellSamples) -> float:
        """Return one cell's repetition SD in the reporting unit, or NaN when the unit is relative."""
        return float("nan")


def require_contrast(
    cells: Sequence[CellSamples], coefficients: Sequence[float], alpha: float, constant_ok: bool = False
) -> np.ndarray:
    """Validate a contrast (coefficients sum to zero, two or more cells, alpha in (0, 1)); return the coefficients.

    ``constant_ok`` accepts cells whose repetitions are all equal (deterministic greedy outputs); the
    finite-value and repetition-count checks stay.
    """
    assert 0.0 < alpha < 1.0, f"alpha {alpha} outside (0, 1)"
    assert len(cells) == len(coefficients) >= 2, (
        "a contrast needs one coefficient per cell and at least two cells"
    )
    weights = np.asarray(coefficients, dtype=float)
    assert np.isfinite(weights).all() and (weights != 0.0).all(), (
        f"coefficients must be finite and non-zero: {coefficients}"
    )
    assert math.isclose(float(weights.sum()), 0.0, abs_tol=1e-12), (
        f"coefficients {coefficients} do not sum to zero"
    )
    for cell in cells:
        if constant_ok:
            assert cell.repetitions.size >= 2 and np.isfinite(cell.repetitions).all(), "need two finite repetitions"
        else:
            require_repetitions(cell.repetitions)
    return weights


def repetition_components(
    cells: Sequence[CellSamples], weights: np.ndarray, scale: float
) -> tuple[float, ...]:
    """Return the Welch components ``scale^2 c_i^2 s_i^2 / R_i`` of every cell's repetition mean."""
    return tuple(
        float(scale**2 * c**2 * cell.repetitions.var(ddof=1) / cell.repetitions.size)
        for cell, c in zip(cells, weights, strict=True)
    )


def repetition_dofs(cells: Sequence[CellSamples]) -> tuple[int, ...]:
    """Return ``R_i - 1`` of every cell."""
    return tuple(cell.repetitions.size - 1 for cell in cells)


@dataclass(frozen=True)
class LogLinearWelchEstimator(LinearContrastEstimator):
    """Relative contrast in % from a Welch-t interval of a linear combination of mean log values.

    Every repetition is logged; ``L = sum c_i mean(log x_i)`` has variance ``sum c_i^2 s_i^2 / R_i``
    (independent cells) and a t reference at Welch-Satterthwaite df; estimate and bounds are
    returned as ``100 * (exp(L) - 1)``. For ``+1, -1`` this is the two-cell
    ``LogRatioWelchEstimator``; for ``+1, -1, -1, +1`` it is the ratio of two ratios.
    """

    @property
    def name(self) -> str:
        """Return the interval method."""
        return "log_linear_welch"

    @property
    def unit(self) -> str:
        """Return percent (of the reference combination's geometric means)."""
        return "%"

    @property
    def uses_draws(self) -> bool:
        """Return False: the interval comes from repetitions only."""
        return False

    def estimate(
        self, cells: Sequence[CellSamples], coefficients: Sequence[float], alpha: float
    ) -> CellDifference:
        """Estimate the back-transformed contrast of mean log values and its Welch interval."""
        weights = require_contrast(cells, coefficients, alpha)
        assert all((cell.repetitions > 0).all() for cell in cells), (
            "log scale needs positive values"
        )
        logged = [CellSamples(np.log(cell.repetitions), cell.draws) for cell in cells]
        point = float(
            sum(c * cell.repetitions.mean() for cell, c in zip(logged, weights, strict=True))
        )
        components = repetition_components(logged, weights, 1.0)
        dof = satterthwaite_dof(components, repetition_dofs(logged))
        half = float(stats.t.ppf(1.0 - alpha / 2.0, dof)) * math.sqrt(sum(components))
        return CellDifference(
            100.0 * math.expm1(point),
            100.0 * math.expm1(point - half),
            100.0 * math.expm1(point + half),
            se=100.0 * math.sqrt(sum(components)),
            dof=dof,
            # On the log scale, where the interval is symmetric: consistent with the back-transformed bounds.
            p_value=two_sided_p(point, math.sqrt(sum(components)), dof),
        )


# Rounding floors of a contrast of bit-identical cells: np.full(7, 0.9).var(ddof=1) is ~1e-32, not 0 (reporting unit).
ZERO_VARIANCE, ZERO_CONTRAST = 1e-18, 1e-9


@dataclass(frozen=True)
class PropagatedLinearEstimator(LinearContrastEstimator):
    """Contrast ``scale * sum c_i mean_i`` with a t interval over the document and repetition parts.

    ``SE^2 = SE_doc^2 + sum c_i^2 s_i^2 / R_i``: the bootstrap variance of ``scale * sum c_i draws_i``
    over the paired units-only draws (every cell scored on the same unit resample per draw) plus
    the Welch parts of the independent repetition means; the interval is ``estimate +- t_df SE``
    with Welch-Satterthwaite df over the repetition parts (the document part counts as
    infinite-df). For ``+1, -1`` this is the two-cell ``PropagatedVarianceEstimator``.

    Attributes:
        scale: Factor from the stored metric to the reporting unit (100: F1 fraction -> pp).
        unit_label: Reporting unit after scaling (e.g. ``pp``).
        allow_constant_repetitions: Accept cells whose repetitions are all equal. Off by default (equal
            repetitions usually mean a join bug); on where greedy decoding is bit-reproducible across
            repetitions (BFCL, T2), so the repetition part is a true zero and the document part, which must
            still vary, carries the interval (df infinite when no repetition part has variance). The join
            itself stays checked by the loader (bootstrap estimate = repetition mean). Cells scored identically
            on every unit then give the degenerate contrast 0 with a zero-width interval (p = 1).
    """

    scale: float
    unit_label: str
    allow_constant_repetitions: bool = False

    def __post_init__(self) -> None:
        """Reject a non-positive scale."""
        assert self.scale > 0, f"scale {self.scale} must be positive"

    @property
    def name(self) -> str:
        """Return the interval method."""
        return "units_bootstrap_se_plus_welch_repetitions_t"

    @property
    def unit(self) -> str:
        """Return the configured reporting unit."""
        return self.unit_label

    @property
    def uses_draws(self) -> bool:
        """Return True: the document part comes from the paired test-set draws."""
        return True

    def repetition_sd(self, cell: CellSamples) -> float:
        """Return the cell's repetition SD scaled to the reporting unit."""
        return self.scale * float(cell.repetitions.std(ddof=1))

    def estimate(
        self, cells: Sequence[CellSamples], coefficients: Sequence[float], alpha: float
    ) -> CellDifference:
        """Estimate the contrast and its propagated-variance t interval."""
        weights = require_contrast(cells, coefficients, alpha, constant_ok=self.allow_constant_repetitions)
        n_boot = cells[0].draws.size
        assert n_boot > 0 and all(cell.draws.shape == (n_boot,) for cell in cells), (
            "draws missing or of unequal length"
        )
        assert all(np.isfinite(cell.draws).all() for cell in cells), "non-finite draws"
        differences = self.scale * sum(
            c * cell.draws for cell, c in zip(cells, weights, strict=True)
        )
        point = self.scale * float(
            sum(c * cell.repetitions.mean() for cell, c in zip(cells, weights, strict=True))
        )
        units = float(differences.var(ddof=1))
        parts = repetition_components(cells, weights, self.scale)
        # Bit-reproducible cells scored identically on every unit: a true zero contrast with no uncertainty.
        identical = units == 0.0 and sum(parts) < ZERO_VARIANCE and abs(point) < ZERO_CONTRAST
        if self.allow_constant_repetitions and identical:
            return CellDifference(0.0, 0.0, 0.0, se=0.0, dof=math.inf, p_value=1.0)
        assert units > 0.0, "constant contrast draws"
        # Units-only draws centre on the plug-in contrast; a larger gap means draws and repetitions were joined wrongly.
        assert abs(float(differences.mean()) - point) <= MAX_DRAW_CENTRE_SE * math.sqrt(units), (
            f"contrast draws centre at {differences.mean():.4g}, far from the estimate {point:.4g}"
        )
        total = units + sum(parts)
        dof = satterthwaite_dof((units, *parts), (math.inf, *repetition_dofs(cells)))
        half = float(stats.t.ppf(1.0 - alpha / 2.0, dof)) * math.sqrt(total)
        shape = draw_shape(differences, alpha)
        return CellDifference(
            point,
            point - half,
            point + half,
            sum(parts) / total,
            shape.skew,
            shape.normal_percentile_gap,
            se=math.sqrt(total),
            dof=dof,
            p_value=two_sided_p(point, math.sqrt(total), dof),
        )
