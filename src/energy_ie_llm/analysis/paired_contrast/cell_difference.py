"""Difference of two serving cells' means with an interval, per metric (used by the Q0 analysis).

A cell is one configuration with its per-repetition values and, for test-set metrics, its
per-draw test-set bootstrap values. Four estimators:

    LogRatioWelchEstimator              ``100 * (exp(mean log num - mean log ref) - 1)`` in %: the
                                        contract's Welch-t interval on a difference of means, taken
                                        on the log scale and back-transformed (energy; the estimand
                                        is the ratio of geometric means).
    WelchRatioEstimator                 ``100 * (mean_num / mean_ref - 1)`` in %, delta-method
                                        interval with Welch-Satterthwaite df (ratio of arithmetic
                                        means; the alternative kept for comparison).
    PropagatedVarianceEstimator         ``scale * (mean_num - mean_ref)`` with a symmetric t
                                        interval whose SE adds two independent parts: the
                                        bootstrap SE of the paired units-only draw differences
                                        (documents) and the Welch SE of the difference of
                                        repetition means (runs); Welch-Satterthwaite df (F1 in pp).
    PairedBootstrapDifferenceEstimator  percentile interval of the same paired units-only draw
                                        differences; the repetition part is reported beside the
                                        interval, not folded in.

All take the interval's miss probability per call, so a familywise adjustment
(``IntervalLevelAdjustment``) sets it per family.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

# Fewest draws beyond each percentile-interval end; fewer make the adjusted quantile a guess.
MIN_TAIL_DRAWS = 10


@dataclass(frozen=True)
class CellDifference:
    """A difference of two cells' means with its two-sided interval, in the estimator's unit.

    Attributes:
        estimate: Plug-in difference from the repetition means.
        ci_low: Lower interval bound.
        ci_high: Upper interval bound.
        repetition_share: Share of the difference variance that repetitions would add to the
            draws' (units-only) variance, ``V_rep / (V_draws + V_rep)``; None for
            repetition-only intervals.
        draw_skew: Skewness of the paired draw differences (0 for a normal shape); None for
            repetition-only intervals.
        normal_percentile_gap: Largest distance between the normal bounds ``mean +- z * SD`` of the
            draw differences and their percentile bounds at the same level, in the reporting
            unit: how much the draws' shape departs from normal where the interval reads it
            (includes the Monte Carlo error of the tail quantiles); None for repetition-only
            intervals.
        se: Standard error of the contrast in the reporting unit (for a log-scale estimator, 100 x the
            SE of the log contrast), for power and minimum-detectable-effect columns; None when the
            estimator does not report it.
        dof: Degrees of freedom of the t reference of ``se``; None when not reported.
        p_value: Two-sided p-value of "the contrast is 0" from the same t reference as the interval
            (the interval excludes 0 at level ``1 - alpha`` exactly when ``p_value < alpha``); None
            when the estimator does not report it.
    """

    estimate: float
    ci_low: float
    ci_high: float
    repetition_share: float | None = None
    draw_skew: float | None = None
    normal_percentile_gap: float | None = None
    se: float | None = None
    dof: float | None = None
    p_value: float | None = None

    def __post_init__(self) -> None:
        """Fail on a non-finite or inverted interval."""
        values = (self.estimate, self.ci_low, self.ci_high)
        assert all(math.isfinite(v) for v in values), f"non-finite {self}"
        assert self.ci_low <= self.ci_high, f"inverted interval {self}"
        assert self.p_value is None or 0.0 <= self.p_value <= 1.0, f"p-value outside [0, 1] in {self}"


@dataclass(frozen=True)
class CellSamples:
    """Values of one metric in one cell.

    Attributes:
        repetitions: Per-repetition values (prompt-averaged run table).
        draws: Per-draw test-set bootstrap values ordered by draw index; empty without draws.
    """

    repetitions: np.ndarray
    draws: np.ndarray


class CellDifferenceEstimator(ABC):
    """Interface estimating a difference of two cells' means with a two-sided interval."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the interval method (a contrast-table column value)."""

    @property
    @abstractmethod
    def unit(self) -> str:
        """Return the reporting unit of the difference."""

    @property
    @abstractmethod
    def uses_draws(self) -> bool:
        """Return whether the estimator needs the cells' test-set bootstrap draws."""

    @abstractmethod
    def estimate(self, num: CellSamples, ref: CellSamples, alpha: float) -> CellDifference:
        """Estimate ``num`` against ``ref`` with a two-sided ``1 - alpha`` interval."""


def require_repetitions(values: np.ndarray) -> None:
    """Fail unless ``values`` holds at least two finite repetitions that are not all equal."""
    assert values.size >= 2, "need at least two repetitions on each side"
    assert np.isfinite(values).all(), "non-finite repetition values"
    assert values.var(ddof=1) > 0.0, "constant repetition values: a measurement or join bug"


def satterthwaite_dof(components: Sequence[float], dofs: Sequence[float]) -> float:
    """Return the Welch-Satterthwaite df of a sum of independent variance components.

    ``(sum v_i)^2 / sum(v_i^2 / dof_i)``; a component with infinite df (e.g. a bootstrap document
    part) adds nothing to the denominator, and the df is infinite when no finite-df component
    carries variance.
    """
    assert len(components) == len(dofs) > 0, "one df per variance component"
    assert all(v >= 0.0 for v in components) and all(d > 0 for d in dofs), "negative variance or df"
    denominator = sum(v**2 / d for v, d in zip(components, dofs, strict=True) if math.isfinite(d))
    return math.inf if denominator == 0.0 else sum(components) ** 2 / denominator


def two_sided_p(point: float, se: float, dof: float) -> float:
    """Two-sided p-value of "the contrast is 0" for ``point`` with standard error ``se`` and a t(dof) reference."""
    assert se > 0.0, "a p-value needs a positive standard error"
    return float(2.0 * stats.t.sf(abs(point) / se, dof))


def welch_half_width(a: np.ndarray, b: np.ndarray, alpha: float) -> float:
    """Return the Welch-t half width of ``mean(a) - mean(b)`` (Welch-Satterthwaite df)."""
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    dof = satterthwaite_dof((va, vb), (a.size - 1, b.size - 1))
    return float(stats.t.ppf(1.0 - alpha / 2.0, dof)) * math.sqrt(va + vb)


@dataclass(frozen=True)
class LogRatioWelchEstimator(CellDifferenceEstimator):
    """Relative difference in % from a Welch-t interval of the difference of mean log values.

    Every repetition is logged, the Welch interval of ``mean(log num) - mean(log ref)`` is
    built as for any difference of means (Welch-Satterthwaite df), and estimate and bounds are
    returned as ``100 * (exp(x) - 1)``. The estimand is the ratio of geometric means; the
    interval is symmetric on the log scale, so asymmetric in %.
    """

    @property
    def name(self) -> str:
        """Return the interval method."""
        return "log_ratio_welch"

    @property
    def unit(self) -> str:
        """Return percent of the reference geometric mean."""
        return "%"

    @property
    def uses_draws(self) -> bool:
        """Return False: the interval comes from repetitions only."""
        return False

    def estimate(self, num: CellSamples, ref: CellSamples, alpha: float) -> CellDifference:
        """Estimate the relative difference and its back-transformed Welch interval."""
        assert 0.0 < alpha < 1.0, f"alpha {alpha} outside (0, 1)"
        require_repetitions(num.repetitions)
        require_repetitions(ref.repetitions)
        assert (num.repetitions > 0).all() and (ref.repetitions > 0).all(), "log scale needs positive values"
        a, b = np.log(num.repetitions), np.log(ref.repetitions)
        difference = float(a.mean() - b.mean())
        half = welch_half_width(a, b, alpha)
        # SE and df of the log contrast (the interval's t reference), for the p-value and power columns.
        va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
        se, dof = math.sqrt(va + vb), satterthwaite_dof((va, vb), (a.size - 1, b.size - 1))
        return CellDifference(
            100.0 * math.expm1(difference), 100.0 * math.expm1(difference - half), 100.0 * math.expm1(difference + half),
            se=100.0 * se, dof=dof, p_value=two_sided_p(difference, se, dof),
        )


@dataclass(frozen=True)
class WelchRatioEstimator(CellDifferenceEstimator):
    """Relative difference ``100 * (mean_num / mean_ref - 1)`` in %, delta-method Welch interval.

    ``Var(R) ~= (s_n^2/n_n + R^2 s_r^2/n_r) / mean_r^2`` for independent samples; the t quantile
    uses Welch-Satterthwaite degrees of freedom over the two variance components.
    """

    @property
    def name(self) -> str:
        """Return the interval method."""
        return "delta_method_welch"

    @property
    def unit(self) -> str:
        """Return percent of the reference mean."""
        return "%"

    @property
    def uses_draws(self) -> bool:
        """Return False: the interval comes from repetitions only."""
        return False

    def estimate(self, num: CellSamples, ref: CellSamples, alpha: float) -> CellDifference:
        """Estimate the relative difference and its delta-method interval from repetitions."""
        assert 0.0 < alpha < 1.0, f"alpha {alpha} outside (0, 1)"
        a, b = num.repetitions, ref.repetitions
        require_repetitions(a)
        require_repetitions(b)
        mean_r = float(b.mean())
        assert mean_r > 0.0, f"reference mean must be positive, got {mean_r}"
        ratio = float(a.mean()) / mean_r
        # Variance components of the ratio, one per sample, and their Welch-Satterthwaite df.
        comp_n = a.var(ddof=1) / a.size / mean_r**2
        comp_r = ratio**2 * b.var(ddof=1) / b.size / mean_r**2
        dof = satterthwaite_dof((comp_n, comp_r), (a.size - 1, b.size - 1))
        half = float(stats.t.ppf(1.0 - alpha / 2.0, dof)) * math.sqrt(comp_n + comp_r)
        return CellDifference(
            100.0 * (ratio - 1.0), 100.0 * (ratio - half - 1.0), 100.0 * (ratio + half - 1.0)
        )


def require_paired_draws(num: CellSamples, ref: CellSamples, alpha: float) -> np.ndarray:
    """Validate paired units-only draws and return them as a difference array (unscaled)."""
    assert 0.0 < alpha < 1.0, f"alpha {alpha} outside (0, 1)"
    assert num.draws.size > 0 and num.draws.shape == ref.draws.shape, "draws missing or of unequal length"
    assert np.isfinite(num.draws).all() and np.isfinite(ref.draws).all(), "non-finite draws"
    assert num.repetitions.size >= 2 and ref.repetitions.size >= 2, "need two repetitions per side"
    return num.draws - ref.draws


@dataclass(frozen=True)
class DrawShape:
    """How far the paired draw differences are from normal at the interval's level.

    Attributes:
        skew: Sample skewness of the differences.
        normal_percentile_gap: ``max(|mean - z SD - q_low|, |mean + z SD - q_high|)``.
    """

    skew: float
    normal_percentile_gap: float


def draw_shape(differences: np.ndarray, alpha: float) -> DrawShape:
    """Skewness and the normal-vs-percentile bound gap of the draw differences at ``1 - alpha``."""
    mean, sd = float(differences.mean()), float(differences.std(ddof=1))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
    gap = max(abs(mean - z * sd - float(low)), abs(mean + z * sd - float(high)))
    return DrawShape(float(stats.skew(differences)), gap)


def repetition_variance_parts(num: CellSamples, ref: CellSamples, scale: float) -> tuple[float, float]:
    """Return the two Welch components ``scale^2 * s^2 / R`` of the difference of repetition means."""
    return tuple(scale**2 * float(c.repetitions.var(ddof=1)) / c.repetitions.size for c in (num, ref))


@dataclass(frozen=True)
class PropagatedVariance:
    """Variance of a paired cell difference from two independent parts, in the reporting unit squared.

    Attributes:
        units: ``SE_doc^2``, the variance of the paired units-only draw differences (bootstrap SE,
            Efron 1979).
        repetitions_num: ``s_num^2 / R_num``, Welch component of the numerator's repetition mean.
        repetitions_ref: ``s_ref^2 / R_ref``, Welch component of the reference's repetition mean.
        r_num: Repetitions of the numerator cell.
        r_ref: Repetitions of the reference cell.
    """

    units: float
    repetitions_num: float
    repetitions_ref: float
    r_num: int
    r_ref: int

    def __post_init__(self) -> None:
        """Fail on a degenerate document part or too few repetitions."""
        assert self.units > 0.0, "constant difference draws"
        assert self.repetitions_num >= 0.0 and self.repetitions_ref >= 0.0, "negative repetition variance"
        assert self.r_num >= 2 and self.r_ref >= 2, "need two repetitions per side"

    @property
    def total(self) -> float:
        """Return ``SE^2 = SE_doc^2 + s_num^2/R_num + s_ref^2/R_ref``."""
        return self.units + self.repetitions_num + self.repetitions_ref

    @property
    def se(self) -> float:
        """Return the standard error of the difference."""
        return math.sqrt(self.total)

    @property
    def units_se(self) -> float:
        """Return the document part ``SE_doc`` alone."""
        return math.sqrt(self.units)

    @property
    def repetition_share(self) -> float:
        """Return the repetition share ``(s_num^2/R_num + s_ref^2/R_ref) / SE^2``."""
        return (self.repetitions_num + self.repetitions_ref) / self.total

    @property
    def dof(self) -> float:
        """Welch-Satterthwaite df; the document part counts as infinite-df (inf without repetition variance)."""
        return satterthwaite_dof(
            (self.units, self.repetitions_num, self.repetitions_ref), (math.inf, self.r_num - 1, self.r_ref - 1)
        )

    def half_width(self, alpha: float) -> float:
        """Return ``t_{1-alpha/2, dof} * SE``, the half width of the two-sided ``1 - alpha`` interval."""
        assert 0.0 < alpha < 1.0, f"alpha {alpha} outside (0, 1)"
        return float(stats.t.ppf(1.0 - alpha / 2.0, self.dof)) * self.se


# Largest distance, in document SEs, between the mean of the paired draw differences and the
# difference of repetition means; units-only draws centre on the plug-in, so more is a join bug.
MAX_DRAW_CENTRE_SE = 4.0


def propagated_variance(num: CellSamples, ref: CellSamples, scale: float) -> PropagatedVariance:
    """Return the propagated variance of ``scale * (mean_num - mean_ref)`` from paired units-only draws."""
    differences = scale * (num.draws - ref.draws)
    point = scale * float(num.repetitions.mean() - ref.repetitions.mean())
    units_se = float(differences.std(ddof=1))
    assert abs(float(differences.mean()) - point) <= MAX_DRAW_CENTRE_SE * units_se, (
        f"draw differences centre at {differences.mean():.4g}, far from the estimate {point:.4g}: draws and repetitions joined wrongly?"
    )
    v_num, v_ref = repetition_variance_parts(num, ref, scale)
    return PropagatedVariance(
        float(differences.var(ddof=1)), v_num, v_ref, num.repetitions.size, ref.repetitions.size
    )


@dataclass(frozen=True)
class PropagatedVarianceEstimator(CellDifferenceEstimator):
    """Difference ``scale * (mean_num - mean_ref)`` with a t interval over two independent variance parts.

    ``SE^2 = SE_doc^2 + SE_rep^2`` (``PropagatedVariance``): ``SE_doc`` is the bootstrap standard
    error of the paired units-only draw differences (Efron 1979: the SD of the replicates; the
    draws must keep every repetition once and share the unit resample),
    ``SE_rep^2 = s_num^2/R_num + s_ref^2/R_ref`` is the contract's Welch variance of a difference
    of repetition means. The interval is ``estimate +- t_df * SE`` with Welch-Satterthwaite df over
    the two repetition components; the document part counts as infinite-df (about a thousand
    documents), so the df is large unless repetitions carry most of the variance.

    Attributes:
        scale: Factor from the stored metric to the reporting unit (100: F1 fraction -> pp).
        unit_label: Reporting unit after scaling (e.g. ``pp``).
    """

    scale: float
    unit_label: str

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
        """Return True: the document SE comes from the paired test-set draws."""
        return True

    def estimate(self, num: CellSamples, ref: CellSamples, alpha: float) -> CellDifference:
        """Estimate the difference and its propagated-variance t interval."""
        differences = self.scale * require_paired_draws(num, ref, alpha)
        point = self.scale * float(num.repetitions.mean() - ref.repetitions.mean())
        variance = propagated_variance(num, ref, self.scale)
        half = variance.half_width(alpha)
        shape = draw_shape(differences, alpha)
        return CellDifference(
            point, point - half, point + half, variance.repetition_share, shape.skew, shape.normal_percentile_gap,
            se=variance.se, dof=variance.dof, p_value=two_sided_p(point, variance.se, variance.dof),
        )


@dataclass(frozen=True)
class PairedBootstrapDifferenceEstimator(CellDifferenceEstimator):
    """Difference ``scale * (mean_num - mean_ref)``, percentile interval of the paired units-only draws.

    The standard paired bootstrap for two systems on one test set (Koehn 2004; Dror et al. 2018):
    the draws must keep every repetition once (bootstrap tag ``repetitions: fixed``) and share
    the unit resample, so ``num[b] - ref[b]`` compares the same documents. The point estimate is
    the plug-in difference of repetition means. Run-to-run noise is not in the interval; the
    unbiased repetition variance of the difference, ``scale^2 * sum(s^2 / R)``, is returned as
    its share of the variance it would add (``repetition_share``).

    Attributes:
        scale: Factor from the stored metric to the reporting unit (100: F1 fraction -> pp).
        unit_label: Reporting unit after scaling (e.g. ``pp``).
    """

    scale: float
    unit_label: str

    def __post_init__(self) -> None:
        """Reject a non-positive scale."""
        assert self.scale > 0, f"scale {self.scale} must be positive"

    @property
    def name(self) -> str:
        """Return the interval method."""
        return "paired_units_bootstrap_percentile"

    @property
    def unit(self) -> str:
        """Return the configured reporting unit."""
        return self.unit_label

    @property
    def uses_draws(self) -> bool:
        """Return True: the interval comes from the paired test-set draws."""
        return True

    def estimate(self, num: CellSamples, ref: CellSamples, alpha: float) -> CellDifference:
        """Estimate the difference, its percentile interval and the repetition share it leaves out."""
        differences = self.scale * require_paired_draws(num, ref, alpha)
        tail = num.draws.size * alpha / 2.0
        assert tail >= MIN_TAIL_DRAWS, f"{tail:.1f} draws per tail at alpha={alpha:.4g}: raise n_boot"
        point = self.scale * float(num.repetitions.mean() - ref.repetitions.mean())
        low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
        assert low <= point <= high, f"estimate {point} outside its percentile interval [{low}, {high}]"
        shape = draw_shape(differences, alpha)
        return CellDifference(
            point, float(low), float(high), self.repetition_share(num, ref, differences), shape.skew, shape.normal_percentile_gap
        )

    def repetition_share(self, num: CellSamples, ref: CellSamples, differences: np.ndarray) -> float:
        """Return ``V_rep / (V_draws + V_rep)``: how much of the difference variance the interval leaves out."""
        v_draws = float(differences.var(ddof=1))
        assert v_draws > 0.0, "constant difference draws"
        v_rep = sum(repetition_variance_parts(num, ref, self.scale))
        return v_rep / (v_draws + v_rep)
