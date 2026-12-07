"""Inference strategies on a paired cell difference: interval, difference test, TOST."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import stats

from energy_ie_llm.analysis.paired_contrast.cell_difference import (
    PropagatedVariance,
    propagated_variance,
)
from energy_ie_llm.analysis.paired_contrast.schema import (
    DifferenceInference,
    Interval,
    PairedSamples,
)


class PairedInference(ABC):
    """Interface turning one contrast's paired cells into intervals and p-values."""

    @abstractmethod
    def infer(self, samples: PairedSamples, alpha: float, margin: float) -> DifferenceInference:
        """Return the ``1 - alpha`` interval, the difference test and TOST against ``+-margin``."""


class PropagatedVarianceInference(PairedInference):
    """t intervals and tests on ``SE^2 = SE_doc^2 + s_t^2/R_t + s_r^2/R_r`` (the shared paired-F1 rule).

    ``SE_doc`` is the bootstrap SE (Efron 1979) of the paired units-only draw differences (paired
    document bootstrap, Koehn 2004; Dror et al. 2018); the repetition part is the contract's Welch
    variance of a difference of repetition means. The reference distribution is t at the
    Welch-Satterthwaite df over the repetition components (``PropagatedVariance.dof``). The tests
    are the inversions of the intervals: the two-sided test at ``alpha`` rejects ``delta = 0`` iff
    the ``1 - alpha`` interval excludes 0; TOST at ``alpha`` declares equivalence iff the
    ``1 - 2 alpha`` interval lies inside ``+-margin``. The relative interval divides the bounds by
    the reference's plug-in metric (its own uncertainty is not propagated).
    """

    def infer(self, samples: PairedSamples, alpha: float, margin: float) -> DifferenceInference:
        """Return the t intervals and p-values of one contrast."""
        assert 0.0 < alpha < 0.5, "alpha must lie in (0, 0.5) for the 1 - 2 alpha TOST interval"
        assert margin > 0, "the equivalence margin must be positive"
        variance = propagated_variance(samples.treatment, samples.reference, 1.0)
        estimate, se, dof = samples.estimate, variance.se, variance.dof
        ci = t_interval(estimate, variance, alpha)
        reference = samples.reference_estimate
        return DifferenceInference(
            se=se,
            se_units=variance.units_se,
            dof=dof,
            repetition_share=variance.repetition_share,
            ci=ci,
            tost_ci=t_interval(estimate, variance, 2 * alpha),
            relative_ci=Interval(100.0 * ci.low / reference, 100.0 * ci.high / reference),
            p_difference=float(2 * stats.t.sf(abs(estimate) / se, dof)),
            # TOST halves: H0 delta <= -margin and H0 delta >= margin.
            p_tost_lower=float(stats.t.sf((estimate + margin) / se, dof)),
            p_tost_upper=float(stats.t.cdf((estimate - margin) / se, dof)),
            skew=float(stats.skew(samples.differences)),
        )


def t_interval(estimate: float, variance: PropagatedVariance, alpha: float) -> Interval:
    """Return the symmetric two-sided ``1 - alpha`` t interval (the shared ``PropagatedVariance.half_width``)."""
    half = variance.half_width(alpha)
    return Interval(estimate - half, estimate + half)


def percentile_interval(values: np.ndarray, alpha: float) -> Interval:
    """Return the equal-tailed ``1 - alpha`` percentile interval of ``values`` (variance pilot)."""
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return Interval(float(low), float(high))
