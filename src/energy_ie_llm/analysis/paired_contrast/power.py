"""Power approximations of the difference test and TOST at a given SE of the difference."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from scipy import stats

from energy_ie_llm.analysis.paired_contrast.schema import PowerEstimate


class PowerApproximation(ABC):
    """Interface returning the power and resolution limits of both tests for an SE, margin and alpha.

    ``dof`` is the df of the t reference of the tests; a strategy may ignore it (normal quantiles).
    """

    @property
    @abstractmethod
    def target(self) -> float:
        """Return the power the minimum detectable effects are computed for."""

    @abstractmethod
    def power(self, se: float, margin: float, alpha: float, dof: float = math.inf) -> PowerEstimate:
        """Return both powers at the margin and both minimum detectable effects at the target power."""

    @abstractmethod
    def mde_difference(self, se: float, alpha: float, dof: float = math.inf) -> float:
        """Return the smallest |delta| the two-sided test at ``alpha`` detects with the target power."""

    @abstractmethod
    def mde_equivalence(self, se: float, alpha: float, dof: float = math.inf) -> float:
        """Return the smallest TOST margin (each one-sided test at ``alpha``) with the target power at delta = 0."""


def require_resolution_inputs(se: float, alpha: float, dof: float) -> None:
    """Reject a non-positive SE or df or an alpha outside (0, 0.5)."""
    assert se > 0 and dof > 0, f"need positive se and dof, got se={se}, dof={dof}"
    assert 0.0 < alpha < 0.5, "alpha must lie in (0, 0.5)"


class NormalPowerApproximation(PowerApproximation):
    """Power under a normal sampling distribution of the difference with known SE.

    The SE is the propagated SE of the difference (``PropagatedVarianceInference``: paired
    document bootstrap SE plus the Welch variance of the repetition means) and is assumed not to
    change with the true difference. The normal quantiles approximate the t reference of the
    tests; the df column of the contrast table says how close that is. With ``z_a = Phi^-1(1 - a)``:

    * TOST at ``alpha``, true delta = 0: ``max(0, 2 Phi(margin / se - z_alpha) - 1)``;
    * non-inferiority at ``alpha``, true delta = 0: ``Phi(margin / se - z_alpha)``;
    * two-sided test at ``alpha``, true delta = margin:
      ``Phi(margin / se - z_{alpha/2}) + Phi(-margin / se - z_{alpha/2})``;
    * minimum detectable effect at power ``target`` (far tail neglected):
      ``se (z_{alpha/2} + z_{1-target})``;
    * smallest TOST margin with power ``target`` at delta = 0:
      ``se (z_alpha + z_{(1-target)/2})``.

    The MDEs carry the test-set size: the SE of a task with ~1k documents (EE, RE) is
    several times that of one with ~10^4-10^5 sentences (NER, MasakhaNER).
    """

    def __init__(self, target: float = 0.8) -> None:
        """Store the power the minimum detectable effects are computed for."""
        assert 0.5 < target < 1.0, f"target power must lie in (0.5, 1), got {target}"
        self._target = target

    @property
    def target(self) -> float:
        """Return the target power."""
        return self._target

    def power(self, se: float, margin: float, alpha: float, dof: float = math.inf) -> PowerEstimate:
        """Return both powers of one contrast; ``dof`` is ignored (normal quantiles)."""
        assert margin > 0, f"need a positive margin, got {margin}"
        require_resolution_inputs(se, alpha, dof)
        ratio = margin / se
        z_one, z_two = stats.norm.ppf(1 - alpha), stats.norm.ppf(1 - alpha / 2)
        noninferiority = float(stats.norm.cdf(ratio - z_one))
        tost = max(0.0, 2 * noninferiority - 1)
        difference = float(stats.norm.cdf(ratio - z_two) + stats.norm.cdf(-ratio - z_two))
        return PowerEstimate(
            tost_at_zero=tost,
            noninferiority_at_zero=noninferiority,
            difference_at_margin=min(1.0, difference),
            target=self._target,
            mde_difference=self.mde_difference(se, alpha, dof),
            mde_equivalence=self.mde_equivalence(se, alpha, dof),
        )

    def mde_difference(self, se: float, alpha: float, dof: float = math.inf) -> float:
        """Return ``se (z_{alpha/2} + z_target)``."""
        require_resolution_inputs(se, alpha, dof)
        return float(se * (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(self._target)))

    def mde_equivalence(self, se: float, alpha: float, dof: float = math.inf) -> float:
        """Return ``se (z_alpha + z_{(1+target)/2})``."""
        require_resolution_inputs(se, alpha, dof)
        return float(se * (stats.norm.ppf(1 - alpha) + stats.norm.ppf((1 + self._target) / 2)))


class StudentPowerApproximation(NormalPowerApproximation):
    """The normal approximation with the t quantiles of the tests' reference at ``dof``.

    Same formulas with ``t_{a,dof}`` in place of ``z_a`` (the central t stands in for the
    non-central one, so the far tail of the two-sided test is still neglected and the observed SE
    is plugged in): the small-R correction the contrast intervals already apply. At ``dof = inf``
    it is the normal approximation.
    """

    def power(self, se: float, margin: float, alpha: float, dof: float = math.inf) -> PowerEstimate:
        """Return both powers of one contrast at the t reference with ``dof``."""
        assert margin > 0, f"need a positive margin, got {margin}"
        require_resolution_inputs(se, alpha, dof)
        ratio = margin / se
        t_one, t_two = stats.t.ppf(1 - alpha, dof), stats.t.ppf(1 - alpha / 2, dof)
        noninferiority = float(stats.t.cdf(ratio - t_one, dof))
        tost = max(0.0, 2 * noninferiority - 1)
        difference = float(stats.t.cdf(ratio - t_two, dof) + stats.t.cdf(-ratio - t_two, dof))
        return PowerEstimate(
            tost_at_zero=tost,
            noninferiority_at_zero=noninferiority,
            difference_at_margin=min(1.0, difference),
            target=self.target,
            mde_difference=self.mde_difference(se, alpha, dof),
            mde_equivalence=self.mde_equivalence(se, alpha, dof),
        )

    def mde_difference(self, se: float, alpha: float, dof: float = math.inf) -> float:
        """Return ``se (t_{alpha/2,dof} + t_{target,dof})``."""
        require_resolution_inputs(se, alpha, dof)
        return float(se * (stats.t.ppf(1 - alpha / 2, dof) + stats.t.ppf(self.target, dof)))

    def mde_equivalence(self, se: float, alpha: float, dof: float = math.inf) -> float:
        """Return ``se (t_{alpha,dof} + t_{(1+target)/2,dof})``."""
        require_resolution_inputs(se, alpha, dof)
        return float(se * (stats.t.ppf(1 - alpha, dof) + stats.t.ppf((1 + self.target) / 2, dof)))
