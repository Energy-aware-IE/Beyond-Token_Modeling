"""Multiplicity adjustments of a family: p-values (tests) and per-interval levels (simultaneous intervals)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from statsmodels.stats.multitest import multipletests


class PValueAdjustment(ABC):
    """Interface adjusting the p-values of one family of tests."""

    @abstractmethod
    def adjust(self, p_values: np.ndarray) -> np.ndarray:
        """Return the adjusted p-values, in the input order."""


def require_family(p_values: np.ndarray) -> None:
    """Fail unless ``p_values`` is a non-empty 1-D family of probabilities."""
    assert p_values.ndim == 1 and len(p_values) > 0, "need a non-empty 1-D family"
    assert ((p_values >= 0) & (p_values <= 1)).all(), "p-values outside [0, 1]"


class HolmAdjustment(PValueAdjustment):
    """Holm step-down adjustment (family-wise error rate, no dependence assumption)."""

    def adjust(self, p_values: np.ndarray) -> np.ndarray:
        """Return Holm-adjusted p-values."""
        require_family(p_values)
        return multipletests(p_values, method="holm")[1]


class UnadjustedPValues(PValueAdjustment):
    """Per-comparison error rate: the p-values unchanged."""

    def adjust(self, p_values: np.ndarray) -> np.ndarray:
        """Return a copy of the p-values."""
        require_family(p_values)
        return np.array(p_values, dtype=float)


class IntervalLevelAdjustment(ABC):
    """Interface giving the per-interval miss probability that controls a family's error rate."""

    @abstractmethod
    def per_interval_alpha(self, familywise_alpha: float, family_size: int) -> float:
        """Return the two-sided miss probability of each of ``family_size`` intervals."""


def require_level(familywise_alpha: float, family_size: int) -> None:
    """Fail unless ``familywise_alpha`` is a probability in (0, 1) and the family is non-empty."""
    assert 0.0 < familywise_alpha < 1.0, f"familywise alpha {familywise_alpha} outside (0, 1)"
    assert family_size >= 1, f"family of {family_size} intervals"


class BonferroniIntervalLevel(IntervalLevelAdjustment):
    """Bonferroni: each interval at ``1 - alpha / m``, so all ``m`` cover jointly with ``>= 1 - alpha``.

    Holds under any dependence and for intervals of different kinds (e.g. Welch t and bootstrap
    percentile intervals in one family), which a max-statistic band does not combine.
    """

    def per_interval_alpha(self, familywise_alpha: float, family_size: int) -> float:
        """Return ``familywise_alpha / family_size``."""
        require_level(familywise_alpha, family_size)
        return familywise_alpha / family_size


class PerComparisonIntervalLevel(IntervalLevelAdjustment):
    """No multiplicity control: every interval at ``1 - alpha``."""

    def per_interval_alpha(self, familywise_alpha: float, family_size: int) -> float:
        """Return ``familywise_alpha`` unchanged."""
        require_level(familywise_alpha, family_size)
        return familywise_alpha
