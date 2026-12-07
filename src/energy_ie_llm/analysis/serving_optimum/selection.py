"""Confidence set for the lowest-energy configuration of one family (Gupta's subset selection).

Gupta, S. S. (1965), "On some multiple decision (selection and ranking) rules", Technometrics 7(2),
225-245, selects, from ``k`` populations, a subset that contains the best one with probability
at least ``P*``: keep population ``i`` unless some other population is significantly better. For a
minimum (lower energy is better) on log values ``y``:

    keep i  <=>  mean(y_i) - mean(y_j) <= d_ij * SE_ij   for every j != i

Gupta's own constant ``d`` assumes a common, pooled variance and equal sample sizes. Energy cells
differ in spread (FP8 vs BF16 KV, preemption-heavy cells) and anomaly exclusions leave unequal
repetition counts, so ``WelchGuptaSubset`` uses the Welch form per pair: ``SE_ij`` from each
cell's own variance, and ``d_ij`` the one-sided Student-t quantile at the Welch-Satterthwaite df and
level ``1 - alpha / (k - 1)``. Correct selection fails only if the true best ``b`` is beaten by one
of its ``k - 1`` comparisons; each fails with probability at most ``alpha / (k - 1)`` (as far as
the Welch t holds), so by Bonferroni the set covers the best with probability ``>= 1 - alpha``,
whatever the configuration of means (a Bonferroni-type subset rule, cf. Hsu 1996, *Multiple
Comparisons*; the Welch form is this project's construction). The estimand is the cell with the lowest
expected log energy (geometric mean) among the cells run, under the study's repetition protocol on
the fixed evaluation set. The per-comparison levels are far-tail one-sided levels (99.4 % at k = 9)
whose coverage the G1 evidence (90 %, n = 7) does not establish, so ``P*`` is nominal.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SubsetMembership:
    """One cell's place in the confidence set for the best.

    Attributes:
        in_set: Whether the cell cannot be ruled out as the lowest-energy cell.
        gap: ``max_j (mean_i - mean_j - d_ij SE_ij)`` on the log scale; ``<= 0`` exactly for members
            (how far the cell is from being kept, or how safely it is kept).
        minimum: Whether the cell has the lowest sample mean of the family.
    """

    in_set: bool
    gap: float
    minimum: bool


class BestSubsetRule(ABC):
    """Interface selecting the confidence set for the lowest-mean cell of one family."""

    @abstractmethod
    def select(self, samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, SubsetMembership]:
        """Return every cell's membership; ``samples`` maps a cell key to its log values."""

    @abstractmethod
    def describe(self) -> str:
        """Return the rule as one caption sentence."""

    @property
    @abstractmethod
    def confidence(self) -> float:
        """Return the nominal probability ``P*`` that the set contains the best cell."""

    @abstractmethod
    def excess_bounds(self, samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, float]:
        """Return each cell's simultaneous upper bound on its excess over the best other cell (log scale, ``>= 0``)."""

    @abstractmethod
    def exclusion_pvalues(self, samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, float]:
        """Return each cell's p-value for "it is the best"; it leaves the set exactly when ``p < 1 - confidence``."""


def require_log_sample(key: Hashable, values: np.ndarray) -> None:
    """Fail unless a cell has two finite, non-constant log values."""
    assert values.ndim == 1 and values.size >= 2, f"{key}: need at least two repetitions"
    assert np.isfinite(values).all(), f"{key}: non-finite log values"
    assert values.var(ddof=1) > 0.0, f"{key}: constant repetitions, a measurement or join bug"


@dataclass(frozen=True)
class WelchMoments:
    """Mean and squared standard error of one cell's log values.

    Attributes:
        mean: Sample mean.
        se2: ``s^2 / n``.
        n: Repetitions.
    """

    mean: float
    se2: float
    n: int

    @classmethod
    def of(cls, values: np.ndarray) -> WelchMoments:
        """Moments of one sample."""
        return cls(float(values.mean()), float(values.var(ddof=1)) / values.size, int(values.size))


def checked_moments(samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, WelchMoments]:
    """Return every cell's moments after checking there are two cells of usable log samples."""
    assert len(samples) >= 2, "comparisons with the best need at least two cells"
    for key, values in samples.items():
        require_log_sample(key, values)
    return {key: WelchMoments.of(values) for key, values in samples.items()}


def welch_dof(a: WelchMoments, b: WelchMoments) -> float:
    """Return the Welch-Satterthwaite degrees of freedom of ``mean_a - mean_b``."""
    return (a.se2 + b.se2) ** 2 / (a.se2**2 / (a.n - 1) + b.se2**2 / (b.n - 1))


def welch_threshold(a: WelchMoments, b: WelchMoments, alpha: float) -> float:
    """Return ``t_{1-alpha, df} * SE`` of ``mean_a - mean_b`` (one-sided, Welch-Satterthwaite df)."""
    return float(stats.t.ppf(1.0 - alpha, welch_dof(a, b))) * math.sqrt(a.se2 + b.se2)


def welch_pvalue(a: WelchMoments, b: WelchMoments) -> float:
    """Return the one-sided Welch p-value of ``mean_a > mean_b`` (Satterthwaite df)."""
    return float(stats.t.sf((a.mean - b.mean) / math.sqrt(a.se2 + b.se2), welch_dof(a, b)))


@dataclass(frozen=True)
class WelchGuptaSubset(BestSubsetRule):
    """Gupta's subset for the minimum with Welch pairwise thresholds at Bonferroni level (module docstring).

    Attributes:
        level: ``P*``, the nominal probability that the set contains the lowest-mean cell.
    """

    level: float

    def __post_init__(self) -> None:
        """Reject a level outside (0, 1)."""
        assert 0.0 < self.level < 1.0, f"level {self.level} outside (0, 1)"

    @property
    def confidence(self) -> float:
        """Return ``P*``."""
        return self.level

    def select(self, samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, SubsetMembership]:
        """Keep every cell no other cell beats at its pairwise Bonferroni-Welch threshold."""
        moments = checked_moments(samples)
        alpha = (1.0 - self.level) / (len(moments) - 1)
        # Below 0.5 the threshold is positive, so the sample minimum is always kept.
        assert alpha < 0.5, f"per-comparison level {alpha:.3f} >= 0.5: raise P* above {1 - 0.5 * (len(moments) - 1):g}"
        lowest = min(m.mean for m in moments.values())
        return {
            key: self._membership(key, moments, alpha, lowest) for key in moments
        }

    @staticmethod
    def _membership(
        key: Hashable, moments: Mapping[Hashable, WelchMoments], alpha: float, lowest: float
    ) -> SubsetMembership:
        """Largest excess of one cell over any other cell's threshold, and the resulting membership."""
        own = moments[key]
        gap = max(own.mean - other.mean - welch_threshold(own, other, alpha) for k, other in moments.items() if k != key)
        return SubsetMembership(in_set=gap <= 0.0, gap=gap, minimum=own.mean == lowest)

    def excess_bounds(self, samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, float]:
        """Return each cell's upper bound on how far its mean exceeds the best other cell's (log scale, ``>= 0``).

        Hsu's constrained multiple comparisons with the best (MCB; Hsu 1996, ch. 4) in the same Welch /
        Bonferroni form as the subset: ``U_i = max(0, max_{j != i} (mean_i - mean_j + d_ij SE_ij))``
        bounds ``theta_i - min_{j != i} theta_j``. All bounds derive from the one event the subset rests
        on (the true best is not beaten in any of its ``k - 1`` comparisons), so they hold simultaneously
        with probability ``>= P*`` (nominal), also for a cell chosen from the data. ``U_i = 0`` means
        cell ``i`` is the best; the subset is the dual (member ⇔ the lower MCB bound is 0).
        """
        moments = checked_moments(samples)
        alpha = (1.0 - self.level) / (len(moments) - 1)
        return {
            key: max(0.0, max(own.mean - other.mean + welch_threshold(own, other, alpha)
                              for k, other in moments.items() if k != key))
            for key, own in moments.items()
        }

    def exclusion_pvalues(self, samples: Mapping[Hashable, np.ndarray]) -> dict[Hashable, float]:
        """Return each cell's p-value for ``H0: its mean <= the lowest other mean`` (it may be the best).

        In the subset's Welch / Bonferroni form: ``p_i = min(1, (k - 1) min_{j != i} p_ij)``, ``p_ij`` the
        one-sided Welch p-value of ``mean_i > mean_j``. A cell leaves the subset at level ``P*`` exactly
        when ``p_i < 1 - P*`` (the MCB-adjusted test of "cell i is the best").
        """
        moments = checked_moments(samples)
        k = len(moments)
        return {key: min(1.0, (k - 1) * min(welch_pvalue(own, other) for j, other in moments.items() if j != key))
                for key, own in moments.items()}

    def describe(self) -> str:
        """Return the rule as one caption sentence."""
        return (
            f"Gupta's (1965) subset for the lowest energy at P* = {100 * self.level:g} % in a Welch/Bonferroni form "
            "(project construction): a cell is kept unless another cell of its family has a lower mean log energy by "
            "more than the one-sided Welch-t threshold (Satterthwaite df) at level 1 − (1 − P*)/(k − 1), so by "
            "Bonferroni the set contains the cell with the lowest expected log energy (geometric mean) among the cells "
            "run with probability ≥ P*; nominal, because it rests on far-tail Welch-t levels (99.4 % one-sided at "
            "k = 9) whose coverage the G1 evidence does not establish"
        )
