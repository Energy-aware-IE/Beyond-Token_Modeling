"""Verdict of one quantization scheme against BF16: an F1 status, an energy status and their class.

The verdict reads the two familywise intervals of one cell, ΔE (%) and ΔF1 (pp); no status rests on
a point estimate. The default ``NonInferiorityVerdictRule`` with the F1 margin m (G3's 1 pp):

    F1 OK            ΔF1 lower bound > -m (non-inferior; one-sided test at half the per-interval α)
    F1 down          otherwise, ΔF1 upper bound < 0 (significantly lower)
    F1 inconclusive  otherwise

    saves energy     ΔE upper bound < 0
    costs energy     ΔE lower bound > 0
    ΔE n.s.          ΔE interval covers 0

Classes (``Verdict.cls``), one per cell:

    F1 \\ ΔE         saved        n.s.          added
    OK              win          neutral       costs energy
    down            trade-off    F1 loss       F1 loss
    inconclusive    trade-off    inconclusive  inconclusive

The verdict is a reading of the intervals at their familywise level, not a further test.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType

import pandas as pd

from energy_ie_llm.analysis.paired_contrast import Interval
from energy_ie_llm.analysis.quantization.schema import ENERGY_PREFIX, F1_PREFIX, interval

# F1 statuses and energy statuses.
F1_OK, F1_DOWN, F1_INCONCLUSIVE = "F1 OK", "F1 down", "F1 inconclusive"
F1_STATUSES = (F1_OK, F1_DOWN, F1_INCONCLUSIVE)
SAVES, COSTS, ENERGY_NS = "energy saved", "energy added", "ΔE n.s."
ENERGY_STATUSES = (SAVES, COSTS, ENERGY_NS)
# Verdict classes, in tally and legend order.
WIN, NEUTRAL, COSTS_ENERGY = "win", "neutral", "costs energy"
TRADE_OFF, F1_LOSS, INCONCLUSIVE = "trade-off", "F1 loss", "inconclusive"
VERDICTS = (WIN, NEUTRAL, COSTS_ENERGY, TRADE_OFF, F1_LOSS, INCONCLUSIVE)
VERDICT_COLUMN = "verdict"
# Class of every (F1 status, energy status) pair.
CLASSES = MappingProxyType({
    (F1_OK, SAVES): WIN, (F1_OK, ENERGY_NS): NEUTRAL, (F1_OK, COSTS): COSTS_ENERGY,
    (F1_DOWN, SAVES): TRADE_OFF, (F1_DOWN, ENERGY_NS): F1_LOSS, (F1_DOWN, COSTS): F1_LOSS,
    (F1_INCONCLUSIVE, SAVES): TRADE_OFF, (F1_INCONCLUSIVE, ENERGY_NS): INCONCLUSIVE,
    (F1_INCONCLUSIVE, COSTS): INCONCLUSIVE,
})
assert set(CLASSES) == {(f1, energy) for f1 in F1_STATUSES for energy in ENERGY_STATUSES}, "class table misses a pair"
assert set(CLASSES.values()) == set(VERDICTS), "class table and VERDICTS disagree"


@dataclass(frozen=True)
class Verdict:
    """The two statuses of one cell.

    Attributes:
        f1: One of ``F1_STATUSES``.
        energy: One of ``ENERGY_STATUSES``.
    """

    f1: str
    energy: str

    def __post_init__(self) -> None:
        """Reject an unknown status."""
        assert self.f1 in F1_STATUSES and self.energy in ENERGY_STATUSES, f"unknown verdict {self}"

    @property
    def cls(self) -> str:
        """The cell's class (one of ``VERDICTS``)."""
        return CLASSES[(self.f1, self.energy)]


def energy_status(energy: Interval) -> str:
    """Energy status from the sign of the ΔE interval."""
    if energy.high < 0.0:
        return SAVES
    if energy.low > 0.0:
        return COSTS
    return ENERGY_NS


class VerdictRule(ABC):
    """Interface turning one scheme's energy and F1 intervals into a ``Verdict``."""

    @abstractmethod
    def verdict(self, energy: Interval, f1: Interval) -> Verdict:
        """Return the cell's verdict."""

    @abstractmethod
    def f1_margin(self) -> float:
        """The F1 margin (pp) the rule judges with; the heatmaps' (eq) mark must use the same one."""

    @abstractmethod
    def describe(self, energy_unit: str, f1_unit: str) -> str:
        """Return the rule as one caption sentence."""

    @abstractmethod
    def claim(self, f1_unit: str) -> str:
        """Return what the verdicts assert at the familywise level, as a caption clause."""


@dataclass(frozen=True)
class NonInferiorityVerdictRule(VerdictRule):
    """F1 OK when non-inferior (ΔF1 lower bound > -margin), down when significantly lower, else inconclusive.

    Attributes:
        margin: F1 non-inferiority margin (pp), read off the lower bound of the familywise interval.
    """

    margin: float

    def __post_init__(self) -> None:
        """Reject a non-positive margin."""
        assert self.margin > 0, f"margin {self.margin} must be positive"

    def f1_status(self, f1: Interval) -> str:
        """Non-inferiority first, then a significant decrease, else inconclusive."""
        if f1.low > -self.margin:
            return F1_OK
        if f1.high < 0.0:
            return F1_DOWN
        return F1_INCONCLUSIVE

    def verdict(self, energy: Interval, f1: Interval) -> Verdict:
        """F1 status from the ΔF1 interval, energy status from the ΔE interval."""
        return Verdict(self.f1_status(f1), energy_status(energy))

    def f1_margin(self) -> float:
        """The non-inferiority margin."""
        return self.margin

    def describe(self, energy_unit: str, f1_unit: str) -> str:
        """Return the rule as one caption sentence."""
        m = f"{self.margin:g} {f1_unit}"
        return (
            f"F1 OK: ΔF1 lower bound > −{m} (non-inferior; a one-sided test at half the per-interval α); F1 down: "
            "otherwise ΔF1 upper bound < 0 (significantly lower); F1 inconclusive: neither. Energy saved where the ΔE "
            "upper bound < 0, added where the ΔE lower bound > 0, n.s. where the ΔE interval covers 0 (not evidence of "
            f"equal energy). The {m} margin is G3's non-inferiority margin, not from the source papers"
        )

    def claim(self, f1_unit: str) -> str:
        """F1 non-inferior or significantly lower where so classed, and the sign of ΔE where established."""
        return (
            f"ΔF1 above −{self.margin:g} {f1_unit} for F1 OK and below 0 for F1 down, and the sign of ΔE where "
            "established"
        )


def verdicts(wide: pd.DataFrame, rule: VerdictRule) -> pd.Series:
    """Return the ``Verdict`` of every wide-table row, aligned on its index."""
    values = [rule.verdict(interval(row, ENERGY_PREFIX), interval(row, F1_PREFIX)) for _, row in wide.iterrows()]
    assert all(isinstance(value, Verdict) for value in values), "rule returned a non-Verdict"
    return pd.Series(values, index=wide.index, name=VERDICT_COLUMN, dtype=object)
