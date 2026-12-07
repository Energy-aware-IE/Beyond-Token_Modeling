"""Verdict of one serving cell against the baseline from its energy interval alone.

The serving analysis works under the assumption that the serving knobs (max_num_seqs,
max_num_batched_tokens) change energy but not the model's outputs, so F1 does not gate the verdict
(unlike Q0's verdict classes, where quantization can lose F1). The ΔF1 interval is still
computed and kept in ``cells.tsv`` as a check of the assumption; the figures do not draw it.

    saves energy  ΔE upper bound < 0     (``WIN``)
    neutral       ΔE interval covers 0   (no detectable ΔE, not equivalence)
    costs energy  ΔE lower bound > 0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from energy_ie_llm.analysis.paired_contrast import Interval
from energy_ie_llm.analysis.quantization.verdict import COSTS_ENERGY, NEUTRAL, WIN

# Verdicts a serving rule may return (Q0's energy labels, so cells.tsv and the colours match Q0's).
SERVING_VERDICTS = (WIN, NEUTRAL, COSTS_ENERGY)


class ServingVerdictRule(ABC):
    """Interface turning a serving cell's energy and F1 intervals into one of ``SERVING_VERDICTS``."""

    @abstractmethod
    def verdict(self, energy: Interval, f1: Interval) -> str:
        """Return one of ``SERVING_VERDICTS``."""

    @abstractmethod
    def describe(self, energy_unit: str, f1_unit: str) -> str:
        """Return the rule as one caption sentence."""


@dataclass(frozen=True)
class EnergyOnlyVerdictRule(ServingVerdictRule):
    """The rule of the module docstring: the sign of the ΔE interval; the F1 interval is ignored."""

    def verdict(self, energy: Interval, f1: Interval) -> str:
        """Return ``WIN``, ``COSTS_ENERGY`` or ``NEUTRAL`` from the energy interval."""
        if energy.high < 0.0:
            return WIN
        if energy.low > 0.0:
            return COSTS_ENERGY
        return NEUTRAL

    def describe(self, energy_unit: str, f1_unit: str) -> str:
        """Return the rule as one caption sentence."""
        return (
            "saves energy: ΔE upper bound < 0; costs energy: ΔE lower bound > 0; neutral: ΔE interval covers 0 (no "
            "detectable ΔE, not equivalence). F1 does not enter the verdict: the serving knobs are assumed not to "
            f"change the outputs; ΔF1 ({f1_unit}) is kept in cells.tsv as a check of that assumption and not drawn"
        )
