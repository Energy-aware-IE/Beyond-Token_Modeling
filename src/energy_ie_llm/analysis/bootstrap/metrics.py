"""Run-level metrics of the bootstrap draws: computed per stratum, then macro-averaged over strata."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from energy_ie_llm.aggregation.ratios import TASK_F1_METRICS
from energy_ie_llm.analysis.bootstrap.schema import GOLD, PRED, TP


def pooled_micro_f1(pooled: np.ndarray) -> np.ndarray:
    """Micro F1 = 2 TP / (n_pred + n_gold) over the last (TP, PRED, GOLD) axis."""
    denom = pooled[..., PRED] + pooled[..., GOLD]
    assert (denom > 0).all(), "no predictions and no gold units"
    return 2 * pooled[..., TP] / denom


class DrawMetric(ABC):
    """A run-level metric computed per stratum from pooled counts and measured energy."""

    name: str
    # Scale applied to the stored ``mean_metrics_prompt*.json`` value before comparison.
    stored_scale: float = 1.0
    # Whether a resample with TP = 0 in a stratum leaves the metric undefined (zero-TP guard).
    requires_positive_tp: bool = False

    @abstractmethod
    def stored_key(self, task: str) -> str:
        """Return the key of the pipeline's per-prompt value in ``mean_metrics_prompt*.json``."""

    def stored_value(self, payload: Mapping[str, Any], task: str) -> float:
        """Return the pipeline's scaled per-prompt value from one ``mean_metrics_prompt*.json`` payload."""
        return self.stored_scale * float(payload[self.stored_key(task)])

    @abstractmethod
    def per_stratum(self, pooled: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """Return the metric per (..., prompt, rep).

        Args:
            pooled: ``(..., n_prompts, n_reps, 3)`` pooled (TP, PRED, GOLD) counts.
            energy: ``(n_prompts, n_reps)`` corrected energy in joules.
        """


class F1Metric(DrawMetric):
    """Micro F1 = 2 TP / (n_pred + n_gold); the task's canonical F1."""

    name = "F1"

    def stored_key(self, task: str) -> str:
        """``ee_arg_c_f1``, ``re_f1`` or ``ner_f1``."""
        assert task in TASK_F1_METRICS, f"task {task!r} has no canonical F1 metric"
        return TASK_F1_METRICS[task]

    def per_stratum(self, pooled: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """Micro F1 from pooled counts."""
        return pooled_micro_f1(pooled)


class JoulesPerTruePositiveMetric(DrawMetric):
    """``J_per_TP_corrected`` = energy_corrected / TP.

    Not wired into ``bootstrap-test-set`` for now: the stored ``J_per_TP_corrected``
    in ``mean_metrics_prompt*.json`` is unreliable, so the identity-weight check fails.
    """

    name = "J_per_TP_corrected"
    requires_positive_tp = True

    def stored_key(self, task: str) -> str:
        """Stored under its own name."""
        return "J_per_TP_corrected"

    def per_stratum(self, pooled: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """Energy per true positive; TP must be positive (the pipeline omits the ratio otherwise)."""
        assert (pooled[..., TP] > 0).all(), "zero true positives in a stratum: J_per_TP undefined"
        return energy / pooled[..., TP]


class F1PerKilojouleMetric(DrawMetric):
    """``F1_per_kJ_corrected`` = 1000 * F1 / energy_corrected."""

    name = "F1_per_kJ_corrected"
    stored_scale = 1000.0

    def stored_key(self, task: str) -> str:
        """Stored per joule as ``F1_per_J_corrected``."""
        return "F1_per_J_corrected"

    def stored_value(self, payload: Mapping[str, Any], task: str) -> float:
        """Stored value; the pipeline omits the ratio at F1 = 0 (``CorrectedEfficiencyMetrics``), where it is 0."""
        if self.stored_key(task) in payload:
            return super().stored_value(payload, task)
        f1 = float(payload[TASK_F1_METRICS[task]])
        assert f1 == 0.0, f"{self.stored_key(task)} missing although stored F1 = {f1}"
        return 0.0

    def per_stratum(self, pooled: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """F1 per kilojoule of corrected energy."""
        assert (energy > 0).all(), "non-positive corrected energy"
        return 1000.0 * pooled_micro_f1(pooled) / energy
