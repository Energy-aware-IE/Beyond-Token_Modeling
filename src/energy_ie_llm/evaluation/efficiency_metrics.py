"""Shared composition helpers for task-aware energy-efficiency metrics."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


class CorrectedEfficiencyMetricComposer(ABC):
    """Interface for composing corrected energy-efficiency metric fields."""

    @abstractmethod
    def compose(
        self,
        *,
        f1: float,
        predicted_count: float,
        true_positive_count: float,
        energy_corrected: float,
        latency_corrected: float,
        throughput_true_positive_count: float | None = None,
    ) -> dict[str, float]:
        """Return corrected efficiency metrics for one task observation.

        Args:
            f1: Task F1 score.
            predicted_count: Number of predicted task units.
            true_positive_count: Number of true-positive task units for energy ratios.
            energy_corrected: Active-window GPU energy in Joules.
            latency_corrected: Active-window latency in seconds.
            throughput_true_positive_count: Optional true-positive count for
                time-throughput ratios. Defaults to ``true_positive_count``.

        Returns:
            Corrected metric names and finite numeric values.
        """


class EnergyNormalizationStrategy(ABC):
    """Interface for normalizing raw energy observations before ratio metrics."""

    @abstractmethod
    def normalize(
        self,
        *,
        energy_values: Mapping[str, float],
        language_count: int,
    ) -> dict[str, float]:
        """Return canonical normalized energy fields plus audit totals.

        Args:
            energy_values: Raw energy totals keyed by canonical metric name.
            language_count: Number of configured language workloads.

        Returns:
            Normalized canonical energy fields and explicit raw-total audit fields.
        """


@dataclass(frozen=True)
class LanguageMeanEnergyNormalizationStrategy(EnergyNormalizationStrategy):
    """Average concatenated multilingual NER energy across configured languages."""

    audit_field_names: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType(
            {
                "energy_j_sum": "energy_j_sum_total",
                "energy_corrected": "energy_corrected_total",
                "csv_prefill_energy_j_sum": "csv_prefill_energy_j_total",
                "csv_generation_energy_j_sum": "csv_generation_energy_j_total",
                "csv_total_energy_j_sum": "csv_total_energy_j_total",
            }
        )
    )

    def normalize(
        self,
        *,
        energy_values: Mapping[str, float],
        language_count: int,
    ) -> dict[str, float]:
        """Return per-language energy means while preserving raw totals.

        Args:
            energy_values: Raw concatenated-run energy values.
            language_count: Number of configured language workloads.

        Returns:
            Mapping with canonical per-language means and ``*_total`` audit fields.
        """
        assert language_count > 0, "language_count must be positive"
        metrics: dict[str, float] = {"energy_language_count": float(language_count)}
        for field_name, raw_value in energy_values.items():
            assert field_name in self.audit_field_names, f"unsupported energy field: {field_name}"
            assert math.isfinite(raw_value), f"{field_name} must be finite"
            assert raw_value >= 0.0, f"{field_name} must be non-negative"
            metrics[self.audit_field_names[field_name]] = raw_value
            metrics[field_name] = raw_value / float(language_count)
        return metrics


@dataclass(frozen=True)
class StandardCorrectedEfficiencyMetricComposer(CorrectedEfficiencyMetricComposer):
    """Compose corrected metrics using a task-specific predicted-unit label."""

    predicted_unit_label: str
    predicted_throughput_label: str

    def compose(
        self,
        *,
        f1: float,
        predicted_count: float,
        true_positive_count: float,
        energy_corrected: float,
        latency_corrected: float,
        throughput_true_positive_count: float | None = None,
    ) -> dict[str, float]:
        """Return corrected efficiency metrics for one task observation.

        Args:
            f1: Task F1 score.
            predicted_count: Number of predicted task units.
            true_positive_count: Number of true-positive task units for energy ratios.
            energy_corrected: Active-window GPU energy in Joules.
            latency_corrected: Active-window latency in seconds.
            throughput_true_positive_count: Optional true-positive count for
                time-throughput ratios. Defaults to ``true_positive_count``.

        Returns:
            Corrected metric names and finite numeric values.
        """
        assert self.predicted_unit_label, "predicted_unit_label must be non-empty"
        assert self.predicted_throughput_label, "predicted_throughput_label must be non-empty"
        metrics: dict[str, float] = {}
        if f1 > 0.0 and energy_corrected > 0.0:
            metrics["J_per_F1_corrected"] = energy_corrected / f1
            metrics["F1_per_J_corrected"] = f1 / energy_corrected
        if predicted_count > 0 and energy_corrected > 0.0:
            metrics[f"J_per_{self.predicted_unit_label}_corrected"] = energy_corrected / predicted_count
            metrics[f"{self.predicted_throughput_label}_per_J_corrected"] = predicted_count / energy_corrected
        if true_positive_count > 0.0 and energy_corrected > 0.0:
            metrics["J_per_TP_corrected"] = energy_corrected / true_positive_count
            metrics["TP_per_J_corrected"] = true_positive_count / energy_corrected
        throughput_tp = true_positive_count if throughput_true_positive_count is None else throughput_true_positive_count
        if throughput_tp > 0.0 and latency_corrected > 0.0:
            metrics["TP_per_s_corrected"] = throughput_tp / latency_corrected
            metrics["s_per_TP_corrected"] = latency_corrected / throughput_tp
        return metrics


ENTITY_CORRECTED_METRICS = StandardCorrectedEfficiencyMetricComposer(
    predicted_unit_label="entity",
    predicted_throughput_label="entities",
)
TRIPLE_CORRECTED_METRICS = StandardCorrectedEfficiencyMetricComposer(
    predicted_unit_label="triple",
    predicted_throughput_label="triples",
)
# BFCL: energy per request and per correct call (the J/TP analogue).
REQUEST_CORRECTED_METRICS = StandardCorrectedEfficiencyMetricComposer(
    predicted_unit_label="request",
    predicted_throughput_label="requests",
)
