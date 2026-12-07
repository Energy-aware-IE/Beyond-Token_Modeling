"""Typed records of the bootstrap Pareto analysis: units, per-unit samples, intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, order=True)
class UnitKey:
    """One compared unit: a serving configuration of one model on one task.

    Attributes:
        task: Task the unit is evaluated on; fronts never span tasks.
        model: Model name (run-table ``model``).
        quantization: Quantization scheme label (``none`` for the unquantized model).
        format: Output format (run-table ``format``, e.g. ``json__none__none``).
        kv_cache_format: KV-cache format (``bf16`` or ``fp8_static``).
    """

    task: str
    model: str
    quantization: str
    format: str
    kv_cache_format: str

    @property
    def label(self) -> str:
        """``model/quantization/format/kv`` for tables and logs."""
        return f"{self.model}/{self.quantization}/{self.format}/{self.kv_cache_format}"


@dataclass(frozen=True)
class Interval:
    """Point estimate and two-sided interval of one quantity.

    Attributes:
        estimate: Point estimate.
        low: Lower bound.
        high: Upper bound.
    """

    estimate: float
    low: float
    high: float

    def __post_init__(self) -> None:
        """Reject non-finite intervals and estimates outside their bounds (they would break error bars)."""
        assert np.isfinite([self.estimate, self.low, self.high]).all(), f"non-finite interval {self}"
        assert self.low <= self.estimate <= self.high, f"estimate outside its interval {self}"


@dataclass(frozen=True)
class UnitSample:
    """Everything the bootstrap front needs from one unit.

    Attributes:
        key: Unit identity.
        study: Study the unit's runs come from.
        energy: Energy (J) of every kept repetition (one value per run).
        n_excluded: Repetitions dropped by the exclusion policy.
        f1_estimate: Observed (repetition-averaged) F1, bootstrap summary ``estimate``.
        f1_draws: Bootstrap F1 draws, aligned by draw index across units of the same task
            (draw ``b`` of every unit resamples the same test documents).
    """

    key: UnitKey
    study: str
    energy: np.ndarray
    n_excluded: int
    f1_estimate: float
    f1_draws: np.ndarray

    def __post_init__(self) -> None:
        """Fail early on samples the bootstrap cannot use."""
        assert self.energy.ndim == 1 and (self.energy > 0).all(), f"{self.key}: bad energy sample"
        assert self.f1_draws.ndim == 1 and np.isfinite(self.f1_draws).all(), f"{self.key}: bad F1 draws"
        assert 0.0 <= self.f1_estimate <= 1.0, f"{self.key}: F1 {self.f1_estimate} outside [0, 1]"
