"""Validation rules for GPU telemetry used by energy-aware evaluations."""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from typing import Any


class TelemetryValidationError(RuntimeError):
    """Raised when present telemetry is physically invalid."""


class TelemetryConfigurationError(TelemetryValidationError):
    """Raised when telemetry validation settings are invalid."""


class TelemetryCollectionError(RuntimeError):
    """Raised when telemetry collection itself becomes unreliable."""


@dataclass(frozen=True)
class TelemetryValidationConfig:
    """Runtime thresholds for rejecting invalid GPU telemetry."""

    max_flat_energy_seconds: float = 5.0
    min_power_w_for_energy_progress: float = 10.0
    min_request_group_latency_seconds: float = 1.0
    min_request_group_tokens: int = 1
    min_positive_csv_energy_j: float = 1e-6
    # Largest tolerated share of unsampled time at the corrected-window edges;
    # see ``ActiveWindowSampling.edge_uncertainty``.
    max_edge_uncertainty_fraction: float = 0.3

    def __post_init__(self) -> None:
        """Validate telemetry validation thresholds."""
        assert math.isfinite(self.max_flat_energy_seconds), (
            "max_flat_energy_seconds must be finite"
        )
        assert self.max_flat_energy_seconds > 0.0, "max_flat_energy_seconds must be positive"
        assert math.isfinite(self.min_power_w_for_energy_progress), (
            "min_power_w_for_energy_progress must be finite"
        )
        assert self.min_power_w_for_energy_progress >= 0.0, (
            "min_power_w_for_energy_progress must be non-negative"
        )
        assert math.isfinite(self.min_request_group_latency_seconds), (
            "min_request_group_latency_seconds must be finite"
        )
        assert self.min_request_group_latency_seconds >= 0.0, (
            "min_request_group_latency_seconds must be non-negative"
        )
        assert isinstance(self.min_request_group_tokens, int) and not isinstance(
            self.min_request_group_tokens,
            bool,
        ), "min_request_group_tokens must be an integer"
        assert self.min_request_group_tokens >= 0, "min_request_group_tokens must be non-negative"
        assert math.isfinite(self.min_positive_csv_energy_j), (
            "min_positive_csv_energy_j must be finite"
        )
        assert self.min_positive_csv_energy_j >= 0.0, (
            "min_positive_csv_energy_j must be non-negative"
        )
        assert math.isfinite(self.max_edge_uncertainty_fraction), (
            "max_edge_uncertainty_fraction must be finite"
        )
        assert 0.0 < self.max_edge_uncertainty_fraction <= 1.0, (
            "max_edge_uncertainty_fraction must be in (0, 1]"
        )

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> TelemetryValidationConfig:
        """Build threshold config from a runtime YAML mapping.

        Args:
            values: Optional ``runtime.failure_policy.telemetry_validation`` mapping.

        Returns:
            Validated telemetry validation config.
        """
        if values is None:
            return cls()
        assert isinstance(values, dict), "runtime.failure_policy.telemetry_validation must be a mapping"
        expected_keys = {
            "max_flat_energy_seconds",
            "min_power_w_for_energy_progress",
            "min_request_group_latency_seconds",
            "min_request_group_tokens",
            "min_positive_csv_energy_j",
            "max_edge_uncertainty_fraction",
        }
        unknown_keys = sorted(set(values) - expected_keys)
        assert not unknown_keys, (
            "runtime.failure_policy.telemetry_validation has unknown keys: "
            f"{unknown_keys}"
        )
        defaults = cls()
        return cls(
            max_flat_energy_seconds=_mapping_float(
                values,
                "max_flat_energy_seconds",
                defaults.max_flat_energy_seconds,
            ),
            min_power_w_for_energy_progress=_mapping_float(
                values,
                "min_power_w_for_energy_progress",
                defaults.min_power_w_for_energy_progress,
            ),
            min_request_group_latency_seconds=_mapping_float(
                values,
                "min_request_group_latency_seconds",
                defaults.min_request_group_latency_seconds,
            ),
            min_request_group_tokens=_mapping_int(
                values,
                "min_request_group_tokens",
                defaults.min_request_group_tokens,
            ),
            min_positive_csv_energy_j=_mapping_float(
                values,
                "min_positive_csv_energy_j",
                defaults.min_positive_csv_energy_j,
            ),
            max_edge_uncertainty_fraction=_mapping_float(
                values,
                "max_edge_uncertainty_fraction",
                defaults.max_edge_uncertainty_fraction,
            ),
        )

    @classmethod
    def from_env(cls) -> TelemetryValidationConfig:
        """Build threshold config from process environment variables."""
        defaults = cls()
        try:
            return cls(
                max_flat_energy_seconds=_env_float(
                    "ENERGY_IE_TELEMETRY_MAX_FLAT_ENERGY_SECONDS",
                    defaults.max_flat_energy_seconds,
                ),
                min_power_w_for_energy_progress=_env_float(
                    "ENERGY_IE_TELEMETRY_MIN_POWER_W",
                    defaults.min_power_w_for_energy_progress,
                ),
                min_request_group_latency_seconds=_env_float(
                    "ENERGY_IE_TELEMETRY_MIN_REQUEST_GROUP_LATENCY_SECONDS",
                    defaults.min_request_group_latency_seconds,
                ),
                min_request_group_tokens=_env_int(
                    "ENERGY_IE_TELEMETRY_MIN_REQUEST_GROUP_TOKENS",
                    defaults.min_request_group_tokens,
                ),
                min_positive_csv_energy_j=_env_float(
                    "ENERGY_IE_TELEMETRY_MIN_POSITIVE_CSV_ENERGY_J",
                    defaults.min_positive_csv_energy_j,
                ),
                max_edge_uncertainty_fraction=_env_float(
                    "ENERGY_IE_TELEMETRY_MAX_EDGE_UNCERTAINTY_FRACTION",
                    defaults.max_edge_uncertainty_fraction,
                ),
            )
        except AssertionError as exc:
            raise TelemetryConfigurationError(str(exc)) from exc

    def as_env(self) -> dict[str, str]:
        """Return shell environment variables for this validation config."""
        return {
            "ENERGY_IE_TELEMETRY_MAX_FLAT_ENERGY_SECONDS": str(
                self.max_flat_energy_seconds
            ),
            "ENERGY_IE_TELEMETRY_MIN_POWER_W": str(
                self.min_power_w_for_energy_progress
            ),
            "ENERGY_IE_TELEMETRY_MIN_REQUEST_GROUP_LATENCY_SECONDS": str(
                self.min_request_group_latency_seconds
            ),
            "ENERGY_IE_TELEMETRY_MIN_REQUEST_GROUP_TOKENS": str(self.min_request_group_tokens),
            "ENERGY_IE_TELEMETRY_MIN_POSITIVE_CSV_ENERGY_J": str(
                self.min_positive_csv_energy_j
            ),
            "ENERGY_IE_TELEMETRY_MAX_EDGE_UNCERTAINTY_FRACTION": str(
                self.max_edge_uncertainty_fraction
            ),
        }

    def as_dict(self) -> dict[str, float | int]:
        """Return JSON-serializable threshold values."""
        return {
            "max_flat_energy_seconds": self.max_flat_energy_seconds,
            "min_power_w_for_energy_progress": self.min_power_w_for_energy_progress,
            "min_request_group_latency_seconds": self.min_request_group_latency_seconds,
            "min_request_group_tokens": self.min_request_group_tokens,
            "min_positive_csv_energy_j": self.min_positive_csv_energy_j,
            "max_edge_uncertainty_fraction": self.max_edge_uncertainty_fraction,
        }


@dataclass(frozen=True)
class GpuTelemetrySample:
    """One parsed DCGM telemetry sample."""

    timestamp: datetime
    gpu_util: float | None
    power_usage: float | None
    energy_consumption: float | None

    @classmethod
    def from_scraper_data(
        cls,
        *,
        timestamp: datetime,
        data: dict[str, float | None],
    ) -> GpuTelemetrySample:
        """Build a sample from the collector's parsed DCGM data."""
        return cls(
            timestamp=timestamp,
            gpu_util=data.get("gpu_util"),
            power_usage=data.get("power_usage"),
            energy_consumption=data.get("energy_consumption"),
        )


@dataclass(frozen=True)
class ActiveWindowSampling:
    """How well the sampled rows resolve the edges of one corrected-energy window.

    The corrected energy is ``E(last active row) - E(first active row)``. The
    cumulative counter makes gaps *inside* that span harmless, but activity
    between the last idle observation and the first active row (and between
    the last active row and the next observation) is not counted. Those two
    intervals bound the energy the window may have missed.

    Attributes:
        n_active: Number of rows above the utilization threshold.
        active_span_s: Seconds between the first and last active rows.
        missed_start_s: Seconds from the last observation before the first
            active row (a sample, or the window start) to the first active row.
        missed_end_s: Seconds from the last active row to the next observation
            (a sample, or the window end).
    """

    n_active: int
    active_span_s: float
    missed_start_s: float
    missed_end_s: float

    def __post_init__(self) -> None:
        """Reject impossible sampling geometry."""
        assert self.n_active >= 1, "an active window needs at least one active row"
        for name in ("active_span_s", "missed_start_s", "missed_end_s"):
            value = getattr(self, name)
            assert math.isfinite(value) and value >= 0.0, f"{name} must be finite and non-negative"

    @classmethod
    def from_timestamps(
        cls,
        *,
        timestamps: Sequence[datetime],
        start_idx: int,
        end_idx: int,
        n_active: int,
        window_start: datetime | None,
        window_end: datetime | None,
    ) -> ActiveWindowSampling:
        """Measure the unsampled time at both edges of an active window.

        Args:
            timestamps: Sorted, unique timestamps of the time-filtered rows.
            start_idx: Index of the first active row.
            end_idx: Index of the last active row.
            n_active: Number of active rows between ``start_idx`` and ``end_idx``.
            window_start: Requested window start; activity cannot precede it.
                None means the first row bounds the window (optimistic: a CSV
                that starts already active scores no start gap).
            window_end: Requested window end; activity cannot follow it.
                None means the last row bounds the window (same caveat).

        Returns:
            Edge-sampling geometry of the window.
        """
        assert 0 <= start_idx <= end_idx < len(timestamps), "active indices out of range"
        assert 1 <= n_active <= end_idx - start_idx + 1, "n_active inconsistent with active indices"
        first_active = timestamps[start_idx]
        last_active = timestamps[end_idx]

        # Last observation before the first active row: the previous sample, else the window start.
        fallback_before = window_start if window_start is not None else first_active
        before = timestamps[start_idx - 1] if start_idx > 0 else fallback_before
        # Next observation after the last active row: the next sample, else the window end.
        fallback_after = window_end if window_end is not None else last_active
        after = timestamps[end_idx + 1] if end_idx + 1 < len(timestamps) else fallback_after

        return cls(
            n_active=n_active,
            active_span_s=max((last_active - first_active).total_seconds(), 0.0),
            missed_start_s=max((first_active - before).total_seconds(), 0.0),
            missed_end_s=max((after - last_active).total_seconds(), 0.0),
        )

    @property
    def edge_uncertainty(self) -> float:
        """Share of the possibly-active period that fell between samples.

        ``(missed_start + missed_end) / (active_span + missed_start + missed_end)``.
        0 means both edges were observed exactly; 1 means no active interval was
        resolved at all (a single active row).
        """
        missed = self.missed_start_s + self.missed_end_s
        total = self.active_span_s + missed
        return missed / total if total > 0.0 else 1.0

    def to_json(self) -> dict[str, float | int]:
        """Return JSON-ready audit fields."""
        return {
            "active_span_s": self.active_span_s,
            "missed_start_s": self.missed_start_s,
            "missed_end_s": self.missed_end_s,
            "edge_uncertainty": self.edge_uncertainty,
        }


class TelemetryValidationStrategy(ABC):
    """Interface for validating GPU telemetry integrity."""

    @abstractmethod
    def validate_monotonic_energy_sample(
        self,
        *,
        previous: GpuTelemetrySample | None,
        current: GpuTelemetrySample,
        flat_since: datetime | None,
        config: TelemetryValidationConfig,
    ) -> datetime | None:
        """Validate one cumulative-energy sample transition."""

    @abstractmethod
    def validate_request_group_energy_consistency(
        self,
        *,
        prompt_tokens: float,
        generation_tokens: float,
        latency_s: float,
        csv_total_energy_j: float,
        gpu_util_avg_overall: float | None,
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate that request-group progress has physically plausible energy."""

    @abstractmethod
    def validate_energy_window(
        self,
        *,
        samples: Sequence[GpuTelemetrySample],
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate cumulative-energy behavior across a sampled window."""

    @abstractmethod
    def validate_active_window_sampling(
        self,
        *,
        sampling: ActiveWindowSampling,
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate that the samples resolve the corrected-energy window."""

    @abstractmethod
    def validate_corrected_energy_positive(
        self,
        *,
        energy_j: float,
        sampling: ActiveWindowSampling,
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate that a resolved corrected-energy window measured energy."""


class StandardTelemetryValidationStrategy(TelemetryValidationStrategy):
    """Default telemetry validation strategy for energy-aware IE runs."""

    def validate_monotonic_energy_sample(
        self,
        *,
        previous: GpuTelemetrySample | None,
        current: GpuTelemetrySample,
        flat_since: datetime | None,
        config: TelemetryValidationConfig,
    ) -> datetime | None:
        """Validate one cumulative-energy sample transition."""
        return _validate_monotonic_energy_sample(
            previous=previous,
            current=current,
            flat_since=flat_since,
            config=config,
        )

    def validate_request_group_energy_consistency(
        self,
        *,
        prompt_tokens: float,
        generation_tokens: float,
        latency_s: float,
        csv_total_energy_j: float,
        gpu_util_avg_overall: float | None,
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate that request-group progress has physically plausible energy."""
        _validate_request_group_energy_consistency(
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            latency_s=latency_s,
            csv_total_energy_j=csv_total_energy_j,
            gpu_util_avg_overall=gpu_util_avg_overall,
            config=config,
        )

    def validate_energy_window(
        self,
        *,
        samples: Sequence[GpuTelemetrySample],
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate cumulative-energy behavior across a sampled window."""
        flat_since: datetime | None = None
        previous: GpuTelemetrySample | None = None
        for current in samples:
            flat_since = self.validate_monotonic_energy_sample(
                previous=previous,
                current=current,
                flat_since=flat_since,
                config=config,
            )
            previous = current

    def validate_active_window_sampling(
        self,
        *,
        sampling: ActiveWindowSampling,
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate that the samples resolve the corrected-energy window."""
        _validate_active_window_sampling(sampling=sampling, config=config)

    def validate_corrected_energy_positive(
        self,
        *,
        energy_j: float,
        sampling: ActiveWindowSampling,
        config: TelemetryValidationConfig,
    ) -> None:
        """Validate that a resolved corrected-energy window measured energy."""
        _validate_corrected_energy_positive(energy_j=energy_j, sampling=sampling, config=config)


def validate_monotonic_energy_sample(
    *,
    previous: GpuTelemetrySample | None,
    current: GpuTelemetrySample,
    flat_since: datetime | None,
    config: TelemetryValidationConfig,
) -> datetime | None:
    """Reject stale cumulative energy while reported power remains nontrivial.

    Args:
        previous: Previous telemetry sample, if any.
        current: Current telemetry sample.
        flat_since: Timestamp when the current flat-energy streak began.
        config: Runtime validation thresholds.

    Returns:
        Updated ``flat_since`` timestamp, or ``None`` when energy progressed.
    """
    return StandardTelemetryValidationStrategy().validate_monotonic_energy_sample(
        previous=previous,
        current=current,
        flat_since=flat_since,
        config=config,
    )


def validate_request_group_energy_consistency(
    *,
    prompt_tokens: float,
    generation_tokens: float,
    latency_s: float,
    csv_total_energy_j: float,
    gpu_util_avg_overall: float | None,
    config: TelemetryValidationConfig,
) -> None:
    """Reject a request group where vLLM progressed but CSV energy stayed zero."""
    StandardTelemetryValidationStrategy().validate_request_group_energy_consistency(
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
        latency_s=latency_s,
        csv_total_energy_j=csv_total_energy_j,
        gpu_util_avg_overall=gpu_util_avg_overall,
        config=config,
    )


def validate_energy_window(
    *,
    samples: Sequence[GpuTelemetrySample],
    config: TelemetryValidationConfig,
) -> None:
    """Reject a sampled telemetry window with invalid energy-counter behavior."""
    StandardTelemetryValidationStrategy().validate_energy_window(
        samples=samples,
        config=config,
    )


def validate_active_window_sampling(
    *,
    sampling: ActiveWindowSampling,
    config: TelemetryValidationConfig,
) -> None:
    """Reject a corrected-energy window the telemetry samples do not resolve."""
    StandardTelemetryValidationStrategy().validate_active_window_sampling(
        sampling=sampling,
        config=config,
    )


def validate_corrected_energy_positive(
    *,
    energy_j: float,
    sampling: ActiveWindowSampling,
    config: TelemetryValidationConfig,
) -> None:
    """Reject a resolved corrected-energy window whose counter did not advance."""
    StandardTelemetryValidationStrategy().validate_corrected_energy_positive(
        energy_j=energy_j,
        sampling=sampling,
        config=config,
    )


def _validate_monotonic_energy_sample(
    *,
    previous: GpuTelemetrySample | None,
    current: GpuTelemetrySample,
    flat_since: datetime | None,
    config: TelemetryValidationConfig,
) -> datetime | None:
    """Implementation for monotonic cumulative-energy validation."""
    if previous is None:
        return None
    if current.energy_consumption is None or previous.energy_consumption is None:
        return None
    if current.energy_consumption > previous.energy_consumption:
        return None
    if current.energy_consumption < previous.energy_consumption:
        raise TelemetryValidationError(
            "invalid GPU telemetry: cumulative energy counter decreased "
            f"from {previous.energy_consumption} to {current.energy_consumption}"
        )

    if not _power_requires_energy_progress(current.power_usage, config):
        return None

    streak_start = flat_since or previous.timestamp
    flat_seconds = max((current.timestamp - streak_start).total_seconds(), 0.0)
    if flat_seconds >= config.max_flat_energy_seconds:
        raise TelemetryValidationError(
            "invalid GPU telemetry: cumulative energy counter stayed flat for "
            f"{flat_seconds:.3f}s while power_usage={current.power_usage} W"
        )
    return streak_start


def _validate_request_group_energy_consistency(
    *,
    prompt_tokens: float,
    generation_tokens: float,
    latency_s: float,
    csv_total_energy_j: float,
    gpu_util_avg_overall: float | None,
    config: TelemetryValidationConfig,
) -> None:
    """Implementation for request-group-level energy plausibility validation."""
    values = {
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "latency_s": latency_s,
        "csv_total_energy_j": csv_total_energy_j,
    }
    for name, value in values.items():
        assert math.isfinite(float(value)), f"{name} must be finite"
    if gpu_util_avg_overall is not None:
        assert math.isfinite(float(gpu_util_avg_overall)), "gpu_util_avg_overall must be finite"

    tokens = prompt_tokens + generation_tokens
    if (
        tokens >= config.min_request_group_tokens
        and latency_s >= config.min_request_group_latency_seconds
        and csv_total_energy_j <= config.min_positive_csv_energy_j
    ):
        util_message = (
            "unknown"
            if gpu_util_avg_overall is None
            else f"{float(gpu_util_avg_overall):.6f}"
        )
        raise TelemetryValidationError(
            "invalid GPU telemetry: vLLM reported token progress "
            f"({tokens:.0f} tokens over {latency_s:.3f}s) but CSV energy was "
            f"{csv_total_energy_j:.6f} J and average GPU utilization was {util_message}"
        )


def _validate_active_window_sampling(
    *,
    sampling: ActiveWindowSampling,
    config: TelemetryValidationConfig,
) -> None:
    """Implementation for corrected-window sampling validation.

    Fails on a window with a single active row (its energy delta is zero by
    construction) and on a window whose unsampled edges exceed
    ``max_edge_uncertainty_fraction`` of the period.
    """
    if sampling.n_active < 2:
        raise TelemetryValidationError(
            "invalid GPU telemetry: corrected-energy window has a single active sample "
            f"(missed_start={sampling.missed_start_s:.3f}s, missed_end={sampling.missed_end_s:.3f}s)"
        )
    if sampling.edge_uncertainty > config.max_edge_uncertainty_fraction:
        raise TelemetryValidationError(
            "invalid GPU telemetry: corrected-energy window edges are under-sampled "
            f"(edge_uncertainty={sampling.edge_uncertainty:.3f} > "
            f"{config.max_edge_uncertainty_fraction}; missed_start={sampling.missed_start_s:.3f}s, "
            f"missed_end={sampling.missed_end_s:.3f}s, active_span={sampling.active_span_s:.3f}s)"
        )


def _validate_corrected_energy_positive(
    *,
    energy_j: float,
    sampling: ActiveWindowSampling,
    config: TelemetryValidationConfig,
) -> None:
    """Implementation for corrected-energy positivity validation."""
    assert math.isfinite(energy_j), "corrected energy must be finite"
    if energy_j <= config.min_positive_csv_energy_j:
        raise TelemetryValidationError(
            "invalid GPU telemetry: corrected-energy window has zero energy "
            f"({energy_j:.6f} J over {sampling.active_span_s:.3f}s of {sampling.n_active} active samples)"
        )


def _mapping_float(values: dict[str, Any], key: str, default: float) -> float:
    """Return a strictly numeric YAML float config value."""
    if key not in values:
        return default
    value = values[key]
    assert isinstance(value, Real) and not isinstance(value, bool), (
        f"runtime.failure_policy.telemetry_validation.{key} must be numeric"
    )
    return float(value)


def _mapping_int(values: dict[str, Any], key: str, default: int) -> int:
    """Return a strictly integer YAML config value."""
    if key not in values:
        return default
    value = values[key]
    assert isinstance(value, int) and not isinstance(value, bool), (
        f"runtime.failure_policy.telemetry_validation.{key} must be an integer"
    )
    return value


def _env_float(name: str, default: float) -> float:
    """Return a telemetry threshold float from the process environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise TelemetryConfigurationError(f"{name} must be a finite float") from exc


def _env_int(name: str, default: int) -> int:
    """Return a telemetry threshold integer from the process environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise TelemetryConfigurationError(f"{name} must be an integer") from exc


def _power_requires_energy_progress(
    power_usage: float | None,
    config: TelemetryValidationConfig,
) -> bool:
    """Return whether reported power is high enough to require energy progress."""
    return (
        power_usage is not None
        and math.isfinite(float(power_usage))
        and float(power_usage) >= config.min_power_w_for_energy_progress
    )
