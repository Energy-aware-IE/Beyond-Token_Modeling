"""MasakhaNER telemetry composition helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from energy_ie_llm.telemetry.validation import TelemetryValidationError

type CsvMetricsAnalyzer = Callable[[float, float, float, float, float], dict[str, float] | None]
type FailFastChecker = Callable[[], bool]
type WarningSink = Callable[[str], None]


@dataclass(frozen=True)
class CsvAnalysisWindow:
    """Timing and token counters required for one metrics CSV analysis window."""

    t0_epoch: float
    t1_epoch: float
    prefill_wall_s: float
    prompt_t: float
    gen_t: float

    def __post_init__(self) -> None:
        """Validate numeric CSV analysis inputs before phase attribution."""
        values = {
            "t0_epoch": self.t0_epoch,
            "t1_epoch": self.t1_epoch,
            "prefill_wall_s": self.prefill_wall_s,
            "prompt_t": self.prompt_t,
            "gen_t": self.gen_t,
        }
        for name, value in values.items():
            assert math.isfinite(float(value)), f"{name} must be finite"
        assert self.t1_epoch >= self.t0_epoch, "t1_epoch must not be earlier than t0_epoch"
        assert self.prefill_wall_s >= 0.0, "prefill_wall_s must be non-negative"
        assert self.prompt_t >= 0.0, "prompt_t must be non-negative"
        assert self.gen_t >= 0.0, "gen_t must be non-negative"


def collect_csv_telemetry_metrics(
    *,
    window: CsvAnalysisWindow,
    analyze_metrics_csv: CsvMetricsAnalyzer,
    fail_fast_enabled: FailFastChecker,
    warn: WarningSink = print,
) -> dict[str, float]:
    """Return canonical CSV telemetry metrics for one Masakha request group.

    Args:
        window: Wall-clock timestamps and vLLM token deltas for one request group.
        analyze_metrics_csv: CSV analyzer with the shared XTREME utility signature.
        fail_fast_enabled: Strict-mode predicate used by the caller.
        warn: Sink for warning messages when strict mode is disabled.

    Returns:
        CSV-derived telemetry using the analyzer's canonical metric names.
    """
    try:
        csv_metrics = analyze_metrics_csv(
            window.t0_epoch,
            window.t1_epoch,
            window.prefill_wall_s,
            window.prompt_t,
            window.gen_t,
        )
        if not csv_metrics:
            return {}
        telemetry = dict(csv_metrics)
        _validate_csv_energy_metrics(telemetry)
    except TelemetryValidationError:
        raise
    except Exception as exc:
        warn(f"[WARN] CSV analysis failed: {exc}")
        if fail_fast_enabled():
            raise
        return {}

    csv_total = telemetry.get("csv_total_energy_j", 0.0)
    csv_prefill = telemetry.get("csv_prefill_energy_j", 0.0)
    if isinstance(csv_total, (int, float)) and isinstance(csv_prefill, (int, float)) and csv_total > 0.0:
        telemetry["csv_prefill_energy_ratio"] = csv_prefill / csv_total
    return telemetry


def _validate_csv_energy_metrics(metrics: Mapping[str, float]) -> None:
    """Assert that CSV phase-energy fields are finite and non-negative."""
    energy_fields = (
        "csv_prefill_energy_j",
        "csv_generation_energy_j",
        "csv_prefill_energy_per_token_j",
        "csv_generation_energy_per_token_j",
        "csv_total_energy_j",
    )
    for field_name in energy_fields:
        if field_name not in metrics:
            continue
        value = metrics[field_name]
        assert isinstance(value, (int, float)), f"{field_name} must be numeric"
        assert math.isfinite(float(value)), f"{field_name} must be finite"
        assert value >= 0.0, f"{field_name} must be non-negative"

    if all(field_name in metrics for field_name in energy_fields[:2] + ("csv_total_energy_j",)):
        total_energy = metrics["csv_total_energy_j"]
        phase_energy = metrics["csv_prefill_energy_j"] + metrics["csv_generation_energy_j"]
        assert math.isclose(
            total_energy,
            phase_energy,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ), "csv_total_energy_j must equal prefill plus generation energy"
