"""Shared request-group telemetry field composition."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from energy_ie_llm.telemetry.vllm import VllmGaugeWindowSummarizer

REQUEST_GROUP_TELEMETRY_BOUNDARY_FIELDS = frozenset({"t_start", "t_end"})
# Per-group counts are summed into explicit rates; averaging them would be meaningless.
REQUEST_GROUP_TELEMETRY_COUNT_FIELDS = frozenset({"cap_hit_count"})
REQUEST_GROUP_TELEMETRY_METADATA_FIELDS = frozenset(
    {
        "request_group_index",
        "prompt_label",
        "system_prompt_choice",
        "variant_label",
        "language",
        "n_requests",
    }
)


class CorrectedEnergyComputer(Protocol):
    """Interface for corrected-energy computation over one telemetry window."""

    def __call__(
        self,
        csv_path: str,
        *,
        start_timestamp: str,
        end_timestamp: str,
    ) -> Mapping[str, Any]:
        """Return corrected-energy metrics for a bounded telemetry window."""


@dataclass(frozen=True)
class RequestGroupTelemetryWindow:
    """Validated timestamp bounds for one measured inference request group."""

    t_start: str
    t_end: str

    def __post_init__(self) -> None:
        """Validate that request-group telemetry bounds are parseable and ordered."""
        start = _parse_iso_timestamp(self.t_start, field_name="t_start")
        end = _parse_iso_timestamp(self.t_end, field_name="t_end")
        assert end >= start, "t_end must not be earlier than t_start"

    @classmethod
    def from_epoch(cls, start_epoch: float, end_epoch: float) -> RequestGroupTelemetryWindow:
        """Build a telemetry window from local Unix epoch timestamps."""
        _assert_finite_epoch(start_epoch, field_name="start_epoch")
        _assert_finite_epoch(end_epoch, field_name="end_epoch")
        assert end_epoch >= start_epoch, "end_epoch must not be earlier than start_epoch"
        return cls(
            t_start=_epoch_to_iso(start_epoch),
            t_end=_epoch_to_iso(end_epoch),
        )

    def to_telemetry_fields(self) -> dict[str, str]:
        """Return canonical JSON-ready request group start and end fields."""
        return {
            "t_start": self.t_start,
            "t_end": self.t_end,
        }


@dataclass(frozen=True)
class CapHitSummary:
    """Decode-cap hits summed over request groups, with the resulting rate.

    ``cap_hit_count_sum`` is ``None`` when no request group measured cap hits (e.g. paths
    without raw HTTP responses); such runs publish no cap-hit fields rather than a false zero.
    """

    cap_hit_count_sum: int | None
    n_requests_sum: int

    def __post_init__(self) -> None:
        """Reject impossible counts early."""
        assert self.n_requests_sum >= 0, f"negative request count: {self.n_requests_sum}"
        if self.cap_hit_count_sum is not None:
            assert 0 <= self.cap_hit_count_sum <= self.n_requests_sum, (
                f"cap hits ({self.cap_hit_count_sum}) exceed requests ({self.n_requests_sum})"
            )

    @property
    def measured(self) -> bool:
        """Whether any request group carried a cap-hit count."""
        return self.cap_hit_count_sum is not None

    @property
    def cap_hit_rate(self) -> float:
        """Share of requests whose generation stopped at ``max_tokens`` (0.0 without requests)."""
        assert self.cap_hit_count_sum is not None, "cap-hit rate of an unmeasured summary"
        if self.n_requests_sum == 0:
            return 0.0
        return self.cap_hit_count_sum / self.n_requests_sum

    def to_fields(self) -> dict[str, float | int]:
        """Return the mean-metrics fields, or nothing when cap hits were not measured."""
        if self.cap_hit_count_sum is None:
            return {}
        return {
            "cap_hit_count_sum": self.cap_hit_count_sum,
            "n_requests_sum": self.n_requests_sum,
            "cap_hit_rate": self.cap_hit_rate,
        }


def cap_hit_summary(records: Sequence[Mapping[str, Any]]) -> CapHitSummary:
    """Sum ``cap_hit_count`` and ``n_requests`` over request-group telemetry records.

    Every record must carry ``cap_hit_count`` or none may: a partially measured run is a bug.
    """
    measured = [record for record in records if "cap_hit_count" in record]
    assert not measured or len(measured) == len(records), (
        f"cap_hit_count present in {len(measured)} of {len(records)} request groups"
    )
    return CapHitSummary(
        cap_hit_count_sum=_sum_int_field(measured, "cap_hit_count") if measured else None,
        n_requests_sum=_sum_int_field(records, "n_requests"),
    )


def _sum_int_field(records: Sequence[Mapping[str, Any]], key: str) -> int:
    """Sum one integral telemetry field over records; missing values count as zero."""
    total = 0
    for record in records:
        value = record.get(key)
        if value is None:
            continue
        assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{key} must be numeric, got {value!r}"
        assert float(value).is_integer(), f"{key} must be integral, got {value!r}"
        total += int(value)
    return total


def mean_numeric_request_group_telemetry(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Return numeric telemetry means, excluding non-meanable boundaries."""
    means: dict[str, float] = {}
    keys = {key for record in records for key in record}
    for key in sorted(
        keys
        - REQUEST_GROUP_TELEMETRY_BOUNDARY_FIELDS
        - REQUEST_GROUP_TELEMETRY_METADATA_FIELDS
        - REQUEST_GROUP_TELEMETRY_COUNT_FIELDS
    ):
        values = [
            float(value)
            for record in records
            if isinstance((value := record.get(key)), (int, float)) and not isinstance(value, bool)
        ]
        if values:
            means[key] = float(sum(values) / len(values))
    return means


@dataclass(frozen=True)
class RequestGroupTelemetryRunMetadata:
    """Run-level metadata required to identify request-group telemetry records."""

    prompt_label: str
    system_prompt_choice: int | str | None = None
    default_language: str | None = None
    variant_label: str | None = None

    def __post_init__(self) -> None:
        """Validate telemetry metadata before it reaches artifact JSON."""
        assert self.prompt_label, "prompt_label must be non-empty"
        if self.default_language is not None:
            assert self.default_language, "default_language must be non-empty"
        if self.variant_label is not None:
            assert self.variant_label, "variant_label must be non-empty"

    def to_fields(self) -> dict[str, str | int]:
        """Return JSON-ready metadata fields, excluding absent optional values."""
        fields: dict[str, str | int] = {"prompt_label": self.prompt_label}
        if self.system_prompt_choice is not None:
            fields["system_prompt_choice"] = self.system_prompt_choice
        if self.variant_label is not None:
            fields["variant_label"] = self.variant_label
        return fields


def enrich_request_group_telemetry_metadata(
    records: Sequence[MutableMapping[str, Any]],
    *,
    metadata: RequestGroupTelemetryRunMetadata,
) -> None:
    """Attach prompt, language, and stable request-group identity metadata."""
    for request_group_index, record in enumerate(records):
        record["request_group_index"] = request_group_index
        record.update(metadata.to_fields())
        if metadata.default_language is not None:
            record.setdefault("language", metadata.default_language)


def attach_corrected_energy_to_request_group_telemetry(
    records: Sequence[MutableMapping[str, Any]],
    *,
    metrics_csv: str | None,
    compute_energy_corrected: CorrectedEnergyComputer,
) -> None:
    """Attach per-request-group corrected-energy GPU breakdowns to telemetry records.

    Args:
        records: Mutable request-group records with canonical ISO timestamp bounds.
        metrics_csv: GPU metrics CSV path. Missing paths leave records unchanged.
        compute_energy_corrected: Corrected-energy strategy callable.
    """
    if not metrics_csv:
        return
    for record in records:
        window = RequestGroupTelemetryWindow(
            t_start=str(record["t_start"]),
            t_end=str(record["t_end"]),
        )
        corrected = compute_energy_corrected(
            metrics_csv,
            start_timestamp=window.t_start,
            end_timestamp=window.t_end,
        )
        record["corrected_energy"] = corrected_energy_payload(corrected)


def attach_vllm_metrics_to_request_group_telemetry(
    records: Sequence[MutableMapping[str, Any]],
    *,
    metrics_vllm_csv: str | None = None,
) -> None:
    """Attach per-request-group vLLM metric summaries to telemetry records.

    Args:
        records: Mutable request-group records with canonical ISO timestamp bounds.
        metrics_vllm_csv: vLLM metrics CSV path. Missing paths leave records unchanged.
    """
    csv_path = metrics_vllm_csv or os.environ.get("METRICS_VLLM_CSV")
    if not csv_path:
        return
    # One read per CSV: the file grows with the allowlist and evaluators call
    # this once per run with every request group.
    summarizer = VllmGaugeWindowSummarizer.from_csv(csv_path)
    for record in records:
        window = RequestGroupTelemetryWindow(
            t_start=str(record["t_start"]),
            t_end=str(record["t_end"]),
        )
        record.update(summarizer.summarize(window.t_start, window.t_end))


def corrected_energy_payload(corrected: Mapping[str, Any]) -> dict[str, Any]:
    """Return a nested corrected-energy telemetry payload."""
    return CorrectedEnergyTelemetryPayload.from_mapping(corrected).to_json()


@dataclass(frozen=True)
class CorrectedEnergyTelemetryPayload:
    """Validated nested telemetry payload for corrected-energy audit details."""

    ok: bool
    reason: str | None = None
    energy_corrected: float | None = None
    latency_corrected: float | None = None
    t_start: str | None = None
    t_end: str | None = None
    n_rows: int | None = None
    n_active: int | None = None
    # Edge-sampling audit fields, see ``ActiveWindowSampling``.
    active_span_s: float | None = None
    missed_start_s: float | None = None
    missed_end_s: float | None = None
    edge_uncertainty: float | None = None
    per_gpu_metrics: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_mapping(cls, corrected: Mapping[str, Any]) -> CorrectedEnergyTelemetryPayload:
        """Build a validated telemetry payload from a corrected-energy result."""
        ok = bool(corrected.get("ok"))
        if not ok:
            return cls(
                ok=False,
                reason=str(corrected.get("reason", "unknown corrected-energy failure")),
            )
        per_gpu_metrics = corrected.get("per_gpu_metrics", ())
        assert isinstance(per_gpu_metrics, list | tuple), "per_gpu_metrics must be a list"
        return cls(
            ok=True,
            energy_corrected=float(corrected["energy_corrected"]),
            latency_corrected=float(corrected["latency_corrected"]),
            t_start=str(corrected["t_start"]),
            t_end=str(corrected["t_end"]),
            n_rows=int(corrected["n_rows"]),
            n_active=int(corrected["n_active"]),
            active_span_s=float(corrected["active_span_s"]),
            missed_start_s=float(corrected["missed_start_s"]),
            missed_end_s=float(corrected["missed_end_s"]),
            edge_uncertainty=float(corrected["edge_uncertainty"]),
            per_gpu_metrics=tuple(per_gpu_metrics),
        )

    def to_json(self) -> dict[str, Any]:
        """Return JSON-ready corrected-energy telemetry."""
        if not self.ok:
            return {"ok": False, "reason": self.reason or "unknown corrected-energy failure"}
        assert self.energy_corrected is not None, "energy_corrected must be present"
        assert self.latency_corrected is not None, "latency_corrected must be present"
        assert self.t_start is not None, "t_start must be present"
        assert self.t_end is not None, "t_end must be present"
        assert self.n_rows is not None, "n_rows must be present"
        assert self.n_active is not None, "n_active must be present"
        for name in ("active_span_s", "missed_start_s", "missed_end_s", "edge_uncertainty"):
            assert getattr(self, name) is not None, f"{name} must be present"
        payload: dict[str, Any] = {
            "ok": True,
            "energy_corrected": self.energy_corrected,
            "latency_corrected": self.latency_corrected,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "n_rows": self.n_rows,
            "n_active": self.n_active,
            "active_span_s": self.active_span_s,
            "missed_start_s": self.missed_start_s,
            "missed_end_s": self.missed_end_s,
            "edge_uncertainty": self.edge_uncertainty,
        }
        if self.per_gpu_metrics:
            payload["per_gpu_metrics"] = list(self.per_gpu_metrics)
        return payload


def _epoch_to_iso(value: float) -> str:
    """Return a local ISO timestamp matching existing corrected-energy windows."""
    return datetime.fromtimestamp(value).isoformat(timespec="microseconds")


def _assert_finite_epoch(value: float, *, field_name: str) -> None:
    """Validate that an epoch timestamp is finite and numeric."""
    assert isinstance(value, (int, float)) and not isinstance(value, bool), (
        f"{field_name} must be numeric"
    )
    assert math.isfinite(float(value)), f"{field_name} must be finite"


def _parse_iso_timestamp(value: str, *, field_name: str) -> datetime:
    """Parse an ISO timestamp from request-group telemetry."""
    assert isinstance(value, str), f"{field_name} must be a string"
    assert value, f"{field_name} must not be empty"
    return datetime.fromisoformat(value)
