"""vLLM Prometheus telemetry parsing and analysis utilities."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from energy_ie_llm.telemetry.dcgm import parse_prometheus_sample
from energy_ie_llm.telemetry.validation import TelemetryCollectionError

DEFAULT_VLLM_METRIC_NAMES: tuple[str, ...] = (
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
    "vllm:kv_cache_usage_perc",
)
UNSUPPORTED_VLLM_SAMPLE_SUFFIXES: tuple[str, ...] = ("_bucket", "_created")
# Gauges summarised into request-group telemetry and mean_metrics. Pinned
# separately from the scraper allowlist, which may grow without changing them.
VLLM_SUMMARY_GAUGE_NAMES: tuple[str, ...] = DEFAULT_VLLM_METRIC_NAMES
VLLM_METRICS_LONG_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "metric_name",
    "model_name",
    "value",
    "labels_json",
)


@dataclass(frozen=True)
class VllmPrometheusMetric:
    """One parsed vLLM Prometheus metric sample."""

    name: str
    labels: Mapping[str, str]
    value: float

    @property
    def model_name(self) -> str:
        """Return the vLLM model label when present."""
        return self.labels.get("model_name", "")

    def row(self, timestamp: str) -> tuple[str, str, str, float, str]:
        """Return this sample as a long-format CSV row."""
        return (
            timestamp,
            self.name,
            self.model_name,
            self.value,
            json.dumps(dict(sorted(self.labels.items())), sort_keys=True),
        )


@dataclass(frozen=True)
class VllmPrometheusParser:
    """Parse allowlisted vLLM Prometheus samples from text exposition."""

    metric_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the configured metric allowlist."""
        validate_vllm_metric_names(self.metric_names)

    def parse(self, text: str) -> tuple[VllmPrometheusMetric, ...]:
        """Return allowlisted vLLM metrics parsed from Prometheus text."""
        allowed = set(self.metric_names)
        metrics: list[VllmPrometheusMetric] = []
        for line in text.splitlines():
            metric = self.parse_line(line)
            if metric is not None and metric.name in allowed:
                metrics.append(metric)
        return tuple(metrics)

    def parse_line(self, line: str) -> VllmPrometheusMetric | None:
        """Parse one Prometheus sample line, ignoring comments and invalid rows."""
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            return None
        try:
            name, labels, value = parse_prometheus_sample(stripped)
        except (AssertionError, ValueError):
            return None
        if not name.startswith("vllm:"):
            return None
        return VllmPrometheusMetric(name=name, labels=labels, value=value)

    def require_all_metrics(self, metrics: Sequence[VllmPrometheusMetric]) -> None:
        """Raise when a scrape lacks any configured allowlisted metric."""
        present = {metric.name for metric in metrics}
        missing = tuple(name for name in self.metric_names if name not in present)
        if missing:
            raise TelemetryCollectionError(
                "required vLLM metrics missing: " + ", ".join(missing)
            )


def validate_vllm_metric_names(metric_names: Sequence[str]) -> tuple[str, ...]:
    """Return a validated vLLM metric allowlist."""
    names = tuple(str(name).strip() for name in metric_names if str(name).strip())
    if not names:
        raise TelemetryCollectionError(
            "METRICS_VLLM_ALLOWLIST must contain at least one metric"
        )
    duplicates = tuple(name for name in names if names.count(name) > 1)
    if duplicates:
        raise TelemetryCollectionError(
            "METRICS_VLLM_ALLOWLIST contains duplicate metric names: "
            + ", ".join(sorted(set(duplicates)))
        )
    invalid = tuple(name for name in names if not name.startswith("vllm:"))
    if invalid:
        raise TelemetryCollectionError(
            "METRICS_VLLM_ALLOWLIST entries must start with 'vllm:': "
            + ", ".join(invalid)
        )
    # Buckets multiply rows by the bucket count; _created is a constant timestamp
    # that only exists in single-process mode, so it would vanish under DP.
    unsupported = tuple(name for name in names if name.endswith(UNSUPPORTED_VLLM_SAMPLE_SUFFIXES))
    if unsupported:
        raise TelemetryCollectionError(
            "METRICS_VLLM_ALLOWLIST must not list histogram buckets or _created samples: "
            + ", ".join(unsupported)
        )
    return names


def parse_vllm_metric_allowlist(raw_value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated vLLM metric allowlist."""
    if raw_value is None or not raw_value.strip():
        return DEFAULT_VLLM_METRIC_NAMES
    return validate_vllm_metric_names(raw_value.split(","))


def vllm_metrics_field_names() -> tuple[str, ...]:
    """Return CSV columns emitted by the vLLM scraper."""
    return VLLM_METRICS_LONG_COLUMNS


def read_vllm_metrics_long_csv(path: str | Path) -> pd.DataFrame:
    """Read long-format vLLM metrics CSV and validate its schema."""
    df = pd.read_csv(path)
    missing_columns = tuple(
        column for column in VLLM_METRICS_LONG_COLUMNS if column not in df.columns
    )
    if missing_columns:
        raise RuntimeError(
            "vLLM metrics CSV lacks required columns: " + ", ".join(missing_columns)
        )
    df = df.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    finite_values = df["value"].map(lambda value: math.isfinite(float(value)))
    if df["value"].isna().any() or not finite_values.all():
        raise RuntimeError("vLLM metrics CSV contains non-finite values")
    return df


@dataclass(frozen=True)
class VllmGaugeWindowSummarizer:
    """Summarise the legacy vLLM gauges over request-group windows of one CSV.

    The CSV is read once, and only ``VLLM_SUMMARY_GAUGE_NAMES`` are summarised:
    the scraper's allowlist also holds counters, histogram sums and labelled
    series, whose mean/max/last would be meaningless and would add keys to
    ``mean_metrics``. Restricting the summary keeps those keys identical for
    every allowlist.

    Attributes:
        frame: Gauge rows with a parsed ``datetime`` column, in file order.
    """

    frame: pd.DataFrame

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        gauge_names: Sequence[str] = VLLM_SUMMARY_GAUGE_NAMES,
    ) -> VllmGaugeWindowSummarizer:
        """Read the scraper CSV once; a missing or empty file summarises to nothing.

        Args:
            path: vLLM metrics long CSV.
            gauge_names: Gauges to summarise.

        Returns:
            Summarizer over the selected gauge rows.
        """
        csv_path = Path(path)
        if not csv_path.is_file():
            return cls(frame=pd.DataFrame(columns=["metric_name", "value", "datetime"]))
        # The full file is validated, so a non-finite sample of any metric still fails.
        df = read_vllm_metrics_long_csv(csv_path)
        frame = df[df["metric_name"].isin(tuple(gauge_names))].copy()
        frame["datetime"] = pd.to_datetime(frame["timestamp"], format="ISO8601", errors="coerce")
        return cls(frame=frame.dropna(subset=["datetime"])[["metric_name", "value", "datetime"]])

    def summarize(self, start_timestamp: str, end_timestamp: str) -> dict[str, float]:
        """Return flattened gauge summaries for one request-group window."""
        if self.frame.empty:
            return {}
        start = pd.to_datetime(start_timestamp, format="ISO8601")
        end = pd.to_datetime(end_timestamp, format="ISO8601")
        assert end >= start, "vLLM telemetry end timestamp must not be earlier than start"
        window = self.frame[(self.frame["datetime"] >= start) & (self.frame["datetime"] <= end)]
        summaries: dict[str, float] = {}
        for metric_name, metric_df in window.groupby("metric_name", sort=True):
            values = [float(value) for value in metric_df["value"].to_list()]
            prefix = f"vllm_{sanitize_vllm_metric_name(str(metric_name))}"
            summaries[f"{prefix}_mean"] = float(sum(values) / len(values))
            summaries[f"{prefix}_max"] = float(max(values))
            summaries[f"{prefix}_last"] = float(values[-1])
            summaries[f"{prefix}_n_samples"] = float(len(values))
        return summaries


def summarize_vllm_metrics_window(
    path: str | Path,
    *,
    start_timestamp: str,
    end_timestamp: str,
) -> dict[str, float]:
    """Return flattened vLLM gauge summaries for a request-group window.

    Reads the CSV on every call; build one ``VllmGaugeWindowSummarizer`` when
    summarising several windows of the same file.
    """
    return VllmGaugeWindowSummarizer.from_csv(path).summarize(start_timestamp, end_timestamp)


def sanitize_vllm_metric_name(metric_name: str) -> str:
    """Return a telemetry-key-safe suffix for a vLLM Prometheus metric name."""
    suffix = metric_name.removeprefix("vllm:")
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", suffix).strip("_").lower()
    assert sanitized, f"vLLM metric name cannot be sanitized: {metric_name!r}"
    return sanitized


def write_vllm_metrics_rows(
    writer: Any,
    *,
    timestamp: str,
    metrics: Iterable[VllmPrometheusMetric],
) -> None:
    """Write parsed vLLM samples to a CSV writer."""
    for metric in metrics:
        writer.writerow(metric.row(timestamp))
