"""Where a run's vLLM counters come from: the 1 s scraper CSV or the 5 s Prometheus WAL.

Runs collected after work item #13 carry their counters (preemptions, token counters,
histogram sums, ``cache_config_info``) in ``artifacts/vllm_metrics.csv``. Older runs
have them only in ``monitoring/prometheus/wal``, because Prometheus scraped the whole
``/metrics`` page while the CSV scraper kept three gauges. Both sources are exposed as
``WalSeries`` so that the counter arithmetic (``increments``) does not know which one it
reads; ``CounterSourceSelector`` strategies decide per run.
"""

from __future__ import annotations

import json
import math
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.run_telemetry.wal import Sample, WalData, WalSeries, read_wal

PREEMPTIONS = "vllm:num_preemptions_total"
CACHE_CONFIG = "vllm:cache_config_info"
ITERATION_TOKENS_SUM = "vllm:iteration_tokens_total_sum"
ITERATION_TOKENS_COUNT = "vllm:iteration_tokens_total_count"
PROMPT_TOKENS = "vllm:prompt_tokens_total"
PROMPT_TOKENS_CACHED = "vllm:prompt_tokens_cached_total"
GENERATION_TOKENS = "vllm:generation_tokens_total"
PREFIX_CACHE_QUERIES = "vllm:prefix_cache_queries_total"
PREFIX_CACHE_HITS = "vllm:prefix_cache_hits_total"
QUEUE_TIME_SUM = "vllm:request_queue_time_seconds_sum"
QUEUE_TIME_COUNT = "vllm:request_queue_time_seconds_count"
PREFILL_TIME_SUM = "vllm:request_prefill_time_seconds_sum"
PREFILL_TIME_COUNT = "vllm:request_prefill_time_seconds_count"
INTER_TOKEN_LATENCY_SUM = "vllm:inter_token_latency_seconds_sum"
INTER_TOKEN_LATENCY_COUNT = "vllm:inter_token_latency_seconds_count"
WAITING_BY_REASON = "vllm:num_requests_waiting_by_reason"

# Every series the features read from a counter source.
COUNTER_METRICS: tuple[str, ...] = (
    PREEMPTIONS,
    CACHE_CONFIG,
    ITERATION_TOKENS_SUM,
    ITERATION_TOKENS_COUNT,
    PROMPT_TOKENS,
    PROMPT_TOKENS_CACHED,
    GENERATION_TOKENS,
    PREFIX_CACHE_QUERIES,
    PREFIX_CACHE_HITS,
    QUEUE_TIME_SUM,
    QUEUE_TIME_COUNT,
    PREFILL_TIME_SUM,
    PREFILL_TIME_COUNT,
    INTER_TOKEN_LATENCY_SUM,
    INTER_TOKEN_LATENCY_COUNT,
    WAITING_BY_REASON,
)
# The series whose presence in the CSV marks a run collected with the extended
# allowlist; the classic three-gauge CSV has none of them.
CSV_REQUIRED_COUNTERS: tuple[str, ...] = (
    PREEMPTIONS,
    CACHE_CONFIG,
    ITERATION_TOKENS_SUM,
    ITERATION_TOKENS_COUNT,
)
SOURCE_WAL = "prometheus_wal"
SOURCE_CSV = "vllm_metrics_csv"


def wal_dir(run_dir: Path) -> Path:
    """Return the Prometheus WAL directory of one run."""
    return run_dir / "monitoring" / "prometheus" / "wal"


@dataclass(frozen=True)
class CounterCoverage:
    """Completeness evidence of the counter source behind the features.

    Attributes:
        counter_source: ``prometheus_wal`` or ``vllm_metrics_csv``.
        counter_period_s: Median spacing of the preemption counter's samples, i.e. the
            resolution of every counter feature (5 s from the WAL, 1 s from the CSV);
            NaN without two samples.
        counter_reads: WAL segments read, or CSV scrapes.
        counter_torn: Torn WAL segments; always 0 for the CSV.
        counter_unknown_records: Undecoded WAL records; always 0 for the CSV.
        preemptions_available: Whether the preemption counter was collected at all.
    """

    counter_source: str
    counter_period_s: float
    counter_reads: int
    counter_torn: int
    counter_unknown_records: int
    preemptions_available: bool


class CounterSource(ABC):
    """Interface to the counter series of one run, whatever stored them."""

    @abstractmethod
    def named(self, metric: str) -> tuple[WalSeries, ...]:
        """Return every series carrying ``metric`` as its metric name."""

    @abstractmethod
    def coverage(self) -> CounterCoverage:
        """Return the completeness evidence of this source."""

    def single(self, metric: str) -> WalSeries | None:
        """Return the only series named ``metric``, or ``None`` when it was never collected.

        Raises:
            AssertionError: If the metric has more than one label set, which would make a
                single-engine reading of it ambiguous.
        """
        matches = self.named(metric)
        assert len(matches) <= 1, f"{metric} has {len(matches)} label sets; expected at most one"
        return matches[0] if matches else None

    def labelled(self, metric: str, label: str, value: str) -> WalSeries | None:
        """Return the only series of ``metric`` whose ``label`` equals ``value``."""
        matches = tuple(series for series in self.named(metric) if series.labels.get(label) == value)
        assert len(matches) <= 1, f"{metric}{{{label}={value!r}}} has {len(matches)} label sets"
        return matches[0] if matches else None

    def _period(self) -> float:
        """Return the median spacing of the preemption counter's samples."""
        series = self.single(PREEMPTIONS)
        if series is None or len(series.samples) < 2:
            return math.nan
        times = [sample.timestamp for sample in series.samples]
        return statistics.median((later - earlier).total_seconds() for earlier, later in zip(times, times[1:], strict=False))


@dataclass(frozen=True)
class WalCounterSource(CounterSource):
    """Counters decoded from the run's Prometheus WAL (5 s scrape period)."""

    wal: WalData

    def named(self, metric: str) -> tuple[WalSeries, ...]:
        """Return every WAL series named ``metric``."""
        return self.wal.named(metric)

    def coverage(self) -> CounterCoverage:
        """Return the WAL read's completeness evidence."""
        return CounterCoverage(
            counter_source=SOURCE_WAL,
            counter_period_s=self._period(),
            counter_reads=self.wal.segments_read,
            counter_torn=self.wal.truncated_segments,
            counter_unknown_records=self.wal.unknown_records,
            preemptions_available=self.single(PREEMPTIONS) is not None,
        )


@dataclass(frozen=True)
class CsvCounterSource(CounterSource):
    """Counters read from the 1 s scraper CSV.

    Attributes:
        series: One series per metric name and label set, samples in time order.
        scrapes: Distinct scrape timestamps in the CSV.
    """

    series: tuple[WalSeries, ...]
    scrapes: int

    @classmethod
    def from_long_frame(cls, frame: pd.DataFrame) -> CsvCounterSource:
        """Build series from the long CSV (``timestamp, metric_name, value, labels_json``).

        Args:
            frame: The scraper CSV with ``timestamp`` parsed to naive local datetimes,
                the clock the WAL decoder also uses.

        Returns:
            The CSV as counter series.
        """
        wanted = frame[frame["metric_name"].isin(COUNTER_METRICS)]
        series = tuple(
            WalSeries(
                labels={"__name__": str(name), **json.loads(str(labels))},
                samples=tuple(
                    Sample(timestamp.to_pydatetime(), float(value))
                    for timestamp, value in zip(group["timestamp"], group["value"], strict=True)
                ),
            )
            for (name, labels), group in wanted.sort_values("timestamp").groupby(["metric_name", "labels_json"], sort=True)
        )
        return cls(series=series, scrapes=int(frame["timestamp"].nunique()))

    def named(self, metric: str) -> tuple[WalSeries, ...]:
        """Return every CSV series named ``metric``."""
        return tuple(series for series in self.series if series.name == metric)

    def coverage(self) -> CounterCoverage:
        """Return the CSV's completeness evidence."""
        return CounterCoverage(
            counter_source=SOURCE_CSV,
            counter_period_s=self._period(),
            counter_reads=self.scrapes,
            counter_torn=0,
            counter_unknown_records=0,
            preemptions_available=self.single(PREEMPTIONS) is not None,
        )


class CounterSourceSelector(ABC):
    """Strategy choosing the counter source of one run."""

    @abstractmethod
    def open(self, run_dir: Path, vllm_long: pd.DataFrame) -> CounterSource:
        """Return the counter source of the run.

        Args:
            run_dir: The repetition directory.
            vllm_long: The run's scraper CSV, already read with ``labels_json``.

        Returns:
            The chosen source.
        """


def csv_has_counters(vllm_long: pd.DataFrame) -> bool:
    """Return whether the scraper CSV was collected with the extended allowlist."""
    present = set(vllm_long["metric_name"].unique())
    return all(metric in present for metric in CSV_REQUIRED_COUNTERS)


@dataclass(frozen=True)
class WalCounterSelector(CounterSourceSelector):
    """Always read the Prometheus WAL; reproduces results computed before the CSV had counters."""

    def open(self, run_dir: Path, vllm_long: pd.DataFrame) -> CounterSource:
        """Decode the run's WAL."""
        return WalCounterSource(read_wal(wal_dir(run_dir), COUNTER_METRICS))


@dataclass(frozen=True)
class CsvCounterSelector(CounterSourceSelector):
    """Always read the scraper CSV; fails on runs collected before it held counters."""

    def open(self, run_dir: Path, vllm_long: pd.DataFrame) -> CounterSource:
        """Read the counters from the scraper CSV."""
        assert csv_has_counters(vllm_long), f"{run_dir}: vllm_metrics.csv lacks the counters {list(CSV_REQUIRED_COUNTERS)}"
        return CsvCounterSource.from_long_frame(vllm_long)


@dataclass(frozen=True)
class AutoCounterSelector(CounterSourceSelector):
    """Prefer the 1 s CSV; fall back to the 5 s WAL for runs collected before it held counters."""

    def open(self, run_dir: Path, vllm_long: pd.DataFrame) -> CounterSource:
        """Return the CSV source when it carries the counters, else the WAL source."""
        if csv_has_counters(vllm_long):
            return CsvCounterSource.from_long_frame(vllm_long)
        assert wal_dir(run_dir).is_dir(), f"{run_dir}: neither vllm_metrics.csv nor a Prometheus WAL holds the counters"
        return WalCounterSource(read_wal(wal_dir(run_dir), COUNTER_METRICS))

