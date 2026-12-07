"""Per-window serving metrics from the vLLM counters and the DCGM samples of a repetition.

These are the variables of the target equation (prefix cache, preemptions, parallelism, KV) and of
the mechanism questions (GPU regime, power cap):

* **vLLM counters** (``vllm_metrics.csv``, or the Prometheus WAL for older runs), as the growth
  between the last sample at or before the window start and the first at or after its end.
  Counters are flat between request groups, so this bracket is exact; it is cross-checked by
  ``counter_prompt_ratio`` / ``counter_gen_ratio`` (counter growth over the telemetry's own
  token counts, 1.0 when both see the same requests).
* **DCGM** (``gpu_metrics.csv``, 100 ms) over the window's active span (the corrected-energy
  interval): SM, DRAM and tensor-pipe activity, SM clock, and the share of time each GPU was
  held back by its power limit.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.run_telemetry.activity import (
    DRAM_ACTIVE,
    POWER_VIOLATION,
    SM_ACTIVE,
    SM_CLOCK,
    TENSOR_ACTIVE,
    read_gpu_activity,
)
from energy_ie_llm.analysis.run_telemetry.counters import (
    GENERATION_TOKENS,
    ITERATION_TOKENS_COUNT,
    PREEMPTIONS,
    PREFIX_CACHE_HITS,
    PREFIX_CACHE_QUERIES,
    PROMPT_TOKENS,
    PROMPT_TOKENS_CACHED,
    AutoCounterSelector,
    CounterSource,
    CounterSourceSelector,
)
from energy_ie_llm.analysis.run_telemetry.increments import counter_increase
from energy_ie_llm.analysis.run_telemetry.vllm import read_vllm_long

# DCGM power-violation counter unit (nanoseconds of throttled time, cumulative per GPU).
NS_PER_S = 1e9


@dataclass(frozen=True)
class WindowSpan:
    """The two intervals of one window: the client window (counters) and the active span (DCGM)."""

    client_start: datetime
    client_end: datetime
    active_start: datetime
    active_end: datetime


@dataclass(frozen=True)
class ServingMetrics:
    """Serving metrics of one window; NaN when the source is missing.

    Attributes:
        prompt_tokens_counter: Growth of ``vllm:prompt_tokens`` (cached tokens included).
        prompt_tokens_cached: Growth of ``vllm:prompt_tokens_cached``.
        gen_tokens_counter: Growth of ``vllm:generation_tokens``.
        cached_share: ``prompt_tokens_cached / prompt_tokens_counter`` (bracketed; exact only when
            the bracket saw just this window's requests, see ``counters_exact``).
        cached_share_inner: The same ratio from samples inside the client window only: never
            contaminated by the next group, but loses up to one scrape at each edge (fallback).
        preemptions: Growth of ``vllm:num_preemptions`` (vLLM counts a lower bound).
        engine_steps: Engine steps that produced output (``iteration_tokens`` histogram count).
        prefix_hit_rate: Prefix-cache hit tokens over queried tokens (diagnostic only: a request
            blocked on KV is looked up again every step).
        sm_active: Mean SM activity over GPUs and samples of the active span.
        dram_active: Mean DRAM activity.
        tensor_active: Mean tensor-pipe activity.
        sm_clock_mhz: Mean SM clock.
        power_cap_share: Throttled time over span time, mean over GPUs.
    """

    prompt_tokens_counter: float = math.nan
    prompt_tokens_cached: float = math.nan
    gen_tokens_counter: float = math.nan
    cached_share: float = math.nan
    cached_share_inner: float = math.nan
    preemptions: float = math.nan
    engine_steps: float = math.nan
    prefix_hit_rate: float = math.nan
    sm_active: float = math.nan
    dram_active: float = math.nan
    tensor_active: float = math.nan
    sm_clock_mhz: float = math.nan
    power_cap_share: float = math.nan


class ServingMetricsReader(ABC):
    """Interface: serving metrics of every window of one repetition."""

    @abstractmethod
    def read(self, rep_dir: Path, spans: Sequence[WindowSpan]) -> list[ServingMetrics]:
        """Return one record per span, in order."""


@dataclass(frozen=True)
class NoServingMetrics(ServingMetricsReader):
    """Skip the counter and DCGM files (all NaN): fast collection, tests."""

    def read(self, rep_dir: Path, spans: Sequence[WindowSpan]) -> list[ServingMetrics]:
        """Return empty records."""
        return [ServingMetrics() for _ in spans]


def bracketed_increase(counters: CounterSource, metric: str, start: datetime, end: datetime) -> float:
    """Return a counter's growth from the last sample at/before ``start`` to the first at/after ``end``.

    Positive deltas are summed (a counter reset contributes its post-reset growth). NaN when the
    counter was never scraped or the window is not bracketed by samples.
    """
    series = counters.single(metric)
    if series is None:
        return math.nan
    samples = [sample for sample in series.samples if not math.isnan(sample.value)]
    before = [index for index, sample in enumerate(samples) if sample.timestamp <= start]
    after = [index for index, sample in enumerate(samples) if sample.timestamp >= end]
    if not before or not after:
        return math.nan
    chosen = samples[before[-1] : after[0] + 1]
    return float(sum(max(later.value - earlier.value, 0.0) for earlier, later in zip(chosen, chosen[1:], strict=False)))


def _ratio(numerator: float, denominator: float) -> float:
    """Return the ratio, NaN for a missing or non-positive denominator."""
    return numerator / denominator if denominator > 0 and not math.isnan(numerator) else math.nan


def _counter_metrics(counters: CounterSource, span: WindowSpan) -> dict[str, float]:
    """Return the counter fields of one window."""

    def grow(metric: str) -> float:
        return bracketed_increase(counters, metric, span.client_start, span.client_end)

    def inner(metric: str) -> float:
        return counter_increase(counters.single(metric), span.client_start, span.client_end).value

    prompt, cached = grow(PROMPT_TOKENS), grow(PROMPT_TOKENS_CACHED)
    assert math.isnan(prompt) or math.isnan(cached) or cached <= prompt, "cached prompt tokens exceed prompt tokens"
    return {
        "prompt_tokens_counter": prompt,
        "prompt_tokens_cached": cached,
        "gen_tokens_counter": grow(GENERATION_TOKENS),
        "cached_share": _ratio(cached, prompt),
        "cached_share_inner": _ratio(inner(PROMPT_TOKENS_CACHED), inner(PROMPT_TOKENS)),
        "preemptions": grow(PREEMPTIONS),
        "engine_steps": grow(ITERATION_TOKENS_COUNT),
        "prefix_hit_rate": _ratio(grow(PREFIX_CACHE_HITS), grow(PREFIX_CACHE_QUERIES)),
    }


def _power_cap_share(samples: pd.DataFrame, seconds: float) -> float:
    """Return throttled seconds over span seconds, averaged over GPUs."""
    if samples.empty or seconds <= 0 or samples[POWER_VIOLATION].isna().all():
        return math.nan
    throttled = samples.groupby("gpu")[POWER_VIOLATION].agg(lambda values: values.max() - values.min()) / NS_PER_S
    return float((throttled / seconds).mean())


def _dcgm_metrics(frame: pd.DataFrame, span: WindowSpan) -> dict[str, float]:
    """Return the DCGM means of one window's active span."""
    samples = frame.loc[span.active_start : span.active_end]  # type: ignore[misc]
    seconds = (span.active_end - span.active_start).total_seconds()
    means = {column: float(samples[column].mean()) if len(samples) else math.nan
             for column in (SM_ACTIVE, DRAM_ACTIVE, TENSOR_ACTIVE, SM_CLOCK)}
    return {
        "sm_active": means[SM_ACTIVE],
        "dram_active": means[DRAM_ACTIVE],
        "tensor_active": means[TENSOR_ACTIVE],
        "sm_clock_mhz": means[SM_CLOCK],
        "power_cap_share": _power_cap_share(samples, seconds),
    }


@dataclass(frozen=True)
class VllmDcgmMetrics(ServingMetricsReader):
    """Read the vLLM counters (CSV, else WAL) and the DCGM CSV of the repetition."""

    selector: CounterSourceSelector = field(default_factory=AutoCounterSelector)

    def read(self, rep_dir: Path, spans: Sequence[WindowSpan]) -> list[ServingMetrics]:
        """Return the counter and DCGM metrics of every span."""
        artifacts = rep_dir / "artifacts"
        counters = self.selector.open(rep_dir, read_vllm_long(artifacts / "vllm_metrics.csv"))
        dcgm = read_gpu_activity(artifacts / "gpu_metrics.csv").frame
        return [ServingMetrics(**_counter_metrics(counters, span), **_dcgm_metrics(dcgm, span)) for span in spans]
