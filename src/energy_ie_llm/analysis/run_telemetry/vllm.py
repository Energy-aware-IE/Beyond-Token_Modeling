"""The vLLM side of a run: scheduler gauges from the 1 s scraper CSV and the served config.

``vllm:num_requests_waiting`` is the *total* backlog: vLLM v1 exports it as the plain
``waiting`` queue plus ``skipped_waiting`` (``v1/metrics/loggers.py``). A structured-output request waits in
``skipped_waiting`` (``reason="deferred"``) until first admitted, whatever blocks it
(``v1/core/sched/scheduler.py``, ``_enqueue_waiting_request``); only after a preemption
does it rejoin plain ``waiting``. The split by reason is therefore a format indicator, not
a capacity signal.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.run_telemetry.counters import CACHE_CONFIG, CounterSource

RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
KV_USAGE = "vllm:kv_cache_usage_perc"
GAUGE_COLUMNS = (RUNNING, WAITING, KV_USAGE)
VLLM_CSV_COLUMNS = ["timestamp", "metric_name", "value", "labels_json"]


@dataclass(frozen=True)
class ServingConfig:
    """Capacity the engine was given, as served rather than as requested.

    ``kv_cache_size_tokens`` is the authoritative capacity: vLLM sums ``num_gpu_blocks``
    across data-parallel engines and may enlarge ``block_size`` for hybrid models, so
    ``num_gpu_blocks * block_size`` is not always the token capacity. It is
    ``max_concurrency * max_model_len`` (v0.26 ``kv_cache_utils``): capacity in
    max-length requests, which for sliding-window models such as Gemma is not the raw
    number of token slots.
    """

    node: str
    tensor_parallel_size: int
    attention_backend: str
    max_num_seqs: int
    max_num_batched_tokens: int
    max_model_len: int
    kv_cache_dtype: str
    kv_cache_size_tokens: float
    num_gpu_blocks: float
    block_size: float


def read_vllm_long(path: Path) -> pd.DataFrame:
    """Read the 1 s vLLM scraper CSV once, for the gauges and the counter source alike.

    Args:
        path: ``<run>/artifacts/vllm_metrics.csv``.

    Returns:
        The long CSV with ``timestamp`` parsed to naive local datetimes.
    """
    assert path.exists(), f"vLLM gauge CSV not found: {path}"
    return pd.read_csv(path, usecols=VLLM_CSV_COLUMNS, parse_dates=["timestamp"])


def read_gauges(long: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Pivot the three scheduler gauges of the scraper CSV into a timestamp-indexed frame.

    Args:
        long: The scraper CSV from ``read_vllm_long``.
        path: Where it was read from, for error messages.

    Returns:
        Frame indexed by naive local timestamp with one column per gauge.
    """
    gauges = long[long["metric_name"].isin(GAUGE_COLUMNS)]
    # One value per gauge per scrape; a second engine or model would silently be collapsed.
    duplicated = gauges.duplicated(subset=["timestamp", "metric_name"]).sum()
    assert not duplicated, f"{path} has {duplicated} duplicate gauge samples; is this a multi-engine run?"
    wide = gauges.pivot(index="timestamp", columns="metric_name", values="value")
    missing = [column for column in GAUGE_COLUMNS if column not in wide.columns]
    assert not missing, f"{path} lacks the gauges {missing}"
    # A scrape cut mid-write leaves a row with only some of the three gauges; it cannot be summarised.
    frame = wide[list(GAUGE_COLUMNS)].dropna().sort_index()
    # Every downstream comparison treats KV usage as a fraction; a percent-valued gauge must fail loudly.
    assert frame[KV_USAGE].between(0.0, 1.0).all(), f"{path}: {KV_USAGE} is not a fraction in [0, 1]"
    return frame


def read_serving_config(artifacts: Path, counters: CounterSource) -> ServingConfig:
    """Read the run's capacity, taking KV capacity from the counters' ``cache_config_info``.

    Args:
        artifacts: ``<run>/artifacts``, holding ``server_config.json`` and the
            ``attention_backend.json`` that records which backend actually served.
        counters: The run's counter source.

    Returns:
        The serving capacity of the run.
    """
    path = artifacts / "server_config.json"
    assert path.exists(), f"server config not found: {path}"
    config = json.loads(path.read_text())
    cache = counters.single(CACHE_CONFIG)
    labels: Mapping[str, str] = cache.labels if cache is not None else {}
    return ServingConfig(
        node=str(config["node"]),
        tensor_parallel_size=int(config["tensor_parallel_size"]),
        attention_backend=attention_backend(artifacts / "attention_backend.json"),
        max_num_seqs=int(config["max_num_seqs"]),
        max_num_batched_tokens=int(config["max_num_batched_tokens"]),
        max_model_len=int(config["max_model_len"]),
        kv_cache_dtype=str(config.get("kv_cache_dtype", labels.get("cache_dtype", ""))),
        kv_cache_size_tokens=_number(labels.get("kv_cache_size_tokens")),
        num_gpu_blocks=_number(labels.get("num_gpu_blocks")),
        block_size=_number(labels.get("block_size")),
    )


def attention_backend(path: Path) -> str:
    """Return the backend that actually served the run, joined when layers differ.

    The KV-cache format is aliased with the backend for some models (see
    ``docs/attention_backend_selection.md``), so any FP8-KV contrast needs this column.
    ``server_config.json`` records only the pre-launch decision, so the observed backend
    comes from ``attention_backend.json``; runs materialized before it existed report "".

    Args:
        path: ``<run>/artifacts/attention_backend.json``.

    Returns:
        The selected backend names joined by ``+``, or "" when the artifact is absent.
    """
    if not path.exists():
        return ""
    observed = json.loads(path.read_text()).get("observed")
    selected = observed.get("selected") if isinstance(observed, Mapping) else None
    assert selected is None or isinstance(selected, list), f"unexpected observed.selected in {path}"
    return "+".join(str(entry) for entry in selected) if selected else ""


def _number(raw: str | None) -> float:
    """Return a Prometheus info label as a number, or NaN when absent or unset."""
    if raw is None or raw == "None":
        return math.nan
    return float(raw)
