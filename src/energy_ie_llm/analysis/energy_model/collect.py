"""Read measurement windows from study run directories and filter them.

Layout read (per finished repetition ``<runs_root>/<study>/<cell>/rep<k>/``):
    done.marker                                   the repetition finished.
    artifacts/server_config.json                  design: model, format, serving, KV, GPUs.
    artifacts/telemetry/telemetry_<prompt>.json   list of request-group windows of one prompt style.
    artifacts/vllm_metrics.csv, gpu_metrics.csv   vLLM counters and DCGM samples (serving_metrics.py).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.energy_model.cached_share import (
    CACHED_SHARE_USED,
    CachedShareRule,
    ExactDonorInnerRule,
)
from energy_ie_llm.analysis.energy_model.schema import (
    BACKEND,
    CLIENT_S,
    CONSTRAINT,
    COUNTER_GEN_RATIO,
    COUNTER_PROMPT_RATIO,
    COUNTER_TOLERANCE,
    COUNTERS_EXACT,
    DECODING,
    ENERGY_J,
    IDLE_S,
    N_GEN_TOKENS,
    N_PROMPT_COMPUTED,
    N_PROMPT_TOKENS,
    NO_CONSTRAINT,
    POWER_W,
    TIME_S,
    Window,
)
from energy_ie_llm.analysis.energy_model.serving_metrics import (
    NoServingMetrics,
    ServingMetricsReader,
    WindowSpan,
)

DONE_MARKER = "done.marker"
SERVER_CONFIG = "artifacts/server_config.json"
# Same pattern as the other telemetry readers (run_telemetry/windows.py, anomaly/telemetry.py).
TELEMETRY_GLOB = "artifacts/telemetry/telemetry_prompt*.json"
TELEMETRY_PREFIX = "telemetry_"
# Group label of single-group tasks (EE, RE), which write no language.
SINGLE_GROUP = "all"


@dataclass(frozen=True)
class StudySelection:
    """One study and, optionally, the tasks taken from it (all tasks when empty)."""

    study: str
    tasks: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> StudySelection:
        """Parse ``STUDY`` or ``STUDY:task1,task2``."""
        study, _, tasks = text.partition(":")
        assert study, f"empty study in {text!r}"
        return cls(study, tuple(task for task in tasks.split(",") if task))

    def takes(self, task: str) -> bool:
        """Return whether windows of ``task`` are taken from this study."""
        return not self.tasks or task in self.tasks


class WindowFilter(ABC):
    """Interface: decide which windows enter the model."""

    @abstractmethod
    def keep(self, window: Window) -> bool:
        """Return whether the window is kept."""


@dataclass(frozen=True)
class UnquantisedBf16Filter(WindowFilter):
    """Keep BF16 weights (no compression scheme) with a bf16 KV cache: the non-quantised scope."""

    kv_dtype: str = "bfloat16"

    def keep(self, window: Window) -> bool:
        """Return whether the window has no weight scheme and the bf16 KV cache."""
        return window.scheme == "none" and window.kv_dtype == self.kv_dtype


def _prompt_label(path: Path) -> str:
    """Return the prompt/format label of a telemetry file (``telemetry_promptp6_v1_yaml.json``)."""
    return path.stem.removeprefix(TELEMETRY_PREFIX)


def task_of(cell: str) -> str:
    """Return the task of a cell (first ``__`` field of its name)."""
    return cell.split("__")[0]


def _gauge(group: Mapping[str, object], key: str) -> float:
    """Return a vLLM gauge mean of a window, NaN when absent or null."""
    value = group.get(key)
    return float("nan") if value is None else float(value)


def _window(config: Mapping[str, object], study: str, cell: str, prompt: str, group: Mapping[str, object]) -> Window:
    """Build one window record from the server config and one telemetry request group."""
    corrected = group["corrected_energy"]
    assert corrected.get("ok") is True, f"{cell} rep{config['repetition_index']} {prompt}: corrected energy not ok"
    decoding = config["decoding"]
    return Window(
        study=study,
        cell=cell,
        repetition=int(config["repetition_index"]),
        prompt=prompt,
        group=str(group.get("language") or SINGLE_GROUP),
        task=task_of(cell),
        model=str(config["model"]),
        file_type=str(decoding["file_type"]),
        constraint=str(decoding["constraint"]),
        backend=str(decoding["backend"]),
        kv_dtype=str(config["kv_cache_dtype"]),
        scheme=str(config.get("scheme", "none")),
        max_num_seqs=int(config["max_num_seqs"]),
        max_num_batched_tokens=int(config["max_num_batched_tokens"]),
        n_gpus=int(config["number_of_allocated_gpus"]),
        node=str(config["node"]),
        # Snapshots without the field predate the client-protocol fix (docs/client_protocol_fix_impact.md).
        client_protocol="post" if config.get("client_protocol") else "pre",
        n_requests=int(group["n_requests"]),
        n_prompt_tokens=float(group["prompt_tokens"]),
        n_gen_tokens=float(group["generation_tokens"]),
        energy_j=float(corrected["energy_corrected"]),
        time_s=float(corrected["latency_corrected"]),
        cap_hits=int(group.get("cap_hit_count", 0)),
        running_mean=_gauge(group, "vllm_num_requests_running_mean"),
        waiting_mean=_gauge(group, "vllm_num_requests_waiting_mean"),
        kv_usage_mean=_gauge(group, "vllm_kv_cache_usage_perc_mean"),
        running_max=_gauge(group, "vllm_num_requests_running_max"),
        kv_usage_max=_gauge(group, "vllm_kv_cache_usage_perc_max"),
        client_s=(datetime.fromisoformat(str(group["t_end"])) - datetime.fromisoformat(str(group["t_start"]))).total_seconds(),
        ttft_mean_s=_gauge(group, "ttft_mean"),
        tpot_s=_gauge(group, "request_time_per_output_token_s"),
        e2e_latency_mean_s=_gauge(group, "e2e_latency_mean"),
        client_start=str(group["t_start"]),
        client_end=str(group["t_end"]),
        active_start=str(corrected["t_start"]),
        active_end=str(corrected["t_end"]),
    )


def _span(window: Window) -> WindowSpan:
    """Return the client window and active span of a window record."""
    return WindowSpan(
        client_start=datetime.fromisoformat(window.client_start),
        client_end=datetime.fromisoformat(window.client_end),
        active_start=datetime.fromisoformat(window.active_start),
        active_end=datetime.fromisoformat(window.active_end),
    )


def repetition_windows(rep_dir: Path, study: str) -> list[Window]:
    """Return every window of one finished repetition (empty when it is unfinished)."""
    if not (rep_dir / DONE_MARKER).exists():
        return []
    config = json.loads((rep_dir / SERVER_CONFIG).read_text())
    cell = rep_dir.parent.name
    files = sorted(rep_dir.glob(TELEMETRY_GLOB))
    assert files, f"{rep_dir}: finished but no telemetry"
    windows = []
    # One telemetry file per prompt style; each holds the windows of its request groups.
    for path in files:
        groups = json.loads(path.read_text())
        assert isinstance(groups, list) and groups, f"{path}: expected a non-empty list of windows"
        windows.extend(_window(config, study, cell, _prompt_label(path), group) for group in groups)
    return windows


def repetition_rows(rep_dir: Path, study: str, keep: WindowFilter, reader: ServingMetricsReader) -> list[dict[str, object]]:
    """Return the kept windows of one repetition merged with their serving metrics."""
    windows = [window for window in repetition_windows(rep_dir, study) if keep.keep(window)]
    if not windows:
        return []
    metrics = reader.read(rep_dir, [_span(window) for window in windows])
    assert len(metrics) == len(windows), f"{rep_dir}: {len(metrics)} metric records for {len(windows)} windows"
    return [{**asdict(window), **asdict(record)} for window, record in zip(windows, metrics, strict=True)]


def add_derived(table: pd.DataFrame, share_rule: CachedShareRule | None = None) -> pd.DataFrame:
    """Add power, decoding backend, idle time, counter cross-checks and computed prompt tokens.

    The cached share of each window is chosen by ``share_rule`` (default: exact bracket, else a
    donor of the same LLM/task/prompt/language, else the in-window share), so the computed prompt
    tokens never use a share contaminated by the next request group.
    """
    rule = share_rule or ExactDonorInnerRule()
    checked = table.assign(
        **{
            POWER_W: table[ENERGY_J] / table[TIME_S],
            DECODING: table[BACKEND].where(table[CONSTRAINT] != NO_CONSTRAINT, NO_CONSTRAINT),
            IDLE_S: table[CLIENT_S] - table[TIME_S],
            COUNTER_PROMPT_RATIO: table["prompt_tokens_counter"] / table[N_PROMPT_TOKENS],
            COUNTER_GEN_RATIO: table["gen_tokens_counter"] / table[N_GEN_TOKENS],
        }
    ).pipe(_flag_exact_counters)
    resolved = rule.resolve(checked)
    # The share is a ratio over the window's own requests, applied to its telemetry token count.
    return resolved.assign(**{N_PROMPT_COMPUTED: resolved[N_PROMPT_TOKENS] * (1.0 - resolved[CACHED_SHARE_USED])})


def _flag_exact_counters(table: pd.DataFrame) -> pd.DataFrame:
    """Flag windows whose counter bracket saw exactly their own requests.

    On short windows the next request group can start before the next 1 s scrape, so the
    bracket also counts its first tokens (ratio > 1); such windows keep their telemetry tokens
    but their counter-derived columns (cached share, preemptions) are less exact.
    """
    exact = ((table[COUNTER_PROMPT_RATIO] - 1).abs() <= COUNTER_TOLERANCE) & (
        (table[COUNTER_GEN_RATIO] - 1).abs() <= COUNTER_TOLERANCE
    )
    return table.assign(**{COUNTERS_EXACT: exact})


def collect_windows(
    runs_root: Path,
    selections: Sequence[StudySelection],
    keep: WindowFilter,
    reader: ServingMetricsReader | None = None,
) -> pd.DataFrame:
    """Return one row per kept window of the selected studies, with serving metrics and derived columns.

    Args:
        runs_root: ``<data root>/outputs/runs``.
        selections: Studies and the tasks taken from each.
        keep: Window filter strategy.
        reader: Serving-metrics strategy (vLLM counters, DCGM); ``None`` reads none (all NaN).

    Returns:
        Window table (see ``add_derived`` for the derived columns).
    """
    reader = reader or NoServingMetrics()
    rows = []
    for selection in selections:
        study_dir = runs_root / selection.study
        assert study_dir.is_dir(), f"study not found: {study_dir}"
        for rep_dir in sorted(study_dir.glob("*__*/rep*")):
            # The task is the first field of the cell name; skip cells of tasks not taken.
            if not selection.takes(task_of(rep_dir.parent.name)):
                continue
            rows.extend(repetition_rows(rep_dir, selection.study, keep, reader))
    assert rows, "no window selected"
    return add_derived(pd.DataFrame(rows))
