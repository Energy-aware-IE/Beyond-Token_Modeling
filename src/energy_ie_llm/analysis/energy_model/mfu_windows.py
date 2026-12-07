"""Per-window sums of vLLM's MFU details (B2_mfu_* studies): recomputed prefill, KV reads, engine steps.

vLLM logs the MFU details every stats interval (10 s) with the log time ``MM-DD HH:MM:SS``
(``analysis.run_telemetry.mfu_log``). A block logged at ``t_k`` sums the engine steps since the
previous block, so it covers ``(t_{k-1}, t_k]`` (the first block: the 10 s before it). A window
``[active_start, active_end]`` (local time of the same node, from the run's telemetry) gets the share
of every block that falls inside it. Work is not uniform within a 10 s block (prefill comes in bursts
at the start of a request group, and EE / MasakhaNER windows last ~15 s), so the share follows the
run's 1 s vLLM counters (``ActivityProfile``): prefill fields by the increase of computed prompt tokens
(prompt − cached), decode fields and engine steps by the increase of generated tokens, each within
the block; a block without such increase falls back to its time overlap. Columns (prefix ``mfu_``):

* ``mfu_prefill_tokens``: tokens computed in prefill, recomputed tokens after a preemption included
  (prefix-cache hits excluded);
* ``mfu_prefill_context`` / ``mfu_prefill_token_context``: context lengths and token x context of prefill
  chunks (attention work of prefill);
* ``mfu_decode_tokens`` / ``mfu_decode_context``: decode tokens and their context lengths (KV reads);
* ``mfu_decode_requests`` and ``mfu_steps``: decode request-steps and engine steps (realised batch
  = decode requests / steps; weight reads once per step);
* ``mfu_edge_share``: share of the window's prefill + decode tokens taken from blocks only partly
  inside it (the attribution uncertainty).

The log of the repetition's final attempt is read: ``logs/services/vllm_<job_id>.log`` with the
``job_id`` of ``artifacts/server_config.json``. The year comes from the window's own timestamps.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import CELL, GROUP, PROMPT, REPETITION, STUDY
from energy_ie_llm.analysis.run_telemetry.mfu_log import MfuInterval, parse_mfu_details

ACTIVE_START, ACTIVE_END = "active_start", "active_end"
RUN_KEY = (STUDY, CELL, REPETITION)
WINDOW_KEY = (*RUN_KEY, PROMPT, GROUP)
# vLLM's default VLLM_LOG_STATS_INTERVAL: the span of the first block of a log.
FIRST_BLOCK = timedelta(seconds=10)
# Context-breakdown fields -> window columns.
MFU_COLUMNS = {
    "prefill_num_tokens": "mfu_prefill_tokens",
    "prefill_context_len": "mfu_prefill_context",
    "prefill_token_context_product": "mfu_prefill_token_context",
    "decode_num_tokens": "mfu_decode_tokens",
    "decode_context_len": "mfu_decode_context",
    "num_decode_requests": "mfu_decode_requests",
}
MFU_STEPS = "mfu_steps"
MFU_EDGE_SHARE = "mfu_edge_share"
# Whether the repetition served with ``--enable-mfu-metrics`` (False: flag-off twin, no MFU sums).
MFU_SWITCH = "mfu_switch"
TOKEN_FIELDS = ("prefill_num_tokens", "decode_num_tokens")
# Which 1 s counter profile splits a block field: prefill work or decode work (steps follow decode).
PREFILL, DECODE = "prefill", "decode"
FIELD_KIND = {
    "prefill_num_tokens": PREFILL,
    "prefill_context_len": PREFILL,
    "prefill_token_context_product": PREFILL,
    "decode_num_tokens": DECODE,
    "decode_context_len": DECODE,
    "num_decode_requests": DECODE,
    "num_batches": DECODE,
}
PROMPT_COUNTER = "vllm:prompt_tokens_total"
CACHED_COUNTER = "vllm:prompt_tokens_cached_total"
GENERATION_COUNTER = "vllm:generation_tokens_total"


@dataclass(frozen=True)
class TimedBlock:
    """One MFU-details block with the time span it covers."""

    start: datetime
    end: datetime
    values: dict[str, float]


@dataclass(frozen=True, eq=False)
class ActivityProfile:
    """Increases of the run's 1 s vLLM counters: computed prompt tokens and generated tokens."""

    times: np.ndarray
    prefill: np.ndarray
    decode: np.ndarray

    def amount(self, kind: str, start: datetime, end: datetime) -> float:
        """Return the counter increase of ``kind`` in ``(start, end]``."""
        inside = (self.times > np.datetime64(start)) & (self.times <= np.datetime64(end))
        return float((self.prefill if kind == PREFILL else self.decode)[inside].sum())

    def share(self, kind: str, block: TimedBlock, start: datetime, end: datetime) -> float:
        """Return the share of a block's ``kind`` work inside ``[start, end]`` (time share if none)."""
        low, high = max(block.start, start), min(block.end, end)
        if high <= low:
            return 0.0
        total = self.amount(kind, block.start, block.end)
        # A block without counter increase (e.g. idle, or recompute only): split by time.
        return self.amount(kind, low, high) / total if total > 0 else _overlap(block, start, end)


def counter_profile(metrics_csv: Path) -> ActivityProfile:
    """Return the 1 s increases of computed prompt and generated tokens from ``vllm_metrics.csv``."""
    long = pd.read_csv(metrics_csv, usecols=["timestamp", "metric_name", "value"])
    long = long[long["metric_name"].isin([PROMPT_COUNTER, CACHED_COUNTER, GENERATION_COUNTER])]
    wide = long.pivot_table(index="timestamp", columns="metric_name", values="value", aggfunc="sum").sort_index()
    missing = sorted({PROMPT_COUNTER, CACHED_COUNTER, GENERATION_COUNTER} - set(wide.columns))
    assert not missing, f"{metrics_csv}: lacks {missing}"
    # Counters only grow; a negative step would be a restart, counted as no work.
    computed = (wide[PROMPT_COUNTER] - wide[CACHED_COUNTER]).diff().clip(lower=0).fillna(0)
    generated = wide[GENERATION_COUNTER].diff().clip(lower=0).fillna(0)
    times = pd.to_datetime(wide.index).to_numpy(dtype="datetime64[us]")
    return ActivityProfile(times, computed.to_numpy(float), generated.to_numpy(float))


class MfuLogReader(ABC):
    """Interface: the MFU-details blocks of one repetition, with absolute times."""

    @abstractmethod
    def switched_on(self, rep_dir: Path) -> bool:
        """Return whether the repetition served with the MFU accounting on."""

    @abstractmethod
    def read(self, rep_dir: Path, year: int) -> list[TimedBlock]:
        """Return the repetition's blocks in time order (only for a switched-on repetition)."""

    @abstractmethod
    def profile(self, rep_dir: Path) -> ActivityProfile:
        """Return the repetition's 1 s activity profile that splits blocks between windows."""


def _stamp(stamp: str, year: int) -> datetime:
    """Return the log time ``MM-DD HH:MM:SS`` of a block in ``year``."""
    return datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S")


def timed_blocks(intervals: Sequence[MfuInterval], year: int) -> list[TimedBlock]:
    """Return the blocks with their spans ``(previous log time, log time]``."""
    blocks, previous = [], None
    for interval in intervals:
        end = _stamp(interval.stamp, year)
        start = previous if previous is not None else end - FIRST_BLOCK
        assert end >= start, f"MFU details out of order at {interval.stamp}"
        values = {key: float(interval.context[key]) for key in MFU_COLUMNS}
        blocks.append(TimedBlock(start, end, {**values, "num_batches": float(interval.num_batches)}))
        previous = end
    return blocks


@dataclass(frozen=True)
class VllmLogMfuReader(MfuLogReader):
    """Read the MFU details from the vLLM log of the repetition's final attempt."""

    def switched_on(self, rep_dir: Path) -> bool:
        """Return ``enable_mfu_metrics`` of ``server_config.json`` (absent: off)."""
        server = json.loads((rep_dir / "artifacts" / "server_config.json").read_text())
        return server.get("enable_mfu_metrics") is True

    def read(self, rep_dir: Path, year: int) -> list[TimedBlock]:
        """Return the blocks of ``logs/services/vllm_<job_id>.log``."""
        server = json.loads((rep_dir / "artifacts" / "server_config.json").read_text())
        log = rep_dir / "logs" / "services" / f"vllm_{server['job_id']}.log"
        assert log.exists(), f"no vLLM log of the final attempt: {log}"
        intervals = parse_mfu_details(log.read_text(errors="replace").splitlines())
        assert intervals, f"{log}: no MFU details (switch off or logging config missing)"
        return timed_blocks(intervals, year)

    def profile(self, rep_dir: Path) -> ActivityProfile:
        """Return the counter profile of ``artifacts/vllm_metrics.csv``."""
        return counter_profile(rep_dir / "artifacts" / "vllm_metrics.csv")


def _overlap(block: TimedBlock, start: datetime, end: datetime) -> float:
    """Return the share of a block's span inside ``[start, end]`` (an instant block counts whole)."""
    span = (block.end - block.start).total_seconds()
    inside = (min(block.end, end) - max(block.start, start)).total_seconds()
    if span <= 0:
        return float(start <= block.end <= end)
    return float(np.clip(inside / span, 0.0, 1.0))


def window_sums(blocks: Sequence[TimedBlock], start: datetime, end: datetime,
                profile: ActivityProfile | None = None) -> dict[str, float]:
    """Return one window's MFU sums and its edge share (blocks shared with the outside).

    With a profile, each field of a block is split by its kind's 1 s counter increase; without one,
    by time overlap.
    """
    assert end > start, f"empty window {start} .. {end}"
    sums = dict.fromkeys([*MFU_COLUMNS.values(), MFU_STEPS], 0.0)
    tokens, edge = 0.0, 0.0
    for block in blocks:
        if block.end <= start or block.start >= end:
            continue
        shares = {kind: (profile.share(kind, block, start, end) if profile else _overlap(block, start, end))
                  for kind in (PREFILL, DECODE)}
        for key, column in MFU_COLUMNS.items():
            sums[column] += shares[FIELD_KIND[key]] * block.values[key]
        sums[MFU_STEPS] += shares[DECODE] * block.values["num_batches"]
        for key in TOKEN_FIELDS:
            part = shares[FIELD_KIND[key]] * block.values[key]
            tokens += part
            edge += part if shares[FIELD_KIND[key]] < 1.0 else 0.0
    sums[MFU_EDGE_SHARE] = edge / tokens if tokens > 0 else float("nan")
    return sums


@dataclass(frozen=True)
class RunWindows:
    """The windows of one repetition: its directory and the window keys with their spans."""

    rep_dir: Path
    keys: tuple[tuple[object, ...], ...]
    spans: tuple[tuple[datetime, datetime], ...]


def _run_sums(run: RunWindows, reader: MfuLogReader) -> list[dict[str, object]]:
    """Return the MFU sums of every window of one repetition (NaN for a switched-off one)."""
    switched = reader.switched_on(run.rep_dir)
    blocks = reader.read(run.rep_dir, run.spans[0][0].year) if switched else []
    profile = reader.profile(run.rep_dir) if switched else None
    empty = dict.fromkeys([*MFU_COLUMNS.values(), MFU_STEPS, MFU_EDGE_SHARE], float("nan"))
    return [
        {**dict(zip(WINDOW_KEY, key, strict=True)), MFU_SWITCH: switched,
         **(window_sums(blocks, start, end, profile) if switched else empty)}
        for key, (start, end) in zip(run.keys, run.spans, strict=True)
    ]


def run_windows(windows: pd.DataFrame, runs_root: Path) -> list[RunWindows]:
    """Group the windows by repetition with their active spans."""
    runs = []
    for (study, cell, repetition), part in windows.groupby(list(RUN_KEY), sort=True):
        spans = tuple(
            (datetime.fromisoformat(str(start)), datetime.fromisoformat(str(end)))
            for start, end in zip(part[ACTIVE_START], part[ACTIVE_END], strict=True)
        )
        keys = tuple(tuple(row) for row in part[list(WINDOW_KEY)].itertuples(index=False))
        runs.append(RunWindows(runs_root / str(study) / str(cell) / f"rep{int(repetition)}", keys, spans))
    return runs


def add_mfu_sums(windows: pd.DataFrame, runs_root: Path, reader: MfuLogReader, workers: int = 8) -> pd.DataFrame:
    """Return the windows with the ``mfu_*`` columns (repetitions read in parallel)."""
    runs = run_windows(windows, runs_root)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_run_sums, runs, [reader] * len(runs)))
    sums = pd.DataFrame([row for part in parts for row in part])
    merged = windows.merge(sums, on=list(WINDOW_KEY), how="left", validate="one_to_one")
    assert len(merged) == len(windows) and merged[MFU_SWITCH].notna().all(), "a window was not read"
    switched = merged[MFU_SWITCH].astype(bool)
    assert merged.loc[switched, MFU_STEPS].notna().all(), "a switched-on window has no MFU sums"
    merged.index = windows.index
    return merged
