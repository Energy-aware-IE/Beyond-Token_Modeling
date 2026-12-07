"""vLLM's per-interval MFU details from a run's vLLM log (``VLLM_DEBUG_MFU_METRICS=1``).

With ``--enable-mfu-metrics`` and ``VLLM_DEBUG_MFU_METRICS=1`` vLLM v0.26 logs, every stats interval
(``VLLM_LOG_STATS_INTERVAL``, 10 s), a DEBUG block from logger ``vllm.v1.metrics.perf``
(``PerfMetricsDebugLogging.log``)::

    DEBUG 11-16 22:03:12 [perf.py:1458] (APIServer pid=1) MFU details: {
    DEBUG 11-16 22:03:12 [perf.py:1458]   "prefill_reqs": 12,
    ...
    DEBUG 11-16 22:03:12 [perf.py:1458] }

Its ``context_breakdown`` sums, over the interval's engine steps and scheduled requests, the
model-independent quantities ``ExecutionContext`` collects (``v1/metrics/perf.py``): prefill and
decode requests, tokens (prefill tokens include tokens recomputed after a preemption; prefix-cache
hits only enter the context length), context lengths and token x context products, plus the
number of engine steps (``num_batches``). The FLOP / byte breakdowns that follow use vLLM's
per-architecture formulas, which do not model Gemma 4's sliding window or Qwen 3.5's linear-
attention layers; the context breakdown does not depend on them.

The study config routes only this logger to DEBUG (``assets/templates/vllm_logging_mfu_debug.json``
through ``VLLM_LOGGING_CONFIG_PATH``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

# Header of every line vLLM's NewLineFormatter writes for the perf logger. vLLM may put a process
# prefix such as ``(APIServer pid=123)`` before it, so the header is searched, not anchored.
LINE = re.compile(r"DEBUG (?P<stamp>\d\d-\d\d \d\d:\d\d:\d\d) \[perf\.py:(?P<line>\d+)\] (?P<body>.*)$")
START = "MFU details: "
CONTEXT_KEYS = (
    "num_prefill_requests",
    "prefill_num_tokens",
    "prefill_context_len",
    "prefill_token_context_product",
    "num_decode_requests",
    "decode_num_tokens",
    "decode_context_len",
    "decode_token_context_product",
)


@dataclass(frozen=True)
class MfuInterval:
    """One logged stats interval: its log time (``MM-DD HH:MM:SS``), steps and context breakdown."""

    stamp: str
    num_batches: int
    context: dict[str, int]

    def __post_init__(self) -> None:
        """Fail on a block without the expected context fields."""
        missing = [key for key in CONTEXT_KEYS if key not in self.context]
        assert not missing, f"MFU details at {self.stamp} lack {missing}"
        assert self.num_batches >= 0, f"MFU details at {self.stamp}: negative num_batches"


def _blocks(lines: Sequence[str]) -> Iterator[tuple[str, str]]:
    """Yield (time stamp, JSON text) of every MFU-details block, joined over its log lines."""
    stamp, parts, source = "", [], ""
    for raw in lines:
        match = LINE.search(raw.rstrip("\n"))
        if match is None:
            continue
        body = match["body"]
        if START in body:
            # A new block; an unfinished previous one is reported by json.loads below.
            if parts:
                yield stamp, "".join(parts)
            stamp, source, parts = match["stamp"], match["line"], [body.split(START, 1)[1]]
        elif parts and match["line"] == source:
            parts.append(body)
        if parts and _balanced("".join(parts)):
            yield stamp, "".join(parts)
            parts = []
    assert not parts, f"unfinished MFU-details block at {stamp}"


def _balanced(text: str) -> bool:
    """Return whether a JSON object text has closed all its braces."""
    return text.count("{") > 0 and text.count("{") == text.count("}")


def parse_mfu_details(lines: Sequence[str]) -> list[MfuInterval]:
    """Return the MFU-details intervals of vLLM log lines, in log order."""
    intervals = []
    for stamp, text in _blocks(lines):
        payload = json.loads(text)
        intervals.append(MfuInterval(stamp, int(payload["num_batches"]),
                                     {key: int(value) for key, value in payload["context_breakdown"].items()}))
    return intervals


def read_mfu_details(rep_dir: Path) -> list[MfuInterval]:
    """Return the MFU-details intervals of a repetition's vLLM logs (``logs/services/vllm_*.log``)."""
    lines = [line for path in sorted((rep_dir / "logs" / "services").glob("vllm_*.log"))
             for line in path.read_text(errors="replace").splitlines()]
    return parse_mfu_details(lines)


def total_context(intervals: Sequence[MfuInterval]) -> dict[str, int]:
    """Return the context breakdown summed over intervals, with the engine-step count."""
    total = {key: sum(interval.context[key] for interval in intervals) for key in CONTEXT_KEYS}
    return {**total, "num_batches": sum(interval.num_batches for interval in intervals)}
