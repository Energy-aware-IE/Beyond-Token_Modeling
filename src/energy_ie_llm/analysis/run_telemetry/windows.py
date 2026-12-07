"""Request groups of a run and the steady-state slice of each one.

A run serves one request group per ``(prompt style, language)`` pair, and every group
has its own ramp-up and drain: the gauges only describe the serving regime in between.
Each group's boundaries come from the per-group telemetry artifacts, which share the
naive local clock of ``vllm_metrics.csv`` and ``gpu_metrics.csv``.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.run_telemetry.vllm import RUNNING

TELEMETRY_GLOB = "telemetry/telemetry_prompt*.json"


@dataclass(frozen=True)
class RequestGroup:
    """One served request group, the interval it occupied and the shape of its workload.

    Attributes:
        prompt_style: Prompt style that served the group.
        language: Language of the group, empty for single-language tasks.
        start: First request submission.
        end: Last response.
        n_requests: Requests served in the group.
        cap_hit_count: Requests whose generation hit the ``max_new_tokens`` cap; a high
            share means the task budget, not the serving capacity, shaped the decode.
        prompt_tokens: Prompt tokens of the group's requests (NaN when not recorded).
        generation_tokens: Tokens generated for the group's requests (NaN when not recorded).
    """

    prompt_style: str
    language: str
    start: datetime
    end: datetime
    n_requests: float
    cap_hit_count: float
    prompt_tokens: float = math.nan
    generation_tokens: float = math.nan

    def __post_init__(self) -> None:
        """Reject an inverted interval, which would silently select no samples at all."""
        assert self.end >= self.start, f"request group ends before it starts: {self.start} -> {self.end}"

    @property
    def seconds(self) -> float:
        """Wall-clock duration of the group."""
        return (self.end - self.start).total_seconds()


def read_request_groups(artifacts_dir: Path) -> tuple[RequestGroup, ...]:
    """Read every request group of one run from its per-prompt telemetry artifacts.

    Args:
        artifacts_dir: ``<run>/artifacts``.

    Returns:
        The run's request groups, ordered by start time.
    """
    files = sorted(artifacts_dir.glob(TELEMETRY_GLOB))
    assert files, f"no telemetry artifacts under {artifacts_dir / 'telemetry'}"
    groups = [_group(entry, _prompt_style(path)) for path in files for entry in json.loads(path.read_text())]
    return tuple(sorted(groups, key=lambda group: group.start))


def _prompt_style(path: Path) -> str:
    """Return the prompt style encoded in a telemetry filename."""
    prefix = "telemetry_prompt"
    assert path.stem.startswith(prefix), f"unexpected telemetry filename {path.name}"
    return path.stem[len(prefix) :]


def _group(entry: dict[str, object], prompt_style: str) -> RequestGroup:
    """Build one request group from a telemetry entry."""
    assert "t_start" in entry and "t_end" in entry, f"telemetry entry without bounds: {sorted(entry)}"
    return RequestGroup(
        prompt_style=prompt_style,
        # Single-language tasks (ee, re) write no language field.
        language=str(entry.get("language", "")),
        start=datetime.fromisoformat(str(entry["t_start"])),
        end=datetime.fromisoformat(str(entry["t_end"])),
        n_requests=float(entry.get("n_requests", math.nan)),
        cap_hit_count=float(entry.get("cap_hit_count", math.nan)),
        prompt_tokens=float(entry.get("prompt_tokens", math.nan)),
        generation_tokens=float(entry.get("generation_tokens", math.nan)),
    )


class SteadyStateWindow(ABC):
    """Strategy selecting the steady-state samples of one request group."""

    @abstractmethod
    def restrict(self, gauges: pd.DataFrame, group: RequestGroup) -> pd.DataFrame:
        """Return the steady-state rows of ``gauges`` for ``group``.

        Args:
            gauges: Gauge samples indexed by timestamp, with a running-requests column.
            group: The request group to slice.

        Returns:
            The steady-state subset, possibly empty.
        """


class FullGroupWindow(SteadyStateWindow):
    """Baseline strategy keeping the whole request-group interval, ramp-up included."""

    def restrict(self, gauges: pd.DataFrame, group: RequestGroup) -> pd.DataFrame:
        """Return every gauge sample inside the group's interval."""
        return _within(gauges, group)


@dataclass(frozen=True)
class ActiveTrimWindow(SteadyStateWindow):
    """Drop the idle head and tail of a group, then trim a fraction of what remains.

    Attributes:
        trim_fraction: Fraction of the active duration removed at each end.
        min_samples: Below this many active samples the group is left untrimmed, so that
            short groups (an EE group runs ~20 s) keep enough samples to summarise.
    """

    trim_fraction: float = 0.1
    min_samples: int = 10

    def __post_init__(self) -> None:
        """Reject trim fractions that would leave nothing behind."""
        assert 0.0 <= self.trim_fraction < 0.5, "trim_fraction must be in [0, 0.5)"
        assert self.min_samples >= 1, "min_samples must be positive"

    def restrict(self, gauges: pd.DataFrame, group: RequestGroup) -> pd.DataFrame:
        """Return the active, trimmed part of the group's gauge samples."""
        active = self._active(_within(gauges, group))
        if len(active) < self.min_samples or self.trim_fraction == 0.0:
            return active
        span = (active.index[-1] - active.index[0]).total_seconds()
        margin = pd.Timedelta(seconds=span * self.trim_fraction)
        return active.loc[active.index[0] + margin : active.index[-1] - margin]

    def _active(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the rows between the first and last sample with a running request."""
        running = frame[RUNNING]
        busy = running[running > 0]
        return frame.loc[busy.index[0] : busy.index[-1]] if len(busy) else frame.iloc[0:0]


def _within(gauges: pd.DataFrame, group: RequestGroup) -> pd.DataFrame:
    """Return the gauge samples inside the group's wall-clock interval."""
    return gauges.loc[pd.Timestamp(group.start) : pd.Timestamp(group.end)]
