"""Idle windows of a run: the telemetry stretches where no request group was being served.

A run's ``gpu_metrics.csv`` starts after warmup and its settling pause, and between
prompt styles the cache-reset strategy settles for a fixed time, so the gaps around
the request groups are model-loaded, KV-cache-allocated idle periods. The request
group bounds share the naive local clock of ``gpu_metrics.csv``
(``analysis.run_telemetry.windows``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any

from energy_ie_llm.analysis.run_telemetry.windows import RequestGroup


@dataclass(frozen=True)
class IdleWindow:
    """One wall-clock interval whose samples are idle-power candidates."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        """Reject empty or inverted intervals; selectors drop them before construction."""
        assert self.end > self.start, f"idle window must have positive length: {self.start} -> {self.end}"

    @property
    def seconds(self) -> float:
        """Wall-clock duration of the window."""
        return (self.end - self.start).total_seconds()

    def to_json(self) -> dict[str, object]:
        """Return a JSON-serializable mapping."""
        return {"start": self.start.isoformat(), "end": self.end.isoformat(), "seconds": self.seconds}


@dataclass(frozen=True)
class BusyInterval:
    """Merged wall-clock interval covered by one or more overlapping request groups."""

    start: datetime
    end: datetime


class IdleWindowSelector(ABC):
    """Strategy choosing the idle windows of one run."""

    @abstractmethod
    def select(
        self,
        groups: Sequence[RequestGroup],
        telemetry_start: datetime,
        telemetry_end: datetime,
    ) -> tuple[IdleWindow, ...]:
        """Return the idle windows inside the telemetry span.

        Args:
            groups: Request groups of the run, ordered by start time.
            telemetry_start: Timestamp of the first telemetry sample.
            telemetry_end: Timestamp of the last telemetry sample.

        Returns:
            Non-overlapping idle windows, ordered by start time.
        """

    @abstractmethod
    def settings(self) -> dict[str, Any]:
        """Return ``{"_target_": ..., **parameters}``, which re-instantiates this strategy."""


@dataclass(frozen=True)
class GapsBetweenGroupsSelector(IdleWindowSelector):
    """Take the gaps before, between, and after the request groups, minus guard margins.

    Attributes:
        settle_after_s: Margin dropped after a group ends. Power decays back to idle
            within about 2-3 s of the last request (median 131 W at 1-2 s, 128.9 W at
            2-3 s, 127.0 W floor on G2/G3 runs), so 3 s keeps the bias under 2 W.
        lead_before_s: Margin dropped before a group starts, covering the gap between
            the recorded ``t_start`` and the first request reaching the GPU.

    The head window starts at the first telemetry sample without a margin: the
    scrapers start only after warmup and its settling pause (10 s by default), and
    head samples sit at the idle floor (127.0 W median on G2/G3).
    """

    settle_after_s: float = 3.0
    lead_before_s: float = 0.5

    def __post_init__(self) -> None:
        """Reject negative margins."""
        assert self.settle_after_s >= 0.0, "settle_after_s must be non-negative"
        assert self.lead_before_s >= 0.0, "lead_before_s must be non-negative"

    def select(
        self,
        groups: Sequence[RequestGroup],
        telemetry_start: datetime,
        telemetry_end: datetime,
    ) -> tuple[IdleWindow, ...]:
        """Return the guarded gaps around the merged request-group intervals."""
        assert groups, "a run without request groups has no defined idle windows"
        assert telemetry_end > telemetry_start, "telemetry span must have positive length"
        busy = merge_busy_intervals(groups)
        # Each gap runs from the end of one busy interval (or the telemetry start) to
        # the start of the next one (or the telemetry end).
        gap_starts = [telemetry_start, *(interval.end + self._settle for interval in busy)]
        gap_ends = [*(interval.start - self._lead for interval in busy), telemetry_end]
        windows = (
            IdleWindow(start=max(start, telemetry_start), end=min(end, telemetry_end))
            for start, end in zip(gap_starts, gap_ends, strict=True)
            if min(end, telemetry_end) > max(start, telemetry_start)
        )
        return tuple(windows)

    def settings(self) -> dict[str, Any]:
        """Return the target and margins of this selector."""
        return {"_target_": strategy_target(self), **asdict(self)}

    @property
    def _settle(self) -> timedelta:
        """Settle margin as a timedelta."""
        return timedelta(seconds=self.settle_after_s)

    @property
    def _lead(self) -> timedelta:
        """Lead margin as a timedelta."""
        return timedelta(seconds=self.lead_before_s)


def merge_busy_intervals(groups: Sequence[RequestGroup]) -> tuple[BusyInterval, ...]:
    """Merge overlapping request groups into disjoint busy intervals.

    Args:
        groups: Request groups in any order.

    Returns:
        Disjoint busy intervals ordered by start time.
    """
    ordered = sorted(groups, key=lambda group: group.start)
    merged: list[BusyInterval] = []
    # Extend the last interval while groups overlap it, otherwise open a new one.
    for group in ordered:
        if merged and group.start <= merged[-1].end:
            merged[-1] = BusyInterval(start=merged[-1].start, end=max(merged[-1].end, group.end))
            continue
        merged.append(BusyInterval(start=group.start, end=group.end))
    return tuple(merged)


def strategy_target(strategy: object) -> str:
    """Return the import path Hydra instantiates ``strategy``'s class from."""
    return f"{type(strategy).__module__}.{type(strategy).__qualname__}"
