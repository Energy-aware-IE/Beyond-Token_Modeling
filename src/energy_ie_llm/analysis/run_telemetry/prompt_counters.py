"""vLLM counter increases over one prompt style of a run (the prompt's request groups bracketed by scrapes).

A run serves its prompt styles one after the other (prefix cache reset in between). Each prompt's request groups
(languages, or one group) are timed in ``artifacts/telemetry/telemetry_<prompt>.json`` (``t_start`` / ``t_end``); a
counter's increase over the prompt is the value at the first scrape at or after the last group's end minus the value
at the last scrape at or before the first group's start (``vllm_metrics.csv``, summed over label sets). Used for
prompt-level shares and means where a group is too short for its own bracket (pilot runs, TTFT split).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


def counter_series(metrics: Path, names: Sequence[str]) -> dict[str, pd.Series]:
    """Return each named counter summed over its label sets, indexed by scrape time (one pass over the CSV)."""
    rows: dict[str, list[tuple[datetime, float]]] = {name: [] for name in names}
    with metrics.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["metric_name"] in rows:
                rows[row["metric_name"]].append((datetime.fromisoformat(row["timestamp"]), float(row["value"])))
    missing = [name for name, values in rows.items() if not values]
    assert not missing, f"{metrics}: no samples of {missing}"
    return {name: pd.DataFrame(values, columns=["time", "value"]).groupby("time")["value"].sum().sort_index()
            for name, values in rows.items()}


def _same_clock(series: pd.Series, moment: datetime) -> None:
    """Assert that scrape times and client times are both naive or carry the same time zone."""
    scrape_zone = series.index[0].tzinfo
    assert (scrape_zone is None) == (moment.tzinfo is None) and (scrape_zone is None or
                                                                 scrape_zone.utcoffset(None) == moment.utcoffset()), \
        f"scrape times ({scrape_zone}) and client times ({moment.tzinfo}) differ in time zone"


def bracket_bounds(series: pd.Series, start: datetime, end: datetime) -> tuple[datetime, datetime]:
    """Return the scrape times of the outer bracket: last at or before ``start``, first at or after ``end``."""
    _same_clock(series, start)
    before, after = series[series.index <= start], series[series.index >= end]
    assert len(before) and len(after), f"no scrape brackets {start} .. {end}"
    return before.index[-1], after.index[0]


def bracket(series: pd.Series, start: datetime, end: datetime) -> float:
    """Return the counter increase from the last scrape at or before ``start`` to the first at or after ``end``."""
    _same_clock(series, start)
    before, after = series[series.index <= start], series[series.index >= end]
    assert len(before) and len(after), f"no scrape brackets {start} .. {end}"
    increase = float(after.iloc[0] - before.iloc[-1])
    assert increase >= 0, f"counter decreased over {start} .. {end}"
    return increase


def assert_isolated(run_dir: Path, prompt: str, prompts: Sequence[str], series: pd.Series) -> None:
    """Assert that no other prompt's request group falls inside this prompt's outer scrape bracket.

    The bracket reaches up to one scrape period beyond the prompt; prompts run back to back with a cache reset and a
    settling pause, so no other prompt's requests should be inside it (else the deltas would mix prompts).
    """
    own = PromptGroups.read(run_dir, prompt)
    assert own is not None, f"{run_dir}: no telemetry for {prompt}"
    low, high = bracket_bounds(series, own.start, own.end)
    for other in prompts:
        groups = PromptGroups.read(run_dir, other) if other != prompt else None
        if groups is not None:
            assert groups.end <= low or groups.start >= high, f"{run_dir}: {other} overlaps the bracket of {prompt}"


@dataclass(frozen=True)
class PromptGroups:
    """The request groups of one prompt style of a run, as the client timed them."""

    prompt: str
    groups: tuple[dict[str, object], ...]

    @classmethod
    def read(cls, run_dir: Path, prompt: str) -> PromptGroups | None:
        """Return the prompt's groups from its telemetry file, ``None`` when the prompt was not served."""
        path = run_dir / "artifacts" / "telemetry" / f"telemetry_{prompt}.json"
        if not path.exists():
            return None
        groups = json.loads(path.read_text())
        assert isinstance(groups, list) and groups, f"{path}: no request groups"
        return cls(prompt, tuple(groups))

    @property
    def start(self) -> datetime:
        """Return the first group's start."""
        return min(datetime.fromisoformat(str(group["t_start"])) for group in self.groups)

    @property
    def end(self) -> datetime:
        """Return the last group's end."""
        return max(datetime.fromisoformat(str(group["t_end"])) for group in self.groups)

    def weighted_mean(self, field: str) -> float:
        """Return the request-weighted mean of a per-group field (e.g. the client's ``ttft_mean``)."""
        counts = [float(group["n_requests"]) for group in self.groups]
        values = [float(group[field]) for group in self.groups]
        assert sum(counts) > 0, "no requests"
        return sum(c * v for c, v in zip(counts, values, strict=True)) / sum(counts)
