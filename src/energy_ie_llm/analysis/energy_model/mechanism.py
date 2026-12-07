"""RQ2 mechanism: does a serving setting or an output format change energy through power or through time?

For a comparison factor (serving cell, or output format) and its reference level, windows are compared
within ``key`` (what must be equal: LLM, task, …, study or client protocol) and within **strata** of
identical requests: request group (language) × prompt style (the format suffix of the prompt label is
removed, so ``promptp6_v1_yaml`` and ``promptp6_v1`` are one style). Per stratum the mean window energy,
time, static energy ``P_idle · time`` and idle power are taken over repetitions; per key × level the
strata present in both the level and the reference are averaged with equal weight, so a different mix
of windows (dropped windows, repetitions, prompt styles) cannot move the comparison.

With ``P̄ = Ē / T̄`` (a time-weighted mean power, not the mean of ``power_w``) the identity
``dlog E = dlog T + dlog P̄`` is exact. The energy change splits into
``static_time_pct = P̄_idle,ref · (T̄ − T̄_ref) / Ē_ref`` (idle power over the time change),
``static_idle_pct`` (the rest of the static change: runs with different idle power) and
``dynamic_pct`` (work above idle; the remainder).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import (
    CLIENT_PROTOCOL,
    DECODING,
    E_STATIC_J,
    ENERGY_J,
    FILE_TYPE,
    GROUP,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    NO_CONSTRAINT,
    P_IDLE_W,
    PROMPT,
    RUNNING_MEAN,
    STUDY,
    TASK,
    TIME_S,
)

LEVEL = "level"
STYLE = "prompt_style"
STRATUM = (GROUP, STYLE)
MEASURES = (ENERGY_J, TIME_S, E_STATIC_J, P_IDLE_W)
REGIME = (RUNNING_MEAN, "sm_active", "dram_active", "power_cap_share")
# A share of the log change is reported only when the energy change is at least this large (1 %).
MIN_DLOG_ENERGY = 0.01
STYLE_PATTERN = re.compile(r"^(prompt[^_]+_v\d+)")


class ComparisonFactor(ABC):
    """Interface: a factor compared against its reference level within a key."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the factor name used in tables."""

    @property
    @abstractmethod
    def reference(self) -> str:
        """Return the reference level label."""

    @property
    @abstractmethod
    def key(self) -> tuple[str, ...]:
        """Return the columns that must be equal between a level and its reference."""

    @abstractmethod
    def labels(self, windows: pd.DataFrame) -> pd.Series:
        """Return the level label of every window."""


@dataclass(frozen=True)
class ServingCellFactor(ComparisonFactor):
    """Serving cell ``<max_num_seqs>/<max_num_batched_tokens>`` against a reference cell."""

    key: tuple[str, ...] = (MODEL, TASK, FILE_TYPE, DECODING, STUDY)
    max_num_seqs: int = 512
    max_num_batched_tokens: int = 16384

    def __post_init__(self) -> None:
        """Store the key as a tuple (a config passes a list)."""
        object.__setattr__(self, "key", tuple(self.key))

    @property
    def name(self) -> str:
        """Return the factor name."""
        return "serving cell"

    @property
    def reference(self) -> str:
        """Return the reference cell label."""
        return f"{self.max_num_seqs}/{self.max_num_batched_tokens}"

    def labels(self, windows: pd.DataFrame) -> pd.Series:
        """Return ``seqs/batched`` per window."""
        return windows[MAX_NUM_SEQS].astype(int).astype(str) + "/" + windows[MAX_BATCHED_TOKENS].astype(int).astype(str)


@dataclass(frozen=True)
class OutputFormatFactor(ComparisonFactor):
    """Output format ``<file_type>/<decoding backend>`` against a reference format."""

    key: tuple[str, ...] = (MODEL, TASK, CLIENT_PROTOCOL)
    reference_format: str = f"json/{NO_CONSTRAINT}"

    def __post_init__(self) -> None:
        """Store the key as a tuple (a config passes a list)."""
        object.__setattr__(self, "key", tuple(self.key))

    @property
    def name(self) -> str:
        """Return the factor name."""
        return "output format"

    @property
    def reference(self) -> str:
        """Return the reference format."""
        return self.reference_format

    def labels(self, windows: pd.DataFrame) -> pd.Series:
        """Return ``file_type/decoding`` per window."""
        return windows[FILE_TYPE] + "/" + windows[DECODING]


def prompt_style(prompts: pd.Series) -> pd.Series:
    """Return the prompt style without the format suffix (``promptp6_v1_yaml`` → ``promptp6_v1``)."""
    styles = prompts.str.extract(STYLE_PATTERN, expand=False)
    assert styles.notna().all(), f"unrecognised prompt labels: {sorted(prompts[styles.isna()].unique())[:3]}"
    return styles


def level_means(windows: pd.DataFrame, factor: ComparisonFactor) -> pd.DataFrame:
    """Return per key x level x stratum the mean of the measures and the regime columns over repetitions."""
    frame = windows.assign(**{LEVEL: factor.labels(windows), STYLE: prompt_style(windows[PROMPT])})
    regime = [column for column in REGIME if column in frame.columns]
    return frame.groupby([*factor.key, LEVEL, *STRATUM], sort=True)[[*MEASURES, *regime]].mean().reset_index()


def _paired(strata: pd.DataFrame, factor: ComparisonFactor) -> pd.DataFrame:
    """Return every non-reference stratum joined to the reference stratum of the same key and requests."""
    reference = strata[strata[LEVEL] == factor.reference].drop(columns=LEVEL)
    others = strata[strata[LEVEL] != factor.reference]
    keys = sorted(set(map(tuple, others[list(factor.key)].to_numpy())) - set(map(tuple, reference[list(factor.key)].to_numpy())))
    assert not keys, f"{factor.name}: keys with levels but no reference {factor.reference}: {keys[:3]}"
    return others.merge(reference, on=[*factor.key, *STRATUM], suffixes=("", "_ref"), validate="many_to_one")


def contrasts(windows: pd.DataFrame, factor: ComparisonFactor) -> pd.DataFrame:
    """Return per key x non-reference level the exact power/time split and the static/dynamic split.

    Only strata present in both the level and the reference count, each with equal weight; a level
    sharing no stratum with its reference fails. ``n_strata`` reports how many were compared.
    """
    paired = _paired(level_means(windows, factor), factor)
    regime = [column for column in REGIME if column in paired.columns]
    columns = [*MEASURES, *regime, *(f"{measure}_ref" for measure in (*MEASURES, *regime))]
    grouped = paired.groupby([*factor.key, LEVEL], sort=True)
    table = grouped[columns].mean()
    table["n_strata"] = grouped.size()
    table = table.reset_index()
    assert (table["n_strata"] > 0).all(), f"{factor.name}: a level shares no stratum with its reference"
    return _split(table).assign(factor=factor.name, reference=factor.reference)


def _split(table: pd.DataFrame) -> pd.DataFrame:
    """Add the log split and the static (time / idle-power) and dynamic parts of the energy change."""
    energy_ref = table[f"{ENERGY_J}_ref"]
    static_change = 100 * (table[E_STATIC_J] - table[f"{E_STATIC_J}_ref"]) / energy_ref
    static_time = 100 * table[f"{P_IDLE_W}_ref"] * (table[TIME_S] - table[f"{TIME_S}_ref"]) / energy_ref
    split = table.assign(
        dlog_energy=np.log(table[ENERGY_J] / energy_ref),
        dlog_time=np.log(table[TIME_S] / table[f"{TIME_S}_ref"]),
        d_energy_pct=100 * (table[ENERGY_J] / energy_ref - 1),
        static_time_pct=static_time,
        static_idle_pct=static_change - static_time,
    )
    split["dlog_power"] = split["dlog_energy"] - split["dlog_time"]
    split["dynamic_pct"] = split["d_energy_pct"] - static_change
    return split


def summarise(table: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Return per ``by`` the mean of the split columns (equal weight per key) and two time shares.

    ``time_share = mean dlog_time / mean dlog_energy`` (NaN when |mean dlog_energy| < 1 %; outside [0, 1]
    when time and power act in opposite directions); ``time_weight = |dlog T| / (|dlog T| + |dlog P|)``
    in [0, 1] says how much of the movement is time, whatever the signs; ``same_sign`` whether time and
    power changes point the same way.
    """
    columns = ["dlog_energy", "dlog_time", "dlog_power", "d_energy_pct", "static_time_pct", "static_idle_pct", "dynamic_pct"]
    grouped = table.groupby(list(by), sort=True)
    summary = grouped[columns].mean()
    energy = summary["dlog_energy"].where(summary["dlog_energy"].abs() >= MIN_DLOG_ENERGY)
    summary["time_share"] = summary["dlog_time"] / energy
    moved = summary["dlog_time"].abs() + summary["dlog_power"].abs()
    summary["time_weight"] = summary["dlog_time"].abs() / moved.where(moved > 0)
    summary["same_sign"] = np.sign(summary["dlog_time"]) == np.sign(summary["dlog_power"])
    summary["n_keys"] = grouped.size()
    return summary.reset_index()


@dataclass(frozen=True)
class OptimalCells:
    """Energy-best and time-best serving cell of one key and what each costs on the other measure."""

    key: str
    n_cells: int
    energy_best_cell: str
    time_best_cell: str
    same_cell: bool
    energy_penalty_of_time_best_pct: float
    time_penalty_of_energy_best_pct: float
    energy_saving_vs_reference_pct: float


def shared_strata(strata: pd.DataFrame, key: Sequence[str]) -> pd.DataFrame:
    """Return the per-level stratum rows whose stratum is measured at every level of its key."""
    cells = strata.groupby(list(key))[LEVEL].nunique().rename("n_cells").reset_index()
    covered = strata.groupby([*key, *STRATUM])[LEVEL].nunique().rename("covered").reset_index()
    shared = covered.merge(cells, on=list(key))
    shared = shared[shared["covered"] == shared["n_cells"]].drop(columns=["covered", "n_cells"])
    return strata.merge(shared, on=[*key, *STRATUM])


def multi_level_keys(table: pd.DataFrame, key: Sequence[str]) -> pd.DataFrame:
    """Return the rows of keys with at least two levels (a single level offers no choice); fail if none."""
    chosen = table[table.groupby(list(key))[LEVEL].transform("nunique") >= 2]
    assert not chosen.empty, "no key with several levels"
    return chosen.reset_index(drop=True)


def split_key(table: pd.DataFrame, key: Sequence[str]) -> pd.DataFrame:
    """Replace the joined ``key`` column (``a|b|...``) by one column per key part."""
    parts = table["key"].str.split("|", expand=True)
    parts.columns = list(key)
    return pd.concat([parts, table.drop(columns="key")], axis=1)


def _cell_means(windows: pd.DataFrame, factor: ServingCellFactor) -> pd.DataFrame:
    """Return per key x cell the equal-weight mean over the strata every cell of the key shares."""
    complete = shared_strata(level_means(windows, factor), factor.key)
    return complete.groupby([*factor.key, LEVEL], sort=True)[[ENERGY_J, TIME_S]].mean().reset_index()


def _optimal(key: str, part: pd.DataFrame, reference: str) -> OptimalCells:
    """Return the energy-best and time-best cell of one key."""
    assert len(part) >= 2 and (part[LEVEL] == reference).any(), f"{key}: needs several cells including {reference}"
    energy_best, time_best = part.loc[part[ENERGY_J].idxmin()], part.loc[part[TIME_S].idxmin()]
    reference_energy = float(part.loc[part[LEVEL] == reference, ENERGY_J].iloc[0])
    return OptimalCells(
        key=key, n_cells=len(part), energy_best_cell=str(energy_best[LEVEL]), time_best_cell=str(time_best[LEVEL]),
        same_cell=energy_best[LEVEL] == time_best[LEVEL],
        energy_penalty_of_time_best_pct=100 * (time_best[ENERGY_J] / energy_best[ENERGY_J] - 1),
        time_penalty_of_energy_best_pct=100 * (energy_best[TIME_S] / time_best[TIME_S] - 1),
        energy_saving_vs_reference_pct=100 * (energy_best[ENERGY_J] / reference_energy - 1),
    )


def optimal_cells(windows: pd.DataFrame, factor: ServingCellFactor) -> pd.DataFrame:
    """Return per key the energy-best and time-best serving cell (hypothesis H4), on shared strata.

    Keys measured at one cell only (e.g. a formats study at the baseline cell) have no choice and are
    left out; ``n_cells`` reports how many cells each remaining key has.
    """
    means = multi_level_keys(_cell_means(windows, factor), factor.key)
    rows = [
        _optimal("|".join(map(str, values)), part, factor.reference)
        for values, part in means.groupby(list(factor.key), sort=True)
    ]
    return split_key(pd.DataFrame([asdict(row) for row in rows]), factor.key)
