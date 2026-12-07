"""Per-request output lengths of every window, read from the responses a run wrote.

Telemetry windows carry only token sums. The KV read volume of decode needs per-request lengths:
request ``r`` reads ``T_in,r · T_out,r + T_out,r² / 2`` cached tokens over its decode steps. The
responses files store ``completion_tokens`` per request (prompt lengths are not stored), so this
module adds ``Σ_r T_out,r² / 2`` per window and checks every window against its telemetry: the
number of responses equals ``n_requests`` and their output tokens sum to ``n_gen_tokens``.

Layout read (per repetition ``<runs_root>/<study>/<cell>/rep<k>/artifacts``, ``<label>`` = the
telemetry file's prompt label, e.g. ``promptp6_v1`` or ``promptp6_v1_yaml``):
    generated_responses/responses_<label>.json                   NER, EE, RE (NER rows carry ``language``)
    generated_results/generated_results_multilang_<label>.json   MasakhaNER (rows carry ``language``)
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    GROUP,
    N_GEN_TOKENS,
    N_REQUESTS,
    OUT_SQ_HALF,
    PROMPT,
    REPETITION,
    STUDY,
)

# A run's responses file per prompt label; exactly one must exist.
RESPONSE_PATTERNS = (
    "artifacts/generated_responses/responses_{label}.json",
    "artifacts/generated_results/generated_results_multilang_{label}.json",
)
OUTPUT_TOKENS = "completion_tokens"
# Request stratum of a response: the benchmark category where the record has one (BFCL), else one stratum.
STRATUM = "stratum"
CATEGORY = "category"
WINDOW_KEY = (STUDY, CELL, REPETITION, PROMPT)
N_RESPONSES = "n_responses"
SUM_OUT = "sum_out"


@dataclass(frozen=True)
class ResponseFile:
    """One responses file, the window key it belongs to, and the window group of language-less rows.

    EE and RE responses carry no ``language``, while their single telemetry window is labelled with
    one (e.g. ``en``); ``single_group`` is that label (None when the key has several windows, whose
    responses must then carry their language).
    """

    path: Path
    study: str
    cell: str
    repetition: int
    prompt: str
    single_group: str | None = None


def response_path(rep_dir: Path, label: str) -> Path:
    """Return the responses file of one prompt label in a repetition (exactly one must exist)."""
    found = [rep_dir / pattern.format(label=label) for pattern in RESPONSE_PATTERNS]
    existing = [path for path in found if path.exists()]
    assert len(existing) == 1, f"{rep_dir}: expected one responses file for {label}, found {existing}"
    return existing[0]


def _group_of(record: dict[str, object], source: ResponseFile) -> str:
    """Return a response's window group: its language, else the key's single window group."""
    language = record.get("language")
    if language:
        return str(language)
    assert source.single_group is not None, f"{source.path}: rows without language but several windows"
    return source.single_group


def _output_tokens(record: dict[str, object], source: ResponseFile) -> object:
    """Return a response's output-token count (the field must exist)."""
    assert OUTPUT_TOKENS in record, f"{source.path}: a response has no {OUTPUT_TOKENS}"
    return record[OUTPUT_TOKENS]


def response_lengths(source: ResponseFile) -> pd.DataFrame:
    """Return one row per response of a file: its window group, request stratum (BFCL category) and ``t_out``."""
    records = json.loads(source.path.read_text())
    assert isinstance(records, list) and records, f"{source.path}: expected a non-empty list"
    lengths = pd.DataFrame(
        {
            GROUP: [_group_of(record, source) for record in records],
            "t_out": [_output_tokens(record, source) for record in records],
            STRATUM: [str(record.get(CATEGORY) or "all") for record in records],
        }
    )
    assert lengths["t_out"].notna().all(), f"{source.path}: a response has no {OUTPUT_TOKENS}"
    return lengths.astype({"t_out": float})


def group_sums(source: ResponseFile) -> pd.DataFrame:
    """Return per request group (language, or ``all``): responses, Σ T_out and Σ T_out² / 2."""
    lengths = response_lengths(source).assign(sq_half=lambda frame: frame["t_out"] ** 2 / 2)
    sums = lengths.groupby(GROUP).agg(**{N_RESPONSES: ("t_out", "size"), SUM_OUT: ("t_out", "sum"), OUT_SQ_HALF: ("sq_half", "sum")})
    key = {STUDY: source.study, CELL: source.cell, REPETITION: source.repetition, PROMPT: source.prompt}
    return sums.reset_index().assign(**key)


class RequestTokenReader(ABC):
    """Interface: per-window sums over per-request output lengths."""

    @abstractmethod
    def read(self, sources: Sequence[ResponseFile]) -> pd.DataFrame:
        """Return one row per (study, cell, repetition, prompt, group) with the sums of ``group_sums``."""


@dataclass(frozen=True)
class GeneratedResponsesReader(RequestTokenReader):
    """Read the responses files in parallel processes (NER files are ~70 MB each)."""

    workers: int = 8

    def __post_init__(self) -> None:
        """Check the worker count."""
        assert self.workers >= 1, "workers must be at least 1"

    def read(self, sources: Sequence[ResponseFile]) -> pd.DataFrame:
        """Return the group sums of every source file."""
        assert sources, "no responses file to read"
        if self.workers == 1:
            return pd.concat([group_sums(source) for source in sources], ignore_index=True)
        # Spawned workers: forking a process that already runs threads can deadlock.
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(group_sums, sources, chunksize=4))
        return pd.concat(parts, ignore_index=True)


def response_sources(windows: pd.DataFrame, runs_root: Path) -> list[ResponseFile]:
    """Return the responses file of every (study, cell, repetition, prompt) of the windows."""
    groups = windows.groupby(list(WINDOW_KEY), sort=True)[GROUP].unique()
    return [
        ResponseFile(
            response_path(runs_root / study / cell / f"rep{repetition}", prompt), study, cell, int(repetition), prompt,
            single_group=str(labels[0]) if len(labels) == 1 else None,
        )
        for (study, cell, repetition, prompt), labels in groups.items()
    ]


def add_request_tokens(windows: pd.DataFrame, runs_root: Path, reader: RequestTokenReader) -> pd.DataFrame:
    """Return the windows with ``out_sq_half``, after checking counts and sums against the telemetry.

    Every window must match one responses group with the same number of requests and the same
    output-token sum; a mismatch means the responses and the window describe different requests.
    """
    sums = reader.read(response_sources(windows, runs_root))
    key = [*WINDOW_KEY, GROUP]
    # Both directions must match: every window has its responses group and every group its window.
    ordered = windows.assign(_row=range(len(windows)))
    merged = ordered.merge(sums, on=key, how="outer", validate="one_to_one", indicator=True)
    unmatched = merged["_merge"] != "both"
    assert not unmatched.any(), f"{int(unmatched.sum())} windows / responses groups without a partner: {merged.loc[unmatched, key].head(3).to_dict('records')}"
    # Restore the windows' order and index (an outer merge sorts by the key).
    merged = merged.sort_values("_row").set_index(windows.index).drop(columns=["_merge", "_row"])
    assert len(merged) == len(windows), "the merge changed the number of windows"
    assert (merged[N_RESPONSES] == merged[N_REQUESTS]).all(), "responses count differs from n_requests"
    assert (merged[SUM_OUT] - merged[N_GEN_TOKENS]).abs().max() < 0.5, "output tokens differ from n_gen_tokens"
    return merged.drop(columns=[N_RESPONSES, SUM_OUT])
