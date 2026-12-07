"""A5: predictive version of the energy model — how much does the error grow with estimated inputs?

The descriptive model uses inputs measured during the run: output tokens ``N_out`` (and ``Σ T_out²``),
realised parallelism ``B̄`` (``running_mean``) and computed prompt tokens ``N_in^comp`` (from the
measured prefix-cache share). To predict energy before a run they must be estimated. Coefficients are
always fitted on the training windows' **measured** inputs (historical data); per fold the held-out
windows get estimated inputs (``evaluation.cross_validate`` with a ``TestInputs`` hook), and an
estimate may learn only from that fold's training windows. Estimates (``InputEstimate`` strategies,
configured under ``predictive.scenarios`` in ``config/analysis/energy_model.yaml``):

- ``PilotOutputLength``: mean output length (and mean of squares) of a pilot of ``k`` requests of the
  same study × LLM × task × format × backend × prompt × language, read from a **different run** than
  the window's own (another serving cell when the key has one, else another repetition). A pilot is a
  small separate run of the task, so it is not restricted to training cells; its share of the
  window's requests is asserted to stay small.
- ``OutputLengthError``: measured ``N_out`` scaled by ``1 + error`` (sensitivity, as in the literature).
- ``DonorCachedShare``: the mean exact prefix-cache share of the same LLM × task × prompt × language in
  the **training** windows. Without a training donor (a new task) the share comes from the prompt template
  (``TemplateCachedShare``) and the window is flagged as a fallback (until 2026-11-28 the window's own measured
  share stood in, a leak; the share is constant over serving cells, ``cached_share.py``).
- ``PilotCachedShare``: the exact prefix-cache share (vLLM counters) the pilot run of the window's key measured
  (the same pilot run as ``PilotOutputLength``: another run than the window's own); it covers a new task, which has
  a pilot but no training windows. The share is a property of the key (constant over serving cells), so the
  pilot reproduces it closely; it is the full pilot run's share, not one of 50 requests.
- ``ShortPilotCachedShare``: the exact prefix-cache share that a **real short pilot run** of the key measured
  (``P1_short_pilot``: a separate vLLM run of the first 50 requests per language, ``scripts/pilot_runs_check.py``), per
  LLM × task × prompt, mean over its repetitions. A short run reuses 2–4 points less than a full one; with
  ``first_request`` the cold start of every language window is added back: its first request computes the cacheable
  prefix that a full run would serve from the cache (template prefix of each language over the pilot's prompt tokens).
  Keys without a pilot run take the template share (flagged as a fallback).
- ``TemplateCachedShare``: the cacheable prompt prefix from the prompt and chat templates
  (``template_share.py``: shared prefix of two renders, floored to the served cache block, 1056 tokens for
  Qwen3.5's hybrid attention), ``share = min(1, prefix · N_req / N_in)``; no measured quantity and no donor, so it
  also covers a new task.
- ``CapacityPreemptions``: preemptions from KV overload. Requests are admitted while their prompt blocks fit;
  the overload is how far the blocks they need at the end of their outputs exceed the capacity,
  ``max(0, B_adm · ⌈(N_in^comp + N_out)/N_req⌉_block / capacity − 1)``; preemptions per request = slope × overload,
  the slope fitted per LLM on the training windows (non-negative, through the origin). ``NoPreemptions`` sets them
  to zero (what the final rung predicts if the recompute term is ignored).
- ``CapacityParallelism``: ``B̂ = min(max_num_seqs, N_req, requests fitting the KV pool)`` with KV per
  request ``(N_in^comp + N_out / 2) / N_req`` from the window's current inputs (measured unless an
  earlier estimate replaced them: ``measured_inputs`` in the score table says which); capacity from
  vLLM's ``cache_config_info`` (known at server start) per LLM × task × ``max_num_batched_tokens``.
  ``calibrated`` scales ``B̂`` by the training windows' median ``B̄ / B̂`` of the LLM (the bound ignores
  ramp-up, the tail and Gemma's sliding-window KV).
- KV pool (``KvPool``, used by both capacity estimates): whole blocks of the served size. Dense LLMs: the reported
  ``kv_cache_size_tokens`` in blocks. Hybrid LLMs (``predictive.state_groups``; Qwen3.5: 3 Gated-DeltaNet state
  groups beside the attention group): the pool is ``num_gpu_blocks`` and each request also holds one block per
  state group (vLLM v0.26 mamba cache mode "align" with prefix caching on: one live state block per group, briefly two
  when a chunk crosses a block boundary; vLLM's own capacity report reserves two, framework review 2026-11-28).
  Approximations: blocks per request from the mean tokens per request (ceil of the mean, not the mean of the ceils;
  undercounts when some requests cross a 1056-token boundary); shared prefix blocks are not taken off the pool once. Measured (B2 / B3 grids, 2026-11-28): Qwen's peak running requests = ``num_gpu_blocks / 4`` in every
  task and budget, while its ``kv_cache_size_tokens`` is concurrency × ``max_model_len`` (changes with the task).
- ``Combined``: estimates in order; an estimate may not read an input that a later one replaces.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.cached_share import (
    CACHED_SHARE,
    CACHED_SHARE_INNER,
)
from energy_ie_llm.analysis.energy_model.cli import (
    evaluations,
    instantiate_spec,
    reused_windows,
    usable_windows,
)
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.evaluation import (
    PREDICTION,
    UNFITTED,
    Score,
    TestInputs,
    cross_validate,
)
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, ServingReference, rung_named
from energy_ie_llm.analysis.energy_model.predictive_uncertainty import (
    CellBootstrap,
    ClusterBootstrap,
    draw_mean_cells,
    draw_summary,
    intervals,
)
from energy_ie_llm.analysis.energy_model.report import CELL_APE, Evaluation, cell_errors
from energy_ie_llm.analysis.energy_model.request_tokens import (
    STRATUM,
    ResponseFile,
    response_lengths,
    response_path,
)
from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    COUNTERS_EXACT,
    DECODING,
    ENERGY_J,
    FILE_TYPE,
    GROUP,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    N_GEN_TOKENS,
    N_PREEMPTIONS,
    N_PROMPT_COMPUTED,
    N_PROMPT_TOKENS,
    N_REQUESTS,
    OUT_SQ_HALF,
    PROMPT,
    REPETITION,
    RUNNING_MEAN,
    STUDY,
    TASK,
)
from energy_ie_llm.analysis.run_telemetry.counters import CACHE_CONFIG
from energy_ie_llm.env import load_environment, read_data_root_from_env

SOURCE_KEY = (STUDY, MODEL, TASK, FILE_TYPE, DECODING, PROMPT)
PILOT_KEY = (*SOURCE_KEY, GROUP)
PILOT_CELL, PILOT_REPETITION, PILOT_SEED = "pilot_cell", "pilot_repetition", "pilot_seed"
# A pilot is a small sample: it must stay well below the window's request count.
MAX_PILOT_COVERAGE = 0.25
CAPACITY_KEY = (MODEL, TASK, MAX_BATCHED_TOKENS)
KV_TOKENS = "kv_cache_size_tokens"
KV_BLOCKS = "num_gpu_blocks"
# Blocks per reported KV token of one LLM × task agree over the budgets to this relative spread (fills unmeasured keys).
MAX_BLOCK_RATIO_SPREAD = 0.02
# A budget ratio is trusted only when at least this many tasks were measured at both budgets.
MIN_RATIO_TASKS = 2
SHARE_KEY = (MODEL, TASK, PROMPT, GROUP)
TEMPLATE_KEY = (MODEL, TASK, FILE_TYPE, PROMPT, GROUP)
FALLBACK = "estimate_fallback"


# --- Pilot output lengths -------------------------------------------------------------------------


@dataclass(frozen=True)
class PilotSource:
    """One responses file of a pilot run and the pilot key fields its file does not carry."""

    responses: ResponseFile
    model: str
    task: str
    file_type: str
    decoding: str


@dataclass(frozen=True)
class PilotStat:
    """Pilot output-length statistics of one pilot key read from one run."""

    study: str
    model: str
    task: str
    file_type: str
    decoding: str
    prompt: str
    group: str
    pilot_cell: str
    pilot_repetition: int
    pilot_n: int
    pilot_t_out: float
    pilot_t_out_sq: float
    pilot_seed: int


class PilotSampler(ABC):
    """Interface: the pilot's mean output length and mean square from one window group's responses."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the sampler name (part of the cached pilot table's parameters)."""

    @abstractmethod
    def moments(self, part: pd.DataFrame, size: int, seed: int) -> tuple[float, float]:
        """Return ``(mean T_out, mean T_out²)`` of a pilot of ``size`` requests of ``part`` (columns t_out, stratum)."""


@dataclass(frozen=True)
class RandomPilotSampler(PilotSampler):
    """A simple random sample of the group's requests."""

    @property
    def name(self) -> str:
        """Return the name."""
        return "random"

    def moments(self, part: pd.DataFrame, size: int, seed: int) -> tuple[float, float]:
        """Return the sample mean and mean square."""
        sample = part["t_out"].sample(n=size, random_state=seed)
        return float(sample.mean()), float((sample**2).mean())


@dataclass(frozen=True)
class StratifiedPilotSampler(PilotSampler):
    """A sample split over the request strata (BFCL categories) in proportion to their known request counts.

    The request list of a job (and so each category's share) is known before the run; only the output lengths are
    not. Allocation by largest remainder (at least one request per stratum); moments weighted by the true shares.
    With one stratum (the IE tasks) it is the simple random sample of ``RandomPilotSampler``.
    """

    @property
    def name(self) -> str:
        """Return the name."""
        return "stratified"

    @staticmethod
    def allocation(counts: pd.Series, size: int) -> pd.Series:
        """Return per stratum the pilot requests: proportional, largest remainder, at least one, summing to ``size``."""
        assert len(counts) <= size, f"{len(counts)} strata do not fit a pilot of {size}"
        exact = counts / counts.sum() * size
        base = np.maximum(np.floor(exact), 1).astype(int)
        # Leftover slots by remainder over the allocated base (negative for strata raised to the minimum of one).
        order = (exact - base).sort_values(ascending=False, kind="stable").index
        for stratum in order[: max(size - int(base.sum()), 0)]:
            base[stratum] += 1
        assert base.sum() == size and (base <= counts).all(), "invalid pilot allocation"
        return base

    def moments(self, part: pd.DataFrame, size: int, seed: int) -> tuple[float, float]:
        """Return the share-weighted stratum means of T_out and T_out²."""
        counts = part.groupby(STRATUM).size()
        if len(counts) == 1:
            return RandomPilotSampler().moments(part, size, seed)
        allocation, shares = self.allocation(counts, size), counts / counts.sum()
        means = {stratum: rows["t_out"].sample(n=int(allocation[stratum]), random_state=seed)
                 for stratum, rows in part.groupby(STRATUM, sort=True)}
        return (float(sum(shares[s] * sample.mean() for s, sample in means.items())),
                float(sum(shares[s] * (sample**2).mean() for s, sample in means.items())))


@dataclass(frozen=True)
class FirstNPilotSampler(PilotSampler):
    """The first ``size`` requests of the group in file (= dataset) order: what a real ``--limit`` pilot run serves.

    Deterministic, so every seed gives the same draw. Used to price a real short pilot run, whose output lengths match
    the full run's first requests to 0.1--4 % (``scripts/pilot_runs_check.py``, run effect).
    """

    @property
    def name(self) -> str:
        """Return the name."""
        return "first_n"

    def moments(self, part: pd.DataFrame, size: int, seed: int) -> tuple[float, float]:
        """Return the mean and mean square of the first ``size`` requests."""
        first = part["t_out"].iloc[:size]
        assert len(first) == size, "group shorter than the pilot"
        return float(first.mean()), float((first**2).mean())


def _pilot_stats(source: PilotSource, size: int, seeds: tuple[int, ...], sampler: PilotSampler) -> list[PilotStat]:
    """Return per window group and pilot draw (seed) of one responses file the pilot's mean output length and square.

    The file is read once; every seed is one independent pilot draw of ``size`` requests.
    """
    lengths = response_lengths(source.responses)
    responses = source.responses
    stats = []
    for group, part in lengths.groupby(GROUP, sort=True):
        assert len(part) > size, f"{responses.path}: group {group} has {len(part)} responses, pilot {size}"
        for seed in seeds:
            mean, mean_sq = sampler.moments(part, size, seed)
            stats.append(PilotStat(
                study=responses.study, model=source.model, task=source.task, file_type=source.file_type,
                decoding=source.decoding, prompt=responses.prompt, group=str(group), pilot_cell=responses.cell,
                pilot_repetition=responses.repetition, pilot_n=size, pilot_t_out=mean, pilot_t_out_sq=mean_sq,
                pilot_seed=seed,
            ))
    return stats


def _first_repetition(part: pd.DataFrame, cell: str) -> int:
    """Return the first repetition of a cell."""
    return int(part.loc[part[CELL] == cell, REPETITION].min())


def pilot_runs(part: pd.DataFrame) -> list[tuple[str, int]]:
    """Return the two runs a key's pilots come from: its two most common cells, else two repetitions.

    Every window then has a pilot from a run other than its own (``_chosen_pilots``).
    """
    counts = part[CELL].value_counts()
    cells = [str(cell) for cell in sorted(counts.index, key=lambda cell: (-counts[cell], str(cell)))]
    if len(cells) >= 2:
        return [(cell, _first_repetition(part, cell)) for cell in cells[:2]]
    repetitions = sorted(part[REPETITION].unique())
    assert len(repetitions) >= 2, f"{part[list(SOURCE_KEY)].iloc[0].tolist()}: one run only, no pilot run"
    return [(str(cells[0]), int(repetitions[0])), (str(cells[0]), int(repetitions[1]))]


def pilot_sources(windows: pd.DataFrame, runs_root: Path) -> list[PilotSource]:
    """Return the responses files of the pilot runs of every pilot key."""
    sources = []
    for values, part in windows.groupby(list(SOURCE_KEY), sort=True):
        key = dict(zip(SOURCE_KEY, map(str, values), strict=True))
        for cell, repetition in pilot_runs(part):
            run = part[(part[CELL] == cell) & (part[REPETITION] == repetition)]
            groups = run[GROUP].unique()
            path = response_path(runs_root / key[STUDY] / cell / f"rep{repetition}", key[PROMPT])
            responses = ResponseFile(path, key[STUDY], cell, repetition, key[PROMPT],
                                     single_group=str(groups[0]) if len(groups) == 1 else None)
            sources.append(PilotSource(responses, key[MODEL], key[TASK], key[FILE_TYPE], key[DECODING]))
    return sources


def pilot_lengths(windows: pd.DataFrame, runs_root: Path, size: int, seeds: Sequence[int], workers: int,
                  sampler: PilotSampler) -> pd.DataFrame:
    """Return the pilot statistics per pilot key, pilot run and pilot draw (files read in parallel, once)."""
    assert len(seeds) >= 1 and len(set(seeds)) == len(seeds), "pilot seeds must be distinct"
    sources = pilot_sources(windows, runs_root)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_pilot_stats, sources, [size] * len(sources), [tuple(seeds)] * len(sources),
                              [sampler] * len(sources)))
    table = pd.DataFrame([asdict(stat) for part in parts for stat in part])
    assert not table.duplicated([*PILOT_KEY, PILOT_CELL, PILOT_REPETITION, PILOT_SEED]).any(), "duplicate pilot keys"
    return table


def pilot_draw(pilots: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return the pilot statistics of one draw (one row per pilot key and pilot run)."""
    draw = pilots[pilots[PILOT_SEED] == seed].drop(columns=[PILOT_SEED])
    assert len(draw), f"no pilot draw with seed {seed}"
    return draw.reset_index(drop=True)


PILOT_SHARE = "pilot_cached_share"


def _run_keys(frame: pd.DataFrame, cell: str, repetition: str) -> pd.DataFrame:
    """Return ``frame`` with the run keys as strings / ints on both sides of a pilot merge (no silent mismatch)."""
    return frame.astype({**{column: str for column in PILOT_KEY}, cell: str, repetition: int})


def with_pilot_shares(pilots: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Return the pilots with the cache share each pilot run measured from its own counters.

    The exact bracketed share where the counters are exact, else the in-window share of the same run
    (``cached_share_inner``, samples inside the window). Never ``cached_share_used``: for an inexact window that is a
    donor mean over the key's windows, which would include held-out windows (engineering review 2026-11-28). A pilot
    run without either keeps NaN; ``PilotCachedShare`` then takes the key's other pilot run, else the template share.
    """
    own = windows[CACHED_SHARE].where(windows[COUNTERS_EXACT].astype(bool), windows[CACHED_SHARE_INNER])
    measured = _run_keys(windows[[*PILOT_KEY, CELL, REPETITION]].assign(**{PILOT_SHARE: own}), CELL, REPETITION)
    measured = measured.rename(columns={CELL: PILOT_CELL, REPETITION: PILOT_REPETITION}).dropna(subset=[PILOT_SHARE])
    measured = measured.groupby([*PILOT_KEY, PILOT_CELL, PILOT_REPETITION], as_index=False)[PILOT_SHARE].mean()
    joined = _run_keys(pilots, PILOT_CELL, PILOT_REPETITION).merge(
        measured, on=[*PILOT_KEY, PILOT_CELL, PILOT_REPETITION], how="left", validate="one_to_one")
    assert len(joined) == len(pilots), "pilot merge changed the row count"
    assert joined[PILOT_SHARE].notna().mean() > 0.95, "most pilot runs lack a measured cache share"
    return joined


def _chosen_pilots(windows: pd.DataFrame, pilots: pd.DataFrame, required: bool = True) -> pd.DataFrame:
    """Return per window the pilot of another run, preferring another serving cell (window index kept).

    With ``required`` every window must get one; otherwise windows without one keep NaN rows.
    """
    rows = _run_keys(windows[[*PILOT_KEY, CELL, REPETITION, N_REQUESTS]], CELL, REPETITION)
    rows = rows.rename_axis("_row").reset_index()
    merged = rows.merge(_run_keys(pilots, PILOT_CELL, PILOT_REPETITION), on=list(PILOT_KEY), how="inner")
    other_cell = merged[PILOT_CELL] != merged[CELL]
    other_run = other_cell | (merged[PILOT_REPETITION] != merged[REPETITION])
    # Rank: another cell first, then another repetition of the same cell; never the window's own run.
    ranked = merged[other_run].assign(_rank=(~other_cell[other_run]).astype(int))
    chosen = ranked.sort_values(["_row", "_rank", PILOT_CELL, PILOT_REPETITION]).drop_duplicates("_row")
    chosen = chosen.set_index("_row").reindex(windows.index)
    assert not required or chosen["pilot_t_out"].notna().all(), "a window has no pilot from another run"
    return chosen


def pilot_coverage(windows: pd.DataFrame, pilots: pd.DataFrame) -> pd.Series:
    """Return per window the pilot size as a share of the window's requests (asserted small)."""
    chosen = _chosen_pilots(windows, pilots)
    coverage = chosen["pilot_n"] / windows[N_REQUESTS]
    assert (coverage <= MAX_PILOT_COVERAGE).all(), f"a pilot covers more than {MAX_PILOT_COVERAGE:.0%} of a window"
    return coverage


# --- KV capacity ----------------------------------------------------------------------------------


def _run_capacity(rep_dir: Path) -> tuple[float, float]:
    """Return a run's ``kv_cache_size_tokens`` and ``num_gpu_blocks`` from its first ``cache_config_info`` row.

    NaN only when the run exported no ``cache_config_info`` (the pre-fix grid); a row without the
    labels fails.
    """
    path = rep_dir / "artifacts" / "vllm_metrics.csv"
    assert path.exists(), f"vLLM metrics CSV not found: {path}"
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["metric_name"] != CACHE_CONFIG:
                continue
            labels = json.loads(row["labels_json"])
            values = (labels.get(KV_TOKENS), labels.get(KV_BLOCKS))
            assert all(value not in (None, "None") for value in values), f"{path}: {CACHE_CONFIG} without capacity"
            return float(values[0]), float(values[1])
    return float("nan"), float("nan")


def _measured_capacity(runs: pd.DataFrame) -> pd.DataFrame:
    """Return per capacity key the median measured capacity (tokens, GPU blocks), its run count and relative spread."""
    measured = runs.dropna(subset=[KV_TOKENS, KV_BLOCKS]).groupby(list(CAPACITY_KEY))
    table = measured[KV_TOKENS].agg(["median", "size", "min", "max"]).rename(columns={"median": KV_TOKENS, "size": "n_runs"})
    table["relative_spread"] = (table["max"] - table["min"]) / table[KV_TOKENS]
    table[KV_BLOCKS] = measured[KV_BLOCKS].median()
    return table.drop(columns=["min", "max"]).reset_index()


def _block_ratios(measured: pd.DataFrame) -> pd.Series:
    """Return per LLM × task the GPU blocks per reported KV token (asserted constant over the token budgets)."""
    ratio = (measured[KV_BLOCKS] / measured[KV_TOKENS]).groupby([measured[MODEL], measured[TASK]])
    spread = (ratio.max() - ratio.min()) / ratio.median()
    assert (spread <= MAX_BLOCK_RATIO_SPREAD).all(), f"blocks per KV token vary over budgets:\n{spread[spread > MAX_BLOCK_RATIO_SPREAD]}"
    return ratio.median()


def kv_capacity(windows: pd.DataFrame, runs_root: Path, workers: int) -> pd.DataFrame:
    """Return the KV capacity [tokens] per LLM × task × token budget, filled where runs lack the metric.

    Measured runs give the median per key (with run count and spread). A key without a measured run
    (the pre-fix grid has no ``cache_config_info``) takes the median over the same LLM × task at the
    other measured budgets, each scaled by the LLM's median capacity ratio between the two budgets;
    ``capacity_source`` names the budgets used. The GPU blocks (``num_gpu_blocks``, the pool the scheduler
    allocates from) of a filled key are its tokens times the measured blocks per token of the same LLM × task.
    """
    runs = windows[[STUDY, CELL, REPETITION, *CAPACITY_KEY]].drop_duplicates([STUDY, CELL, REPETITION])
    dirs = [runs_root / study / cell / f"rep{int(rep)}" for study, cell, rep in runs[[STUDY, CELL, REPETITION]].itertuples(index=False)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        read = list(pool.map(_run_capacity, dirs, chunksize=16))
    runs = runs.assign(**{KV_TOKENS: [tokens for tokens, _ in read], KV_BLOCKS: [blocks for _, blocks in read]})
    measured = _measured_capacity(runs)
    table = windows[list(CAPACITY_KEY)].drop_duplicates().merge(measured, on=list(CAPACITY_KEY), how="left")
    table["capacity_source"] = "measured"
    # Fill the unmeasured keys from the other budgets of the same LLM x task.
    ratios = _budget_ratios(measured)
    missing = table[KV_TOKENS].isna()
    filled = [_scaled(str(model), str(task), int(budget), measured, ratios)
              for model, task, budget in table.loc[missing, list(CAPACITY_KEY)].itertuples(index=False)]
    table.loc[missing, KV_TOKENS] = [value for value, _ in filled]
    table.loc[missing, "capacity_source"] = [source for _, source in filled]
    per_token = table.join(_block_ratios(measured).rename("_per_token"), on=[MODEL, TASK])["_per_token"]
    table.loc[missing, KV_BLOCKS] = table.loc[missing, KV_TOKENS] * per_token[missing]
    assert table[KV_TOKENS].notna().all() and (table[KV_TOKENS] > 0).all(), "no KV capacity for some LLM x task"
    assert table[KV_BLOCKS].notna().all() and (table[KV_BLOCKS] > 0).all(), "no GPU block count for some LLM x task"
    return table


def _budget_ratios(measured: pd.DataFrame) -> dict[tuple[str, int, int], float]:
    """Return per LLM and budget pair ``(a, b)`` the median ``capacity(a) / capacity(b)`` over tasks."""
    wide = measured.pivot_table(index=[MODEL, TASK], columns=MAX_BATCHED_TOKENS, values=KV_TOKENS)
    ratios = {}
    for model, part in wide.groupby(level=0):
        for a in part.columns:
            for b in part.columns:
                pair = (part[a] / part[b]).dropna()
                # Trivial pairs and ratios resting on a single task are not used.
                if a != b and len(pair) >= MIN_RATIO_TASKS:
                    ratios[(str(model), int(a), int(b))] = float(pair.median())
    return ratios


def _scaled(model: str, task: str, budget: int, measured: pd.DataFrame,
            ratios: Mapping[tuple[str, int, int], float]) -> tuple[float, str]:
    """Return the median over the other measured budgets of ``capacity(other) · ratio(budget, other)``."""
    same = measured[(measured[MODEL] == model) & (measured[TASK] == task)]
    pairs = [(int(other), float(value)) for other, value in zip(same[MAX_BATCHED_TOKENS], same[KV_TOKENS], strict=True)
             if (model, budget, int(other)) in ratios]
    assert pairs, f"{model} {task} {budget}: no measured budget with a ratio"
    scaled = [value * ratios[(model, budget, other)] for other, value in pairs]
    return float(np.median(scaled)), "scaled from budgets " + ",".join(str(other) for other, _ in pairs)


# --- Input estimates ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class KvPool:
    """Per window: the scheduler's KV pool in blocks, the block size [tokens] and the state blocks per request."""

    blocks: np.ndarray
    block: np.ndarray
    state: np.ndarray
    index: pd.Index

    def __post_init__(self) -> None:
        """Check shapes and signs."""
        assert len(self.blocks) == len(self.block) == len(self.state) == len(self.index), "KV pool shape mismatch"
        assert (self.blocks > 0).all() and (self.block > 0).all() and (self.state >= 0).all(), "invalid KV pool"

    def per_request(self, tokens: pd.Series) -> np.ndarray:
        """Return the blocks one request of ``tokens`` KV tokens holds: state blocks + at least one attention block."""
        values = tokens.to_numpy(float)
        assert np.isfinite(values).all() and (values >= 0).all(), "invalid KV tokens per request"
        return self.state + np.maximum(np.ceil(values / self.block), 1.0)

    def fitting(self, tokens: pd.Series) -> np.ndarray:
        """Return how many requests of ``tokens`` KV tokens each fit into the pool."""
        return self.blocks / self.per_request(tokens)


@dataclass(frozen=True, eq=False)
class PredictiveInputs:
    """Tables an estimate may read besides the fold's windows: pilot statistics, KV capacity, template prefixes."""

    pilots: pd.DataFrame
    capacity: pd.DataFrame
    template: pd.DataFrame | None = None
    blocks: Mapping[str, int] | None = None  # served prefix-cache block size per LLM (template table's block_tokens)
    # KV-cache groups per LLM that hold a fixed per-request state block (hybrid models; absent = 0, dense attention).
    state_groups: Mapping[str, int] | None = None
    # Real short pilot runs per LLM × task × prompt: measured share and the share lost to cold window starts.
    short_pilot: pd.DataFrame | None = None

    def kv_pool(self, windows: pd.DataFrame) -> KvPool:
        """Return each window's KV block pool: capacity in blocks, block size and fixed state blocks per request.

        Dense LLMs (no state group): capacity = reported KV tokens / block (the token bound in whole blocks; for Llama
        ``num_gpu_blocks × 16`` equals the reported tokens). Hybrid LLMs: capacity = ``num_gpu_blocks``, since vLLM
        reports their ``kv_cache_size_tokens`` as concurrency × ``max_model_len`` (it changes with the task at a fixed
        pool) and each running request also holds one block per state group.
        """
        merged = windows[list(CAPACITY_KEY)].merge(self.capacity[[*CAPACITY_KEY, KV_TOKENS, KV_BLOCKS]],
                                                   on=list(CAPACITY_KEY), how="left", validate="many_to_one")
        assert merged[[KV_TOKENS, KV_BLOCKS]].notna().all().all(), "a window has no KV capacity"
        block = self.block_tokens(windows).to_numpy(float)
        state = windows[MODEL].map(self.state_groups or {}).fillna(0).to_numpy(float)
        tokens, gpu_blocks = merged[KV_TOKENS].to_numpy(float), merged[KV_BLOCKS].to_numpy(float)
        return KvPool(blocks=np.where(state > 0, gpu_blocks, tokens / block), block=block, state=state,
                      index=windows.index)

    def block_tokens(self, windows: pd.DataFrame) -> pd.Series:
        """Return each window's served cache block size (tokens), from the per-LLM block table."""
        assert self.blocks is not None, "predictive: no block sizes configured (template prefix table)"
        block = windows[MODEL].map(self.blocks)
        assert block.notna().all(), f"no block size for {set(windows.loc[block.isna(), MODEL])}"
        return block.astype(float)

    def template_rows(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the template prefix row of every window (asserted present)."""
        assert self.template is not None, "predictive: no template prefix table configured"
        joined = windows[list(TEMPLATE_KEY)].merge(self.template, on=list(TEMPLATE_KEY), how="left",
                                                   validate="many_to_one")
        assert joined["prefix_block_tokens"].notna().all(), "a window has no template prefix"
        return joined.set_axis(windows.index)


def _flag(test: pd.DataFrame, flags: pd.Series) -> pd.DataFrame:
    """Return the windows with ``estimate_fallback`` OR-ed with ``flags``."""
    previous = test[FALLBACK] if FALLBACK in test.columns else pd.Series(False, index=test.index)
    return test.assign(**{FALLBACK: previous | flags.astype(bool)})


class InputEstimate(ABC):
    """Interface: replace measured inputs of a fold's held-out windows by estimates known before the run.

    ``reads`` are the window inputs the estimate uses, ``writes`` the ones it replaces. ``apply``
    may learn only from ``train`` (the fold's training windows) and the ``PredictiveInputs``.
    """

    reads: ClassVar[tuple[str, ...]] = ()
    writes: ClassVar[tuple[str, ...]] = ()

    @property
    @abstractmethod
    def label(self) -> str:
        """Return the scenario label."""

    @abstractmethod
    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the held-out windows with the estimated input columns."""

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return the measured inputs the estimate still uses."""
        return self.reads

    @property
    def uses_pilot(self) -> bool:
        """Return whether the estimate reads the pilot statistics (its error then depends on the pilot draw)."""
        return False

    def hook(self, inputs: PredictiveInputs) -> TestInputs:
        """Return the per-fold hook of ``cross_validate`` (adds ``estimate_fallback`` to every window)."""
        return lambda train, test: _flag(self.apply(train, test, inputs), pd.Series(False, index=test.index))


@dataclass(frozen=True)
class Measured(InputEstimate):
    """Oracle: keep the measured inputs (the descriptive model)."""

    @property
    def label(self) -> str:
        """Return the label."""
        return "measured (descriptive)"

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return all inputs."""
        return (N_GEN_TOKENS, OUT_SQ_HALF, N_PROMPT_COMPUTED, RUNNING_MEAN, N_PREEMPTIONS)

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows unchanged."""
        return test


@dataclass(frozen=True)
class OutputLengthError(InputEstimate):
    """Measured output tokens scaled by ``1 + error`` (and their squares by ``(1 + error)²``)."""

    error: float
    reads: ClassVar[tuple[str, ...]] = (N_GEN_TOKENS, OUT_SQ_HALF)
    writes: ClassVar[tuple[str, ...]] = (N_GEN_TOKENS, OUT_SQ_HALF)

    def __post_init__(self) -> None:
        """Keep output tokens positive."""
        assert self.error > -1.0, "an output-length error must stay above -100 %"

    @property
    def label(self) -> str:
        """Return e.g. ``N_out +15 %``."""
        return f"N_out {100 * self.error:+.0f} %"

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with scaled output tokens."""
        factor = 1.0 + self.error
        return test.assign(**{N_GEN_TOKENS: test[N_GEN_TOKENS] * factor, OUT_SQ_HALF: test[OUT_SQ_HALF] * factor**2})


@dataclass(frozen=True)
class PilotOutputLength(InputEstimate):
    """Output tokens from a pilot run: ``N_req · mean T_out`` and ``N_req · mean T_out² / 2``."""

    reads: ClassVar[tuple[str, ...]] = (N_REQUESTS,)
    writes: ClassVar[tuple[str, ...]] = (N_GEN_TOKENS, OUT_SQ_HALF)

    @property
    def label(self) -> str:
        """Return the label."""
        return "N_out from pilot"

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return no measured input (the request count is known before the run)."""
        return ()

    @property
    def uses_pilot(self) -> bool:
        """Return True: the estimate reads the pilot."""
        return True

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with pilot-based output tokens."""
        chosen = _chosen_pilots(test, inputs.pilots)
        requests = test[N_REQUESTS]
        return test.assign(**{N_GEN_TOKENS: requests * chosen["pilot_t_out"],
                              OUT_SQ_HALF: requests * chosen["pilot_t_out_sq"] / 2})


@dataclass(frozen=True)
class DonorCachedShare(InputEstimate):
    """Cached share: mean exact share of the same LLM × task × prompt × language in the training windows."""

    reads: ClassVar[tuple[str, ...]] = (N_PROMPT_TOKENS,)
    writes: ClassVar[tuple[str, ...]] = (N_PROMPT_COMPUTED,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "cache share from training cells"

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return no measured input (the prompt tokens are known before the run)."""
        return ()

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with computed prompt tokens from the donor share (fallback flagged)."""
        exact = train[train[COUNTERS_EXACT].astype(bool)]
        donors = exact.groupby(list(SHARE_KEY))[CACHED_SHARE].mean().rename("_donor")
        donor = test.join(donors, on=list(SHARE_KEY))["_donor"]
        # No training donor (new task): the prompt-template share (never the held-out window's own measured share,
        # engineering review 2026-11-28), flagged as a fallback.
        missing = donor.isna()
        share = donor.copy()
        if missing.any():
            share[missing] = TemplateCachedShare.template_share(test[missing], inputs)
        estimated = test.assign(**{N_PROMPT_COMPUTED: test[N_PROMPT_TOKENS] * (1.0 - share)})
        return _flag(estimated, donor.isna())


@dataclass(frozen=True)
class PilotCachedShare(InputEstimate):
    """Cached share measured by the pilot run of the window's key (another run than its own).

    Where neither pilot run of the key has a measured share other than the window's own run, the template share
    stands in and the window is flagged as a fallback.
    """

    reads: ClassVar[tuple[str, ...]] = (N_PROMPT_TOKENS,)
    writes: ClassVar[tuple[str, ...]] = (N_PROMPT_COMPUTED,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "cache share from pilot"

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return no measured input of the window itself (the pilot is another run)."""
        return ()

    @property
    def uses_pilot(self) -> bool:
        """Return True: the estimate reads the pilot."""
        return True

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with computed prompt tokens from the pilot's cache share."""
        measured = inputs.pilots[inputs.pilots[PILOT_SHARE].notna()]
        share = _chosen_pilots(test, measured, required=False)[PILOT_SHARE]
        missing = share.isna()
        if missing.any():
            share = share.copy()
            share[missing] = TemplateCachedShare.template_share(test[missing], inputs)
        estimated = test.assign(**{N_PROMPT_COMPUTED: test[N_PROMPT_TOKENS] * (1.0 - share)})
        return _flag(estimated, missing)


SHORT_PILOT_KEY = (MODEL, TASK, PROMPT)
SHORT_SHARE, COLD_SHARE = "short_pilot_share", "cold_start_share"


def short_pilot_table(path: Path, template: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM × task × prompt the cache share of the real short pilot runs and the share of cold window starts.

    The pilot measured one share per prompt over all its language windows (``pilot_cache_shares.csv``). Each window of
    50 requests starts with an empty cache for its language's prefix; the cold-start share is the sum of the served
    template prefixes (plain JSON, block-floored) of the task's languages over the pilot prompt's prompt tokens. Both
    are averaged over the pilot's repetitions.
    """
    assert path.is_file(), f"missing short pilot table {path}"
    runs = pd.read_csv(path)
    assert {"pilot_share", "prompt_tokens", *SHORT_PILOT_KEY} <= set(runs.columns), "unexpected short pilot table"
    assert runs["pilot_share"].between(0, 1).all() and (runs["prompt_tokens"] > 0).all(), "implausible pilot run"
    plain = template[template[FILE_TYPE] == "json"]
    prefix = plain.groupby(list(SHORT_PILOT_KEY))["prefix_block_tokens"].sum().rename("_prefix")
    runs = runs.join(prefix, on=list(SHORT_PILOT_KEY))
    assert runs["_prefix"].notna().all(), "a pilot prompt has no template prefix"
    runs = runs.assign(**{COLD_SHARE: runs["_prefix"] / runs["prompt_tokens"]})
    assert (runs[COLD_SHARE] < 0.25).all(), "cold starts above a quarter of the pilot's prompt tokens"
    return (runs.groupby(list(SHORT_PILOT_KEY))[["pilot_share", COLD_SHARE]].mean()
            .rename(columns={"pilot_share": SHORT_SHARE}).reset_index())


@dataclass(frozen=True)
class ShortPilotCachedShare(InputEstimate):
    """Cached share measured by a real short pilot run of the key, optionally corrected for its cold window starts."""

    first_request: bool = False
    reads: ClassVar[tuple[str, ...]] = (N_PROMPT_TOKENS,)
    writes: ClassVar[tuple[str, ...]] = (N_PROMPT_COMPUTED,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "cache share from a short pilot run" + (", first request corrected" if self.first_request else "")

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return no measured input of the window itself (the pilot is a separate run)."""
        return ()

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with computed prompt tokens from the short pilot's share (template where it has none)."""
        assert inputs.short_pilot is not None, "predictive: no short pilot table configured"
        pilot = test.join(inputs.short_pilot.set_index(list(SHORT_PILOT_KEY)), on=list(SHORT_PILOT_KEY))
        share = pilot[SHORT_SHARE] + (pilot[COLD_SHARE] if self.first_request else 0.0)
        missing = share.isna()
        if missing.any():
            share = share.copy()
            share[missing] = TemplateCachedShare.template_share(test[missing], inputs)
        estimated = test.assign(**{N_PROMPT_COMPUTED: test[N_PROMPT_TOKENS] * (1.0 - np.minimum(share, 1.0))})
        return _flag(estimated, missing)


@dataclass(frozen=True)
class TemplateCachedShare(InputEstimate):
    """Cached share from the prompt template: ``min(1, cacheable prefix · N_req / N_in)`` (no donor, no measurement).

    ``calibrated`` scales the template share by the median measured / template share of the fold's training windows
    of the LLM (exact counters only): served hit rates fall short of the template where cached prefix blocks are
    evicted under load (Gemma-12B NER) and exceed it where the user turn opens with fixed text (EE).
    """

    calibrated: bool = False
    reads: ClassVar[tuple[str, ...]] = (N_PROMPT_TOKENS, N_REQUESTS)
    writes: ClassVar[tuple[str, ...]] = (N_PROMPT_COMPUTED,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "cache share from the template" + (", calibrated" if self.calibrated else "")

    @staticmethod
    def template_share(windows: pd.DataFrame, inputs: PredictiveInputs) -> pd.Series:
        """Return ``min(1, prefix · N_req / N_in)`` per window."""
        prefix = inputs.template_rows(windows)["prefix_block_tokens"]
        return np.minimum(prefix * windows[N_REQUESTS] / windows[N_PROMPT_TOKENS], 1.0)

    def factor(self, train: pd.DataFrame, inputs: PredictiveInputs) -> float:
        """Return the median measured / template share of the training windows (1 if uncalibrated or no prefix)."""
        if not self.calibrated:
            return 1.0
        assert train[MODEL].nunique() == 1, "calibration is per LLM"
        exact = train[train[COUNTERS_EXACT].astype(bool)]
        template = self.template_share(exact, inputs)
        usable = template > 0
        if not usable.any():
            return 1.0
        factor = float((exact.loc[usable, CACHED_SHARE] / template[usable]).median())
        assert 0.5 < factor < 1.5, f"implausible template calibration {factor:.2f}"
        return factor

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return no measured input (prompt tokens and request count are known before the run)."""
        return ()

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with computed prompt tokens from the (calibrated) template prefix."""
        share = np.minimum(self.factor(train, inputs) * self.template_share(test, inputs), 1.0)
        return test.assign(**{N_PROMPT_COMPUTED: test[N_PROMPT_TOKENS] * (1.0 - share)})


def kv_overload(windows: pd.DataFrame, inputs: PredictiveInputs) -> pd.Series:
    """Return how far the admitted requests' final KV blocks exceed the pool (0 when they fit).

    Admission: ``B_adm = min(max_num_seqs, N_req, pool / prompt blocks per request)``; final demand
    ``B_adm · blocks of (prompt + output) per request``; whole blocks of the served size plus the state blocks of a
    hybrid LLM (``PredictiveInputs.kv_pool``).
    """
    pool = inputs.kv_pool(windows)
    requests = windows[N_REQUESTS].astype(float)
    assert (requests > 0).all(), "non-positive request count"
    prompt = windows[N_PROMPT_COMPUTED] / requests
    final = (windows[N_PROMPT_COMPUTED] + windows[N_GEN_TOKENS]) / requests
    admitted = np.minimum.reduce([windows[MAX_NUM_SEQS].to_numpy(float), requests.to_numpy(), pool.fitting(prompt)])
    return pd.Series(np.maximum(admitted * pool.per_request(final) / pool.blocks - 1.0, 0.0), index=windows.index)


@dataclass(frozen=True)
class CapacityPreemptions(InputEstimate):
    """Preemptions per request = slope × KV overload; slope per LLM from the training windows (NNLS, origin)."""

    reads: ClassVar[tuple[str, ...]] = (N_PROMPT_COMPUTED, N_GEN_TOKENS, N_REQUESTS)
    writes: ClassVar[tuple[str, ...]] = (N_PREEMPTIONS,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "preemptions from KV overload"

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return the measured token inputs of the overload (unless an earlier estimate replaced them)."""
        return (N_PROMPT_COMPUTED, N_GEN_TOKENS)

    def slope(self, train: pd.DataFrame, inputs: PredictiveInputs) -> float:
        """Return the non-negative least-squares slope of preemptions per request on overload (0 if none)."""
        assert train[MODEL].nunique() == 1, "the slope is per LLM"
        overload = kv_overload(train, inputs)
        rate = train[N_PREEMPTIONS] / train[N_REQUESTS]
        assert np.isfinite(overload).all() and np.isfinite(rate).all(), "non-finite overload or preemption rate"
        denominator = float((overload * overload).sum())
        return max(float((overload * rate).sum()) / denominator, 0.0) if denominator > 0 else 0.0

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with the overload-based preemption count."""
        overload = kv_overload(test, inputs)
        return test.assign(**{N_PREEMPTIONS: self.slope(train, inputs) * overload * test[N_REQUESTS]})


@dataclass(frozen=True)
class NoPreemptions(InputEstimate):
    """No preemptions: what the final rung predicts if the recompute term is left out before the run."""

    writes: ClassVar[tuple[str, ...]] = (N_PREEMPTIONS,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "no preemptions"

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with zero preemptions."""
        return test.assign(**{N_PREEMPTIONS: 0.0})


@dataclass(frozen=True)
class CapacityParallelism(InputEstimate):
    """Running requests from the KV capacity, optionally calibrated on the training windows of the LLM."""

    calibrated: bool = False
    reads: ClassVar[tuple[str, ...]] = (N_PROMPT_COMPUTED, N_GEN_TOKENS, N_REQUESTS)
    writes: ClassVar[tuple[str, ...]] = (RUNNING_MEAN,)

    @property
    def label(self) -> str:
        """Return the label."""
        return "B̄ from KV capacity" + (", calibrated" if self.calibrated else "")

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return the measured token inputs of the KV-per-request estimate."""
        return (N_PROMPT_COMPUTED, N_GEN_TOKENS)

    def factor(self, train: pd.DataFrame, inputs: PredictiveInputs) -> float:
        """Return the calibration factor: median ``B̄ / B̂`` over the training windows (1 if uncalibrated)."""
        if not self.calibrated:
            return 1.0
        assert train[MODEL].nunique() == 1, "calibration is per LLM"
        factor = float((train[RUNNING_MEAN] / predicted_parallelism(train, inputs)).median())
        assert 0 < factor <= 1.5, f"implausible calibration factor {factor:.2f}"
        return factor

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Return the windows with the (calibrated) capacity-bound parallelism."""
        factor = self.factor(train, inputs)
        return test.assign(**{RUNNING_MEAN: factor * predicted_parallelism(test, inputs)})


def predicted_parallelism(windows: pd.DataFrame, inputs: PredictiveInputs) -> pd.Series:
    """Return ``min(max_num_seqs, N_req, requests of (N_in^comp + N_out / 2) / N_req KV tokens fitting the pool)``.

    The pool counts whole blocks and, for a hybrid LLM, the state blocks every running request holds
    (``PredictiveInputs.kv_pool``).
    """
    requests = windows[N_REQUESTS].to_numpy(float)
    assert (requests > 0).all(), "non-positive request count"
    per_request = (windows[N_PROMPT_COMPUTED] + windows[N_GEN_TOKENS] / 2) / windows[N_REQUESTS]
    assert (per_request > 0).all(), "non-positive KV per request"
    bound = inputs.kv_pool(windows).fitting(per_request)
    return pd.Series(np.minimum.reduce([windows[MAX_NUM_SEQS].to_numpy(float), requests, bound]), index=windows.index)


@dataclass(frozen=True)
class Combined(InputEstimate):
    """Several estimates applied in order (e.g. cache share, pilot output length, then parallelism)."""

    estimates: tuple[InputEstimate, ...]

    def __post_init__(self) -> None:
        """Store a tuple and reject an estimate that reads an input a later one replaces."""
        object.__setattr__(self, "estimates", tuple(self.estimates))
        assert self.estimates, "Combined needs at least one estimate"
        for position, estimate in enumerate(self.estimates):
            later = {column for other in self.estimates[position + 1:] for column in other.writes}
            stale = sorted(set(estimate.reads) & later)
            assert not stale, f"{estimate.label} reads {stale}, replaced only by a later estimate"

    @property
    def label(self) -> str:
        """Return the joined labels."""
        return " + ".join(estimate.label for estimate in self.estimates)

    @property
    def measured_inputs(self) -> tuple[str, ...]:
        """Return the measured inputs some estimate uses before an earlier one replaced them."""
        used, written = [], set()
        for estimate in self.estimates:
            used += [column for column in estimate.measured_inputs if column not in written and column not in used]
            written |= set(estimate.writes)
        return tuple(used)

    @property
    def uses_pilot(self) -> bool:
        """Return whether any estimate reads the pilot."""
        return any(estimate.uses_pilot for estimate in self.estimates)

    def apply(self, train: pd.DataFrame, test: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
        """Apply every estimate in order."""
        for estimate in self.estimates:
            test = estimate.apply(train, test, inputs)
        return test


# --- Scoring --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PredictiveScore:
    """Held-out error of one scenario on one evaluation (windows and cell means, as the ladder report)."""

    evaluation: str
    scenario: str
    measured_inputs: str
    n_windows: int
    mape: float
    median_ape: float
    n_negative: int
    n_unfitted: int
    fallback_share: float
    skipped_models: str
    n_cells: int
    mean_cell_ape: float
    median_cell_ape: float
    max_cell_ape: float


def held_out_predictions(evaluation: Evaluation, rung: Rung, estimator: Estimator, estimate: InputEstimate,
                         inputs: PredictiveInputs) -> pd.DataFrame:
    """Return the out-of-fold predictions of measured-input fits on the estimated held-out inputs."""
    return cross_validate(evaluation.windows, rung, estimator, evaluation.splitter, estimate.hook(inputs))


def score(evaluation: str, estimate: InputEstimate, predicted: pd.DataFrame, cells: pd.DataFrame) -> PredictiveScore:
    """Return the window and cell-mean errors (cell = study × cell, ``cell_errors``) of one scenario."""
    assert predicted[PREDICTION].notna().all() and np.isfinite(predicted[PREDICTION]).all(), "invalid predictions"
    windows = Score.of(predicted[ENERGY_J].to_numpy(float), predicted[PREDICTION].to_numpy(float))
    return PredictiveScore(
        evaluation=evaluation, scenario=estimate.label, measured_inputs=",".join(estimate.measured_inputs),
        n_windows=windows.n, mape=windows.mape, median_ape=windows.median_ape, n_negative=windows.n_negative,
        n_unfitted=int(predicted[UNFITTED].sum()), fallback_share=float(predicted[FALLBACK].mean()),
        skipped_models=",".join(predicted.attrs["skipped_models"]), n_cells=len(cells),
        mean_cell_ape=float(cells[CELL_APE].mean()), median_cell_ape=float(cells[CELL_APE].median()),
        max_cell_ape=float(cells[CELL_APE].max()),
    )


def predictive_scores(chosen: Sequence[Evaluation], rung: Rung, estimator: Estimator,
                      scenarios: Sequence[InputEstimate], inputs: PredictiveInputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the held-out error of every scenario on every evaluation and the per-cell errors behind it."""
    rows, cells = [], []
    for evaluation in chosen:
        for scenario in scenarios:
            predicted = held_out_predictions(evaluation, rung, estimator, scenario, inputs)
            errors = cell_errors(predicted)
            rows.append(score(evaluation.name, scenario, predicted, errors))
            cells.append(errors.assign(evaluation=evaluation.name, scenario=scenario.label))
    return pd.DataFrame([asdict(row) for row in rows]), pd.concat(cells, ignore_index=True)


def _correlation(predicted: pd.Series, measured: pd.Series) -> float:
    """Return the Pearson correlation, NaN when either side is constant."""
    if predicted.std() == 0 or measured.std() == 0:
        return float("nan")
    return float(np.corrcoef(predicted, measured)[0, 1])


def parallelism_check(windows: pd.DataFrame, inputs: PredictiveInputs) -> pd.DataFrame:
    """Return per LLM × task the agreement of the capacity bound (measured inputs) with the running requests."""
    assert (windows[RUNNING_MEAN] > 0).all(), "a window has no running requests"
    predicted = predicted_parallelism(windows, inputs)
    ratio = predicted / windows[RUNNING_MEAN]
    frame = windows[[MODEL, TASK, RUNNING_MEAN]].assign(predicted=predicted, ratio=ratio, log_error=np.abs(np.log(ratio)))
    grouped = frame.groupby([MODEL, TASK])
    table = grouped.agg(median_ratio=("ratio", "median"), q10=("ratio", lambda r: r.quantile(0.1)),
                        q90=("ratio", lambda r: r.quantile(0.9)), median_abs_log=("log_error", "median"))
    correlation = grouped.apply(lambda part: _correlation(part["predicted"], part[RUNNING_MEAN]), include_groups=False)
    return table.join(correlation.rename("correlation")).reset_index()


# --- Configuration and cached tables --------------------------------------------------------------


@dataclass(frozen=True)
class PredictiveSettings:
    """The ``predictive`` node of the energy-model config."""

    rung: str
    evaluations: tuple[str, ...]
    folds: int
    seed: int
    pilot_size: int
    pilot_seed: int
    scenarios: tuple[Mapping[str, object], ...]
    template_prefix: Path | None = None
    state_groups: Mapping[str, int] | None = None  # LLM -> KV-cache groups with a fixed per-request state block
    sampler: PilotSampler = RandomPilotSampler()  # how the pilot's requests are drawn (``pilot_sampler`` node)
    pilot_draws: int = 1  # pilot draws (seeds pilot_seed, pilot_seed + 1, ...) every pilot-based scenario is scored on
    short_pilot_shares: Path | None = None  # pilot_cache_shares.csv of the real short pilot runs (pilot_runs_check.py)

    @property
    def pilot_seeds(self) -> tuple[int, ...]:
        """Return the seeds of the pilot draws (the first one is the main draw of ``predictive_scores.csv``)."""
        return tuple(range(self.pilot_seed, self.pilot_seed + self.pilot_draws))

    @classmethod
    def of(cls, raw: Mapping[str, object]) -> PredictiveSettings:
        """Parse and check the config node."""
        settings = cls(
            rung=str(raw["rung"]), evaluations=tuple(str(name) for name in raw["evaluations"]),
            folds=int(raw["folds"]), seed=int(raw["seed"]), pilot_size=int(raw["pilot_size"]),
            pilot_seed=int(raw["pilot_seed"]), scenarios=tuple(raw["scenarios"]),
            template_prefix=Path(str(raw["template_prefix"])) if raw.get("template_prefix") else None,
            state_groups={str(model): int(groups) for model, groups in dict(raw.get("state_groups") or {}).items()},
            sampler=instantiate_spec(raw["pilot_sampler"], PilotSampler) if raw.get("pilot_sampler") else RandomPilotSampler(),
            pilot_draws=int(raw.get("pilot_draws", 1)),
            short_pilot_shares=Path(str(raw["short_pilot_shares"])) if raw.get("short_pilot_shares") else None,
        )
        assert settings.evaluations and settings.scenarios, "predictive: no evaluation or scenario configured"
        assert settings.pilot_size >= 1 and settings.folds >= 2, "predictive: invalid pilot size or folds"
        assert settings.pilot_draws >= 1, "predictive: at least one pilot draw"
        return settings


def run_fingerprint(windows: pd.DataFrame) -> str:
    """Return a hash of the window set's runs and pilot keys (a cached table is valid only for it)."""
    keys = windows[[*PILOT_KEY, CELL, REPETITION, MAX_BATCHED_TOKENS]].drop_duplicates().astype(str)
    text = "\n".join(sorted("|".join(row) for row in keys.itertuples(index=False)))
    return hashlib.sha256(text.encode()).hexdigest()


def cached_table(path: Path, params: Mapping[str, object], build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Return the table at ``path`` when its ``.params.json`` matches ``params``, else build and write both.

    Reading the runs again takes minutes; the parameters (and the windows' run fingerprint) guard
    against reusing a table built for another window set, pilot size or runs root.
    """
    sidecar = path.with_suffix(".params.json")
    if path.exists() and sidecar.exists() and json.loads(sidecar.read_text()) == dict(params):
        print(f"predictive: reusing {path}")
        return pd.read_csv(path, keep_default_na=False, na_values=[""])
    print(f"predictive: building {path}")
    table = build()
    table.to_csv(path, index=False)
    sidecar.write_text(json.dumps(dict(params), indent=2, sort_keys=True))
    return table


def chosen_evaluations(windows: pd.DataFrame, settings: PredictiveSettings) -> list[Evaluation]:
    """Return the configured evaluations by name (each must exist)."""
    by_name = {evaluation.name: evaluation for evaluation in evaluations(windows, ServingReference(), settings.folds, settings.seed)}
    missing = [name for name in settings.evaluations if name not in by_name]
    assert not missing, f"predictive: unknown evaluations {missing}"
    return [by_name[name] for name in settings.evaluations]


# --- Command line ---------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv written by energy-model")
    parser.add_argument("--runs-root", type=Path, help="run root (default: <data root>/outputs/runs)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/analysis/energy_model.yaml"))
    parser.add_argument("--config-override", type=Path, action="append", default=[],
                        help="override file(s) merged over --config in order (e.g. another pilot sampler)")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def build_inputs(windows: pd.DataFrame, settings: PredictiveSettings, args: argparse.Namespace) -> dict[int, PredictiveInputs]:
    """Return per pilot draw (seed) the pilot, capacity and template inputs (tables cached, guarded by their parameters)."""
    runs_root = args.runs_root or read_data_root_from_env() / "outputs" / "runs"
    common = {"runs_root": str(runs_root), "runs": run_fingerprint(windows)}
    pilots = cached_table(args.output_dir / "pilot_lengths.csv",
                          {**common, "size": settings.pilot_size, "seeds": list(settings.pilot_seeds),
                           "sampler": settings.sampler.name},
                          lambda: pilot_lengths(windows, runs_root, settings.pilot_size, settings.pilot_seeds, args.workers,
                                                settings.sampler))
    # ``columns``: version of the table layout (2 = tokens and GPU blocks), so an older table is rebuilt.
    capacity = cached_table(args.output_dir / "kv_capacity.csv", {**common, "columns": 2},
                            lambda: kv_capacity(windows, runs_root, args.workers))
    template = read_template(settings.template_prefix)
    short = None
    if settings.short_pilot_shares is not None:
        assert template is not None, "predictive: the short pilot correction needs the template prefix table"
        short = short_pilot_table(settings.short_pilot_shares, template)
    return {seed: PredictiveInputs(with_pilot_shares(pilot_draw(pilots, seed), windows), capacity, template,
                                   block_sizes(template), settings.state_groups, short)
            for seed in settings.pilot_seeds}


def read_template(path: Path | None) -> pd.DataFrame | None:
    """Return the template prefix table (``energy-model-template-share``), if configured."""
    if path is None:
        return None
    assert path.is_file(), f"missing template prefix table {path}"
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def block_sizes(template: pd.DataFrame | None) -> dict[str, int] | None:
    """Return the served cache block size per LLM from the template table (one value per LLM)."""
    if template is None:
        return None
    sizes = template.groupby(MODEL)["block_tokens"].unique()
    assert all(len(values) == 1 for values in sizes), "an LLM has several block sizes"
    return {str(model): int(values[0]) for model, values in sizes.items()}


def main(argv: Sequence[str] | None = None) -> None:
    """Write pilot lengths, KV capacity, the pilot coverage, the parallelism check and the predictive scores."""
    load_environment()
    args = parse_args(argv)
    config = load_config(args.config, args.config_override)
    settings = PredictiveSettings.of(config.predictive)
    # Strategies and the scored rung come from the config; fail before reading the runs.
    rung = rung_named(instantiate_spec(config.ladder, Ladder).rungs, settings.rung)
    estimator = instantiate_spec(config.estimator, Estimator)
    scenarios = [instantiate_spec(spec, InputEstimate) for spec in settings.scenarios]
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = usable_windows(reused_windows(args.windows_from, config, keep))
    chosen = chosen_evaluations(windows, settings)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_seed = build_inputs(windows, settings, args)
    inputs = by_seed[settings.pilot_seed]
    coverage = pilot_coverage(windows, inputs.pilots)
    print(f"predictive: pilot covers {100 * coverage.median():.1f} % (median), {100 * coverage.max():.1f} % (max) of a window")
    parallelism_check(windows, inputs).to_csv(args.output_dir / "parallelism_check.csv", index=False)
    # Main draw: every scenario, with per-cell errors and bootstrap intervals against the descriptive model.
    table, cells = predictive_scores(chosen, rung, estimator, scenarios, inputs)
    table.to_csv(args.output_dir / "predictive_scores.csv", index=False)
    cells.to_csv(args.output_dir / "predictive_cells.csv", index=False)
    reference = Measured().label
    pd.concat([intervals(cells, reference, resampler) for resampler in (CellBootstrap(), ClusterBootstrap())],
              ignore_index=True).to_csv(args.output_dir / "predictive_intervals.csv", index=False)
    print(table.drop(columns=["measured_inputs", "skipped_models"]).round(2).to_string(index=False))
    # Further pilot draws: the pilot-based scenarios only (the others do not depend on the draw).
    if settings.pilot_draws > 1:
        draws, draw_cells = pilot_draws(chosen, rung, estimator, [s for s in scenarios if s.uses_pilot], by_seed, table,
                                        cells, settings)
        draws.to_csv(args.output_dir / "predictive_draws.csv", index=False)
        # Interval of the headline (mean over draws): cell errors averaged over the draws, resampled like one draw.
        averaged = pd.concat([draw_mean_cells(draw_cells), cells[cells["scenario"] == reference]], ignore_index=True)
        averaged.to_csv(args.output_dir / "predictive_draw_cells.csv", index=False)
        pd.concat([intervals(averaged, reference, resampler) for resampler in (CellBootstrap(), ClusterBootstrap())],
                  ignore_index=True).to_csv(args.output_dir / "predictive_draw_intervals.csv", index=False)
        summary = draw_summary(draws)
        summary.to_csv(args.output_dir / "predictive_draw_summary.csv", index=False)
        print(summary.round(2).to_string(index=False))


def pilot_draws(chosen: Sequence[Evaluation], rung: Rung, estimator: Estimator, scenarios: Sequence[InputEstimate],
                by_seed: Mapping[int, PredictiveInputs], main_scores: pd.DataFrame, main_cells: pd.DataFrame,
                settings: PredictiveSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the scores and per-cell errors of the pilot-based scenarios on every pilot draw.

    The main draw is taken from ``main_scores`` / ``main_cells``; both outputs carry a ``pilot_seed`` column.
    """
    labels = {scenario.label for scenario in scenarios}
    scores = [main_scores[main_scores["scenario"].isin(labels)].assign(pilot_seed=settings.pilot_seed)]
    cells = [main_cells[main_cells["scenario"].isin(labels)].assign(pilot_seed=settings.pilot_seed)]
    for seed in settings.pilot_seeds[1:]:
        seed_scores, seed_cells = predictive_scores(chosen, rung, estimator, scenarios, by_seed[seed])
        scores.append(seed_scores.assign(pilot_seed=seed))
        cells.append(seed_cells.assign(pilot_seed=seed))
    return pd.concat(scores, ignore_index=True), pd.concat(cells, ignore_index=True)


if __name__ == "__main__":
    # Under ``python -m`` this file is ``__main__``: run the package module, whose classes the config
    # instantiates (otherwise ``isinstance`` checks see two copies of every class).
    from energy_ie_llm.analysis.energy_model.predictive import main as package_main

    package_main()
