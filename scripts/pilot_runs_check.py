"""Real short pilot runs (P1_short_pilot) against the full runs they stand for (B2_mfu_counters baseline cell).

The predictive equation (A5, ``predictive.py``) takes the output length and the prefix-cache share of a window from
a pilot of 50 requests. So far that pilot was a sample drawn from another full run. P1_short_pilot runs the pilot for
real: a separate vLLM run of the first 50 requests per window key (evaluators' ``--limit``), at B2's baseline cell.
This script answers whether such a run reproduces the full run's inputs, and splits the output-length error into:

- **run effect**: the pilot run vs the *same* first 50 requests inside the full run (cold server, small batch);
- **selection effect**: those first 50 requests vs all requests of the full run (first-N is not a random sample);
- **sampling noise** (reference): random 50 requests of the full run vs all of it (20 draws, what A5 used).

Cache share: per prompt (one pilot prompt lasts seconds, the counters are scraped about twice a second, so per
language brackets would be too coarse), from vLLM's ``prompt_tokens_cached_total`` / ``prompt_tokens_total`` deltas
bracketing the prompt's request groups; the full run's prompt-level share is the prompt-token weighted mean of its
exact window shares (``windows.csv`` of the B2 energy-model run).

    uv run python scripts/pilot_runs_check.py --runs-root <RUNS_ROOT>/outputs/runs \\
        --b2-windows data/energy_model/2026-11-17_mfu/windows.csv --output-dir data/energy_model/2026-11-28_pilot_runs
"""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.run_telemetry.prompt_counters import (
    PromptGroups,
    assert_isolated,
    bracket,
    counter_series,
)

PILOT_STUDY, FULL_STUDY = "P1_short_pilot", "B2_mfu_counters"
PROMPTS = ("promptp6_v1", "promptp6_v2", "promptp6_v3")
RESPONSE_PATTERNS = ("artifacts/generated_responses/responses_{prompt}.json",
                     "artifacts/generated_results/generated_results_multilang_{prompt}.json")
# Fields that identify a request across runs, by task family (first present wins).
REQUEST_FIELDS = ("doc_key", "title", "id", "sentence", "tokens")
PILOT_SIZE, RANDOM_DRAWS = 50, 20
CACHED, PROMPT_TOTAL = "vllm:prompt_tokens_cached_total", "vllm:prompt_tokens_total"


@dataclass(frozen=True)
class Run:
    """One repetition directory of a study configuration."""

    study: str
    model: str
    task: str
    path: Path


class RunIndex(ABC):
    """Interface: the runs of a study at the cell the pilot reproduces."""

    @abstractmethod
    def runs(self, study: str) -> list[Run]:
        """Return the repetitions of ``study`` (baseline configurations only)."""


@dataclass(frozen=True)
class ManifestRunIndex(RunIndex):
    """Baseline-cell runs from the study's ``sweep.tsv`` (``param_changed == BASELINE``, finished runs only)."""

    runs_root: Path

    def runs(self, study: str) -> list[Run]:
        """Return the finished baseline runs listed in the manifest next to the runs root."""
        manifest = self.runs_root.parent / "manifests" / study / "sweep.tsv"
        assert manifest.is_file(), f"missing manifest {manifest}"
        table = pd.read_csv(manifest, sep="\t")
        baseline = table[table["param_changed"] == "BASELINE"]
        assert len(baseline), f"{study}: no baseline runs"
        return [Run(study, str(row.model), str(row.task), Path(row.run_dir)) for row in baseline.itertuples()
                if (Path(row.run_dir) / "done.marker").exists() or _has_responses(Path(row.run_dir))]


def _has_responses(path: Path) -> bool:
    """Return whether a run wrote at least one responses file (a run may fail after inference, e.g. telemetry)."""
    return any((path / pattern.format(prompt=prompt)).exists() for pattern in RESPONSE_PATTERNS for prompt in PROMPTS)


def _request_key(record: dict[str, object]) -> str:
    """Return a request's identity (its document / sentence field and language)."""
    field = next((name for name in REQUEST_FIELDS if name in record), None)
    assert field is not None, f"record without an identity field: {sorted(record)}"
    return f"{record.get('language', '')}|{record[field]}"


def responses(run: Run) -> pd.DataFrame:
    """Return one row per response of every prompt of a run: prompt, group, request key, position, output tokens."""
    frames = []
    for prompt in PROMPTS:
        paths = [run.path / pattern.format(prompt=prompt) for pattern in RESPONSE_PATTERNS]
        found = [path for path in paths if path.exists()]
        if not found:
            continue
        records = json.loads(found[0].read_text())
        assert isinstance(records, list) and records, f"{found[0]}: empty responses"
        frame = pd.DataFrame({
            "prompt": prompt, "group": [str(r.get("language") or "all") for r in records],
            "request": [_request_key(r) for r in records],
            "t_out": [float(r["completion_tokens"]) for r in records],
        })
        # Request identity = text key + its occurrence number in file order: the same sentence occurs several times
        # in the NER test sets (e.g. 50 Spanish pilot sentences match 315 full-run rows by text alone).
        frames.append(frame.assign(position=frame.groupby("group").cumcount(),
                                   occurrence=frame.groupby(["group", "request"]).cumcount()))
    assert frames, f"{run.path}: no responses"
    return pd.concat(frames, ignore_index=True).assign(model=run.model, task=run.task, path=str(run.path))


@dataclass(frozen=True)
class LengthRow:
    """Output-length comparison of one LLM × task × prompt × group (pilot repetitions and full repetitions pooled)."""

    model: str
    task: str
    prompt: str
    group: str
    n_full: int
    full_mean: float
    pilot_mean: float
    first50_mean: float
    matched_share: float
    run_effect_pct: float
    selection_pct: float
    pilot_vs_full_pct: float
    random50_abs_pct: float


def _pct(value: float, reference: float) -> float:
    """Return the signed relative difference [%]."""
    return 100.0 * (value / reference - 1.0)


LENGTH_KEY = ["model", "task", "prompt", "group"]


def _random_noise(whole: pd.DataFrame, rng: np.random.Generator) -> float:
    """Return the mean |error| [%] of random 50-request samples within one full run (A5's pilot), over draws."""
    full_mean, errors = float(whole["t_out"].mean()), []
    for _, run in whole.groupby("path"):
        assert len(run) > PILOT_SIZE, "a full-run group is not larger than the pilot"
        errors += [abs(_pct(run["t_out"].sample(PILOT_SIZE, random_state=int(rng.integers(1 << 31))).mean(), full_mean))
                   for _ in range(RANDOM_DRAWS)]
    return float(np.mean(errors))


def length_row(key: tuple[str, ...], part: pd.DataFrame, whole: pd.DataFrame, rng: np.random.Generator) -> LengthRow:
    """Return the decomposition of one key; the pilot's requests are matched to the full run by request identity."""
    identity = ["request", "occurrence"]
    wanted = set(map(tuple, part[identity].to_numpy()))
    same = whole[[pair in wanted for pair in map(tuple, whole[identity].to_numpy())]]
    found = set(map(tuple, same[identity].to_numpy()))
    matched = float(np.mean([pair in found for pair in map(tuple, part[identity].to_numpy())]))
    assert matched == 1.0, f"{key}: {1 - matched:.0%} of the pilot requests are not in the full runs"
    # The matched requests should be the full run's first requests of the group (the evaluators' --limit).
    first_share = float((same["position"] < PILOT_SIZE).mean())
    pilot_mean, same_mean, full_mean = (float(frame["t_out"].mean()) for frame in (part, same, whole))
    return LengthRow(
        model=key[0], task=key[1], prompt=key[2], group=key[3], n_full=len(whole), full_mean=full_mean,
        pilot_mean=pilot_mean, first50_mean=same_mean, matched_share=first_share,
        run_effect_pct=_pct(pilot_mean, same_mean), selection_pct=_pct(same_mean, full_mean),
        pilot_vs_full_pct=_pct(pilot_mean, full_mean), random50_abs_pct=_random_noise(whole, rng),
    )


def length_rows(pilot: pd.DataFrame, full: pd.DataFrame, seed: int = 0) -> tuple[list[LengthRow], list[tuple]]:
    """Return per key the three output-length errors of the pilot (module docstring) and the keys without a full run."""
    rng = np.random.default_rng(seed)
    reference = dict(tuple(full.groupby(LENGTH_KEY, sort=True)))
    rows, missing = [], []
    for key, part in pilot.groupby(LENGTH_KEY, sort=True):
        if key not in reference:
            missing.append(key)
            continue
        rows.append(length_row(key, part, reference[key], rng))
    return rows, missing


@dataclass(frozen=True)
class ShareRow:
    """Prompt-level prefix-cache share of one pilot run."""

    model: str
    task: str
    prompt: str
    path: str
    pilot_share: float
    prompt_tokens: float


def pilot_shares(run: Run) -> list[ShareRow]:
    """Return per prompt the cached share of the pilot run's prompt tokens (counter deltas over the prompt)."""
    series = counter_series(run.path / "artifacts" / "vllm_metrics.csv", (CACHED, PROMPT_TOTAL))
    rows = []
    for prompt in PROMPTS:
        groups = PromptGroups.read(run.path, prompt)
        if groups is None:
            continue
        assert_isolated(run.path, prompt, PROMPTS, series[PROMPT_TOTAL])
        tokens = bracket(series[PROMPT_TOTAL], groups.start, groups.end)
        assert tokens > 0, f"{run.path} {prompt}: no prompt tokens in the bracket"
        cached = bracket(series[CACHED], groups.start, groups.end)
        rows.append(ShareRow(run.model, run.task, prompt, str(run.path), cached / tokens, tokens))
    return rows


def full_shares(windows: pd.DataFrame, cells: set[str]) -> pd.DataFrame:
    """Return per LLM × task × prompt the prompt-token weighted exact share of the full baseline runs."""
    part = windows[windows["cell"].isin(cells) & windows["counters_exact"].astype(bool)]
    part = part.assign(cached=part["cached_share"] * part["n_prompt_tokens"])
    grouped = part.groupby(["model", "task", "prompt"])[["cached", "n_prompt_tokens"]].sum()
    return (grouped["cached"] / grouped["n_prompt_tokens"]).rename("full_share").reset_index()


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True, help="runs of both studies (manifests next to it)")
    parser.add_argument("--b2-windows", type=Path, required=True, help="windows.csv of the B2 energy-model run")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the output-length and cache-share comparisons and their summaries."""
    args = parse_args(argv)
    index = ManifestRunIndex(args.runs_root)
    pilots, fulls = index.runs(PILOT_STUDY), index.runs(FULL_STUDY)
    # B2 baseline includes the flag-off twin only as a one-step change, so BASELINE rows are the 512 / 16384 cell.
    pilot = pd.concat([responses(run) for run in pilots], ignore_index=True)
    full = pd.concat([responses(run) for run in fulls], ignore_index=True)
    rows, missing = length_rows(pilot, full)
    print(f"pilot keys without a full baseline run: {len(missing)} {missing[:5]}")
    lengths = pd.DataFrame([asdict(row) for row in rows])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths.to_csv(args.output_dir / "pilot_lengths_vs_full.csv", index=False)
    absolute = lengths.assign(**{column: lengths[column].abs()
                                 for column in ("run_effect_pct", "selection_pct", "pilot_vs_full_pct")})
    length_summary = absolute.groupby(["model", "task"])[
        ["matched_share", "run_effect_pct", "selection_pct", "pilot_vs_full_pct", "random50_abs_pct"]].mean()
    length_summary.to_csv(args.output_dir / "pilot_lengths_summary.csv")
    print("mean |error| per LLM x task [%] (matched_share: matched requests that are the full run's first 50)")
    print(length_summary.round(2).to_string())

    windows = pd.read_csv(args.b2_windows, low_memory=False)
    windows = windows[windows["study"] == FULL_STUDY]
    assert len(windows), f"no {FULL_STUDY} windows in {args.b2_windows}"
    cells = {Path(run.path).parent.name for run in fulls}
    shares = pd.DataFrame([asdict(row) for run in pilots for row in pilot_shares(run)])
    shares = shares.merge(full_shares(windows, cells), on=["model", "task", "prompt"], how="left")
    shares["share_diff_pp"] = 100 * (shares["pilot_share"] - shares["full_share"])
    shares.to_csv(args.output_dir / "pilot_cache_shares.csv", index=False)
    share_summary = shares.groupby(["model", "task"]).agg(
        pilot_share=("pilot_share", "mean"), full_share=("full_share", "mean"),
        mean_diff_pp=("share_diff_pp", "mean"), max_abs_diff_pp=("share_diff_pp", lambda d: d.abs().max()))
    share_summary.to_csv(args.output_dir / "pilot_cache_summary.csv")
    print("prompt-level prefix-cache share, pilot run vs full run")
    print(share_summary.round(3).to_string())


if __name__ == "__main__":
    main()
