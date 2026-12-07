"""How much of the time to first token is waiting in vLLM's queue (offline load: all requests submitted at once)?

The paper's latency section (§6, RQ3) reports TTFT; under offline batch load most of it should be queueing, not
prefill compute. vLLM v1 records per finished request the time from arrival to first schedule
(``vllm:request_queue_time_seconds``) and the prefill time (``vllm:request_prefill_time_seconds``). Per run and prompt
style this script takes their mean over the prompt's requests (counter deltas, ``run_telemetry.prompt_counters``) and
compares them with the client's TTFT (request-weighted ``ttft_mean`` of the prompt's request groups).

Runs: every repetition of the B2_mfu_counters grid (post-fix client, counters exported); serving settings joined from
the B2 energy-model windows.

    uv run python scripts/ttft_queue_split.py --runs-root <RUNS_ROOT>/outputs/runs \\
        --b2-windows data/energy_model/2026-11-17_mfu/windows.csv --output-dir data/energy_model/2026-11-28_ttft_queue
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.run_telemetry.counters import (
    PREFILL_TIME_COUNT,
    PREFILL_TIME_SUM,
    QUEUE_TIME_COUNT,
    QUEUE_TIME_SUM,
)
from energy_ie_llm.analysis.run_telemetry.prompt_counters import (
    PromptGroups,
    assert_isolated,
    bracket,
    counter_series,
)

STUDY = "B2_mfu_counters"
PROMPTS = ("promptp6_v1", "promptp6_v2", "promptp6_v3")
COUNTERS = (QUEUE_TIME_SUM, QUEUE_TIME_COUNT, PREFILL_TIME_SUM, PREFILL_TIME_COUNT)
# The counters count finished requests; a prompt's bracket must hold about its requests (late finishes of the
# previous prompt are impossible: prompts run back to back after a cache reset and settling pause).
MIN_COUNT_RATIO, MAX_COUNT_RATIO = 0.95, 1.05


@dataclass(frozen=True)
class SplitRow:
    """Mean queue, prefill and client TTFT of one run's prompt [s]."""

    cell: str
    repetition: str
    prompt: str
    n_requests: float
    counted: float
    queue_s: float
    prefill_s: float
    ttft_s: float


def run_split(run_dir: Path) -> list[SplitRow]:
    """Return the per-prompt split of one repetition (prompts without telemetry are skipped)."""
    series = counter_series(run_dir / "artifacts" / "vllm_metrics.csv", COUNTERS)
    rows = []
    for prompt in PROMPTS:
        groups = PromptGroups.read(run_dir, prompt)
        if groups is None:
            continue
        assert_isolated(run_dir, prompt, PROMPTS, series[QUEUE_TIME_COUNT])
        delta = {name: bracket(series[name], groups.start, groups.end) for name in COUNTERS}
        requests = sum(float(group["n_requests"]) for group in groups.groups)
        for count in (QUEUE_TIME_COUNT, PREFILL_TIME_COUNT):
            ratio = delta[count] / requests
            assert MIN_COUNT_RATIO <= ratio <= MAX_COUNT_RATIO, f"{run_dir} {prompt}: {count} {ratio:.3f} x the requests"
        rows.append(SplitRow(
            cell=run_dir.parent.name, repetition=run_dir.name, prompt=prompt, n_requests=requests,
            counted=delta[QUEUE_TIME_COUNT], queue_s=delta[QUEUE_TIME_SUM] / delta[QUEUE_TIME_COUNT],
            prefill_s=delta[PREFILL_TIME_SUM] / delta[PREFILL_TIME_COUNT], ttft_s=groups.weighted_mean("ttft_mean"),
        ))
    return rows


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--b2-windows", type=Path, required=True, help="windows.csv of the B2 energy-model run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-run split and its summary per LLM × task × serving setting."""
    args = parse_args(argv)
    windows = pd.read_csv(args.b2_windows, low_memory=False)
    windows = windows[windows["study"] == STUDY]
    assert len(windows), f"no {STUDY} windows in {args.b2_windows}"
    cells = windows[["cell", "model", "task", "max_num_seqs", "max_num_batched_tokens"]].drop_duplicates("cell")
    runs = sorted(path for path in (args.runs_root / STUDY).glob("*/rep*") if path.parent.name in set(cells["cell"]))
    assert runs, f"no {STUDY} runs under {args.runs_root}"
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(run_split, runs, chunksize=8))
    table = pd.DataFrame([asdict(row) for part in parts for row in part]).merge(cells, on="cell", how="left",
                                                                                 validate="many_to_one")
    assert table["model"].notna().all(), "a run without serving settings"
    table = table.assign(queue_share=table["queue_s"] / table["ttft_s"], rest_s=table["ttft_s"] - table["queue_s"]
                         - table["prefill_s"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "ttft_split_runs.csv", index=False)
    summary = table.groupby(["model", "task", "max_num_seqs", "max_num_batched_tokens"])[
        ["ttft_s", "queue_s", "prefill_s", "rest_s", "queue_share"]].median().reset_index()
    summary.to_csv(args.output_dir / "ttft_split_summary.csv", index=False)
    overall = table.groupby(["model", "task"])["queue_share"].agg(["median", "min", "max"])
    overall.to_csv(args.output_dir / "ttft_queue_share.csv")
    print(overall.round(3).to_string())


if __name__ == "__main__":
    main()
