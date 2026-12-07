"""What-if: energy of one agent turn when the prefix cache is broken vs hit, from the fitted energy equation.

Scenario (Manus, "Context Engineering for AI Agents", 2025): agent contexts are about 100:1 input to output, and a
timestamp at the top of the system prompt invalidates the KV cache for the whole context. One turn: ``--context``
prompt tokens, ``--output`` generated tokens; with a cache hit only ``--new`` prompt tokens are computed.

Per-request energy from the final equation L4c-a (NNLS, BF16, H100; ``coefficients.csv`` of the ladder):
    E = c_p * computed prompt tokens + c_o * output tokens + c_k * (context * output + output^2 / 2)
The KV-read term counts the cached context too (decode still attends over it). The batch-shared per-step term and
c_0 are left out (per-request share small in a busy batch). Caveat: the coefficients are fitted on IE prompts of at
most about 2k tokens; at 20k tokens the linear prefill term underestimates attention, so the broken-cache energy is a
lower bound.

    uv run python scripts/cache_break_scenario.py --context 20000 --new 1000 --output 200
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

COEFFICIENTS = Path("data/energy_model/2026-11-14_ladder2/coefficients.csv")
RUNG = "L4c-a recompute as prefill, ours"
ESTIMATOR = "NonNegativeRelativeLeastSquares"
TERMS = {"prefill_with_recompute": "c_p", "n_gen_tokens": "c_o", "kv_reads": "c_k"}
MODELS = {"gemma-4-E4B-it": "Gemma E4B", "gemma-4-12B-it": "Gemma 12B", "qwen-3.5-35B-A3B": "Qwen 35B-A3B",
          "llama-3-3-70B-it": "Llama 70B (2 GPUs)"}


def coefficients() -> pd.DataFrame:
    """Return c_p, c_o, c_k (J per token, J per token^2) per LLM from the final equation."""
    table = pd.read_csv(COEFFICIENTS)
    table = table[(table["rung"] == RUNG) & (table["estimator"] == ESTIMATOR) & table["term"].isin(TERMS)]
    wide = table.pivot(index="model", columns="term", values="coefficient").rename(columns=TERMS)
    assert set(wide.index) == set(MODELS) and wide.notna().all().all(), "missing coefficients"
    return wide.loc[list(MODELS)]


def turn_energy(c: pd.Series, computed: int, context: int, output: int) -> float:
    """Energy (J) of one request: computed prompt, generated tokens and KV reads over the full context."""
    return c["c_p"] * computed + c["c_o"] * output + c["c_k"] * (context * output + output**2 / 2)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--context", type=int, default=20000, help="prompt tokens of the turn")
    parser.add_argument("--new", type=int, default=1000, help="prompt tokens not in the cache when it hits")
    parser.add_argument("--output", type=int, default=200, help="generated tokens of the turn")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Print broken-cache vs cache-hit energy per turn and their ratio per LLM."""
    args = parse_args(argv)
    assert 0 < args.new <= args.context, "new tokens must be part of the context"
    rows = []
    for model, c in coefficients().iterrows():
        broken = turn_energy(c, args.context, args.context, args.output)
        hit = turn_energy(c, args.new, args.context, args.output)
        kv_share = c["c_k"] * (args.context * args.output + args.output**2 / 2) / hit
        rows.append({"model": MODELS[model], "broken_J": broken, "hit_J": hit, "ratio": broken / hit,
                     "saving_pct": 100 * (1 - hit / broken), "kv_share_of_hit_pct": 100 * kv_share})
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
