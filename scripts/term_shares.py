"""Share of each term of the final equation (L4c-a) in the predicted GPU energy, per task (IE B0) and BFCL protocol.

The coefficients are the ladder's per-LLM fit (``coefficients.csv``, NNLS on relative error, fitted on all B0
windows); every window's predicted energy is split into its terms (coefficient x feature) and summed per task. The
prefill share is the computed-prompt term (recomputation included); decode is output + shared steps + KV reads; the
constant is reported apart. Shares are pooled over the LLMs (energy-weighted) and also given per LLM. IE: plain JSON
without grammar; BFCL: the B3 grid with the frozen IE coefficients. They are shares of a fitted model, not a
measurement per phase (prefill and decode share engine steps under continuous batching).

    uv run python scripts/term_shares.py --ie <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --bfcl <data>/energy_model/2026-11-18_bfcl/windows.csv \
        --coefficients <data>/energy_model/2026-11-14_ladder2/coefficients.csv --output-dir <data>/energy_model/<date>_term_shares
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from bfcl_transfer import BFCL_OVERRIDE, prepared

from energy_ie_llm.analysis.energy_model.cli import instantiate_spec
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, rung_named
from energy_ie_llm.env import load_environment

ESTIMATOR = "NonNegativeRelativeLeastSquares"
PREFILL = "prefill_with_recompute"
CONSTANT = "fixed"


def contributions(windows: pd.DataFrame, rung: Rung, coefficients: pd.DataFrame, group: str) -> pd.DataFrame:
    """Return per window the predicted energy of each term, with the LLM and the group column."""
    parts = []
    for model, part in windows.groupby("model"):
        coefs = coefficients[coefficients["model"] == model].set_index("term")["coefficient"]
        assert len(coefs), f"no coefficients for {model}"
        design = rung.design(part)
        assert set(coefs.index) <= set(design.columns), f"{model}: terms missing in the design"
        parts.append((design[coefs.index] * coefs).assign(model=model, group=part[group].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def shares(terms: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return the prefill, decode and constant share [%] of the summed predicted energy per ``keys``."""
    sums = terms.groupby(keys).sum(numeric_only=True)
    total = sums.sum(axis=1)
    assert (total > 0).all(), "zero predicted energy"
    constant = sums[CONSTANT] if CONSTANT in sums else 0.0
    prefill = sums[PREFILL]
    table = pd.DataFrame({"prefill_pct": 100 * prefill / total, "constant_pct": 100 * constant / total})
    table["decode_pct"] = 100 - table["prefill_pct"] - table["constant_pct"]
    return table.reset_index()


def main(argv: Sequence[str] | None = None) -> None:
    """Write pooled and per-LLM term shares for the IE tasks and the BFCL protocols."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--ie", "--bfcl", "--coefficients", "--output-dir"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    load_environment()
    config = load_config(DEFAULT_CONFIG)
    rung = rung_named(instantiate_spec(config.ladder, Ladder).rungs, config.final_rung)
    coefficients = pd.read_csv(args.coefficients)
    coefficients = coefficients[(coefficients["rung"] == rung.name) & (coefficients["estimator"] == ESTIMATOR)]
    ie = prepared(args.ie, config)
    ie = ie[(ie["file_type"] == "json") & (ie["decoding"] == "none")].assign(workload="IE")
    bfcl = prepared(args.bfcl, load_config(DEFAULT_CONFIG, [BFCL_OVERRIDE])).assign(workload="BFCL")
    terms = pd.concat([contributions(ie, rung, coefficients, "task"), contributions(bfcl, rung, coefficients, "file_type")],
                      ignore_index=True)
    pooled, per_llm = shares(terms, ["group"]), shares(terms, ["group", "model"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(args.output_dir / "term_shares.csv", index=False)
    per_llm.to_csv(args.output_dir / "term_shares_per_llm.csv", index=False)
    print(pooled.round(1).to_string(index=False))
    print(per_llm.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
