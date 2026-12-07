"""How much of the output-format effect on energy the ladder explains without a format term.

For every format x backend cell paired with the json / no-backend cell of the same LLM x task x serving
cell x study (``grid``) or of the same LLM x task at the post-fix baseline cell 512 / 16384 across studies
(``baseline``, includes B1's yaml and guidance), compares the measured energy change with the change
predicted on held-out cells by a rung without format terms (default L4c-a). The residual is the part a
per-token format cost (rung L5) would have to explain.

    uv run python scripts/format_through_tokens.py --ladder-dir data/energy_model/2026-11-14_ladder2 \
        --output-dir data/energy_model/2026-11-17_format
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE = "json/none"
BASELINE = (512, 16384)


def cell_meta(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per study x cell the format, backend, protocol, serving cell and mean output tokens."""
    meta = windows.groupby(["study", "cell"]).agg(
        file_type=("file_type", "first"), decoding=("decoding", "first"), protocol=("client_protocol", "first"),
        seqs=("max_num_seqs", "first"), batched=("max_num_batched_tokens", "first"), n_out=("n_gen_tokens", "mean"),
    ).reset_index()
    return meta.assign(fmt=meta["file_type"] + "/" + meta["decoding"])


def paired(cells: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Return every non-reference cell joined with its json / no-backend reference on ``key``."""
    reference = cells[cells["fmt"] == REFERENCE][[*key, "measured_j", "predicted_j", "n_out"]]
    assert not reference.duplicated(key).any(), f"several reference cells per {key}"
    pairs = cells[cells["fmt"] != REFERENCE].merge(reference, on=key, suffixes=("", "_ref"))
    assert len(pairs), f"no format pairs on {key}"
    return pairs.assign(
        measured_pct=100 * (pairs["measured_j"] / pairs["measured_j_ref"] - 1),
        predicted_pct=100 * (pairs["predicted_j"] / pairs["predicted_j_ref"] - 1),
        output_tokens_pct=100 * (pairs["n_out"] / pairs["n_out_ref"] - 1),
    ).assign(residual_pct=lambda frame: frame["measured_pct"] - frame["predicted_pct"])


def summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return per pairing x format x task the median changes and the measured-vs-predicted correlation."""
    def one(group: pd.DataFrame) -> pd.Series:
        """Return the summary of one group of pairs."""
        corr = np.corrcoef(group["measured_pct"], group["predicted_pct"])[0, 1] if len(group) > 2 else np.nan
        return pd.Series({
            "pairs": len(group), "measured_pct": group["measured_pct"].median(), "predicted_pct": group["predicted_pct"].median(),
            "output_tokens_pct": group["output_tokens_pct"].median(), "residual_pct": group["residual_pct"].median(),
            "abs_residual_pct": group["residual_pct"].abs().median(), "correlation": corr,
        })
    return pairs.groupby(["pairing", "fmt", "task"]).apply(one, include_groups=False).reset_index()


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ladder-dir", type=Path, required=True, help="energy-model output (windows.csv, cell_errors.csv)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rung", default="L4c-a recompute as prefill, ours")
    parser.add_argument("--evaluation", default="held-out cells")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the paired format effects and their summary."""
    args = parse_args(argv)
    meta = cell_meta(pd.read_csv(args.ladder_dir / "windows.csv", low_memory=False))
    errors = pd.read_csv(args.ladder_dir / "cell_errors.csv")
    chosen = errors[(errors["evaluation"] == args.evaluation) & (errors["rung"] == args.rung)
                    & errors["estimator"].str.startswith("NonNegative")]
    assert len(chosen), f"no cells for {args.rung} on {args.evaluation}"
    cells = chosen.merge(meta, on=["study", "cell"], validate="many_to_one")
    baseline = cells[(cells["seqs"] == BASELINE[0]) & (cells["batched"] == BASELINE[1]) & (cells["protocol"] == "post")]
    pairs = pd.concat([
        paired(cells, ["model", "task", "study", "seqs", "batched"]).assign(pairing="grid"),
        paired(baseline, ["model", "task"]).assign(pairing="baseline cell, post-fix"),
    ], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output_dir / "format_pairs.csv", index=False)
    table = summary(pairs)
    table.to_csv(args.output_dir / "format_through_tokens.csv", index=False)
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
