"""RQ2 serving beyond the B0 grid: RE at 128 sequences (below KV capacity) vs the post-fix 512 / 16384 cell, BF16.

The B0 grid (256-768 sequences) never goes below the BF16 KV capacity of Llama 70B and Qwen 35B on RE: every RE cell
preempts. The maintainer's ``B0_serving_re_below_capacity`` adds 128 / 16384 (RE, JSON, bf16 KV, 7 reps, post-fix).
Its reference is the post-fix 512 / 16384 RE cell of ``B0_serving_baseline_kv_masakha_re_postfix`` (same
generation; the pre-fix B0 grid is not mixed in, decisions register). Per run, window sums of our energy (DCGM over
the active windows; decisions register 2026-11-27), window time and preemptions; F1 per run from the quality table.
Per LLM: Welch t on log run energy (90 % t interval; one contrast per LLM, Holm over the three), the split
log E = log time + log power, mean preemptions per run, ΔF1 (pp, repetition means; RE has no document bootstrap here,
descriptive) and the F1-per-joule change, on DocRED (all documents, stored) and on Re-DocRED (443 identical-entity
documents; ``collect_redocred_runs.py``).

    uv run python scripts/re_below_capacity.py --capacity data/energy_model/2026-11-27_re_capacity/windows.csv \
        --reference data/energy_model/2026-11-14_ladder2/windows.csv --quality data/quality/2026-11-27_run_quality.csv \
        --redocred data/quality/2026-11-28_redocred_runs.csv \
        --output-dir data/energy_model/2026-11-27_re_capacity/contrast
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from energy_ie_llm.analysis.quant_format.inference import holm_adjusted

CAPACITY_STUDY = "B0_serving_re_below_capacity"
REFERENCE_STUDY = "B0_serving_baseline_kv_masakha_re_postfix"
REFERENCE_CELL = (512, 16384)
CAPACITY_CELL = (128, 16384)
CONFIDENCE = 0.90
RUN = ["study", "model", "cell", "repetition"]


def runs_of(windows: pd.DataFrame, study: str, cell: tuple[int, int]) -> pd.DataFrame:
    """Return per run the summed energy, time, preemptions and tokens of one study's RE JSON bf16-KV cell."""
    chosen = windows[(windows["study"] == study) & (windows["task"] == "re") & (windows["file_type"] == "json")
                     & (windows["decoding"] == "none") & (windows["kv_dtype"] == "bfloat16") & (windows["scheme"] == "none")
                     & (windows["max_num_seqs"] == cell[0]) & (windows["max_num_batched_tokens"] == cell[1])]
    assert len(chosen), f"no RE windows of {study} at {cell}"
    assert set(chosen["client_protocol"]) == {"post"}, f"{study}: not post-fix only"
    return chosen.groupby(RUN, sort=True).agg(
        energy_j=("energy_j", "sum"), time_s=("time_s", "sum"), preemptions=("preemptions", "sum"),
        n_gen_tokens=("n_gen_tokens", "sum")).reset_index()


def with_f1(runs: pd.DataFrame, quality: pd.DataFrame, redocred: pd.DataFrame) -> pd.DataFrame:
    """Return the runs joined with their DocRED F1 (quality table) and Re-DocRED F1 (443 identical documents)."""
    keys = ["study", "cell", "repetition"]
    joined = runs.merge(quality[[*keys, "re_f1"]], on=keys, how="left", validate="one_to_one").merge(
        redocred[[*keys, "redocred_f1_identical"]].rename(columns={"redocred_f1_identical": "redocred_f1"}),
        on=keys, how="left", validate="one_to_one")
    assert joined[["re_f1", "redocred_f1"]].notna().all().all(), "runs without DocRED or Re-DocRED F1"
    return joined


def contrast(model: str, arm: pd.DataFrame, reference: pd.DataFrame) -> dict[str, object]:
    """Return the 128 vs 512 contrast of one LLM: energy (Welch), time / power split, preemptions, F1, F1 per joule."""
    log_e = np.log(arm["energy_j"]).mean() - np.log(reference["energy_j"]).mean()
    log_t = np.log(arm["time_s"]).mean() - np.log(reference["time_s"]).mean()
    test = stats.ttest_ind(np.log(arm["energy_j"]), np.log(reference["energy_j"]), equal_var=False)
    low, high = test.confidence_interval(CONFIDENCE)
    f1_ratio = arm["re_f1"].mean() / reference["re_f1"].mean()
    return {"model": model, "n_arm": len(arm), "n_reference": len(reference),
            "energy_pct": 100 * np.expm1(log_e), "energy_low": 100 * np.expm1(low), "energy_high": 100 * np.expm1(high),
            "energy_p": float(test.pvalue), "time_pct": 100 * np.expm1(log_t), "power_pct": 100 * np.expm1(log_e - log_t),
            "preemptions_reference": reference["preemptions"].mean(), "preemptions_arm": arm["preemptions"].mean(),
            "output_tokens_pct": 100 * (arm["n_gen_tokens"].mean() / reference["n_gen_tokens"].mean() - 1),
            "f1_reference": reference["re_f1"].mean(), "f1_delta_pp": 100 * (arm["re_f1"].mean() - reference["re_f1"].mean()),
            "f1_per_j_pct": 100 * (f1_ratio * np.exp(-log_e) - 1),
            "redocred_reference": reference["redocred_f1"].mean(),
            "redocred_delta_pp": 100 * (arm["redocred_f1"].mean() - reference["redocred_f1"].mean()),
            "redocred_per_j_pct": 100 * (arm["redocred_f1"].mean() / reference["redocred_f1"].mean() * np.exp(-log_e) - 1)}


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--capacity", type=Path, required=True, help="windows.csv of B0_serving_re_below_capacity")
    parser.add_argument("--reference", type=Path, required=True, help="windows.csv holding the post-fix 512/16384 RE cell")
    parser.add_argument("--quality", type=Path, required=True, help="per-run quality table")
    parser.add_argument("--redocred", type=Path, required=True, help="per-run Re-DocRED table (collect_redocred_runs.py)")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-run table and the per-LLM contrasts."""
    args = parse_args(argv)
    quality, redocred = pd.read_csv(args.quality, low_memory=False), pd.read_csv(args.redocred)
    arm = with_f1(runs_of(pd.read_csv(args.capacity, low_memory=False), CAPACITY_STUDY, CAPACITY_CELL), quality, redocred)
    reference = with_f1(runs_of(pd.read_csv(args.reference, low_memory=False), REFERENCE_STUDY, REFERENCE_CELL), quality, redocred)
    assert set(arm["model"]) <= set(reference["model"]), "an LLM lacks the 512 / 16384 reference"
    table = pd.DataFrame([contrast(model, part, reference[reference["model"] == model])
                          for model, part in arm.groupby("model", sort=True)])
    table["energy_p_holm"] = holm_adjusted(table["energy_p"].to_numpy())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([arm, reference], ignore_index=True).to_csv(args.output_dir / "runs.csv", index=False)
    table.to_csv(args.output_dir / "re_below_capacity.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
