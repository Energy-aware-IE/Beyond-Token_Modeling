"""RQ2 serving lever: how much the vLLM settings move energy, time, power and F1 across the whole B0 grid.

Reads the per-run table of the RQ3 best-set run (``performance_sets`` ``runs.csv``: window energy = DCGM energy over
the active windows, the energy of the equation; decisions register 2026-11-27) and the per-run quality table.
Per key (LLM x task x format x backend x study) with the full grid (3 x 3; Qwen 35B 2 x 3, no 768 sequences) of ``max_num_seqs`` x
``max_num_batched_tokens``:

* every cell vs the 512 / 16384 reference: Welch t on log run energy (90 % t interval), Holm within the key
  (m = 8; statistics rules 1-4), and the split log E = log time + log mean power;
* the spread: worst vs best cell (ratio of geometric means) of energy, time and power;
* F1: per-cell mean run F1 (NER / MasakhaNER rescored, issue #18) and its range over the grid in pp; F1 per joule
  as F1 / energy of the cell means. F1 differences across serving cells come from batch-dependent numerics only
  (greedy decoding), so they are reported descriptively (no document bootstrap here). RE also on Re-DocRED (the 443
  documents with identical entity lists, ``collect_redocred_runs.py``; decisions register 2026-11-28).

Outputs (``<output-dir>``): ``serving_cells.csv`` (every cell vs reference), ``serving_keys.csv`` (spread per key).

    uv run python scripts/serving_range.py --runs data/energy_model/2026-11-26_rq3_sets/B0/runs.csv \
        --quality data/quality/2026-11-27_run_quality.csv --redocred data/quality/2026-11-28_redocred_runs.csv \
        --output-dir data/energy_model/2026-11-27_serving_range
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from energy_ie_llm.analysis.quant_format.inference import holm_adjusted

KEY = ["model", "task", "file_type", "decoding", "study"]
REFERENCE = "512/16384"
# Full grid: 3 x 3 cells; Qwen 35B has no 768-sequence cells (more than its single GPU holds), so 2 x 3.
GRID_CELLS = {"qwen-3.5-35B-A3B": 6}
DEFAULT_GRID_CELLS = 9
CONFIDENCE = 0.90
F1_COLUMN = {"ner": "ner_f1", "masakha": "ner_f1", "ee": "ee_arg_c_f1", "re": "re_f1"}


def with_f1(runs: pd.DataFrame, quality: pd.DataFrame, redocred: pd.DataFrame) -> pd.DataFrame:
    """Return the runs joined with their task F1 (one quality row per run, NER rescored) and RE's Re-DocRED F1."""
    quality = quality.assign(f1=[row[F1_COLUMN[row["task"]]] if row["task"] in F1_COLUMN else np.nan
                                 for _, row in quality.iterrows()])
    ner = quality["task"].isin(["ner", "masakha"])
    assert quality.loc[ner & quality["study"].isin(runs["study"]), "ner_rescored"].all(), "NER F1 not rescored"
    joined = runs.merge(quality[["study", "cell", "repetition", "f1"]], on=["study", "cell", "repetition"],
                        how="left", validate="one_to_one")
    assert joined["f1"].notna().all(), "runs without F1"
    # Re-DocRED on the 443 identical-entity documents: every RE run must have it, other tasks have none.
    joined = joined.merge(redocred[["study", "cell", "repetition", "redocred_f1_identical"]].rename(
        columns={"redocred_f1_identical": "redocred_f1"}), on=["study", "cell", "repetition"], how="left", validate="one_to_one")
    assert joined.loc[joined["task"] == "re", "redocred_f1"].notna().all(), "RE runs without Re-DocRED F1"
    return joined


def full_grid(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the runs of keys that hold their model's full serving grid, the reference cell included."""
    cells = runs.groupby(KEY)["level"].transform("nunique")
    expected = runs["model"].map(GRID_CELLS).fillna(DEFAULT_GRID_CELLS)
    grid = runs[cells == expected]
    assert set(grid["model"]) == set(runs["model"]), f"LLMs without a full grid: {set(runs['model']) - set(grid['model'])}"
    assert grid.groupby(KEY)["level"].apply(lambda levels: REFERENCE in set(levels)).all(), "a key lacks 512/16384"
    return grid


def welch_log(arm: np.ndarray, reference: np.ndarray) -> tuple[float, float, float, float]:
    """Return the ratio of geometric means (%), its 90 % Welch t interval (%) and the p-value."""
    test = stats.ttest_ind(np.log(arm), np.log(reference), equal_var=False)
    low, high = test.confidence_interval(CONFIDENCE)
    diff = np.log(arm).mean() - np.log(reference).mean()
    return 100 * np.expm1(diff), 100 * np.expm1(low), 100 * np.expm1(high), float(test.pvalue)


def cell_rows(key: tuple, runs: pd.DataFrame) -> pd.DataFrame:
    """Return every non-reference cell of one key against 512 / 16384, Holm-adjusted within the key."""
    reference = runs[runs["level"] == REFERENCE]
    rows = []
    for level, arm in runs[runs["level"] != REFERENCE].groupby("level", sort=True):
        energy = welch_log(arm["window_energy"].to_numpy(), reference["window_energy"].to_numpy())
        log_time = np.log(arm["run_time_s"]).mean() - np.log(reference["run_time_s"]).mean()
        log_energy = np.log(arm["window_energy"]).mean() - np.log(reference["window_energy"]).mean()
        rows.append({**dict(zip(KEY, key, strict=True)), "level": level, "n_arm": len(arm), "n_reference": len(reference),
                     "energy_pct": energy[0], "energy_low": energy[1], "energy_high": energy[2], "energy_p": energy[3],
                     "time_pct": 100 * np.expm1(log_time), "power_pct": 100 * np.expm1(log_energy - log_time),
                     "f1_delta_pp": 100 * (arm["f1"].mean() - reference["f1"].mean()),
                     "redocred_delta_pp": 100 * (arm["redocred_f1"].mean() - reference["redocred_f1"].mean()),
                     "f1_per_j_pct": 100 * ((arm["f1"].mean() / reference["f1"].mean()) * np.exp(-log_energy) - 1)})
    table = pd.DataFrame(rows)
    table["energy_p_holm"] = holm_adjusted(table["energy_p"].to_numpy())
    return table.assign(detected=table["energy_p_holm"] < 1 - CONFIDENCE)


def key_spread(key: tuple, runs: pd.DataFrame) -> dict[str, object]:
    """Return the worst / best cell spread of energy, time and power and the F1 range of one key."""
    cells = runs.groupby("level").agg(energy=("window_energy", lambda x: np.exp(np.log(x).mean())),
                                      time=("run_time_s", lambda x: np.exp(np.log(x).mean())), f1=("f1", "mean"),
                                      redocred=("redocred_f1", "mean"))
    worst, best = cells["energy"].idxmax(), cells["energy"].idxmin()
    log_e = np.log(cells.loc[worst, "energy"] / cells.loc[best, "energy"])
    log_t = np.log(cells.loc[worst, "time"] / cells.loc[best, "time"])
    efficiency = cells["f1"] / cells["energy"]
    return {**dict(zip(KEY, key, strict=True)), "best_cell": best, "worst_cell": worst,
            "energy_spread_pct": 100 * np.expm1(log_e), "time_of_spread_pct": 100 * np.expm1(log_t),
            "power_of_spread_pct": 100 * np.expm1(log_e - log_t),
            "best_vs_reference_pct": 100 * (cells.loc[best, "energy"] / cells.loc[REFERENCE, "energy"] - 1),
            "worst_vs_reference_pct": 100 * (cells.loc[worst, "energy"] / cells.loc[REFERENCE, "energy"] - 1),
            "time_spread_pct": 100 * (cells["time"].max() / cells["time"].min() - 1),
            "f1_range_pp": 100 * (cells["f1"].max() - cells["f1"].min()),
            "redocred_range_pp": 100 * (cells["redocred"].max() - cells["redocred"].min()),
            "f1_per_j_spread_pct": 100 * (efficiency.max() / efficiency.min() - 1)}


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True, help="runs.csv of energy-model-performance-sets (B0)")
    parser.add_argument("--quality", type=Path, required=True, help="per-run quality table (rescored NER F1)")
    parser.add_argument("--redocred", type=Path, required=True, help="per-run Re-DocRED table (collect_redocred_runs.py)")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-cell contrasts and the per-key spreads."""
    args = parse_args(argv)
    runs = full_grid(with_f1(pd.read_csv(args.runs), pd.read_csv(args.quality, low_memory=False), pd.read_csv(args.redocred)))
    groups = list(runs.groupby(KEY, sort=True))
    cells = pd.concat([cell_rows(key, part) for key, part in groups], ignore_index=True)
    keys = pd.DataFrame([key_spread(key, part) for key, part in groups])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.output_dir / "serving_cells.csv", index=False)
    keys.to_csv(args.output_dir / "serving_keys.csv", index=False)
    print(keys.drop(columns=["study"]).round(2).to_string(index=False))
    print(f"\ncells detected (Holm within key, 90 %): {int(cells['detected'].sum())} of {len(cells)}")


if __name__ == "__main__":
    main()
