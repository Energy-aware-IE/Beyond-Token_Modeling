"""Compare energy-model conclusions across measurement boundaries (ICS validation plan P1.2, P2.7).

Reads the outputs of ``energy-model`` and ``energy-model-performance`` run on the same windows moved to the GPU,
allocation and node boundaries (``node-power boundary``) and writes one table per conclusion:

    uv run python scripts/compare_boundaries.py data/energy_model/2026-11-26_boundary

Outputs in the given directory: ``compare_rq1_ladder.csv`` (main rung, NNLS, per evaluation),
``compare_rq1_thresholds.csv``, ``compare_rq2_formats.csv``, ``compare_h4_optimal_cells.csv``,
``compare_rq3_performance.csv``. Static (idle-floor) shares per boundary are in ``scripts/allocation_granularity.py``:
``energy-model`` recomputes ``e_static_j`` from the GPU's loaded-idle power, so its ``static_share.csv`` stays
GPU-only on moved windows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BOUNDARIES = ("gpu", "allocation", "node")
MAIN_RUNG = "L4c-a recompute as prefill"
ESTIMATOR = "NonNegativeRelativeLeastSquares"
CELL_KEY = ["model", "task", "file_type", "decoding", "study"]


def read(root: Path, name: str, key: list[str]) -> pd.DataFrame:
    """One output table of every boundary, stacked with a ``boundary`` column; ``key`` must be unique per boundary."""
    tables = [pd.read_csv(root / b / name, keep_default_na=False, na_values=[""]).assign(boundary=b) for b in BOUNDARIES]
    table = pd.concat(tables, ignore_index=True)
    assert not table.duplicated([*key, "boundary"]).any(), f"{name}: rows not unique per {key}"
    return table


def ladder(root: Path) -> pd.DataFrame:
    """RQ1: cell errors of the main rung and the literature forms per evaluation and boundary."""
    table = read(root, "ladder_scores.csv", ["evaluation", "rung", "estimator"])
    table = table[(table["estimator"] == ESTIMATOR)
                  & (table["rung"].str.startswith(MAIN_RUNG) | table["rung"].str.startswith("B "))]
    wide = table.pivot(index=["evaluation", "rung"], columns="boundary", values=["mean_cell_ape", "max_cell_ape"])
    return wide[[(metric, b) for metric in ("mean_cell_ape", "max_cell_ape") for b in BOUNDARIES]]


def thresholds(root: Path) -> pd.DataFrame:
    """RQ1 transfer: LLM x held-out task pairs passing the thresholds, main rung."""
    table = read(root, "thresholds.csv", ["evaluation", "rung", "estimator", "model", "task"])
    table = table[(table["estimator"] == ESTIMATOR) & table["rung"].str.startswith(MAIN_RUNG)
                  & (table["status"] == "evaluated")]
    return table.pivot(index=["evaluation", "model", "task"], columns="boundary", values=["median_cell_ape", "passes"])


def formats(root: Path) -> pd.DataFrame:
    """RQ2: energy change of each output format vs json at the baseline cell, per boundary."""
    key = ["model", "task", "client_protocol", "level"]
    table = read(root, "mechanism_formats.csv", key)
    return table.pivot(index=key, columns="boundary", values="d_energy_pct")[list(BOUNDARIES)]


def optimal_cells(root: Path) -> pd.DataFrame:
    """H4 / RQ2: energy-best serving cell per key and its saving vs the baseline cell, per boundary."""
    table = read(root, "optimal_cells.csv", CELL_KEY)
    wide = table.pivot(index=CELL_KEY, columns="boundary",
                       values=["energy_best_cell", "energy_saving_vs_reference_pct",
                                     "energy_penalty_of_time_best_pct", "time_penalty_of_energy_best_pct"])
    for b in BOUNDARIES[1:]:
        wide[("same_best_as_gpu", b)] = wide[("energy_best_cell", b)] == wide[("energy_best_cell", "gpu")]
    return wide


def performance(root: Path) -> pd.DataFrame:
    """RQ3: agreement of energy-best and metric-best cells per metric, per boundary."""
    table = read(root, "performance/performance_summary.csv", ["metric"])
    return table.pivot(index="metric", columns="boundary",
                             values=["same_cell_share", "energy_penalty_median", "energy_penalty_max",
                                     "metric_penalty_median", "rank_agreement_median"])


def main() -> None:
    """Write the comparison tables and print the headline numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    tables = {"rq1_ladder": ladder(root), "rq1_thresholds": thresholds(root), "rq2_formats": formats(root),
              "h4_optimal_cells": optimal_cells(root), "rq3_performance": performance(root)}
    for name, table in tables.items():
        table.to_csv(root / f"compare_{name}.csv")
    pd.set_option("display.width", 220)
    print(tables["rq1_ladder"].round(2).to_string())
    passes = tables["rq1_thresholds"]["passes"].groupby(level="evaluation").sum()
    print("threshold passes (main rung):\n", passes.to_string())
    cells = tables["h4_optimal_cells"]
    print("energy-best cell same as at the GPU boundary:",
          {b: round(float(cells[("same_best_as_gpu", b)].mean()), 3) for b in BOUNDARIES[1:]})
    print("energy-best == time-best:", {b: round(float((cells[("energy_penalty_of_time_best_pct", b)] == 0).mean()), 3) for b in BOUNDARIES})
    print("saving of energy-best vs baseline cell, median / max %:",
          {b: (round(float(cells[("energy_saving_vs_reference_pct", b)].median()), 2),
               round(float(cells[("energy_saving_vs_reference_pct", b)].abs().max()), 2)) for b in BOUNDARIES})
    print(tables["rq3_performance"].round(3).to_string())
    f = tables["rq2_formats"]
    print("format effects: corr gpu vs node", round(float(f["gpu"].corr(f["node"])), 3),
          "; median |d| gpu / alloc / node", [round(float(f[b].abs().median()), 2) for b in BOUNDARIES],
          "; sign flips gpu->node", int(((f["gpu"] * f["node"]) < 0).sum()), "of", len(f))


if __name__ == "__main__":
    main()
