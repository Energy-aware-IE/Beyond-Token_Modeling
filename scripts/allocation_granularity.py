"""Energy of whole-node vs shared-node allocation per LLM x task (ICS validation plan P2.8) and the idle floor.

Inputs: the node power model (``node-power fit``) and a GPU-boundary window table (energy-model windows.csv).

    uv run python scripts/allocation_granularity.py data/node_power/2026-11-26_x0/node_power_model.json \
        data/energy_model/2026-11-14_ladder2/windows.csv data/node_power/2026-11-26_x0/allocation_granularity.csv

Per study x LLM x task: energy at the allocation boundary (job's GPUs + its GPU-count share of the node's base power;
a shared node) and at the node boundary (an exclusive node, idle GPUs included); the extra cost of exclusive
allocation; and the idle floor (power drawn with no work: base power, idle GPUs, the job's GPUs at loaded-idle
power P_idle) as a share of energy at each boundary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.node_power.boundary import NodePowerModel

KEY = ["study", "client_protocol", "model", "n_gpus", "task"]


def granularity(windows: pd.DataFrame, model: NodePowerModel) -> pd.DataFrame:
    """Summed energies and idle floors per study x LLM x task (pre and post client protocol never pooled)."""
    t, gpu, n = windows["time_s"], windows["energy_j"], windows["n_gpus"]
    loaded_idle = windows["e_static_j"]  # the job's GPUs at loaded-idle power x time (p_idle_w is per job; RQ2)
    # The idle floor at a boundary is that boundary applied to the loaded-idle GPU energy.
    parts = windows.assign(
        gpu_j=gpu, allocation_j=model.allocation_j(gpu, t, n), node_j=model.node_j(gpu, t, n),
        floor_gpu_j=loaded_idle, floor_allocation_j=model.allocation_j(loaded_idle, t, n),
        floor_node_j=model.node_j(loaded_idle, t, n))
    columns = ["gpu_j", "allocation_j", "node_j", "floor_gpu_j", "floor_allocation_j", "floor_node_j"]
    table = parts.groupby(KEY)[columns].sum().reset_index()
    return table.assign(
        node_over_allocation=table["node_j"] / table["allocation_j"],
        allocation_over_gpu=table["allocation_j"] / table["gpu_j"],
        node_over_gpu=table["node_j"] / table["gpu_j"],
        **{f"floor_share_{b}": table[f"floor_{b}_j"] / table[f"{b}_j"] for b in ("gpu", "allocation", "node")})


def main() -> None:
    """Write the table and print it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    windows = pd.read_csv(args.windows, keep_default_na=False, na_values=[""])
    assert windows["e_static_j"].notna().all(), "windows without loaded-idle energy"
    table = granularity(windows, NodePowerModel.read(args.model))
    table.to_csv(args.output, index=False)
    shown = ["study", "model", "n_gpus", "task", "allocation_over_gpu", "node_over_gpu", "node_over_allocation",
             "floor_share_gpu", "floor_share_allocation", "floor_share_node"]
    print(table[shown].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
