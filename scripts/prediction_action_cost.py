"""Cost of the standard actions of the before-run prediction (P, M, S) relative to one full run of the task.

For every LLM x task at the default cell (plain JSON, ``max_num_seqs`` 512, ``max_num_batched_tokens`` 16,384), the cost
of one action is given as a share of the GPU energy (and time) of one full run, the mean over its repetitions:

- **P (pilot)**: the energy and time of the real short pilot runs (``P1_short_pilot`` windows, 50 requests per window key);
- **M (measured partial run)**: the share of a full run's energy and time in ``groups`` random languages (all prompt
  styles), mean over random choices; EE and RE have one language, so M is the whole run there;
- **S (vLLM start)**: the server start-up time from the vLLM log (first line to "Available routes are"; and to the KV
  cache report, which is all that S needs), its energy estimated as loaded-idle power x time (a lower bound: loading the
  weights and capturing graphs draw more than idle power).

Energies are GPU energy over the active windows (start-up of the measured runs not included).

    uv run python scripts/prediction_action_cost.py --windows data/energy_model/2026-11-14_ladder2/windows.csv \\
        --pilot-windows data/energy_model/2026-12-03_p1_windows/windows.csv \\
        --pilot-runs /data/backup_ics2027/runs/P1_short_pilot --output data/energy_model/2026-12-03_action_cost.csv
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

GRID = ("B0_serving_sweep", "B0_serving_sweep_ner_postfix", "B0_serving_sweep_ee_postfix")
DEFAULT_CELL = (512, 16384)
KEY = ["model", "task"]
RUN = [*KEY, "repetition"]
STAMP = r"INFO (\d\d-\d\d \d\d:\d\d:\d\d)"
READY, KV_REPORT = "Available routes are", "KV cache size"


def default_runs(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the plain-JSON windows of the grid's default cell."""
    part = windows[(windows["file_type"] == "json") & (windows["decoding"] == "none") & windows["study"].isin(GRID)
                   & (windows["max_num_seqs"] == DEFAULT_CELL[0]) & (windows["max_num_batched_tokens"] == DEFAULT_CELL[1])]
    assert len(part), "no default-cell windows"
    return part


def full_run(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM x task the mean energy, time and requests of one full run."""
    runs = windows.groupby(RUN).agg(full_j=("energy_j", "sum"), full_s=("time_s", "sum"), requests=("n_requests", "sum"))
    return runs.groupby(KEY).mean()


def partial_share(windows: pd.DataFrame, groups: int, draws: int, seed: int) -> pd.DataFrame:
    """Return per LLM x task the mean share of a run's energy, time and requests in ``groups`` random languages."""
    rng, rows = np.random.default_rng(seed), []
    for (model, task, _), run in windows.groupby(RUN):
        by_group = run.groupby("group")[["energy_j", "time_s", "n_requests"]].sum()
        names, k = by_group.index.to_numpy(), min(groups, by_group.index.nunique())
        picks = [by_group.loc[rng.choice(names, k, replace=False)].sum() / by_group.sum() for _ in range(draws)]
        rows.append({"model": model, "task": task, **pd.DataFrame(picks).mean().add_prefix("m_share_").to_dict()})
    return pd.DataFrame(rows).groupby(KEY).mean()


def pilot_cost(pilot_windows: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM x task the mean energy and time of one real short pilot run."""
    runs = pilot_windows.groupby(RUN).agg(pilot_j=("energy_j", "sum"), pilot_s=("time_s", "sum"))
    return runs.groupby(KEY).mean()


def seconds_until(log: str, marker: str) -> float:
    """Return the seconds from the first timestamped vLLM log line to the first line containing ``marker``."""
    first, hit = re.search(STAMP, log), re.search(STAMP + r"[^\n]*" + re.escape(marker), log)
    if not (first and hit):
        return float("nan")
    parse = lambda text: datetime.strptime(text, "%m-%d %H:%M:%S")  # noqa: E731
    return (parse(hit.group(1)) - parse(first.group(1))).total_seconds()


def start_up(pilot_runs: Path) -> pd.DataFrame:
    """Return per LLM x task the mean server start-up time (to readiness and to the KV cache report)."""
    rows = []
    for log in pilot_runs.glob("*/rep*/logs/services/vllm_*.log"):
        task, model = log.parents[3].name.split("__")[:2]
        text = log.read_text(errors="ignore")
        rows.append({"model": model, "task": task, "start_s": seconds_until(text, READY),
                     "kv_report_s": seconds_until(text, KV_REPORT)})
    assert rows, f"no vLLM logs under {pilot_runs}"
    return pd.DataFrame(rows).groupby(KEY).mean()


def cost_table(windows: pd.DataFrame, pilot_windows: pd.DataFrame, pilot_runs: Path, groups: int) -> pd.DataFrame:
    """Return the cost of P, M and S per LLM x task as % of one full run."""
    runs = default_runs(windows)
    idle = runs.groupby("model")["p_idle_w"].median().rename("idle_w")
    table = (full_run(runs).join(partial_share(runs, groups, draws=200, seed=0)).join(pilot_cost(pilot_windows))
             .join(start_up(pilot_runs)).join(idle, on="model"))
    return table.assign(
        P_energy_pct=100 * table["pilot_j"] / table["full_j"], P_time_pct=100 * table["pilot_s"] / table["full_s"],
        M_requests_pct=100 * table["m_share_n_requests"], M_energy_pct=100 * table["m_share_energy_j"],
        S_energy_pct=100 * table["kv_report_s"] * table["idle_w"] / table["full_j"],
        S_ready_energy_pct=100 * table["start_s"] * table["idle_w"] / table["full_j"])


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per LLM x task costs and print the means per task."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows", type=Path, required=True, help="windows.csv of the B0 ladder")
    parser.add_argument("--pilot-windows", type=Path, required=True, help="windows.csv of P1_short_pilot")
    parser.add_argument("--pilot-runs", type=Path, required=True, help="run directory of P1_short_pilot (vLLM logs)")
    parser.add_argument("--groups", type=int, default=3, help="languages in a measured partial run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    table = cost_table(pd.read_csv(args.windows, low_memory=False), pd.read_csv(args.pilot_windows, low_memory=False),
                       args.pilot_runs, args.groups)
    table.to_csv(args.output)
    columns = ["M_requests_pct", "M_energy_pct", "P_energy_pct", "P_time_pct", "kv_report_s", "start_s", "S_energy_pct"]
    print(table.groupby(level="task")[columns].mean().round(1).to_string())


if __name__ == "__main__":
    main()
