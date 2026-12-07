"""RQ2: split the energy change of the DST and grammar variants into run time (static energy) and work (dynamic energy).

Energy of a run = static energy (loaded-idle power x active time) + dynamic energy (work above idle). For each variant
against plain JSON of the same series, LLM and task, the change of the mean run energy is split into the change of the
static energy and of the dynamic energy, both in per cent of the plain JSON energy, so the two parts add up exactly.

    uv run python scripts/format_static_dynamic.py --ie-b0 <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --f0 <data>/energy_model/2026-11-27_f0/windows.csv --output-dir <data>/energy_model/<date>_static_dynamic
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from format_f0_contrasts import F0_OVERRIDE, REFERENCE, prepared
from format_grid_contrasts import ARMS, families

from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.env import load_environment

RUN = ["model", "task", "fmt", "repetition"]


def run_split(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per run the energy, time and static energy (every window must carry its idle-power estimate)."""
    assert windows["e_static_j"].notna().all(), "a window has no loaded-idle power"
    runs = windows.groupby(RUN)[["energy_j", "e_static_j", "time_s", "n_gen_tokens"]].sum().reset_index()
    return runs.assign(dynamic_j=runs["energy_j"] - runs["e_static_j"])


def split_rows(runs: pd.DataFrame, series: str) -> list[dict[str, object]]:
    """Return each variant's change of energy split into static and dynamic parts (% of the plain JSON energy)."""
    rows = []
    for (model, task), part in runs.groupby(["model", "task"]):
        means = part.groupby("fmt")[["energy_j", "e_static_j", "dynamic_j", "time_s", "n_gen_tokens"]].mean()
        ref = means.loc[REFERENCE]
        for arm in ARMS:
            d = means.loc[arm] - ref
            total = 100 * d["energy_j"] / ref["energy_j"]
            static, dynamic = 100 * d["e_static_j"] / ref["energy_j"], 100 * d["dynamic_j"] / ref["energy_j"]
            assert abs(total - static - dynamic) < 1e-9, "parts do not add up"
            rows.append({"series": series, "model": model, "task": task, "arm": arm, "energy_pct": total,
                         "static_points": static, "dynamic_points": dynamic, "dynamic_share": dynamic / total,
                         "time_pct": 100 * d["time_s"] / ref["time_s"],
                         "output_tokens_pct": 100 * d["n_gen_tokens"] / ref["n_gen_tokens"],
                         "static_share_json": ref["e_static_j"] / ref["energy_j"]})
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    """Write the split for both series of experiments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--ie-b0", "--f0", "--output-dir"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    load_environment()
    f0 = prepared(args.f0, load_config(DEFAULT_CONFIG, [F0_OVERRIDE]))
    rows = split_rows(run_split(f0), "first")
    for family in families(prepared(args.ie_b0, load_config(DEFAULT_CONFIG))):
        rows += split_rows(run_split(family.windows), "second")
    table = pd.DataFrame(rows)
    assert len(table) == 32, "expected 2 series x 2 tasks x 4 LLMs x 2 arms"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "static_dynamic.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
