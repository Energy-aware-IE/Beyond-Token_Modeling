"""Does the equation pick an energy-efficient serving setting? Selection by the lowest predicted energy (held-out cells).

For every key (LLM x task x format x study of the serving grid) and every set of held-out predictions, the setting with
the lowest **predicted** energy is selected, and its **measured** energy is compared with the measured best setting of
the key and with the default setting (``max_num_seqs`` 512, ``max_num_batched_tokens`` 16,384). A prediction that is
accurate per cell can still pick the wrong setting when two settings are close, so this is reported apart from the cell
error. Energy of a cell = mean window energy (``measured_j`` / ``predicted_j`` of the cell tables), comparable within a
key because all its cells serve the same windows.

Inputs: ``predictive_cells.csv`` (one draw, every scenario and evaluation of ``energy-model-predictive``) and
``few_runs_cells.csv`` (several draws, ``few_runs.py``); a source with a ``draw`` column is evaluated per draw and the
metrics are averaged over draws. Only the cells that a source predicts are compared (in the few-runs sources, the
settings measured for the fit are not among them).

    uv run python scripts/setting_selection.py --windows data/energy_model/2026-11-14_ladder2/windows.csv \\
        --source "new serving setting, before the run=data/energy_model/2026-12-03_short_pilot_share/predictive_cells.csv|held-out serving cell|cache share from pilot +" \\
        --output data/energy_model/2026-12-03_setting_selection.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GRID = ("B0_serving_sweep", "B0_serving_sweep_ner_postfix", "B0_serving_sweep_ee_postfix")
DEFAULT = (512, 16384)
CELL_COLUMNS = ["cell", "study", "file_type", "decoding", "max_num_seqs", "max_num_batched_tokens"]
KEY = ["model", "task", "study", "file_type", "decoding"]


@dataclass(frozen=True)
class Source:
    """One set of held-out predictions: a label, the cell table, the evaluation and the scenario prefix."""

    label: str
    path: Path
    evaluation: str
    scenario: str

    @classmethod
    def parse(cls, text: str) -> Source:
        """Parse ``label=path|evaluation|scenario prefix``."""
        label, rest = text.split("=", 1)
        path, evaluation, scenario = rest.split("|")
        return cls(label, Path(path), evaluation, scenario)

    def cells(self, cell_settings: pd.DataFrame) -> pd.DataFrame:
        """Return the source's grid cells with their key and setting (a ``draw`` column is added if absent)."""
        table = pd.read_csv(self.path)
        part = table[(table["evaluation"] == self.evaluation) & table["scenario"].str.startswith(self.scenario)]
        assert part["scenario"].nunique() == 1, f"{self.label}: scenario prefix matches {part['scenario'].unique()}"
        part = part.merge(cell_settings, on=["cell", "study"], how="inner", validate="many_to_one")
        assert len(part), f"{self.label}: no grid cell"
        return part if "draw" in part.columns else part.assign(draw=0)


def cell_settings(windows: Path) -> pd.DataFrame:
    """Return the serving setting and format of every grid cell."""
    frame = pd.read_csv(windows, usecols=CELL_COLUMNS, low_memory=False).drop_duplicates()
    frame = frame[frame["study"].isin(GRID)]
    assert not frame.duplicated(["cell", "study"]).any(), "a grid cell has two settings"
    return frame


def select(key_cells: pd.DataFrame) -> dict[str, float]:
    """Return the selection metrics of one key in one draw (``nan`` vs default when the default was not predicted)."""
    chosen = key_cells.loc[key_cells["predicted_j"].idxmin()]
    best = key_cells["measured_j"].min()
    default = key_cells[(key_cells["max_num_seqs"] == DEFAULT[0]) & (key_cells["max_num_batched_tokens"] == DEFAULT[1])]
    default_j = float(default["measured_j"].iloc[0]) if len(default) else np.nan
    return {"settings": len(key_cells), "hit": float(chosen["measured_j"] == best),
            "regret_pct": 100 * (chosen["measured_j"] / best - 1),
            "chosen_vs_default_pct": 100 * (chosen["measured_j"] / default_j - 1),
            "best_vs_default_pct": 100 * (best / default_j - 1),
            "spread_pct": 100 * (key_cells["measured_j"].max() / best - 1)}


def evaluate(source: Source, settings: pd.DataFrame) -> pd.DataFrame:
    """Return per key the selection metrics averaged over the source's draws."""
    cells = source.cells(settings)
    rows = [{**dict(zip(KEY, key, strict=True)), "draw": draw, **select(group)}
            for (*key, draw), group in cells.groupby([*KEY, "draw"]) if len(group) >= 2]
    per_draw = pd.DataFrame(rows)
    return per_draw.groupby(KEY).mean(numeric_only=True).drop(columns="draw").reset_index().assign(source=source.label)


def summary(keys: pd.DataFrame) -> pd.DataFrame:
    """Return per source the mean and maximum regret, the hit rate and the savings against the default."""
    return keys.groupby("source", sort=False).agg(
        keys=("regret_pct", "size"), hit_rate=("hit", "mean"), regret_mean=("regret_pct", "mean"),
        regret_median=("regret_pct", "median"), regret_max=("regret_pct", "max"),
        chosen_vs_default=("chosen_vs_default_pct", "mean"), best_vs_default=("best_vs_default_pct", "mean"),
        spread_mean=("spread_pct", "mean"))


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-key metrics and print the summary per source."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows", type=Path, required=True, help="windows.csv of the B0 ladder (cell settings)")
    parser.add_argument("--source", action="append", required=True, help="label=path|evaluation|scenario prefix")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = cell_settings(args.windows)
    keys = pd.concat([evaluate(Source.parse(text), settings) for text in args.source], ignore_index=True)
    keys.to_csv(args.output, index=False)
    table = summary(keys)
    table.to_csv(args.output.with_name(args.output.stem + "_summary.csv"))
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
