"""Before-run prediction for a task that was never run: cache share from a real short pilot vs the other sources.

Reads the per-cell errors (mean over pilot draws) of ``energy-model-predictive`` run with
``config/analysis/energy_model_short_pilot.yaml`` and keeps the plain-JSON cells, because the short pilot runs
(P1_short_pilot) exist only in plain JSON. On these cells it reports, per evaluation, the mean cell error of every
scenario with its 90 % LLM x task cluster interval and the paired difference to the scenario whose cache share comes
from another full run of the task (the paper's main before-run numbers).

    uv run python scripts/short_pilot_comparison.py --predictive-dir data/energy_model/2026-12-03_short_pilot_share \
        --windows data/energy_model/2026-11-14_ladder2/windows.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.energy_model.predictive_uncertainty import ClusterBootstrap, intervals

REFERENCE_PREFIX = "cache share from pilot +"
PLAIN = ("json", "none")


def plain_cells(windows: Path) -> set[str]:
    """Return the cell ids whose windows are plain JSON without constrained decoding."""
    frame = pd.read_csv(windows, usecols=["cell", "file_type", "decoding"], low_memory=False).drop_duplicates()
    assert not frame.duplicated("cell").any(), "a cell has windows of several formats"
    return set(frame.loc[(frame["file_type"] == PLAIN[0]) & (frame["decoding"] == PLAIN[1]), "cell"])


def comparison(cells: pd.DataFrame, plain: set[str]) -> pd.DataFrame:
    """Return the cluster intervals of every scenario on the plain-JSON cells, paired with the full-run share."""
    part = cells[cells["cell"].isin(plain)]
    assert len(part), "no plain-JSON cell"
    references = [s for s in part["scenario"].unique() if s.startswith(REFERENCE_PREFIX)]
    assert len(references) == 1, f"expected one full-run pilot scenario, got {references}"
    return intervals(part, references[0], ClusterBootstrap())


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``short_pilot_comparison.csv`` next to the predictive outputs and print it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictive-dir", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    args = parser.parse_args(argv)
    cells = pd.read_csv(args.predictive_dir / "predictive_draw_cells.csv")
    table = comparison(cells, plain_cells(args.windows))
    table.to_csv(args.predictive_dir / "short_pilot_comparison.csv", index=False)
    shown = table.assign(scenario=table["scenario"].str.split(" \\+ ").str[0])
    print(shown[["evaluation", "scenario", "n_cells", "mean_cell_ape", "low", "high", "delta", "delta_low", "delta_high"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
