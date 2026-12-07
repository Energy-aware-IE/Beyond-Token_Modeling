"""RQ3 figure: energy vs TPOT of every serving cell, relative to its key's baseline cell (512 / 16384).

One point per key (LLM x task x format x backend x study) x serving cell from ``performance_cells.csv`` of
``energy-model-performance``; x = TPOT change, y = energy change, both in % of the key's baseline cell; colour and
marker = ``max_num_seqs`` (ordinal blue ramp + distinct markers, readable in greyscale); one panel per task.
Single ACM column (3.33 in).

    uv run python scripts/figure_rq3_energy_tpot.py data/energy_model/2026-11-25_performance/performance_cells.csv \
        results/artifacts/rq_energy_model/rq3_energy_tpot.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

KEY = ["model", "task", "file_type", "decoding", "study"]
BASELINE = "512/16384"
# Ordinal one-hue ramp (reference palette, blue steps 250 / 450 / 650) plus a marker per level.
SEQS_STYLE = {256: ("#84b9f3", "o"), 512: ("#257de0", "s"), 768: ("#0f4a96", "^")}
TASKS = {"ner": "NER", "masakha": "MasakhaNER", "ee": "EE", "re": "RE"}
TEXT, GRID = "#333333", "#e5e5e5"


def relative_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Energy and TPOT change (%) of every cell against its key's baseline cell."""
    base = cells[cells["level"] == BASELINE].set_index(KEY)[["energy_j", "tpot_s"]]
    assert not base.index.duplicated().any(), "two baseline cells in one key"
    joined = cells.join(base, on=KEY, rsuffix="_base")
    assert joined["energy_j_base"].notna().all(), "a key without its baseline cell"
    return joined.assign(d_energy_pct=100 * (joined["energy_j"] / joined["energy_j_base"] - 1),
                         d_tpot_pct=100 * (joined["tpot_s"] / joined["tpot_s_base"] - 1),
                         max_num_seqs=joined["level"].str.split("/").str[0].astype(int))


def draw(table: pd.DataFrame, output: Path) -> None:
    """Four task panels sharing both axes; the baseline cell sits at the origin."""
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.9), sharex=True, sharey=True)
    for ax, (task, label) in zip(axes.flat, TASKS.items(), strict=True):
        part = table[table["task"] == task]
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        for seqs, (color, marker) in SEQS_STYLE.items():
            points = part[part["max_num_seqs"] == seqs]
            ax.scatter(points["d_tpot_pct"], points["d_energy_pct"], s=9, c=color, marker=marker,
                       edgecolors="white", linewidths=0.3, label=str(seqs), zorder=2)
        ax.set_title(label, fontsize=7, color=TEXT, pad=2)
        ax.tick_params(length=2, width=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.supxlabel("TPOT vs baseline cell (%)", fontsize=7, color=TEXT, y=0.035)
    fig.supylabel("Energy vs baseline cell (%)", fontsize=7, color=TEXT, x=0.035)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="max_num_seqs", loc="upper center", ncol=3, frameon=False, fontsize=6,
               title_fontsize=6, bbox_to_anchor=(0.55, 1.01), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(rect=(0.04, 0.05, 1, 0.92), h_pad=0.6, w_pad=0.4)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=200)


def main() -> None:
    """Build and save the figure; print the extremes for the caption."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cells", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = relative_cells(pd.read_csv(args.cells, keep_default_na=False, na_values=[""]))
    assert set(table["task"]) <= set(TASKS) and set(table["max_num_seqs"]) <= set(SEQS_STYLE), "unexpected task or level"
    draw(table, args.output)
    print(table.groupby(["task", "max_num_seqs"])[["d_tpot_pct", "d_energy_pct"]].median().round(1).to_string())


if __name__ == "__main__":
    main()
