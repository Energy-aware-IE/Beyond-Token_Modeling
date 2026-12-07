"""Slide figure: energy per request against output tokens per request for plain JSON, DST and the JSON grammar.

One panel per LLM, one colour per task. Each point is the mean over the repetitions of one format at the baseline cell
(``max_num_seqs`` 512, ``max_num_batched_tokens`` 16,384): NER and MasakhaNER from the F0 series, EE and RE from the
serving grid (the same runs as ``format_static_dynamic.py``). A thin line joins plain JSON and DST of one task: if a
format acts only through its tokens, the grammar point of that task lies near the same line. Absolute values are
shown for the mechanism (slope ~ decode cost, level ~ prompt cost); the paper uses the relative changes
(``rq2_tokens``), which carry the intervals.

    uv run python scripts/format_absolute_figure.py --ie-b0 <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --f0 <data>/energy_model/2026-11-27_f0/windows.csv --out results/artifacts/presentation
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from format_f0_contrasts import F0_OVERRIDE, prepared  # noqa: E402
from format_grid_contrasts import families  # noqa: E402

from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config  # noqa: E402
from energy_ie_llm.env import load_environment  # noqa: E402

RUN = ["model", "task", "fmt", "repetition"]
LLM = {"gemma-4-E4B-it": "Gemma-E4B", "gemma-4-12B-it": "Gemma-12B", "qwen-3.5-35B-A3B": "Qwen-35B",
       "llama-3-3-70B-it": "Llama-70B"}
TASK_COLOR = {"ner": ("NER", "#2a78d6"), "masakha": ("MasakhaNER", "#1baf7a"), "ee": ("EE", "#8e44ad"),
              "re": ("RE", "#eb6834")}
# Plain JSON is drawn last as a large open ring, so the grammar point at almost the same tokens stays visible inside.
FORMAT_MARKER = {"dst/none": ("o", "DST", None, 5.5), "json/xgrammar": ("^", "JSON + grammar", None, 4.5),
                 "json/none": ("o", "plain JSON", "none", 9.0)}
SURFACE, TEXT, GRID = "#fcfcfb", "#0b0b0b", "#e5e5e5"


def per_request(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM x task x format the mean over runs of energy and output tokens per request."""
    runs = windows.groupby(RUN)[["energy_j", "n_gen_tokens", "n_requests"]].sum()
    assert (runs["n_requests"] > 0).all(), "a run without requests"
    runs = runs.assign(energy=runs["energy_j"] / runs["n_requests"], tokens=runs["n_gen_tokens"] / runs["n_requests"])
    return runs.groupby(["model", "task", "fmt"])[["energy", "tokens"]].mean().reset_index()


def points(f0: Path, ie_b0: Path) -> pd.DataFrame:
    """Return the per-request means of both series; every LLM x task has all three formats."""
    parts = [per_request(prepared(f0, load_config(DEFAULT_CONFIG, [F0_OVERRIDE])))]
    parts += [per_request(family.windows) for family in families(prepared(ie_b0, load_config(DEFAULT_CONFIG)))]
    table = pd.concat(parts, ignore_index=True)
    table = table[table["fmt"].isin(FORMAT_MARKER)]
    counts = table.groupby(["model", "task"])["fmt"].nunique()
    assert len(counts) == len(LLM) * len(TASK_COLOR) and (counts == len(FORMAT_MARKER)).all(), "missing formats"
    return table


def panel(ax: plt.Axes, table: pd.DataFrame) -> None:
    """Draw the JSON-DST line and the three format points of every task of one LLM."""
    for task, (_, color) in TASK_COLOR.items():
        part = table[table["task"] == task].set_index("fmt")
        ends = part.loc[["json/none", "dst/none"]]
        ax.plot(ends["tokens"], ends["energy"], color=color, lw=0.8, alpha=0.7, zorder=1)
        for fmt, (marker, _, face, size) in FORMAT_MARKER.items():
            ax.plot(part.loc[fmt, "tokens"], part.loc[fmt, "energy"], marker, ms=size, mfc=face or color, mec=color,
                    mew=1.1, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
    ax.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=0.5, which="major")
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure(table: pd.DataFrame) -> plt.Figure:
    """Four panels (LLMs) with shared log axes and one legend."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharex=True, sharey=True, facecolor=SURFACE)
    for ax, (model, name) in zip(axes, LLM.items(), strict=True):
        panel(ax, table[table["model"] == model])
        ax.set_title(name, fontsize=10, color=TEXT)
        ax.set_xlabel("output tokens per request", fontsize=9)
    axes[0].set_ylabel("GPU energy per request (J)", fontsize=9)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=7, color=c, label=n) for n, c in TASK_COLOR.values()]
    handles += [plt.Line2D([], [], marker=m, ls="", ms=min(s, 7), mfc=f or TEXT, mec=TEXT, label=n)
                for m, n, f, s in FORMAT_MARKER.values()]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``format_absolute.{pdf,png}`` and print the plotted means."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--ie-b0", "--f0", "--out"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    load_environment()
    table = points(args.f0, args.ie_b0)
    print(table.round(2).to_string(index=False))
    fig = figure(table)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "format_absolute.pdf")
    fig.savefig(args.out / "format_absolute.png", dpi=200)


if __name__ == "__main__":
    main()
