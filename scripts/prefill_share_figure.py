"""Slide figure: share of inference energy in prefill vs decode per task.

Bars: the average of two methods (BFCL: ours only); a black line spans the two estimates. Method 1: our estimate from
the L4c-a terms (computed prompt incl. recompute = prefill; output, steps and KV reads =
decode), values from ``results/findings-energy-model.md`` ("Where the energy goes per task", ``scripts/term_shares.py``).
Method 2: the maintainer's independent phase split, averaged over its LLMs (regression of each engine step's energy on the prefill and decode
tokens it ran), one marker per LLM (Gemma E4B, Gemma 12B, Qwen 35B; the Llama 70B split is marked invalid), read from
``--phase-shares`` (the TSV on branch dev/quantization).

    git show origin/dev/quantization:results/artifacts/rq_output_format/phase_shares.tsv > /tmp/phase_shares.tsv
    uv run python scripts/prefill_share_figure.py --phase-shares /tmp/phase_shares.tsv --out results/artifacts/presentation
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Our prefill shares (%) of predicted energy, L4c-a, from scripts/term_shares.py (findings-energy-model.md).
OURS = {"EE": 82.8, "MasakhaNER": 69.5, "NER": 56.4, "RE": 32.1, "BFCL (pycall)": 81.2, "BFCL (fc)": 49.3}
TASK_KEYS = {"ee": "EE", "masakha": "MasakhaNER", "ner": "NER", "re": "RE"}
VALID_MODELS = ("gemma-4-E4B-it", "gemma-4-12B-it", "qwen-3.5-35B-A3B")
ORDER = ["EE", "BFCL (pycall)", "MasakhaNER", "NER", "BFCL (fc)", "RE"]
ORANGE, BLUE = "#eb6834", "#2a78d6"
SURFACE, TEXT, MUTED, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c2"


def phase_shares(path: Path) -> pd.DataFrame:
    """Return the prefill energy share (%) of the maintainer's phase split, IE task x LLM."""
    table = pd.read_csv(path, sep="\t")
    table = table[(table["quantization"] == "none") & (table["target"] == "energy")
                  & table["model"].isin(VALID_MODELS)]
    assert len(table) == len(VALID_MODELS) * len(TASK_KEYS), "unexpected rows in the phase-share table"
    shares = table.pivot(index="task", columns="model", values="prefill").mul(100)
    return shares.rename(index=TASK_KEYS)


def method_estimates(shares: pd.DataFrame) -> pd.DataFrame:
    """Per task: prefill share (%) of our equation, of the second method (mean over its LLMs), and their average.

    BFCL has no second-method estimate; there the average is our value alone.
    """
    second = shares.mean(axis=1).reindex(ORDER)
    table = pd.DataFrame({"ours": pd.Series(OURS).reindex(ORDER), "second": second})
    assert table["ours"].notna().all(), "missing our estimate for a task"
    table["average"] = table[["ours", "second"]].mean(axis=1)  # NaN-skipping: BFCL falls back to ours
    assert table["average"].between(0, 100).all(), "prefill share outside 0-100 %"
    return table


def figure(shares: pd.DataFrame) -> plt.Figure:
    """Stacked 100 % bars (prefill, decode) per task at the average of both methods; a line spans the two estimates."""
    table = method_estimates(shares)
    print(table.round(1).to_string())
    fig, ax = plt.subplots(figsize=(6.6, 3.6), facecolor=SURFACE)
    prefill = table["average"].tolist()
    ax.barh(ORDER, prefill, color=ORANGE, height=0.55, label="prefill (prompt)")
    ax.barh(ORDER, [100 - p for p in prefill], left=prefill, color=BLUE, height=0.55, label="decode (output)")
    for y, task in enumerate(ORDER):
        ax.text(min(prefill[y] / 2, 20), y, f"{prefill[y]:.0f} %", ha="center", va="center", fontsize=9, color="white",
                fontweight="bold")
        # Range of the two methods, only where both exist.
        low, high = sorted(table.loc[task, ["ours", "second"]]) if pd.notna(table.loc[task, "second"]) else (None, None)
        if low is not None:
            ax.plot([low, high], [y, y], color=TEXT, lw=1.6, solid_capstyle="butt", zorder=4)
            ax.plot([low, low, None, high, high], [y - 0.12, y + 0.12, None, y - 0.12, y + 0.12], color=TEXT, lw=1.6,
                    zorder=4)
    ax.plot([], [], color=TEXT, lw=1.6, label="range of two methods (equation vs. step regression)")
    ax.axvline(50, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"])
    ax.set_xlabel("share of inference energy", color=TEXT, fontsize=9)
    ax.tick_params(axis="y", labelsize=9.5, colors=TEXT, length=0)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(NEUTRAL)
    ax.set_facecolor(SURFACE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    return fig


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase-shares", type=Path, required=True, help="phase_shares.tsv of the maintainer")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the figure as PNG and PDF."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    fig = figure(phase_shares(args.phase_shares))
    for suffix in ("png", "pdf"):
        fig.savefig(args.out / f"prefill_share.{suffix}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
