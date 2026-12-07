"""Forest plot of paired contrasts: one panel per task, one row per contrast.

Each row shows the plug-in difference and its ``1 - alpha`` interval on a fixed
symmetric x range (an interval reaching past it ends in an arrowhead), with dashed reference
lines at ``+-margin`` and zero as a solid line. Colour is the contrast's reference level
(identity, categorical slots in fixed order). The figure carries no explanatory title; its
description is the generated caption (``paired_contrast.caption``). Sizes, fonts and labels
come from the shared ``FigureStyle`` (energy_ie_llm.analysis.figure_style).
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from energy_ie_llm.analysis.figure_style import (
    CATEGORICAL,
    SURFACE,
    TEXT,
    TEXT_MUTED,
    FigureStyle,
)

# Panel height per contrast row (in) and fixed overhead (axes labels, legend).
ROW_IN, OVERHEAD_IN = 0.42, 0.9
# Names of the CATEGORICAL slots, for captions that describe the colours.
COLOUR_NAMES = ("blue", "orange", "green", "yellow")


def contrast_label(row: pd.Series, style: FigureStyle) -> str:
    """Return ``Treatment − Reference`` with display labels."""
    return f"{style.label(row['treatment'])} − {style.label(row['reference'])}"


def draw_clipped_interval(
    ax: plt.Axes, y: float, low: float, high: float, limit: float, colour: str
) -> None:
    """Draw ``[low, high]`` clipped to ``+-limit``; a clipped end gets an outward arrowhead."""
    ax.hlines(y, max(low, -limit), min(high, limit), color=colour, linewidth=2.0, zorder=2)
    for end, beyond, marker in ((-limit, low < -limit, "<"), (limit, high > limit, ">")):
        if beyond:
            ax.plot(end, y, marker=marker, markersize=5, color=colour, clip_on=False, zorder=3)


def draw_contrast(
    ax: plt.Axes, y: float, row: pd.Series, colour: str, limit: float, style: FigureStyle
) -> None:
    """Draw one contrast: clipped interval, estimate marker, label."""
    draw_clipped_interval(ax, y, row["ci_low"], row["ci_high"], limit, colour)
    ax.plot(
        row["estimate"],
        y,
        marker="o",
        markersize=5,
        color=colour,
        zorder=3,
    )
    text = f"{row['estimate']:+.2f} [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"
    # Centred in the panel, so the label never leaves the fixed x range.
    ax.annotate(
        text,
        (0.0, y),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=style.annotation_pt,
        color=TEXT,
        zorder=4,
        bbox={"boxstyle": "square,pad=0.1", "facecolor": SURFACE, "edgecolor": "none"},
    )


def draw_panel(
    ax: plt.Axes, rows: pd.DataFrame, colours: dict[str, str], limit: float, style: FigureStyle
) -> None:
    """Draw one task's contrasts, top to bottom in table order."""
    margin = float(rows["margin"].iloc[0])
    ax.axvline(0.0, color=TEXT_MUTED, linewidth=0.8, zorder=1)
    for side in (-margin, margin):
        ax.axvline(side, color=TEXT_MUTED, linewidth=0.8, linestyle="--", zorder=1)
    for y, (_, row) in enumerate(rows.iterrows()):
        draw_contrast(ax, -y, row, colours[row["reference"]], limit, style)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.grid(axis="x", color="#f0efec", linewidth=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)


def task_rows(table: pd.DataFrame, task: str, contrasts: Sequence[str]) -> pd.DataFrame:
    """Return one task's contrast rows in ``contrasts`` order (fails on a missing contrast)."""
    return table[table["task"] == task].set_index("contrast").loc[list(contrasts)].reset_index()


def legend_handles(colours: dict[str, str], style: FigureStyle) -> list[Line2D]:
    """Return legend entries: one per reference level, then the margin reference line."""
    handles = [
        Line2D([], [], color=c, marker="o", linewidth=2.0, label=f"vs {style.label(level)}")
        for level, c in colours.items()
    ]
    handles.append(Line2D([], [], color=TEXT_MUTED, linestyle="--", label="± margin"))
    return handles


def reference_colours(table: pd.DataFrame) -> dict[str, int]:
    """Return the categorical slot of every reference level, in table order (shared by figure and caption)."""
    references = list(dict.fromkeys(table["reference"]))
    assert len(references) <= len(CATEGORICAL), (
        f"{len(references)} reference levels exceed the categorical slots"
    )
    return {level: slot for slot, level in enumerate(references)}


def forest_figure(
    table: pd.DataFrame, tasks: Sequence[str], unit: str, limit: float, style: FigureStyle
) -> plt.Figure:
    """Return the forest plot of every task's contrasts on the x range ``+-limit`` (contrast rows in table order)."""
    assert limit > table["margin"].max(), f"x limit {limit} must exceed the margin to show it"
    assert set(tasks) == set(table["task"]), (
        f"tasks {list(tasks)} differ from the table's {sorted(set(table['task']))}"
    )
    contrasts = list(dict.fromkeys(table["contrast"]))
    colours = {level: CATEGORICAL[slot] for level, slot in reference_colours(table).items()}
    height = min(style.max_height_in, OVERHEAD_IN + ROW_IN * len(contrasts))
    fig, axes = plt.subplots(
        1,
        len(tasks),
        figsize=(style.width_in, height),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, task in zip(axes[0], tasks, strict=True):
        rows = task_rows(table, task, contrasts)
        draw_panel(ax, rows, colours, limit, style)
        ax.set_title(style.label(task), fontsize=style.font_pt + 0.5)
        ax.set_xlabel(f"Δ {table['metric'].iloc[0]} ({unit})")
    first = task_rows(table, tasks[0], contrasts)
    axes[0][0].set_yticks(
        [-y for y in range(len(contrasts))], [contrast_label(r, style) for _, r in first.iterrows()]
    )
    # Constrained layout reserves the outside legend row (and a title, if the style enables one).
    fig.legend(
        handles=legend_handles(colours, style),
        loc="outside lower center",
        ncol=len(colours) + 1,
        frameon=False,
        fontsize=style.annotation_pt + 0.5,
    )
    return fig
