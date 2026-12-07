"""Markdown caption of the paired-contrast forest plot: the figure's description and plotted values.

Paper figures carry no title; what a title would say goes into the caption. The caption is
generated from the same contrast table as the figure, so its numbers (draws, level, margin)
cannot drift from what is plotted.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energy_ie_llm.analysis.figure_style import FigureStyle
from energy_ie_llm.analysis.paired_contrast.plotting import (
    COLOUR_NAMES,
    reference_colours,
    task_rows,
)


@dataclass(frozen=True)
class CaptionSettings:
    """What the caption states beyond the contrast table.

    Attributes:
        figure: File stem of the captioned figure.
        unit: Display unit of the differences (e.g. ``pp``).
        tasks: Panel order (left to right).
    """

    figure: str
    unit: str
    tasks: tuple[str, ...]


def single_value(table: pd.DataFrame, column: str) -> object:
    """Return the one value ``column`` takes in the table; fail when it varies."""
    values = table[column].unique()
    assert len(values) == 1, f"caption needs one {column}, the table has {list(values)}"
    return values[0]


def colour_sentence(table: pd.DataFrame, style: FigureStyle) -> str:
    """Return the sentence naming the colour of every reference level."""
    parts = [
        f"{COLOUR_NAMES[slot]}: against {style.label(level)}"
        for level, slot in reference_colours(table).items()
    ]
    return "Colour gives the reference arm (" + "; ".join(parts) + ")."


def margin_role(table: pd.DataFrame, style: FigureStyle) -> str:
    """Return what the margin lines mean: the gate of the non-inferiority contrasts, if any."""
    gated = table[table["noninferiority"].astype(bool)]
    if gated.empty:
        return "a reference for the size of a difference"
    labels = sorted({style.label(level) for level in gated["reference"]})
    return f"the non-inferiority margin of the contrasts against {' and '.join(labels)}"


def caption_paragraph(table: pd.DataFrame, settings: CaptionSettings, style: FigureStyle) -> str:
    """Return the caption text: what is plotted, how the interval is built, how to read it."""
    metric, unit = single_value(table, "metric"), settings.unit
    level = 100 * (1 - float(single_value(table, "alpha")))
    n_boot, margin = int(single_value(table, "n_boot")), float(single_value(table, "margin"))
    panels = ", ".join(style.label(task) for task in settings.tasks)
    return (
        f"Paired difference in {metric} ({unit}) between KV-cache formats, one panel per task "
        f"({panels}) and one row per contrast (treatment − reference). Points are the difference "
        f"of the repetition means; bars are {level:.0f} % t intervals, estimate ± t·SE, with SE² "
        f"the variance of {n_boot:,} paired test-set bootstrap draws of the difference plus the Welch variance of the "
        f"repetition means (t at Welch–Satterthwaite df). Each draw resamples the test units (within "
        f"language for the multilingual tasks) once and scores both configurations on that same "
        f"resample with every repetition kept, so the difference cancels test-set difficulty and "
        f"run-to-run noise enters only through the repetition means. "
        f"{colour_sentence(table, style)} The solid "
        f"line marks no difference; dashed lines mark ±{margin:g} {unit}, {margin_role(table, style)}."
    )


def values_table(table: pd.DataFrame, settings: CaptionSettings, style: FigureStyle) -> str:
    """Return a Markdown table of the plotted values, in panel and row order."""
    unit = settings.unit
    lines = [
        f"| Task | Contrast | Δ ({unit}) | CI low | CI high |",
        "|---|---|---:|---:|---:|",
    ]
    contrasts = list(dict.fromkeys(table["contrast"]))
    for task in settings.tasks:
        for _, row in task_rows(table, task, contrasts).iterrows():
            label = f"{style.label(row['treatment'])} − {style.label(row['reference'])}"
            lines.append(
                f"| {style.label(task)} | {label} | {row['estimate']:+.2f} "
                f"| {row['ci_low']:+.2f} | {row['ci_high']:+.2f} |"
            )
    return "\n".join(lines)


def forest_caption(table: pd.DataFrame, settings: CaptionSettings, style: FigureStyle) -> str:
    """Return the Markdown caption document of the forest plot."""
    assert set(settings.tasks) == set(table["task"]), "caption tasks differ from the table's"
    return (
        f"# {settings.figure}\n\n"
        f"## Caption\n\n{caption_paragraph(table, settings, style)}\n\n"
        f"## Plotted values\n\n{values_table(table, settings, style)}\n"
    )
