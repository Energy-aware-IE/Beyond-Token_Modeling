"""Figures of the format x quantization tables (one strategy per figure, selected by Hydra ``_target_``).

``QuantFormatHeatmapFigure`` draws one metric (energy or F1) in two stacked heatmap panels with
one column per (task, model), task panes side by side:

    effect panel        rows = scheme x output format: the scheme against BF16 weights in that format
                        (Δ, in % for energy, pp for F1);
    interaction panel   rows = scheme x (format vs reference format): the scheme's effect under the
                        format minus under the reference format (ΔΔ); for F1 a positive value means the
                        format loses less F1 to quantization than the reference format.

Cell text is the estimate, bold where its familywise interval excludes 0; colour is green where
the change is better (less energy, more F1) and saturates at the configured scale. Sizes, fonts and
display labels come from the shared ``FigureStyle`` (energy_ie_llm.analysis.figure_style).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.layout_engine import PlaceHolderLayoutEngine

from energy_ie_llm.aggregation.schema import FORMAT_COLUMN, MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.energy_norm.columns import ENERGY_NORM_COLUMN
from energy_ie_llm.analysis.factor_effect.schema import TREATMENT_COLUMN, FamilywiseLevel
from energy_ie_llm.analysis.figure_style import TEXT, TEXT_MUTED, FigureStyle
from energy_ie_llm.analysis.quant_format.inference import DETECTED_COLUMN
from energy_ie_llm.analysis.quant_format.schema import (
    Metric,
    MetricFacts,
    QuantFormatLevels,
    QuantFormatTables,
)
from energy_ie_llm.analysis.quant_format.statements import PanelStatement, ProtectionStatement
from energy_ie_llm.analysis.quantization.plotting import (
    INK,
    INK_MUTED,
    MISSING_CELL,
    TWO_SIDED_RAMP,
)

# Horizontal layout (in): label column (scheme names, row labels), gap between task panes, colour bar
# and its tick labels. Vertical layout (in): panel heading, task name, rotated model names, gap
# between panels, largest row height.
LABEL_COLUMN_IN, PANE_GAP_IN, COLOURBAR_IN, COLOURBAR_TICKS_IN = 1.7, 0.08, 0.1, 0.32
HEADING_IN, TASK_TITLE_IN, MODEL_LABELS_IN, PANEL_GAP_IN, MAX_ROW_IN = 0.2, 0.17, 0.42, 0.12, 0.2
# Notation line under the panels (in): how bold and regular cell text read.
NOTATION_IN = 0.22
NOTATION = ("bold = change detected (Holm over the panel's 16 task × model cells, α = 0.05);  "
            "regular grey = not detected")
# Line widths (pt): page-coloured gap between rows, dark rule between scheme groups.
ROW_GAP_PT, GROUP_RULE_PT = 0.8, 1.0
# Narrowest model column (in) that still holds a bold "+12.3" at the annotation size.
MIN_COLUMN_IN = 0.25
# Caption noun of each family scope (``factor_effect.FamilyScope``).
SCOPE_NOUNS = {"cell": "(task, model, format)", "block": "(task, model)", "task": "task", "figure": "figure"}
# Caption noun of each split column (``factor_effect.SPLIT_COLUMNS``).
SPLIT_NOUNS = {"treatment": "scheme", "metric": "metric"}


def family_phrase(level: FamilywiseLevel) -> str:
    """Where one family lies, e.g. ``within each task, scheme and metric``."""
    nouns = [SCOPE_NOUNS[level.scope], *(SPLIT_NOUNS[column] for column in level.split)]
    joined = nouns[0] if len(nouns) == 1 else f"{', '.join(nouns[:-1])} and {nouns[-1]}"
    return f"within each {joined}"


def family_composition(level: FamilywiseLevel, formats: str) -> str:
    """What one family holds, e.g. ``models × formats``; ``formats`` names the format factor of the question."""
    parts = []
    if level.scope == "figure":
        parts.append("tasks")
    if level.scope in ("task", "figure"):
        parts.append("models")
    if "treatment" not in level.split:
        parts.append("schemes")
    if level.scope != "cell":
        parts.append(formats)
    if "metric" not in level.split:
        parts.append("both metrics")
    return " × ".join(parts) if parts else "one interval"


def two_lines(label: str) -> str:
    """Break a label at the space nearest its middle (a narrow label column holds two short lines)."""
    spaces = [i for i, c in enumerate(label) if c == " "]
    if not spaces:
        return label
    cut = min(spaces, key=lambda i: abs(i - len(label) / 2))
    return f"{label[:cut]}\n{label[cut + 1:]}"


@dataclass(frozen=True)
class Geometry:
    """Inch layout of the stacked panels: every axes placed explicitly (no layout engine).

    Attributes:
        width_in: Figure width.
        n_tasks: Task panes per panel.
        n_models: Model columns per pane.
        rows: Rows of each panel, top to bottom.
        row_in: Height of one heatmap row.
    """

    width_in: float
    n_tasks: int
    n_models: int
    rows: tuple[int, ...]
    row_in: float

    @classmethod
    def fit(cls, style: FigureStyle, n_tasks: int, n_models: int, rows: Sequence[int]) -> Geometry:
        """Rows as tall as the height budget allows (at most ``MAX_ROW_IN``); the panes share the width."""
        overhead = (len(rows) * (HEADING_IN + TASK_TITLE_IN + MODEL_LABELS_IN) + (len(rows) - 1) * PANEL_GAP_IN
                    + NOTATION_IN)
        row_in = min(MAX_ROW_IN, (style.max_height_in - overhead) / sum(rows))
        assert row_in > 0.08, f"{sum(rows)} rows do not fit {style.max_height_in} in; raise max_height_in"
        geometry = cls(style.width_in, n_tasks, n_models, tuple(rows), row_in)
        assert geometry.pane_in / n_models >= MIN_COLUMN_IN, (
            f"{n_tasks} x {n_models} model columns do not fit {style.width_in} in"
        )
        return geometry

    @property
    def pane_in(self) -> float:
        """Width of one task pane (a gap before every pane and before the colour bar)."""
        free = self.width_in - LABEL_COLUMN_IN - COLOURBAR_IN - COLOURBAR_TICKS_IN - (self.n_tasks + 1) * PANE_GAP_IN
        return free / self.n_tasks

    @property
    def panel_heights(self) -> tuple[float, ...]:
        """Height of each panel: heading, task title, model names and its rows."""
        return tuple(HEADING_IN + TASK_TITLE_IN + MODEL_LABELS_IN + n * self.row_in for n in self.rows)

    @property
    def height_in(self) -> float:
        """Figure height."""
        return sum(self.panel_heights) + (len(self.rows) - 1) * PANEL_GAP_IN + NOTATION_IN

    def heat_box(self, panel: int) -> tuple[float, float]:
        """``(bottom, height)`` of one panel's heatmap rows, in inches from the figure bottom."""
        below = sum(self.panel_heights[panel + 1:]) + (len(self.rows) - 1 - panel) * PANEL_GAP_IN + NOTATION_IN
        return below, self.rows[panel] * self.row_in

    def axes(self, fig: plt.Figure, panel: int, left_in: float, width_in: float) -> plt.Axes:
        """An axes over one panel's heatmap rows at ``left_in`` with ``width_in``."""
        bottom, height = self.heat_box(panel)
        return fig.add_axes((left_in / self.width_in, bottom / self.height_in,
                             width_in / self.width_in, height / self.height_in))

    def pane_left(self, task: int) -> float:
        """Left edge (in) of one task pane."""
        return LABEL_COLUMN_IN + PANE_GAP_IN + task * (self.pane_in + PANE_GAP_IN)

    @property
    def colourbar_left(self) -> float:
        """Left edge (in) of the colour bars."""
        return self.pane_left(self.n_tasks)

    def heading_y(self, panel: int) -> float:
        """Figure-fraction height of one panel's heading baseline."""
        bottom, height = self.heat_box(panel)
        return (bottom + height + TASK_TITLE_IN + MODEL_LABELS_IN + 0.03) / self.height_in


@dataclass(frozen=True)
class PanelRows:
    """The rows of one heatmap panel: ``(scheme, format)`` pairs, scheme-major, and their labels.

    Attributes:
        keys: ``(scheme, format)`` per row, in drawing order.
        labels: Display label of the row's format part (the scheme labels the group).
        schemes: Scheme groups in order; each covers consecutive rows.
    """

    keys: tuple[tuple[str, str], ...]
    labels: tuple[str, ...]
    schemes: tuple[str, ...]

    def __post_init__(self) -> None:
        """One label per row; every scheme's rows are consecutive and equally many."""
        assert self.keys and self.schemes and len(self.labels) == len(self.keys), "one label per row, schemes given"
        per_scheme = len(self.keys) // len(self.schemes)
        assert [k[0] for k in self.keys] == [s for s in self.schemes for _ in range(per_scheme)], (
            "rows must be scheme-major with the same formats in every scheme"
        )

    @property
    def per_scheme(self) -> int:
        """Rows inside one scheme group."""
        return len(self.keys) // len(self.schemes)


@dataclass(frozen=True)
class Panel:
    """What one panel draws: its rows, the metric rows of its table, its header, scale and colour map.

    Attributes:
        rows: The panel's rows.
        table: One metric's rows of a long table (``format`` and ``treatment`` identify a row).
        header: Panel heading (what Δ means, unit).
        vmax: Colour saturates at ±vmax.
        cmap: Diverging colour map (green = better).
        digits: Decimals of the cell text (more for a detected effect that would round to 0).
        complete: Whether every cell must have an estimate (F1 is never skipped; an energy cell may be).
    """

    rows: PanelRows
    table: pd.DataFrame
    header: str
    vmax: float
    cmap: Colormap
    digits: int
    complete: bool

    def values(self, task: str, models: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Estimate and the detection decision per (row, model) of one task; NaN / False where not computed."""
        rows = self.table[self.table[TASK_COLUMN].astype(str) == task]
        indexed = rows.set_index([TREATMENT_COLUMN, FORMAT_COLUMN, MODEL_COLUMN])
        assert indexed.index.is_unique, f"{task}: a (scheme, format, model) appears twice"
        estimate = np.full((len(self.rows.keys), len(models)), np.nan)
        strong = np.zeros(estimate.shape, dtype=bool)
        for i, (scheme, fmt) in enumerate(self.rows.keys):
            for j, model in enumerate(models):
                key = (scheme, fmt, model)
                if key in indexed.index:
                    estimate[i, j] = float(indexed.at[key, "estimate"])
                    strong[i, j] = bool(indexed.at[key, DETECTED_COLUMN])
        # A blank F1 cell is a label or dtype mismatch, not a skipped contrast: fail instead of drawing it. A model
        # without any row of the task is an excluded block (named in the analysis notes) and stays blank.
        present = np.array([model in set(rows[MODEL_COLUMN].astype(str)) for model in models])
        assert not self.complete or np.isfinite(estimate[:, present]).all(), f"{task}: cells without an estimate in a complete panel"
        return estimate, strong


@dataclass(frozen=True)
class CaptionText:
    """Configured caption text of one analysis' figures.

    Attributes:
        question: The analysis' question, the caption's bold first sentence.
        notes: Sentences appended after the interval sentence (data facts, e.g. the cross-study caveat).
    """

    question: str
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject an empty question; coerce the notes (Hydra / JSON pass lists)."""
        assert self.question.strip(), "empty caption question"
        object.__setattr__(self, "notes", tuple(str(note) for note in self.notes))


def cell_text(value: float, digits: int, strong: bool, extra: int = 2) -> str:
    """The estimate with ``digits`` decimals; a detected effect that would print as ±0.0 gets up to ``extra`` more.

    A bold "+0.0" reads as "zero but significant"; the added decimal shows the (small) effect that was detected.
    """
    decimals = digits
    while strong and round(abs(value), decimals) == 0 and decimals < digits + extra:
        decimals += 1
    return f"{value:+.{decimals}f}"


def two_sided_cmap(better_low: bool) -> Colormap:
    """Diverging ramp green-white-red, reversed when larger values are better (F1)."""
    colours = list(TWO_SIDED_RAMP) if better_low else list(reversed(TWO_SIDED_RAMP))
    return LinearSegmentedColormap.from_list("two_sided", colours).with_extremes(bad=MISSING_CELL)


class QuantFormatFigure(ABC):
    """Interface: one figure of the format x quantization tables and its caption."""

    @abstractmethod
    def draw(self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle) -> plt.Figure:
        """Return the figure."""

    @abstractmethod
    def caption(
        self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle, text: CaptionText
    ) -> str:
        """Return the Markdown caption: the question, what is drawn, the interval sentence, the configured notes."""


@dataclass(frozen=True)
class QuantFormatHeatmapFigure(QuantFormatFigure):
    """One metric's quantization effect per format (top) and its format interaction (bottom).

    Attributes:
        metric: ``energy`` (the tables' energy column, %) or ``F1`` (pp).
        effect_vmax: Colour saturates at ±this effect.
        interaction_vmax: Colour saturates at ±this interaction.
        digits: Decimals of the cell text.
    """

    metric: Metric
    effect_vmax: float
    interaction_vmax: float
    digits: int = 1

    def __post_init__(self) -> None:
        """Coerce the metric (Hydra passes a string) and reject non-positive scales or negative digits."""
        object.__setattr__(self, "metric", Metric(self.metric))
        assert self.effect_vmax > 0 and self.interaction_vmax > 0, "non-positive heatmap scale"
        assert int(self.digits) == self.digits >= 0, "digits must be a non-negative integer"

    @property
    def better_low(self) -> bool:
        """Whether a lower value is better (energy) or a higher one (F1)."""
        return self.metric is Metric.ENERGY

    def symbol(self, tables: QuantFormatTables) -> str:
        """Display name of the metric (``E_norm`` for the device-corrected energy, ``E`` otherwise, ``F1``)."""
        if self.metric is Metric.F1:
            return "F1"
        return "E_norm" if tables.energy_metric == ENERGY_NORM_COLUMN else "E"

    def panels(self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle) -> tuple[Panel, Panel]:
        """The effect and the interaction panel of the figure's metric."""
        symbol, unit = self.symbol(tables), MetricFacts.from_tables(tables, self.metric).unit
        reference, ref_format = style.label(levels.reference), style.label(levels.reference_format)
        cmap, digits = two_sided_cmap(self.better_low), int(self.digits)
        effect_rows = PanelRows(
            tuple((s, f) for s in levels.schemes for f in levels.formats),
            tuple(style.label(f) for _ in levels.schemes for f in levels.formats),
            levels.schemes,
        )
        # One compared format (one question per analysis): the heading names it and the rows need no label.
        single = len(levels.interaction_formats) == 1
        compared = style.label(levels.interaction_formats[0]) if single else "a format"
        interaction_rows = PanelRows(
            tuple((s, f) for s in levels.schemes for f in levels.interaction_formats),
            tuple("" if single else f"{style.label(f)} − {ref_format}"
                  for _ in levels.schemes for f in levels.interaction_formats),
            levels.schemes,
        )
        hint = "green = less energy" if self.better_low else "green = higher F1"
        protects = "green = saves more" if self.better_low else "green = keeps more F1"
        complete = self.metric is Metric.F1
        return (
            Panel(effect_rows, tables.rows(tables.effects, self.metric),
                  f"Δ{symbol} vs. {reference} weights, same format [{unit}]   ({hint})",
                  self.effect_vmax, cmap, digits, complete),
            Panel(interaction_rows, tables.rows(tables.interactions, self.metric),
                  f"ΔΔ{symbol} = Δ{symbol} under {compared} − under {ref_format} [{unit}]   ({protects})",
                  self.interaction_vmax, cmap, digits, complete),
        )

    def draw(self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle) -> plt.Figure:
        """Two stacked panels: label column, one pane per task, a colour bar each, placed in inches."""
        panels = self.panels(tables, levels, style)
        geometry = Geometry.fit(style, len(levels.tasks), len(levels.models), [len(panel.rows.keys) for panel in panels])
        fig = plt.figure(figsize=(geometry.width_in, geometry.height_in))
        # Every axes is placed in inches: a placeholder engine keeps save() from re-laying it out.
        fig.set_layout_engine(PlaceHolderLayoutEngine(adjust_compatible=False, colorbar_gridspec=False))
        for p, panel in enumerate(panels):
            for t, task in enumerate(levels.tasks):
                self.pane(geometry.axes(fig, p, geometry.pane_left(t), geometry.pane_in), panel, task, levels, style)
            self.labels(geometry.axes(fig, p, 0.0, LABEL_COLUMN_IN), panel, style)
            self.colourbar(fig, geometry.axes(fig, p, geometry.colourbar_left, COLOURBAR_IN), panel, style)
            fig.text(LABEL_COLUMN_IN / geometry.width_in, geometry.heading_y(p), panel.header,
                     ha="left", va="bottom", fontsize=style.font_pt, color=TEXT)
        # The cell-text key sits under the last panel, so the figure reads without its caption.
        fig.text(LABEL_COLUMN_IN / geometry.width_in, 0.25 * NOTATION_IN / geometry.height_in, NOTATION,
                 ha="left", va="bottom", fontsize=style.font_pt - 1, color=TEXT_MUTED)
        return fig

    @staticmethod
    def pane(ax: plt.Axes, panel: Panel, task: str, levels: QuantFormatLevels, style: FigureStyle) -> None:
        """One task's heatmap: model columns, estimate text, gaps between rows, rules between schemes."""
        estimate, strong = panel.values(task, levels.models)
        norm = TwoSlopeNorm(vmin=-panel.vmax, vcenter=0.0, vmax=panel.vmax)
        ax.imshow(np.clip(estimate, -panel.vmax, panel.vmax), cmap=panel.cmap, norm=norm, aspect="auto")
        # Estimate per computed cell: bold and dark where the familywise interval excludes 0.
        for (i, j), value in np.ndenumerate(estimate):
            if np.isfinite(value):
                ax.text(j, i, cell_text(value, panel.digits, bool(strong[i, j])), ha="center", va="center",
                        fontsize=style.font_pt - (0.9 if strong[i, j] else 1.4),
                        fontweight="bold" if strong[i, j] else "normal", color=INK if strong[i, j] else INK_MUTED)
        # Page-coloured gaps between rows; a dark rule between scheme groups.
        background = ax.figure.get_facecolor()
        for k in range(1, len(panel.rows.keys)):
            group_end = k % panel.rows.per_scheme == 0
            ax.axhline(k - 0.5, color=TEXT if group_end else background,
                       linewidth=GROUP_RULE_PT if group_end else ROW_GAP_PT)
        for k in range(1, len(levels.models)):
            ax.axvline(k - 0.5, color=background, linewidth=ROW_GAP_PT)
        ax.set_xticks(range(len(levels.models)), [style.label(m) for m in levels.models], rotation=45,
                      ha="left", rotation_mode="anchor", fontsize=style.font_pt - 1.5)
        ax.xaxis.set_ticks_position("top")
        # Task name above the rotated model names.
        ax.text(0.5, 1.0 + (MODEL_LABELS_IN + 0.02) / (ax.get_position().height * ax.figure.get_figheight()),
                style.label(task), transform=ax.transAxes, ha="center", va="bottom", fontsize=style.font_pt,
                fontweight="bold", color=TEXT)
        ax.set_yticks([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylim(len(panel.rows.keys) - 0.5, -0.5)

    @staticmethod
    def labels(ax: plt.Axes, panel: Panel, style: FigureStyle) -> None:
        """Scheme names (bold, at their group's centre, rule between groups) and the row labels.

        A group of two or more rows breaks its scheme name onto two lines; a one-row group keeps it on one.
        """
        n = len(panel.rows.keys)
        ax.set_xlim(0, 1)
        ax.set_ylim(n - 0.5, -0.5)
        ax.axis("off")
        per = panel.rows.per_scheme
        for g, scheme in enumerate(panel.rows.schemes):
            name = two_lines(style.label(scheme)) if per > 1 else style.label(scheme)
            ax.text(0.0, g * per + (per - 1) / 2, name, ha="left", va="center",
                    fontsize=style.font_pt - (0.5 if per > 1 else 1.0), fontweight="bold", color=TEXT, linespacing=1.1)
            if g:
                ax.axhline(g * per - 0.5, xmin=0.0, xmax=1.0, color=TEXT, linewidth=GROUP_RULE_PT)
        for i, label in enumerate(panel.rows.labels):
            ax.text(0.98, i, label, ha="right", va="center", fontsize=style.font_pt - 1, color=TEXT_MUTED)

    @staticmethod
    def colourbar(fig: plt.Figure, cax: plt.Axes, panel: Panel, style: FigureStyle) -> None:
        """Colour bar of one panel's scale (values beyond ±vmax take the end colour)."""
        norm = TwoSlopeNorm(vmin=-panel.vmax, vcenter=0.0, vmax=panel.vmax)
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=panel.cmap), cax=cax, extend="both")
        bar.ax.tick_params(labelsize=style.font_pt - 1.5, length=2)
        bar.outline.set_visible(False)

    def caption(
        self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle, text: CaptionText
    ) -> str:
        """The question, what both panels show, the interval sentence, the configured notes."""
        facts = MetricFacts.from_tables(tables, self.metric)
        lines = [
            f"**{text.question.strip()}**",
            self.drawn_sentence(tables, levels, style, facts),
            *self.statement_sentences(tables, levels, style),
            interval_sentence(facts, self.symbol(tables), self.metric),
            *text.notes,
        ]
        return " ".join(line.strip() for line in lines if line.strip()) + "\n"

    def statement_sentences(self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle) -> list[str]:
        """The ΔΔ panel statements per scheme and compared format: detection, and equivalence where judged."""
        rows = tables.rows(tables.interactions, self.metric)
        out = []
        for scheme in levels.schemes:
            for fmt in levels.interaction_formats:
                own = rows[(rows[TREATMENT_COLUMN].astype(str) == scheme) & (rows[FORMAT_COLUMN].astype(str) == fmt)]
                statement = PanelStatement.from_rows(own)
                parts = [statement.detection_sentence(style), statement.equivalence_sentence(style)]
                out.append(f"ΔΔ {style.label(scheme)}, {style.label(fmt)} − {style.label(levels.reference_format)}: "
                           + "; ".join(p for p in parts if p) + ".")
        if self.metric is Metric.F1:
            out += [ProtectionStatement.from_rows(rows[rows[FORMAT_COLUMN].astype(str) == fmt]).sentence(
                style, style.label(fmt), style.label(levels.reference_format)) for fmt in levels.interaction_formats]
        return out

    def drawn_sentence(
        self, tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle, facts: MetricFacts
    ) -> str:
        """What both panels show, how to read ΔΔ, the cell encoding and the colour scales."""
        symbol, unit = self.symbol(tables), facts.unit
        reference, ref_format = style.label(levels.reference), style.label(levels.reference_format)
        formats = ", ".join(style.label(f) for f in levels.formats)
        reading = (
            f"a negative ΔΔ means the scheme saves more energy (or costs less) under that format than under "
            f"{ref_format}. A non-zero ΔΔ needs no scheme-specific mechanism: a cost the format adds that "
            "quantization does not shrink (e.g. grammar-mask computation) dilutes the relative saving, and the "
            "format's output length changes the prefill/decode mix and KV pressure through which quantization acts"
            if self.better_low
            else f"a positive ΔΔ means the format loses fewer pp of F1 to quantization than {ref_format}. A pp "
            "difference depends on each format's BF16 F1 level (a format starting lower has less to lose), so it "
            f"is not by itself protection; BF16 F1 per format, min–max over tasks × models: "
            f"{reference_f1_ranges(tables, levels, style)}"
        )
        blank = (
            " A blank cell was not computed (fewer kept energy repetitions than the floor in a cell)."
            if self.better_low else ""
        )
        return (
            f"Quantization effect on {symbol} in the output formats {formats}. Top: Δ{symbol} of each weight scheme "
            f"against {reference} weights in the same output format, at the same serving cell; bottom: ΔΔ{symbol}, "
            f"the scheme's Δ{symbol} under a format minus under {ref_format} (four-cell interaction contrast); "
            f"{reading}. Columns are task × model. Cell text is the estimate in {unit}: bold where the change is "
            "detected (Holm-adjusted p < 0.05 over the panel's 16 task × model cells: one scheme and format for Δ, "
            "one scheme for ΔΔ), regular grey otherwise (the key is printed under the panels; a detected effect that "
            "would round to 0 is printed with "
            f"more decimals); colour saturates at ±{self.effect_vmax:g} {unit} (top) "
            f"and ±{self.interaction_vmax:g} {unit} (bottom), green = better.{blank}"
        )


def reference_f1_ranges(tables: QuantFormatTables, levels: QuantFormatLevels, style: FigureStyle) -> str:
    """BF16 F1 (%) per format, min–max over tasks × models (the effect rows' reference means)."""
    f1 = tables.rows(tables.effects, Metric.F1)
    parts = []
    for fmt in levels.formats:
        means = 100 * f1[f1[FORMAT_COLUMN].astype(str) == fmt].groupby([TASK_COLUMN, MODEL_COLUMN])["mean_reference"].first()
        assert not means.empty, f"no BF16 F1 for format {fmt}"
        parts.append(f"{style.label(fmt)} {means.min():.0f}–{means.max():.0f} %")
    return ", ".join(parts)


def interval_sentence(facts: MetricFacts, symbol: str, metric: Metric) -> str:
    """How the metric's intervals are built (per cell, or simultaneous over a family) and how far they resolve."""
    method = (
        f"Welch-t interval of the linear contrast of mean log {symbol} over the kept repetitions, back-transformed "
        "(a ratio of geometric means for Δ, a ratio of two ratios for ΔΔ; not normalised by output length)"
        if metric is Metric.ENERGY
        else "t interval whose variance adds the bootstrap SE² of the same contrast of the paired document "
        f"resample (B = {facts.n_boot}, every cell scores the same resample) to the Welch variance of the "
        f"repetition means; repetitions carry at most {100 * facts.max_repetition_share:.0f} % of a contrast's "
        "variance; the document part is i.i.d.-based and too narrow for MasakhaNER's clustered sentences"
    )
    metric_name = "energy" if metric is Metric.ENERGY else "F1"
    return (
        f"Intervals: {method}; Satterthwaite df; {level_clause(facts)}; far-tail coverage is not established "
        f"(R = {facts.repetitions_text} repetitions per cell). The median smallest change a cell detects with 80 % "
        f"power is {facts.effect_mde_median:.2f} {facts.unit} for Δ and {facts.interaction_mde_median:.2f} "
        f"{facts.unit} for ΔΔ. {facts.n_skipped} {metric_name} interval(s) were not computed."
    )


def level_clause(facts: MetricFacts) -> str:
    """The intervals' level: per cell (families of one interval) or simultaneous over the configured families."""
    effect, inter = facts.effect, facts.interaction
    if effect.family_size == inter.family_size == 1:
        return f"per-cell {100 * (1 - effect.familywise_alpha):g} %, not adjusted for multiplicity (each speaks for its own cell)"
    return (
        f"nominal simultaneous {100 * (1 - effect.familywise_alpha):g} % {family_phrase(effect)}, one family per question: "
        f"{effect.adjustment} over m = {effect.family_size} effects ({family_composition(effect, 'formats')}, each at "
        f"{100 * (1 - effect.per_interval_alpha):.2f} %) and m = {inter.family_size} interactions "
        f"({family_composition(inter, 'compared formats')}, each at {100 * (1 - inter.per_interval_alpha):.2f} %)"
    )


__all__ = ["CaptionText", "Geometry", "Panel", "PanelRows", "QuantFormatFigure", "QuantFormatHeatmapFigure", "interval_sentence"]
