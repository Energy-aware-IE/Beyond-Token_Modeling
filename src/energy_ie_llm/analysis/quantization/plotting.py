"""Figures of the quantization contrasts (one strategy per figure, selected by Hydra ``_target_``).

Every figure draws the wide contrast table (``schema.wide_contrasts``) for the configured level
orders and returns its Markdown caption from the table's ``ContrastFacts``. The comparison's
wording (``ComparisonWording``: Q0 schemes against BF16 weights, or calibrated methods against RTN)
names the reference in titles and captions; a "scheme" below is one compared row of the table:

    TradeoffScatterFigure   (task row, model column) panels; one point per scheme at (ΔE, ΔF1)
                            with both intervals; linear ΔF1 axis with a ±margin band; schemes
                            below the ΔF1 range in a strip under the axis; schemes beyond the
                            other limits listed at the strip's edge.
    TwoSidedHeatmapFigure   two heatmaps (ΔE, ΔF1) with one pane per task; rows = model x scheme;
                            bold text where the interval excludes 0.
    VerdictHeatmapFigure    one heatmap: the ``VerdictRule`` class of each cell (F1 status x
                            energy status) as one colour, the effect size as the shade; the
                            metric the colour does not encode is flagged in its text colour.

Colour identifies the scheme (fixed configured order, pareto ``COLOURS``); sizes, fonts and
display labels come from the shared ``FigureStyle`` (energy_ie_llm.analysis.figure_style) (``max_height_in`` is every figure's height).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from energy_ie_llm.aggregation.schema import MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.figure_style import TEXT, TEXT_MUTED, FigureStyle
from energy_ie_llm.analysis.pareto.plotting import COLOURS, ordered_levels
from energy_ie_llm.analysis.quantization.schema import (
    ENERGY_PREFIX,
    F1_PREFIX,
    SCHEME_COLUMN,
    ComparisonWording,
    ContrastFacts,
    interval,
)
from energy_ie_llm.analysis.quantization.verdict import (
    COSTS,
    COSTS_ENERGY,
    ENERGY_NS,
    F1_LOSS,
    INCONCLUSIVE,
    NEUTRAL,
    SAVES,
    TRADE_OFF,
    VERDICT_COLUMN,
    VERDICTS,
    WIN,
    Verdict,
    VerdictRule,
    verdicts,
)

# Level-order keys of the shared figure config (``orders``).
ORDER_KEYS = (TASK_COLUMN, MODEL_COLUMN, SCHEME_COLUMN)
# Light "darkgrid" panels of the scatter: surface, grid and the strip below the axis.
PANEL_SURFACE, PANEL_GRID, STRIP_SURFACE = "#eaeaf2", "#ffffff", "#d9d9e3"
# Most schemes the edge list of one scatter panel can hold without leaving the strip.
MAX_LISTED_PER_PANEL = 3
# Heatmap ink on light and on dark cells (the verdict heatmap picks by contrast, ``ink_on``) and the missing-cell colour.
INK, INK_MUTED, INK_ON_DARK, MISSING_CELL = "#212121", "#616161", "#ffffff", "#ffffff"
# Diverging ramp of the two-sided heatmap (green = better, white = 0, red = worse).
TWO_SIDED_RAMP = ("#1baf7a", "#ffffff", "#e34948")
# Verdict class ramps (Material, light = small effect; floors above 50 so a small effect is not grey):
# win by energy saved, costs energy by energy added, trade-off by energy saved, F1 loss by F1 lost.
CLASS_RAMPS: Mapping[str, tuple[str, str]] = MappingProxyType({
    WIN: ("#C8E6C9", "#2E7D32"),  # Green 100 -> 800
    COSTS_ENERGY: ("#FFE0B2", "#EF6C00"),  # Orange 100 -> 800
    TRADE_OFF: ("#CFD8DC", "#455A64"),  # Blue Grey 100 -> 700
    F1_LOSS: ("#EF9A9A", "#C62828"),  # Red 200 -> 800: even a small loss reads as red
})
# Flat cells: neutral (F1 OK, ΔE n.s.) grey; inconclusive white under grey hatching.
NEUTRAL_CELL, INCONCLUSIVE_CELL = "#EEEEEE", "#FFFFFF"
INCONCLUSIVE_HATCH, HATCH_INK = "////", "#BDBDBD"
# Flagged text (the metric the cell colour does not encode): ΔF1 not OK in red (trade-off, inconclusive),
# added ΔE in orange (inconclusive; a red F1-loss cell keeps contrast ink), outlined in white (pt).
F1_FLAG, ENERGY_FLAG, FLAG_OUTLINE_PT = "#B71C1C", "#E65100", 1.1
# Diverging ΔE colour stops of F1 OK cells, saved (left, -vmax) to added (right, +vmax): the win and
# costs-energy ramps joined at ΔE = 0, each linear over its half as the cells are shaded.
ENERGY_DIVERGING_STOPS = (
    (0.0, CLASS_RAMPS[WIN][1]), (0.5, CLASS_RAMPS[WIN][0]),
    (0.5, CLASS_RAMPS[COSTS_ENERGY][0]), (1.0, CLASS_RAMPS[COSTS_ENERGY][1]),
)
# Heatmap layout: label column width (in), block gap and title row as pane ratios, verdict legend strip (in).
LABEL_COLUMN_IN, BLOCK_GAP_RATIO, TITLE_ROW_RATIO = 1.75, 0.3, 0.045
# Smallest title row (in): a short figure keeps room for its one-line titles.
TITLE_ROW_IN = 0.24
LEGEND_BAR_IN, LEGEND_GAP_IN, LEGEND_BOTTOM_IN, LEGEND_HEIGHT_IN, LEGEND_RESERVE_IN = 0.85, 0.22, 0.38, 0.1, 0.78
# Cell-text notation line at the bottom of the heatmaps (in) and the strip the two-sided heatmap reserves for it.
NOTATION_BOTTOM_IN, NOTATION_RESERVE_IN = 0.06, 0.25
# Verdict heatmap gaps (pt, page colour) between scheme rows, at a group divider and between model blocks.
ROW_GAP_PT, GROUP_GAP_PT, MODEL_GAP_PT = 2.0, 3.5, 7.0
# Mark after a ΔF1 whose familywise interval lies inside ±margin.
EQUIVALENT_MARK = "(eq)"
MISSING_CELL_CLAUSE = "A blank cell was not computed (fewer than two finished repetitions on one side)."


@dataclass(frozen=True)
class Levels:
    """Ordered levels of the wide table and the scheme groups the heatmaps separate.

    Attributes:
        tasks, models, schemes: Levels present in the table, in the configured order.
        scheme_order: Every configured scheme; a scheme's colour is its position here, so a
            missing scheme does not recolour the others.
        groups: ``(name, schemes)`` in row order; together they partition ``schemes``.
        shown_group: The one scheme group a split figure draws (``select_scheme_group``); ``None``
            for a joint figure, whatever groups the table holds.
    """

    tasks: tuple[str, ...]
    models: tuple[str, ...]
    schemes: tuple[str, ...]
    scheme_order: tuple[str, ...]
    groups: tuple[tuple[str, tuple[str, ...]], ...]
    shown_group: str | None = None

    def __post_init__(self) -> None:
        """Groups must partition the schemes in order (colour slots are checked where a figure asks for one)."""
        grouped = tuple(scheme for _, members in self.groups for scheme in members)
        assert grouped == self.schemes, f"scheme groups {grouped} do not partition the schemes {self.schemes} in order"
        assert self.tasks and self.models and self.schemes, "empty level"
        assert set(self.schemes) <= set(self.scheme_order), "a present scheme is not in the scheme order"
        names = tuple(name for name, _ in self.groups)
        assert self.shown_group is None or names == (self.shown_group,), f"shown group {self.shown_group!r} but groups {names}"

    @classmethod
    def build(
        cls,
        wide: pd.DataFrame,
        orders: Mapping[str, Sequence[str]],
        groups: Mapping[str, Sequence[str]],
        shown_group: str | None = None,
    ) -> Levels:
        """Levels present in ``wide`` in the configured order; groups restricted to present schemes.

        Every level of the table must be configured: an unknown task, model or scheme fails here.
        ``shown_group`` marks a split figure of that one group (``groups`` must hold only it).
        """
        missing = sorted(set(ORDER_KEYS) - set(orders))
        assert not missing, f"orders lack {missing}"
        for key in ORDER_KEYS:
            unknown = sorted(set(wide[key].astype(str)) - set(orders[key]))
            assert not unknown, f"{key} values without a configured order: {unknown}"
        tasks, models, schemes = (ordered_levels(wide[key], orders[key]) for key in ORDER_KEYS)
        present = tuple((name, tuple(s for s in members if s in schemes)) for name, members in groups.items())
        return cls(tasks, models, schemes, tuple(orders[SCHEME_COLUMN]), tuple(g for g in present if g[1]), shown_group)

    @property
    def rows(self) -> tuple[tuple[str, str], ...]:
        """Heatmap rows: every (model, scheme), model-major."""
        return self.grid.rows

    @property
    def grid(self) -> HeatmapGrid:
        """The heatmap row layout: task columns, model blocks of scheme rows, scheme groups."""
        return HeatmapGrid(self.tasks, self.models, self.schemes, SCHEME_COLUMN, self.groups)

    def colour(self, scheme: str) -> str:
        """Fixed scheme colour (position in the configured scheme order); only the scatter colours by row."""
        position = self.scheme_order.index(scheme)
        assert position < len(COLOURS), f"at most {len(COLOURS)} schemes have a colour slot; {scheme!r} is number {position + 1}"
        return COLOURS[position]

    def scope_sentence(self) -> str:
        """Caption sentence of a split figure: its group, and that the interval facts span every scheme.

        Empty for a joint figure.
        """
        if self.shown_group is None:
            return ""
        return (
            f"Only the {self.shown_group} schemes are shown; the familywise intervals and the repetition "
            "bounds below span every row of the (task, model) families, including those of the companion figure. "
        )


@dataclass(frozen=True)
class HeatmapGrid:
    """Row and column layout of a (task column) x (model block x inner row) heatmap.

    Shared by the Q0 figures (inner rows = schemes) and the B0 KV-effect heatmap (inner rows =
    output formats): one pane per task, one block per model, one row per inner level inside it.

    Attributes:
        tasks: Pane columns, in order.
        models: Row blocks, in order.
        inner: Rows inside every model block, in order.
        inner_column: Wide-table column holding the inner level (e.g. ``scheme``, ``format``).
        groups: ``(name, members)`` partitioning ``inner`` in order; a dashed line separates
            consecutive groups inside each block and the label column names them. Empty for no
            grouping.
    """

    tasks: tuple[str, ...]
    models: tuple[str, ...]
    inner: tuple[str, ...]
    inner_column: str
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        """Reject empty levels and groups that do not partition the inner rows in order."""
        assert self.tasks and self.models and self.inner, "empty level"
        grouped = tuple(level for _, members in self.groups for level in members)
        assert not self.groups or grouped == self.inner, f"groups {grouped} do not partition {self.inner} in order"

    @property
    def rows(self) -> tuple[tuple[str, str], ...]:
        """Heatmap rows: every (model, inner level), model-major."""
        return tuple((model, level) for model in self.models for level in self.inner)

    @property
    def group_offsets(self) -> tuple[int, ...]:
        """Row offsets inside a block after which a group ends (the last group excluded)."""
        return tuple(int(k) for k in np.cumsum([len(members) for _, members in self.groups])[:-1])


class QuantizationFigure(ABC):
    """Interface: one figure of a quantization contrast table and its caption.

    ``colours_rows``: the figure gives every drawn row its own colour, so it can draw at most
    ``len(COLOURS)`` rows (checked when the workflow parses its config).
    """

    colours_rows: ClassVar[bool] = False

    @abstractmethod
    def draw(self, wide: pd.DataFrame, levels: Levels, style: FigureStyle, wording: ComparisonWording) -> plt.Figure:
        """Return the figure of the wide contrast table."""

    @abstractmethod
    def caption(
        self, wide: pd.DataFrame, levels: Levels, facts: ContrastFacts, style: FigureStyle, wording: ComparisonWording
    ) -> str:
        """Return the Markdown caption: what is drawn, then ``facts.interval_sentence(wording)``."""


# ----------------------------------------------------------------------------- trade-off scatter


@dataclass(frozen=True)
class AxisRange:
    """Range of one axis; values beyond are clipped and marked.

    Attributes:
        low: Lower limit.
        high: Upper limit.
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        """Reject a range that does not contain the zero line."""
        assert self.low < 0.0 < self.high, f"axis range [{self.low}, {self.high}] must contain 0"

    @property
    def span(self) -> float:
        """Return ``high - low``."""
        return self.high - self.low

    def clip(self, value: float) -> float:
        """Return ``value`` clipped into the range."""
        return float(np.clip(value, self.low, self.high))

    def integer_ticks(self, step: int = 1) -> list[float]:
        """Every multiple of ``step`` inside the range (0 is always one when the range spans it)."""
        assert step >= 1, f"tick step {step} must be a positive integer"
        first = int(np.ceil(self.low / step)) * step
        return [float(t) for t in range(first, int(np.floor(self.high)) + 1, step)]


class Placement(Enum):
    """Where the scatter draws one scheme."""

    CROSS = "cross"  # inside both ranges: point with both intervals
    STRIP = "strip"  # ΔF1 below the axis: point in the strip at its ΔE, labelled with its ΔF1
    LISTED = "listed"  # beyond any other limit: text entry at the strip's right edge


@dataclass(frozen=True)
class TradeoffScatterFigure(QuantizationFigure):
    """Energy-F1 trade-off per (task, model): one point per scheme with cross-shaped intervals.

    Attributes:
        x_limits: ΔE axis range (%).
        y_limits: ΔF1 axis range (pp), linear.
        margin: Half-width of the dashed F1 margin band (pp); the loss side (-margin) must
            lie inside ``y_limits``, the gain side is drawn only when it does.
        strip_fraction: Height of the strip below the axis as a fraction of the ΔF1 range.
        fill_by_significance: Fill a point when its F1 interval excludes 0; hollow otherwise.
            False fills every point.
        point_pt: Marker size (pt).
        y_tick_step: ΔF1 tick spacing (pp, integer); widen it for a long ΔF1 range.
    """

    # One colour per drawn row (legend and points).
    colours_rows: ClassVar[bool] = True

    x_limits: tuple[float, float]
    y_limits: tuple[float, float]
    margin: float
    strip_fraction: float = 0.25
    fill_by_significance: bool = True
    point_pt: float = 4.5
    y_tick_step: int = 1

    def __post_init__(self) -> None:
        """Coerce the limits (Hydra passes lists) and validate the ranges and the margin."""
        object.__setattr__(self, "x_limits", tuple(float(v) for v in self.x_limits))
        object.__setattr__(self, "y_limits", tuple(float(v) for v in self.y_limits))
        assert len(self.x_limits) == 2 and len(self.y_limits) == 2, "limits are [low, high]"
        assert self.margin > 0 and self.y.low < -self.margin, "the -margin line must lie inside the ΔF1 range"
        assert 0.0 < self.strip_fraction < 1.0, "strip_fraction must lie in (0, 1)"
        assert self.point_pt > 0, "point size must be positive"
        assert int(self.y_tick_step) == self.y_tick_step >= 1, "y_tick_step must be a positive integer"

    @property
    def x(self) -> AxisRange:
        """ΔE axis range."""
        return AxisRange(*self.x_limits)

    @property
    def y(self) -> AxisRange:
        """ΔF1 axis range."""
        return AxisRange(*self.y_limits)

    @property
    def strip(self) -> tuple[float, float]:
        """(bottom, top) of the strip in data units, below the ΔF1 range."""
        top = self.y.low - 0.08 * self.y.span
        return top - self.strip_fraction * self.y.span, top

    def placement(self, row: pd.Series) -> Placement:
        """Classify one scheme; the caption counts and the panel draw from the same rule."""
        e, f = float(row[f"{ENERGY_PREFIX}_estimate"]), float(row[f"{F1_PREFIX}_estimate"])
        if e < self.x.low or e > self.x.high or f > self.y.high:
            return Placement.LISTED
        if f < self.y.low:
            return Placement.STRIP
        return Placement.CROSS

    def placements(self, wide: pd.DataFrame) -> pd.Series:
        """Placement of every wide row."""
        return pd.Series([self.placement(row) for _, row in wide.iterrows()], index=wide.index, dtype=object)

    def draw(self, wide: pd.DataFrame, levels: Levels, style: FigureStyle, wording: ComparisonWording) -> plt.Figure:
        """One panel per (task row, model column) and a scheme legend below."""
        fig, axes = plt.subplots(
            len(levels.tasks), len(levels.models), figsize=(style.width_in, style.max_height_in),
            sharex=True, sharey=True, squeeze=False, layout="constrained",
        )
        for r, task in enumerate(levels.tasks):
            for c, model in enumerate(levels.models):
                rows = wide[(wide[TASK_COLUMN] == task) & (wide[MODEL_COLUMN] == model)]
                self._panel(axes[r, c], rows, levels, style)
            axes[r, 0].set_ylabel(f"{style.label(task)}\nΔF1 [pp]  better ↑")
        for c, model in enumerate(levels.models):
            axes[0, c].set_title(style.label(model))
            axes[-1, c].set_xlabel("← less energy   ΔE [%]")
        self._legend(fig, levels, style)
        return fig

    def _panel(self, ax: plt.Axes, rows: pd.DataFrame, levels: Levels, style: FigureStyle) -> None:
        """Darkgrid panel: frame, then every scheme by its placement."""
        self._frame(ax, style)
        placed = self.placements(rows)
        for _, row in rows[placed == Placement.CROSS].iterrows():
            self._cross(ax, row, levels)
        for _, row in rows[placed == Placement.STRIP].iterrows():
            self._strip_point(ax, row, levels, style)
        self._edge_list(ax, rows[placed == Placement.LISTED], levels, style)

    def _frame(self, ax: plt.Axes, style: FigureStyle) -> None:
        """Zero lines, ±margin band, the strip and its label."""
        bottom, top = self.strip
        ax.set_facecolor(PANEL_SURFACE)
        ax.set_xlim(self.x.low, self.x.high)
        ax.set_ylim(bottom, self.y.high)
        ax.set_yticks(self.y.integer_ticks(int(self.y_tick_step)))
        ax.grid(color=PANEL_GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axhline(0.0, color=TEXT_MUTED, linewidth=0.9, zorder=1)
        ax.axvline(0.0, color=TEXT_MUTED, linewidth=0.9, zorder=1)
        for m in (-self.margin, self.margin):
            ax.axhline(m, color=TEXT_MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
        ax.axhspan(bottom, top, color=STRIP_SURFACE, linewidth=0, zorder=0.6)
        ax.text(self.x.low + 0.02 * self.x.span, (bottom + top) / 2, f"< {self.y.low:g} pp",
                fontsize=style.annotation_pt - 0.5, color=TEXT_MUTED, va="center", ha="left", zorder=2)

    def _cross(self, ax: plt.Axes, row: pd.Series, levels: Levels) -> None:
        """One in-range scheme: both intervals (clipped, arrowheads where cut) and its point."""
        colour = levels.colour(row[SCHEME_COLUMN])
        x, y = float(row[f"{ENERGY_PREFIX}_estimate"]), float(row[f"{F1_PREFIX}_estimate"])
        e, f = interval(row, ENERGY_PREFIX), interval(row, F1_PREFIX)
        line = {"color": colour, "linewidth": 0.8, "zorder": 2}
        y_floor = self.strip[1] + 0.03 * self.y.span
        ax.hlines(y, self.x.clip(e.low), self.x.clip(e.high), **line)
        ax.vlines(x, max(f.low, y_floor), min(f.high, self.y.high), **line)
        for end_x, end_y, cut, marker in (
            (self.x.low, y, e.low < self.x.low, "<"), (self.x.high, y, e.high > self.x.high, ">"),
            (x, y_floor, f.low < y_floor, "v"), (x, self.y.high, f.high > self.y.high, "^"),
        ):
            if cut:
                ax.plot(end_x, end_y, marker=marker, markersize=3, color=colour, clip_on=False, zorder=3)
        filled = not self.fill_by_significance or f.excludes_zero()
        self._point(ax, x, y, colour, filled, self.point_pt)

    def _strip_point(self, ax: plt.Axes, row: pd.Series, levels: Levels, style: FigureStyle) -> None:
        """A scheme below the ΔF1 range: filled point in the strip at its ΔE, labelled with its ΔF1."""
        colour = levels.colour(row[SCHEME_COLUMN])
        x, y = float(row[f"{ENERGY_PREFIX}_estimate"]), sum(self.strip) / 2
        self._point(ax, x, y, colour, True, self.point_pt - 0.5)
        ax.annotate(f"{row[f'{F1_PREFIX}_estimate']:+.0f}", (x, y), xytext=(0, 3.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=style.annotation_pt - 0.5, color=colour, zorder=4)

    def _edge_list(self, ax: plt.Axes, rows: pd.DataFrame, levels: Levels, style: FigureStyle) -> None:
        """Schemes beyond a limit: an arrowhead at the strip's right edge with their values, one line each."""
        assert len(rows) <= MAX_LISTED_PER_PANEL, f"{len(rows)} schemes beyond the limits in one panel; widen the limits"
        step = 0.3 * (self.strip[1] - self.strip[0])
        for i, (_, row) in enumerate(rows.iterrows()):
            colour, y = levels.colour(row[SCHEME_COLUMN]), sum(self.strip) / 2 + step * (0.7 - i)
            e = float(row[f"{ENERGY_PREFIX}_estimate"])
            marker = "<" if e < self.x.low else (">" if e > self.x.high else "^")
            ax.plot(self.x.high, y, marker=marker, markersize=4, color=colour, clip_on=False, zorder=3)
            text = f"{e:+.0f}% / {row[f'{F1_PREFIX}_estimate']:+.1f} pp"
            ax.annotate(text, (self.x.high, y), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=style.annotation_pt - 0.5, color=colour, zorder=4)

    @staticmethod
    def _point(ax: plt.Axes, x: float, y: float, colour: str, filled: bool, size: float) -> None:
        """A filled (white-edged) or hollow circle."""
        if filled:
            ax.plot(x, y, "o", markersize=size, markerfacecolor=colour, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
        else:
            ax.plot(x, y, "o", markersize=size, markerfacecolor="none", markeredgecolor=colour, markeredgewidth=1.1, zorder=3)

    def _legend(self, fig: plt.Figure, levels: Levels, style: FigureStyle) -> None:
        """Scheme colours, plus the fill meaning when it encodes significance."""
        handles = [
            Line2D([], [], color=levels.colour(s), marker="o", markersize=self.point_pt, markeredgecolor="white",
                   markeredgewidth=0.7, linewidth=0.8, label=style.label(s))
            for s in levels.schemes
        ]
        if self.fill_by_significance:
            handles += [
                Line2D([], [], color=TEXT_MUTED, marker="o", markersize=self.point_pt, markeredgecolor="white",
                       linewidth=0, label="F1 CI excludes 0"),
                Line2D([], [], color=TEXT_MUTED, marker="o", markersize=self.point_pt, markerfacecolor="none",
                       markeredgewidth=1.1, linewidth=0, label="F1 CI includes 0"),
            ]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, columnspacing=1.0)

    def caption(
        self, wide: pd.DataFrame, levels: Levels, facts: ContrastFacts, style: FigureStyle, wording: ComparisonWording
    ) -> str:
        """What the panels, strip, band and fills mean, then the interval sentence."""
        placed = self.placements(wide)
        in_strip, listed = int((placed == Placement.STRIP).sum()), int((placed == Placement.LISTED).sum())
        fill = "filled where the ΔF1 interval excludes 0, hollow otherwise" if self.fill_by_significance else "filled"
        return (
            f"**Energy-F1 trade-off of {wording.subject} against {wording.reference}.** {levels.scope_sentence()}Rows are "
            f"tasks, columns models; each point is one {wording.item} (colour; {fill}) at (ΔE, ΔF1) with its two "
            f"intervals. Dashed lines mark ±{self.margin:g} pp: −{self.margin:g} pp is the verdict's non-inferiority margin, both "
            f"sides bound the (eq) mark (a project choice). The ΔF1 axis is linear on [{self.y.low:g}, "
            f"{self.y.high:g}] pp; the {in_strip} {wording.item}(s) below it sit in the strip at their ΔE, labelled with "
            f"their ΔF1; the {listed} {wording.item}(s) beyond ΔE = [{self.x.low:g}, {self.x.high:g}] % or above the ΔF1 "
            f"range are listed at the strip's right edge. {facts.interval_sentence(wording)}\n"
        )


# ----------------------------------------------------------------------------- heatmaps


@dataclass(frozen=True)
class HeatmapFrame:
    """Gridspec of a heatmap figure: title row, label column, one pane per task per metric block.

    Attributes:
        fig: The figure.
        panes: ``block -> task pane axes`` in task order.
        label_axis: The label column axis (model names, group brackets, scheme names).
    """

    fig: plt.Figure
    panes: tuple[tuple[plt.Axes, ...], ...]
    label_axis: plt.Axes


def heatmap_frame(
    grid: HeatmapGrid, style: FigureStyle, titles: Sequence[str], label_column_in: float = LABEL_COLUMN_IN
) -> HeatmapFrame:
    """Lay out ``len(titles)`` metric blocks of task panes with a shared label column and titles.

    ``label_column_in`` is the label column's width (in): Q0's default leaves room for the group
    brackets; a grid without groups can take a narrower one.
    """
    n_tasks, n_blocks = len(grid.tasks), len(titles)
    assert label_column_in > 0 and style.width_in > 2 * label_column_in, (
        f"figure narrower than twice the {label_column_in} in label column"
    )
    # The label column keeps its width in inches whatever the figure width; the panes share the rest.
    pane_ratios = n_blocks * n_tasks + (n_blocks - 1) * BLOCK_GAP_RATIO
    widths = [label_column_in / (style.width_in - label_column_in) * pane_ratios]
    for b in range(n_blocks):
        widths += [1.0] * n_tasks + ([BLOCK_GAP_RATIO] if b < n_blocks - 1 else [])
    fig = plt.figure(figsize=(style.width_in, style.max_height_in), layout="constrained")
    title_ratio = max(TITLE_ROW_RATIO, TITLE_ROW_IN / style.max_height_in)
    gs = fig.add_gridspec(2, len(widths), width_ratios=widths, height_ratios=[title_ratio, 1], wspace=0.03, hspace=0.02)
    panes = []
    for b, title in enumerate(titles):
        c0 = 1 + b * (n_tasks + 1)
        title_axis = fig.add_subplot(gs[0, c0:c0 + n_tasks])
        title_axis.axis("off")
        # Long titles stay out of the layout, or constrained layout squeezes the label column.
        title_axis.text(0.5, 0.0, title, ha="center", va="bottom", fontsize=style.font_pt + 0.5, color=TEXT,
                        transform=title_axis.transAxes).set_in_layout(False)
        panes.append(tuple(task_pane(fig.add_subplot(gs[1, c0 + j]), task, grid, style) for j, task in enumerate(grid.tasks)))
    label_axis = label_column(fig.add_subplot(gs[1, 0]), grid, style)
    return HeatmapFrame(fig, tuple(panes), label_axis)


def task_pane(ax: plt.Axes, task: str, grid: HeatmapGrid, style: FigureStyle) -> plt.Axes:
    """One task column of a heatmap: task name on top, model and group separators, no frame."""
    n_s = len(grid.inner)
    ax.set_xticks([0], [style.label(task)])
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=style.font_pt - 0.5)
    ax.xaxis.set_ticks_position("top")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for k in range(1, len(grid.models)):
        ax.axhline(k * n_s - 0.5, color=TEXT, linewidth=1.0)
    # Dashed line after every group but the last, inside each model block.
    for k in range(len(grid.models)):
        for offset in grid.group_offsets:
            ax.axhline(k * n_s + offset - 0.5, color=TEXT_MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
    ax.set_ylim(len(grid.rows) - 0.5, -0.5)
    return ax


def row_gaps(ax: plt.Axes, grid: HeatmapGrid) -> None:
    """Page-coloured gaps between the rows of a pane, wider at group dividers and model blocks.

    The model rule and the group divider are redrawn on top, centred in their gaps.
    """
    n_s = len(grid.inner)
    group_offsets = set(grid.group_offsets)
    background = ax.figure.get_facecolor()
    for k in range(1, len(grid.rows)):
        width = MODEL_GAP_PT if k % n_s == 0 else GROUP_GAP_PT if k % n_s in group_offsets else ROW_GAP_PT
        ax.axhline(k - 0.5, color=background, linewidth=width, zorder=2.5)
    for k in range(len(grid.models)):
        for offset in group_offsets:
            ax.axhline(k * n_s + offset - 0.5, color=TEXT_MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=3)
    for k in range(1, len(grid.models)):
        ax.axhline(k * n_s - 0.5, color=TEXT, linewidth=1.0, zorder=3)


def label_column(ax: plt.Axes, grid: HeatmapGrid, style: FigureStyle) -> plt.Axes:
    """Model names (bold, rotated), one bracket per group, and the inner row names.

    A grid with a single inner level (one row per model) writes the model name horizontally as the
    row label instead; the inner level is then named by the figure's title or caption.
    """
    n_s = len(grid.inner)
    ax.set_ylim(len(grid.rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.axis("off")
    if n_s == 1:
        for k, model in enumerate(grid.models):
            ax.text(0.98, k, style.label(model), ha="right", va="center", fontsize=style.font_pt, fontweight="bold", color=TEXT)
        return ax
    for k, model in enumerate(grid.models):
        y0 = k * n_s
        ax.text(0.06, y0 + (n_s - 1) / 2, style.label(model), rotation=90, ha="center", va="center",
                fontsize=style.font_pt, fontweight="bold", color=TEXT)
        for name, members in grid.groups:
            start = y0 + grid.inner.index(members[0])
            end = start + len(members) - 1
            ax.plot([0.30, 0.30], [start - 0.3, end + 0.3], color=TEXT_MUTED, linewidth=0.7)
            ax.text(0.25, (start + end) / 2, name, rotation=90, ha="center", va="center",
                    fontsize=style.annotation_pt - 0.5, color=TEXT_MUTED)
        for i, level in enumerate(grid.inner):
            ax.text(0.98, y0 + i, style.label(level), ha="right", va="center", fontsize=style.font_pt - 1, color=TEXT)
    return ax


def f1_text(row: pd.Series, margin: float, unit: str = "") -> str:
    """ΔF1 estimate of a cell, followed by the equivalence mark when its interval lies inside ±margin."""
    mark = f" {EQUIVALENT_MARK}" if interval(row, F1_PREFIX).inside(margin) else ""
    return f"{float(row[f'{F1_PREFIX}_estimate']):+.1f}{unit}{mark}"


def notation_text(margin: float) -> str:
    """One legend line for the cell text: bold = interval excludes 0, the mark = interval inside the margin."""
    return (
        r"$\mathbf{bold}$ = familywise interval excludes 0 (ΔE and ΔF1)      "
        f"{EQUIVALENT_MARK} = ΔF1 interval inside ±{margin:g} pp"
    )


def notation_strip(fig: plt.Figure, margin: float, style: FigureStyle) -> None:
    """Draw ``notation_text`` centred in the strip the figure reserves at its bottom.

    Constrained layout ignores figure texts, so the reserved strip keeps it clear of the panes; it
    stays "in layout" so ``savefig(bbox_inches="tight")`` does not crop it away.
    """
    fig.text(0.5, NOTATION_BOTTOM_IN / style.max_height_in, notation_text(margin), ha="center", va="bottom",
             fontsize=style.annotation_pt - 0.5, color=TEXT)


def notation_caption(margin: float, f1_unit: str) -> str:
    """Caption sentence explaining the mark (a reading of the familywise interval, not a separate test)."""
    return (
        f"{EQUIVALENT_MARK} marks a ΔF1 whose familywise interval lies inside ±{margin:g} {f1_unit}: the difference is "
        f"within ±{margin:g} {f1_unit} at the familywise level, read off the drawn interval, so the claim holds jointly "
        "with the other intervals of the family. "
    )


def cell_rows(wide: pd.DataFrame, task: str, grid: HeatmapGrid) -> list[pd.Series | None]:
    """The wide-table row of every heatmap row for ``task`` (None where the cell is missing)."""
    rows: list[pd.Series | None] = []
    for model, level in grid.rows:
        hit = wide[(wide[TASK_COLUMN] == task) & (wide[MODEL_COLUMN] == model) & (wide[grid.inner_column] == level)]
        assert len(hit) <= 1, f"{task} {model} {level}: {len(hit)} rows"
        rows.append(hit.iloc[0] if len(hit) else None)
    return rows


def two_sided_cell_text(ax: plt.Axes, row: int, text: str, strong: bool, style: FigureStyle) -> None:
    """The estimate of one heatmap cell: bold and dark where its interval excludes 0, muted otherwise."""
    ax.text(0, row, text, ha="center", va="center", fontsize=style.font_pt - (0.8 if strong else 1.4),
            fontweight="bold" if strong else "normal", color=INK if strong else INK_MUTED)


@dataclass(frozen=True)
class TwoSidedHeatmapFigure(QuantizationFigure):
    """ΔE and ΔF1 heatmaps side by side; cell text is the estimate, bold where its interval excludes 0.

    Attributes:
        energy_vmax: Colour saturates at ±this ΔE (%).
        f1_vmax: Colour saturates at ±this ΔF1 (pp).
        equivalence_margin: A ΔF1 whose interval lies inside ±this (pp) carries ``EQUIVALENT_MARK``.
    """

    energy_vmax: float
    f1_vmax: float
    equivalence_margin: float

    def __post_init__(self) -> None:
        """Reject non-positive scales and margin."""
        assert self.energy_vmax > 0 and self.f1_vmax > 0, "non-positive heatmap scale"
        assert self.equivalence_margin > 0, f"equivalence margin {self.equivalence_margin} must be positive"

    def draw(self, wide: pd.DataFrame, levels: Levels, style: FigureStyle, wording: ComparisonWording) -> plt.Figure:
        """Two blocks of task panes: ΔE and ΔF1 (its sign flipped on the ramp so green = better on both)."""
        reference = wording.reference_short
        titles = (f"ΔE vs. {reference} [%]   (green = less energy)", f"ΔF1 vs. {reference} [pp]   (green = higher F1)")
        frame = heatmap_frame(levels.grid, style, titles)
        reserve = NOTATION_RESERVE_IN / style.max_height_in
        frame.fig.get_layout_engine().set(rect=(0, reserve, 1, 1 - reserve))
        cmap = LinearSegmentedColormap.from_list("two_sided", list(TWO_SIDED_RAMP))
        cmap.set_bad(MISSING_CELL)
        blocks = ((ENERGY_PREFIX, self.energy_vmax, 1.0), (F1_PREFIX, self.f1_vmax, -1.0))
        for panes, (prefix, vmax, sign) in zip(frame.panes, blocks, strict=True):
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            for ax, task in zip(panes, levels.tasks, strict=True):
                rows = cell_rows(wide, task, levels.grid)
                values = np.array([np.nan if r is None else float(r[f"{prefix}_estimate"]) for r in rows])
                ax.imshow(np.clip(sign * values, -vmax, vmax)[:, None], cmap=cmap, norm=norm, aspect="auto")
                for i, row in enumerate(rows):
                    if row is not None:
                        two_sided_cell_text(ax, i, self._text(row, prefix), interval(row, prefix).excludes_zero(), style)
                ax.set_ylim(len(levels.rows) - 0.5, -0.5)
        notation_strip(frame.fig, self.equivalence_margin, style)
        return frame.fig

    def _text(self, row: pd.Series, prefix: str) -> str:
        """Cell text: ΔE as a whole percent, ΔF1 to 0.1 pp with the equivalence mark."""
        if prefix == F1_PREFIX:
            return f1_text(row, self.equivalence_margin)
        return f"{float(row[f'{prefix}_estimate']):+.0f}"

    def caption(
        self, wide: pd.DataFrame, levels: Levels, facts: ContrastFacts, style: FigureStyle, wording: ComparisonWording
    ) -> str:
        """Cell encoding, scale clipping and the group divider (or scope), then the interval sentence."""
        groups = " | ".join(name for name, _ in levels.groups)
        divider = f"; the dashed line inside a model block separates the scheme groups ({groups})" if len(levels.groups) > 1 else ""
        return (
            f"**{wording.lead} against {wording.reference}: ΔE (left) and ΔF1 (right) per task.** "
            f"{levels.scope_sentence()}Rows are model × {wording.item}{divider}. Cell text is the estimate, bold where its "
            f"familywise interval excludes 0; {notation_caption(self.equivalence_margin, facts.f1_unit)}Colour "
            f"saturates at ±{self.energy_vmax:g} % and ±{self.f1_vmax:g} pp (green = better, red = worse). "
            f"{MISSING_CELL_CLAUSE} {facts.interval_sentence(wording)}\n"
        )


def ramp_stops(colours: tuple[str, str]) -> tuple[tuple[float, str], ...]:
    """Stops of a plain two-colour ramp (light end first)."""
    return ((0.0, colours[0]), (1.0, colours[1]))


def ramp_colour(ramp: tuple[str, str], shade: float) -> tuple[float, float, float]:
    """RGB at ``shade`` in [0, 1] along a ``(light, dark)`` ramp."""
    assert 0.0 <= shade <= 1.0, f"shade {shade} outside [0, 1]"
    light, dark = (np.array(to_rgb(c)) for c in ramp)
    r, g, b = (float(x) for x in light + shade * (dark - light))
    return (r, g, b)


def relative_luminance(rgb: tuple[float, float, float]) -> float:
    """WCAG relative luminance of an sRGB colour."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def ink_on(rgb: tuple[float, float, float]) -> str:
    """Text colour (``INK`` or ``INK_ON_DARK``) with the higher WCAG contrast against ``rgb``."""
    background = relative_luminance(rgb)
    dark_contrast = (background + 0.05) / (relative_luminance(to_rgb(INK)) + 0.05)
    light_contrast = (relative_luminance(to_rgb(INK_ON_DARK)) + 0.05) / (background + 0.05)
    return INK if dark_contrast >= light_contrast else INK_ON_DARK


class LegendItem(ABC):
    """Interface: one titled item of the verdict legend, ``units`` bar widths wide."""

    title: str
    units: int

    @property
    def width_in(self) -> float:
        """Item width in inches, gaps between units included."""
        assert self.units >= 1, f"legend item width {self.units} units"
        return self.units * LEGEND_BAR_IN + (self.units - 1) * LEGEND_GAP_IN

    @abstractmethod
    def draw(self, ax: plt.Axes, style: FigureStyle) -> None:
        """Draw the item into ``ax`` (kept out of the layout)."""

    def _frame(self, ax: plt.Axes, style: FigureStyle) -> None:
        """Title above, no spines, no y ticks."""
        ax.set_in_layout(False)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=style.annotation_pt - 0.5, pad=1)
        ax.set_title(self.title, fontsize=style.annotation_pt - 0.5, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)


@dataclass(frozen=True)
class LegendBar(LegendItem):
    """One gradient bar of the verdict legend.

    Attributes:
        title: Text above the bar.
        stops: ``(position in [0, 1], colour)`` ramp stops from ``low`` to ``high``; a repeated
            position makes a hard step (``ramp_stops`` builds a plain two-colour ramp).
        low, high: Data range of the bar.
        tick_labels: Tick labels spread evenly over ``[low, high]`` (none, or at least the two ends).
        units: Width in ``LEGEND_BAR_IN`` units, e.g. 2 for a bar as wide as two bars and their gap.
    """

    title: str
    stops: tuple[tuple[float, str], ...]
    low: float
    high: float
    tick_labels: tuple[str, ...]
    units: int = 1

    def __post_init__(self) -> None:
        """Reject a ramp not spanning [0, 1], an inverted range and a single tick."""
        positions = [position for position, _ in self.stops]
        assert len(positions) >= 2 and positions[0] == 0.0 and positions[-1] == 1.0, f"stops must span [0, 1]: {self.stops}"
        assert positions == sorted(positions), f"stops out of order: {self.stops}"
        assert self.low < self.high, f"inverted legend range [{self.low}, {self.high}]"
        assert len(self.tick_labels) != 1, "one tick label cannot mark both ends of a bar"

    def colormap(self) -> LinearSegmentedColormap:
        """The bar's ramp as a colormap over [0, 1]."""
        return LinearSegmentedColormap.from_list(self.title, list(self.stops))

    def draw(self, ax: plt.Axes, style: FigureStyle) -> None:
        """Draw the ramp with its ticks and title."""
        self._frame(ax, style)
        ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=self.colormap(), aspect="auto", extent=(self.low, self.high, 0, 1))
        ax.set_xticks(np.linspace(self.low, self.high, len(self.tick_labels)), list(self.tick_labels))


@dataclass(frozen=True)
class SwatchColumn:
    """One column of a ``ColumnSwatch``.

    Attributes:
        label: Text under the column.
        colour: Fill colour.
        hatch: Matplotlib hatch pattern over the column ("" for none).
    """

    label: str
    colour: str
    hatch: str = ""


@dataclass(frozen=True)
class ColumnSwatch(LegendItem):
    """Flat swatches side by side, each labelled below.

    Attributes:
        title: Text above the swatch.
        columns: The columns, left to right.
        units: Width in ``LEGEND_BAR_IN`` units.
    """

    title: str
    columns: tuple[SwatchColumn, ...]
    units: int = 1

    def __post_init__(self) -> None:
        """At least one column."""
        assert self.columns, "column swatch needs a column"

    def draw(self, ax: plt.Axes, style: FigureStyle) -> None:
        """One flat colour per column, hatching where set, a label under each column."""
        self._frame(ax, style)
        image = np.array([[to_rgb(column.colour) for column in self.columns]])
        ax.imshow(image, aspect="auto", extent=(0, len(self.columns), 0, 1), interpolation="nearest")
        for k, column in enumerate(self.columns):
            if column.hatch:
                ax.add_patch(Rectangle((k, 0), 1, 1, fill=False, hatch=column.hatch, edgecolor=HATCH_INK, linewidth=0))
        ax.set_xticks(np.arange(len(self.columns)) + 0.5, [column.label for column in self.columns])


@dataclass(frozen=True)
class CellStyle:
    """How one verdict cell is drawn.

    Attributes:
        fill: Cell colour.
        hatched: Hatch the cell (inconclusive).
        energy_flag: Colour of the ΔE text when it flags added energy in a cell whose colour encodes F1
            (``None``: contrast ink).
        f1_flag: Colour of the ΔF1 text when it flags an F1 that is not OK in a cell whose colour
            encodes energy (``None``: contrast ink).
    """

    fill: tuple[float, float, float]
    hatched: bool = False
    energy_flag: str | None = None
    f1_flag: str | None = None

    @property
    def ink(self) -> str:
        """Text colour with the higher contrast on the fill."""
        return ink_on(self.fill)


@dataclass(frozen=True)
class VerdictHeatmapFigure(QuantizationFigure):
    """One heatmap: each cell coloured by its ``Verdict`` class, shaded by the effect that class is about.

    win / costs energy: one diverging green (saved) / orange (added) ΔE scale; neutral: flat grey;
    trade-off: blue-grey by the energy saved, ΔF1 text in red; F1 loss: red by the F1 lost; inconclusive:
    hatched white, ΔF1 in red and an added ΔE in orange. Flagged text is outlined in white so it reads
    on any fill.

    Attributes:
        rule: The verdict rule; its F1 margin must equal ``equivalence_margin``.
        energy_vmax: Energy shade saturates at this |ΔE| (%).
        f1_loss_vmax: F1-loss shade saturates at this F1 loss (pp).
        equivalence_margin: A ΔF1 whose interval lies inside ±this (pp) carries ``EQUIVALENT_MARK``.
    """

    rule: VerdictRule
    energy_vmax: float
    f1_loss_vmax: float
    equivalence_margin: float

    def __post_init__(self) -> None:
        """Reject a non-rule, non-positive scales and an (eq) margin other than the rule's."""
        assert isinstance(self.rule, VerdictRule), "rule is not a VerdictRule"
        assert self.energy_vmax > 0 and self.f1_loss_vmax > 0, "non-positive verdict scale"
        assert self.equivalence_margin > 0, f"equivalence margin {self.equivalence_margin} must be positive"
        assert self.equivalence_margin == self.rule.f1_margin(), (
            f"(eq) margin {self.equivalence_margin} differs from the verdict margin {self.rule.f1_margin()}"
        )

    def energy_shade(self, row: pd.Series) -> float:
        """|ΔE| / energy_vmax, clipped."""
        return float(np.clip(abs(float(row[f"{ENERGY_PREFIX}_estimate"])) / self.energy_vmax, 0.0, 1.0))

    def loss_shade(self, row: pd.Series) -> float:
        """F1 lost / f1_loss_vmax, clipped (0 for a non-negative estimate)."""
        return float(np.clip(-float(row[f"{F1_PREFIX}_estimate"]) / self.f1_loss_vmax, 0.0, 1.0))

    def cell_style(self, verdict: Verdict, row: pd.Series) -> CellStyle:
        """Fill and flagged text of one cell, by its class; the ΔE estimate must share its interval's sign."""
        estimate = float(row[f"{ENERGY_PREFIX}_estimate"])
        assert verdict.energy == ENERGY_NS or (estimate < 0.0) == (verdict.energy == SAVES), (
            f"ΔE estimate {estimate} contradicts the energy status {verdict.energy!r}"
        )
        added = ENERGY_FLAG if verdict.energy == COSTS else None
        styles = {
            WIN: lambda: CellStyle(ramp_colour(CLASS_RAMPS[WIN], self.energy_shade(row))),
            COSTS_ENERGY: lambda: CellStyle(ramp_colour(CLASS_RAMPS[COSTS_ENERGY], self.energy_shade(row))),
            NEUTRAL: lambda: CellStyle(to_rgb(NEUTRAL_CELL)),
            TRADE_OFF: lambda: CellStyle(ramp_colour(CLASS_RAMPS[TRADE_OFF], self.energy_shade(row)), f1_flag=F1_FLAG),
            F1_LOSS: lambda: CellStyle(ramp_colour(CLASS_RAMPS[F1_LOSS], self.loss_shade(row))),
            INCONCLUSIVE: lambda: CellStyle(to_rgb(INCONCLUSIVE_CELL), hatched=True, energy_flag=added, f1_flag=F1_FLAG),
        }
        assert set(styles) == set(VERDICTS), f"cell styles {sorted(styles)} do not cover {VERDICTS}"
        return styles[verdict.cls]()

    def draw(self, wide: pd.DataFrame, levels: Levels, style: FigureStyle, wording: ComparisonWording) -> plt.Figure:
        """One block of task panes; text = ΔE % over ΔF1 pp."""
        judged = wide.assign(**{VERDICT_COLUMN: verdicts(wide, self.rule)})
        frame = heatmap_frame(levels.grid, style, (f"verdict vs. {wording.reference};  shade = effect size;  text = ΔE % / ΔF1 pp",))
        reserve = LEGEND_RESERVE_IN / style.max_height_in
        frame.fig.get_layout_engine().set(rect=(0, reserve, 1, 1 - reserve))
        for ax, task in zip(frame.panes[0], levels.tasks, strict=True):
            rows = cell_rows(judged, task, levels.grid)
            img = np.full((len(rows), 1, 3), to_rgb(MISSING_CELL))
            for i, row in enumerate(rows):
                if row is not None:
                    cell = self.cell_style(row[VERDICT_COLUMN], row)
                    img[i, 0] = cell.fill
                    self._cell(ax, i, row, cell, style)
            ax.imshow(img, aspect="auto", interpolation="nearest")
            row_gaps(ax, levels.grid)
            ax.set_ylim(len(rows) - 0.5, -0.5)
        self._legend(frame.fig, style)
        notation_strip(frame.fig, self.equivalence_margin, style)
        return frame.fig

    def _cell(self, ax: plt.Axes, i: int, row: pd.Series, cell: CellStyle, style: FigureStyle) -> None:
        """Hatch if inconclusive; write ΔE over ΔF1, each bold where its interval excludes 0, flags outlined."""
        if cell.hatched:
            ax.add_patch(Rectangle((-0.5, i - 0.5), 1, 1, fill=False, hatch=INCONCLUSIVE_HATCH, edgecolor=HATCH_INK,
                                   linewidth=0, zorder=1.5))
        texts = (
            (i - 0.17, f"{row[f'{ENERGY_PREFIX}_estimate']:+.0f} %", ENERGY_PREFIX, cell.energy_flag, style.font_pt - 1),
            (i + 0.24, f1_text(row, self.equivalence_margin, " pp"), F1_PREFIX, cell.f1_flag, style.font_pt - 1.8),
        )
        for y, text, prefix, flag, size in texts:
            ax.text(0, y, text, ha="center", va="center", fontsize=size, color=flag or cell.ink,
                    fontweight="bold" if interval(row, prefix).excludes_zero() else "normal",
                    path_effects=[withStroke(linewidth=FLAG_OUTLINE_PT, foreground="white")] if flag else None)

    def legend_items(self) -> tuple[LegendItem, ...]:
        """The F1 OK diverging ΔE bar, the trade-off and F1-loss bars, and the neutral / inconclusive swatch."""
        e, f = self.energy_vmax, self.f1_loss_vmax
        return (
            LegendBar("F1 OK · ΔE %  (green = saved, orange = added)", ENERGY_DIVERGING_STOPS, -e, e,
                      (f"−{e:g}", "0", f"+{e:g}"), 2),
            LegendBar("trade-off · energy saved %", ramp_stops(CLASS_RAMPS[TRADE_OFF]), 0.0, e, ("0", f"{e:g}")),
            LegendBar("F1 loss · F1 lost pp", ramp_stops(CLASS_RAMPS[F1_LOSS]), 0.0, f, ("0", f"{f:g}")),
            ColumnSwatch("neutral · inconclusive", (SwatchColumn("neutral", NEUTRAL_CELL),
                                                 SwatchColumn("inconcl.", INCONCLUSIVE_CELL, INCONCLUSIVE_HATCH))),
        )

    def _legend(self, fig: plt.Figure, style: FigureStyle) -> None:
        """Legend items in the reserved strip below the panes (figure coordinates, outside the layout)."""
        items = self.legend_items()
        width_in, height_in = style.width_in, style.max_height_in
        total_in = sum(item.width_in for item in items) + (len(items) - 1) * LEGEND_GAP_IN
        assert total_in <= width_in, f"verdict legend needs {total_in:.1f} in, figure is {width_in} in wide"
        left_in = (width_in - total_in) / 2
        for item in items:
            item.draw(fig.add_axes((left_in / width_in, LEGEND_BOTTOM_IN / height_in, item.width_in / width_in,
                                    LEGEND_HEIGHT_IN / height_in)), style)
            left_in += item.width_in + LEGEND_GAP_IN

    def caption(
        self, wide: pd.DataFrame, levels: Levels, facts: ContrastFacts, style: FigureStyle, wording: ComparisonWording
    ) -> str:
        """The rule, the class colours and the tally, then the interval sentence."""
        counts = verdicts(wide, self.rule).map(lambda verdict: verdict.cls).value_counts()
        tally = ", ".join(f"{int(counts.get(v, 0))} {v}" for v in VERDICTS)
        return (
            f"**Verdict of {wording.subject} against {wording.reference}, per task.** "
            f"{levels.scope_sentence()}Rows are model × {wording.item}. Each cell has an F1 status and an energy status "
            f"({self.rule.describe(facts.energy_unit, facts.f1_unit)}), and one class with one colour. F1 OK: win "
            f"(green, energy saved) and costs energy (orange, energy added) on one diverging scale up to "
            f"±{self.energy_vmax:g} %, neutral (flat grey) where ΔE is n.s. F1 down or inconclusive with energy saved: "
            f"trade-off (blue-grey, shaded by the energy saved), its ΔF1 in red. F1 down without a saving: F1 loss "
            f"(red, shaded by the F1 lost up to {self.f1_loss_vmax:g} pp). F1 inconclusive without a saving: "
            "inconclusive (hatched white), its ΔF1 in red and an added ΔE in orange; a significant ΔF1 drop inside the "
            "margin is F1 OK (non-inferiority is read first), so a bold negative ΔF1 can sit in a green cell; "
            "flagged numbers are outlined in white. What the verdicts of one (task, model) assert "
            f"({self.rule.claim(facts.f1_unit)}) holds jointly at the nominal familywise level, so its {wording.item}s can be "
            "compared; across (task, model) pairs no level holds, and the tally pools families and carries no level. "
            "Text is ΔE % over ΔF1 pp, each bold where its familywise interval excludes 0; "
            f"{notation_caption(self.equivalence_margin, facts.f1_unit)}{MISSING_CELL_CLAUSE} Tally of the shown "
            f"cells: {tally}. {facts.interval_sentence(wording)}\n"
        )
