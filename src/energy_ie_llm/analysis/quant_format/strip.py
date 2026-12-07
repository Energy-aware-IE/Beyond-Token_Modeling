"""Paper-body figure of the format x quantization question: the format interactions of several analyses in one row.

Each analysis (one question, e.g. JSON+schema vs JSON) contributes one panel per metric: x = ΔΔ, the
scheme's effect under the compared format minus under the reference format; one row per task (per
drawn scheme), inside it one point per model with its per-cell 95 % interval; colour and marker =
model, filled where the panel's detection rule (Holm over its cells) names the cell. "Same effect in
both formats" is ΔΔ = 0; an F1 panel shades the equivalence margin. Points beyond the axis are drawn at
its edge as arrows and listed in the caption, which also states each panel's detection and
equivalence result (``statements.PanelStatement``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from energy_ie_llm.aggregation.schema import MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.energy_norm.columns import ENERGY_NORM_COLUMN
from energy_ie_llm.analysis.factor_effect.schema import TREATMENT_COLUMN
from energy_ie_llm.analysis.figure_style import (
    CATEGORICAL,
    MARKERS,
    TEXT,
    TEXT_MUTED,
    FigureStyle,
)
from energy_ie_llm.analysis.quant_format.inference import (
    COLLAPSED_COLUMN,
    DEGRADED_COLUMN,
    DETECTED_COLUMN,
)
from energy_ie_llm.analysis.quant_format.plotting import CaptionText
from energy_ie_llm.analysis.quant_format.schema import (
    Metric,
    MetricFacts,
    QuantFormatLevels,
    QuantFormatTables,
)
from energy_ie_llm.analysis.quant_format.statements import (
    PanelStatement,
    ProtectionStatement,
    truthy,
)
from energy_ie_llm.analysis.quantization.plotting import PANEL_GRID, PANEL_SURFACE

# Share of a task row the model points spread over (the rest separates the rows).
BAND_FILL = 0.7
# Marker size (pt) and interval bar width (pt).
POINT_PT, BAR_PT = 3.8, 1.6
# Lane of a collapsed cell (quantization removes most of BF16 quality): colour and half-height (row units).
COLLAPSE_FILL, COLLAPSE_HALF = "#f6c9c4", 0.1


@dataclass(frozen=True)
class AnalysisPanels:
    """One analysis' tables, levels and caption text: the input of its panels.

    Attributes:
        name: Analysis name (``quant_format.analyses`` key).
        tables: Its effect and interaction tables (annotated with the detection and equivalence columns).
        levels: Its ordered levels (one compared format besides the reference format).
        text: Its question (and the shared notes).
    """

    name: str
    tables: QuantFormatTables
    levels: QuantFormatLevels
    text: CaptionText

    def __post_init__(self) -> None:
        """A strip panel compares exactly one format with the reference format."""
        assert len(self.levels.interaction_formats) == 1, (
            f"{self.name}: a strip panel needs one compared format, got {self.levels.interaction_formats}"
        )

    @property
    def compared(self) -> str:
        """The format compared with the reference format."""
        return self.levels.interaction_formats[0]


@dataclass(frozen=True)
class AxisLimits:
    """ΔΔ axis range of one metric; points beyond it are drawn at the edge and listed.

    Attributes:
        low, high: The range; it must contain 0.
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        """Reject a range without the zero line."""
        assert self.low < 0.0 < self.high, f"axis range [{self.low}, {self.high}] must contain 0"

    def outside(self, value: float) -> bool:
        """Whether a value lies beyond the range."""
        return not self.low <= value <= self.high

    def clip(self, value: float) -> float:
        """The value clipped into the range."""
        return float(np.clip(value, self.low, self.high))


class QuantFormatSummaryFigure(ABC):
    """Interface: one figure over several analyses' tables and its caption."""

    @abstractmethod
    def draw(self, analyses: Sequence[AnalysisPanels], style: FigureStyle) -> plt.Figure:
        """Return the figure."""

    @abstractmethod
    def caption(self, analyses: Sequence[AnalysisPanels], style: FigureStyle, notes: Sequence[str]) -> str:
        """Return the Markdown caption: the questions, what is drawn, the statements, the intervals, the notes."""


@dataclass(frozen=True)
class InteractionStripFigure(QuantFormatSummaryFigure):
    """ΔΔ of every analysis and metric in one row of strip panels.

    Attributes:
        metrics: Metrics drawn per analysis, in panel order (``F1``, ``energy``).
        f1_limits, energy_limits: ΔΔ axis ranges ([low, high]).
        margin: Half-width of the shaded F1 band (pp): the equivalence margin of the tables' TOST columns
            (checked against them when the caption is written).
        schemes: Weight schemes drawn, one band each, in order (e.g. only the weight-only scheme, or the
            chosen weight-activation scheme).
        panel_height_in: Height of the panel row.
    """

    metrics: tuple[Metric, ...]
    f1_limits: tuple[float, float]
    energy_limits: tuple[float, float]
    margin: float
    schemes: tuple[str, ...]
    panel_height_in: float = 2.4

    def __post_init__(self) -> None:
        """Coerce Hydra lists and strings; reject repeated metrics and a band outside the F1 range."""
        object.__setattr__(self, "metrics", tuple(Metric(m) for m in self.metrics))
        object.__setattr__(self, "f1_limits", tuple(float(v) for v in self.f1_limits))
        object.__setattr__(self, "energy_limits", tuple(float(v) for v in self.energy_limits))
        object.__setattr__(self, "schemes", tuple(str(v) for v in self.schemes))
        assert self.schemes and len(set(self.schemes)) == len(self.schemes), f"schemes {self.schemes}"
        assert self.metrics and len(set(self.metrics)) == len(self.metrics), f"metrics {self.metrics}"
        assert self.limits(Metric.F1).low < -self.margin < 0 < self.margin, "the F1 band must lie inside the range"
        assert self.panel_height_in > 1.0, "panel row too short"

    def limits(self, metric: Metric) -> AxisLimits:
        """The ΔΔ axis range of a metric."""
        return AxisLimits(*(self.f1_limits if metric is Metric.F1 else self.energy_limits))

    @staticmethod
    def symbol(tables: QuantFormatTables, metric: Metric) -> str:
        """Display name of the metric."""
        return "F1" if metric is Metric.F1 else ("E_norm" if tables.energy_metric == ENERGY_NORM_COLUMN else "E")

    def panels(self, analyses: Sequence[AnalysisPanels]) -> list[tuple[AnalysisPanels, Metric]]:
        """Every (analysis, metric) panel, analysis-major."""
        assert analyses, "no analysis to draw"
        missing = {a.name: sorted(set(self.schemes) - set(a.levels.schemes)) for a in analyses}
        assert not any(missing.values()), f"schemes not in the analyses' tables: {missing}"
        return [(analysis, metric) for analysis in analyses for metric in self.metrics]

    def draw(self, analyses: Sequence[AnalysisPanels], style: FigureStyle) -> plt.Figure:
        """One sub-figure per analysis (its question as header, one panel per metric), a model legend below."""
        self.panels(analyses)
        fig = plt.figure(figsize=(style.width_in, self.panel_height_in), layout="constrained")
        subfigs = np.atleast_1d(fig.subfigures(1, len(analyses), wspace=0.02))
        first = None
        for i, (subfig, analysis) in enumerate(zip(subfigs, analyses, strict=True)):
            axes = subfig.subplots(1, len(self.metrics), sharey=first if first is not None else False, squeeze=False)[0]
            for ax, metric in zip(axes, self.metrics, strict=True):
                self.panel(ax, analysis, metric, style)
            subfig.suptitle(f"({i + 1}) {style.label(analysis.compared)} vs. {style.label(analysis.levels.reference_format)}",
                            fontsize=style.font_pt, fontweight="bold", color=TEXT)
            first = axes[0] if first is None else first
            for ax in axes[1:] if i == 0 else axes:
                ax.tick_params(labelleft=False)
        self.row_labels(first, analyses[0].levels, style)
        self.legend(fig, analyses[0].levels, style)
        return fig

    def panel(self, ax: plt.Axes, analysis: AnalysisPanels, metric: Metric, style: FigureStyle) -> None:
        """One analysis and metric: frame, then every (scheme, task) row with one point per model."""
        levels, limits = analysis.levels, self.limits(metric)
        rows = analysis.tables.rows(analysis.tables.interactions, metric)
        self.frame(ax, metric, limits, len(levels.tasks))
        offsets = lane_offsets(len(levels.models))
        collapsed = collapsed_cells(analysis)
        blocks = set(analysis.tables.effects[[TASK_COLUMN, MODEL_COLUMN]].astype(str).itertuples(index=False, name=None))
        for r, (scheme, task) in enumerate(self.row_keys(levels)):
            for k, model in enumerate(levels.models):
                # A collapsed cell's lane is highlighted in every panel of its question (quality and energy).
                if (scheme, task, model) in collapsed:
                    y = r + offsets[k]
                    ax.axhspan(y - COLLAPSE_HALF, y + COLLAPSE_HALF, color=COLLAPSE_FILL, linewidth=0, zorder=0.8)
                # F1 is never skipped; an energy interaction may be (a cell below the repetition floor), and an
                # excluded (task, model) block has no rows at all.
                row = one_row(rows, scheme, task, model, required=metric is Metric.F1 and (task, model) in blocks)
                if row is not None:
                    self.point(ax, row, r + offsets[k], levels, model, limits)
        unit = MetricFacts.from_tables(analysis.tables, metric).unit
        ax.set_xlabel(f"ΔΔ{self.symbol(analysis.tables, metric)} [{unit}]", fontsize=style.font_pt - 0.5)
        ax.set_title("quality" if metric is Metric.F1 else "energy", fontsize=style.font_pt - 0.5, color=TEXT_MUTED)

    def row_keys(self, levels: QuantFormatLevels) -> list[tuple[str, str]]:
        """``(scheme, task)`` per row, scheme-major."""
        return [(scheme, task) for scheme in self.schemes for task in levels.tasks]

    def row_labels(self, ax: plt.Axes, levels: QuantFormatLevels, style: FigureStyle) -> None:
        """Task names as row labels; the scheme names the y axis (one scheme) or prefixes each group's first row."""
        keys = self.row_keys(levels)
        single = len(self.schemes) == 1
        labels = [style.label(task) if single or i % len(levels.tasks) else f"{style.label(scheme)}: {style.label(task)}"
                  for i, (scheme, task) in enumerate(keys)]
        ax.set_yticks(range(len(keys)), labels, fontsize=style.font_pt - 0.5)
        if single:
            ax.set_ylabel(style.label(self.schemes[0]), fontsize=style.font_pt - 0.5, fontweight="bold", color=TEXT)

    def frame(self, ax: plt.Axes, metric: Metric, limits: AxisLimits, n_tasks: int) -> None:
        """Panel surface, zero line, F1 equivalence band, task and scheme separators, x range."""
        n_rows = len(self.schemes) * n_tasks
        ax.set_facecolor(PANEL_SURFACE)
        ax.set_xlim(limits.low, limits.high)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.grid(axis="x", color=PANEL_GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if metric is Metric.F1:
            ax.axvspan(-self.margin, self.margin, color=PANEL_GRID, alpha=0.9, linewidth=0, zorder=0.5)
        ax.axvline(0.0, color=TEXT_MUTED, linewidth=0.9, zorder=1)
        # Thin page-coloured lines between task rows, a dark rule between scheme groups.
        for r in range(1, n_rows):
            group_end = r % n_tasks == 0
            ax.axhline(r - 0.5, color=TEXT if group_end else PANEL_GRID, linewidth=1.2 if group_end else 0.8, zorder=1)

    @staticmethod
    def point(ax: plt.Axes, row: pd.Series, y: float, levels: QuantFormatLevels, model: str, limits: AxisLimits) -> None:
        """One interaction: clipped per-cell interval, point (filled where detected), arrow at the edge when outside."""
        colour, marker = model_style(levels, model)
        estimate = float(row["estimate"])
        ax.hlines(y, limits.clip(float(row["ci_low_unadj"])), limits.clip(float(row["ci_high_unadj"])), color=colour,
                  linewidth=BAR_PT, alpha=0.7, zorder=2, capstyle="butt")
        if limits.outside(estimate):
            edge = ">" if estimate > limits.high else "<"
            ax.plot(limits.clip(estimate), y, marker=edge, markersize=POINT_PT + 1, color=colour, clip_on=False, zorder=3)
            return
        filled = bool(row[DETECTED_COLUMN])
        ax.plot(estimate, y, marker=marker, markersize=POINT_PT, color=colour, markerfacecolor=colour if filled else "white",
                markeredgewidth=0.8, linestyle="", zorder=3)
        # A cell where quantization costs quality (the protection test's selection): its loss under the reference format.
        if truthy(row.get(DEGRADED_COLUMN)):
            label = f"{float(row['effect_reference_format']):.0f} ({100 * float(row['relative_loss_reference']):.0f} %)"
            ax.annotate(label, (limits.clip(float(row["ci_high_unadj"])), y),
                        xytext=(2, 0), textcoords="offset points", ha="left", va="center", fontsize=4.5,
                        color=TEXT_MUTED, zorder=3)

    @staticmethod
    def legend(fig: plt.Figure, levels: QuantFormatLevels, style: FigureStyle) -> None:
        """Model colours and markers, the interval and the fill rule in one line below the panels."""
        handles = [Line2D([], [], linestyle="", marker=model_style(levels, m)[1], color=model_style(levels, m)[0],
                          label=style.label(m)) for m in levels.models]
        handles += [Line2D([], [], color=TEXT_MUTED, linewidth=BAR_PT, alpha=0.7, label="95 % CI"),
                    Line2D([], [], linestyle="", marker="o", color=TEXT_MUTED, label="filled: detected (Holm over the panel)"),
                    Patch(color=COLLAPSE_FILL, label="collapsed cell")]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=style.font_pt - 1,
                   frameon=False, handletextpad=0.4, handlelength=1.6, columnspacing=1.0)

    def caption(self, analyses: Sequence[AnalysisPanels], style: FigureStyle, notes: Sequence[str]) -> str:
        """The questions, what each panel shows, each panel's statements, the clipped points, the intervals, the notes."""
        panels = self.panels(analyses)
        questions = " ".join(f"({i + 1}) {a.text.question.strip()}" for i, a in enumerate(analyses))
        reference = style.label(analyses[0].levels.reference_format)
        lines = [
            f"**{questions}**",
            f"Each panel shows ΔΔ = the quantization effect (scheme against {style.label(analyses[0].levels.reference)} "
            f"weights) under the compared format minus under {reference}, one row per task and one point per model "
            "with its per-cell 95 % interval; colour and marker = model. ΔΔ = 0 means the same effect in both formats; "
            "for F1 a positive ΔΔ means the format loses fewer pp to quantization, for energy a negative ΔΔ means "
            "quantization saves more under the compared format. A filled point is a detected change: Holm-adjusted "
            "p < 0.05 over the panel's cells (the set an \"only in these cells\" statement selects from); a hollow "
            f"point detected none. The shaded band on the quality panels is the ±{self.margin:g} pp equivalence "
            "margin; energy has no declared margin and is not judged for equivalence. A small number beside a "
            "quality point is the quantization loss under the reference format, in pp and as a share of BF16 F1, of "
            "a cell where quantization costs more than the protection threshold (the protection test's cells); a "
            "shaded lane marks a collapsed cell (quantization removes more than the collapse share of BF16 F1 under "
            "both formats), where any recovery leaves the output unusable. Drawn: "
            f"{', '.join(style.label(s) for s in self.schemes)}.",
            *(self.panel_sentence(analysis, metric, scheme, style) for analysis, metric in panels for scheme in self.schemes),
            *(self.protection_sentence(analysis, style) for analysis in analyses if Metric.F1 in self.metrics),
            self.outside_sentence(panels, style),
            self.interval_sentence(analyses),
            *notes,
        ]
        return " ".join(line.strip() for line in lines if line.strip()) + "\n"

    def panel_sentence(self, analysis: AnalysisPanels, metric: Metric, scheme: str, style: FigureStyle) -> str:
        """One panel's detection and equivalence statements."""
        rows = analysis.tables.rows(analysis.tables.interactions, metric)
        statement = PanelStatement.from_rows(rows[rows[TREATMENT_COLUMN].astype(str) == scheme])
        assert statement.margin is None or abs(statement.margin - self.margin) < 1e-12, (
            f"the drawn band ±{self.margin} differs from the tables' equivalence margin ±{statement.margin}"
        )
        parts = [statement.detection_sentence(style), statement.equivalence_sentence(style)]
        head = f"{style.label(analysis.compared)} vs. {style.label(analysis.levels.reference_format)}, {metric.value}"
        return f"{head}: " + "; ".join(p for p in parts if p) + "."

    @staticmethod
    def protection_sentence(analysis: AnalysisPanels, style: FigureStyle) -> str:
        """The question's protection test over its degraded cells (every scheme, not only the drawn ones)."""
        rows = analysis.tables.rows(analysis.tables.interactions, Metric.F1)
        return ProtectionStatement.from_rows(rows).sentence(
            style, style.label(analysis.compared), style.label(analysis.levels.reference_format)
        )

    def interval_sentence(self, analyses: Sequence[AnalysisPanels]) -> str:
        """How the ΔΔ intervals are built and how far they resolve (median 80 % MDE per panel)."""
        facts = {(a.name, m): MetricFacts.from_tables(a.tables, m) for a in analyses for m in self.metrics}
        f1 = [f for (_, m), f in facts.items() if m is Metric.F1]
        energy = [f for (_, m), f in facts.items() if m is Metric.ENERGY]
        methods = []
        if energy:
            methods.append("ΔΔ energy: Welch-t interval of the four-cell contrast of mean log energy over the kept repetitions "
                           f"(R = {repetition_range(energy)}), back-transformed to a ratio of two ratios, not normalised by output length")
        if f1:
            methods.append("ΔΔF1: t interval adding the bootstrap variance of the same contrast of the paired document resample "
                           f"(B = {max(f.n_boot for f in f1)}) to the Welch variance of the repetition means (R = "
                           f"{repetition_range(f1)}; document part i.i.d.-based, too narrow for MasakhaNER)")
        resolution = "; ".join(
            f"({i + 1}) " + ", ".join(f"{m.value} {facts[(a.name, m)].interaction_mde_median:.2f} {facts[(a.name, m)].unit}"
                                      for m in self.metrics)
            for i, a in enumerate(analyses)
        )
        skipped = sum(f.n_skipped for f in facts.values())
        return (
            f"Intervals: {'; '.join(methods)}; Satterthwaite df; per-cell 95 %, not adjusted for multiplicity (each "
            "speaks for its own cell; the panel statements above carry the adjustment). Median smallest ΔΔ a cell "
            f"detects with 80 % power: {resolution}. {skipped} interval(s) were not computed; far-tail coverage is "
            "not established."
        )

    def outside_sentence(self, panels: Sequence[tuple[AnalysisPanels, Metric]], style: FigureStyle) -> str:
        """The points drawn as arrows at a panel edge, with their values; empty when none."""
        listed = []
        for analysis, metric in panels:
            rows = self.shown(analysis.tables.rows(analysis.tables.interactions, metric))
            limits = self.limits(metric)
            for _, row in rows[[limits.outside(float(v)) for v in rows["estimate"]]].iterrows():
                listed.append(f"{style.label(analysis.compared)} {metric.value}: {style.label(row[TREATMENT_COLUMN])}, "
                              f"{style.label(row[TASK_COLUMN])}, {style.label(row[MODEL_COLUMN])} "
                              f"{float(row['estimate']):+.1f} {row['unit']}")
        return f"Beyond the axis (arrows at the edge): {'; '.join(listed)}." if listed else ""

    def shown(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The rows of the drawn schemes."""
        return rows[rows[TREATMENT_COLUMN].astype(str).isin(self.schemes)]


def collapsed_cells(analysis: AnalysisPanels) -> set[tuple[str, str, str]]:
    """``(scheme, task, model)`` of every collapsed cell of a question (read from its F1 interaction rows)."""
    rows = analysis.tables.rows(analysis.tables.interactions, Metric.F1)
    hits = rows[rows[COLLAPSED_COLUMN].map(truthy)]
    return {(str(r[TREATMENT_COLUMN]), str(r[TASK_COLUMN]), str(r[MODEL_COLUMN])) for _, r in hits.iterrows()}


def repetition_range(facts: Sequence[MetricFacts]) -> str:
    """Repetitions per cell over several panels: one number, or the range."""
    low, high = min(f.min_repetitions for f in facts), max(f.max_repetitions for f in facts)
    return str(low) if low == high else f"{low}–{high}"


def model_style(levels: QuantFormatLevels, model: str) -> tuple[str, str]:
    """Colour and marker of a model (its position in the configured model order)."""
    i = levels.models.index(model)
    return CATEGORICAL[i % len(CATEGORICAL)], MARKERS[i % len(MARKERS)]


def lane_offsets(n: int) -> np.ndarray:
    """``n`` evenly spaced offsets inside a task row (centred on the row, ``BAND_FILL`` of its height)."""
    assert n >= 1, "a band needs a point"
    return np.linspace(-BAND_FILL / 2, BAND_FILL / 2, n) if n > 1 else np.zeros(1)


def one_row(rows: pd.DataFrame, scheme: str, task: str, model: str, required: bool) -> pd.Series | None:
    """The one interaction row of (scheme, task, model); None when absent and not ``required``."""
    match = rows[(rows[TREATMENT_COLUMN].astype(str) == scheme) & (rows[TASK_COLUMN].astype(str) == task)
                 & (rows[MODEL_COLUMN].astype(str) == model)]
    assert len(match) <= 1, f"{len(match)} interaction rows for ({scheme}, {task}, {model})"
    assert len(match) == 1 or not required, f"no interaction row for ({scheme}, {task}, {model})"
    return match.iloc[0] if len(match) else None


__all__ = ["AnalysisPanels", "AxisLimits", "InteractionStripFigure", "QuantFormatSummaryFigure", "lane_offsets"]
