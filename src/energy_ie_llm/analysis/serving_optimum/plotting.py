"""Figures of the optimum-serving table (one strategy per figure, selected by Hydra ``_target_``).

    VerdictGridFigure   one KV-cache format; (model row, task column) panels, each the
                        max_num_seqs x max_num_batched_tokens grid. Hue = the verdict of the cell
                        against the family's baseline (``VerdictRule``; B0: energy only), shade = its
                        effect size (the Q0 verdict ramps); the legend lists the verdicts drawn;
                        text = ΔE % (ΔF1 is not drawn: serving knobs are assumed not to change F1); the
                        baseline is white with its geometric-mean energy;
                        a box marks the confidence set for the lowest energy, a star the lowest mean.

Sizes, fonts and display labels come from the shared ``FigureStyle`` (energy_ie_llm.analysis.figure_style); ``max_height_in`` is the height.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from energy_ie_llm.aggregation.schema import MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.figure_style import FigureStyle
from energy_ie_llm.analysis.quantization.plotting import (
    CLASS_RAMPS,
    INK,
    INK_MUTED,
    INK_ON_DARK,
    NEUTRAL_CELL,
    ink_on,
)
from energy_ie_llm.analysis.quantization.verdict import (
    COSTS_ENERGY,
    NEUTRAL,
    WIN,
)
from energy_ie_llm.analysis.serving_optimum.table import (
    BASELINE_VERDICT,
    KV_COLUMN,
    SEQS_COLUMN,
    TOKENS_COLUMN,
)

# Cell fills that are not a verdict ramp: the baseline and a grid point the study did not run.
BASELINE_CELL, MISSING_CELL, MISSING_HATCH = "#ffffff", "#f7f7f7", "#c8c8c8"
# Best-set box: inset from the cell edge (cell units) and line width (pt); star offset from the cell centre.
BOX_INSET, BOX_WIDTH_PT, STAR_OFFSET = 0.06, 1.6, (-0.4, -0.3)
# Verdict legend strip (in): bar width, gap, bottom, height, and the strip the layout leaves free.
LEGEND_BAR_IN, LEGEND_GAP_IN, LEGEND_BOTTOM_IN, LEGEND_HEIGHT_IN, LEGEND_RESERVE_IN = 1.0, 0.3, 0.12, 0.1, 0.5
# Left margin and largest width share of the verdict bars; the box/star/baseline keys sit to their right.
LEGEND_LEFT_SHARE, LEGEND_BARS_SHARE, LEGEND_KEYS_GAP_IN = 0.02, 0.62, 0.3
# Energy above this many joules is written in MJ on the baseline cell, else in kJ.
MEGAJOULE = 1.0e6


@dataclass(frozen=True)
class OptimumFacts:
    """What every caption states about the table and the rules behind it.

    Attributes:
        study: Study label.
        pinned: Display text of the pinned slice (e.g. ``JSON, BF16 weights``).
        baseline: Display text of the baseline cell (e.g. ``512 seqs / 16384 batched tokens``).
        energy: Display text of the energy the cells compare (what the column measures).
        exclusion: Display text of the energy exclusion.
        verdict_sentence: ``VerdictRule.describe`` of the verdict.
        best_set_sentence: ``BestSubsetRule.describe`` of the best set.
        adjustment: Familywise strategy name.
        familywise_level: Nominal familywise coverage, %.
    """

    study: str
    pinned: str
    baseline: str
    energy: str
    exclusion: str
    verdict_sentence: str
    best_set_sentence: str
    adjustment: str
    familywise_level: float


class ServingOptimumFigure(ABC):
    """Interface drawing one figure of the optimum-serving table and returning its caption."""

    @abstractmethod
    def draw(self, table: pd.DataFrame, style: FigureStyle) -> plt.Figure:
        """Return the figure."""

    @abstractmethod
    def caption(self, table: pd.DataFrame, facts: OptimumFacts, style: FigureStyle) -> str:
        """Return the Markdown caption."""


def verdict_shade(row: pd.Series, energy_vmax: float, f1_loss_vmax: float) -> float:
    """Shade in [0, 1] of a non-baseline cell: the energy saved (win) or added (costs energy); 0 for neutral."""
    e, verdict = float(row["e_estimate"]), str(row["verdict"])
    value, vmax = {WIN: (-e, energy_vmax), COSTS_ENERGY: (e, energy_vmax), NEUTRAL: (0.0, 1.0)}[verdict]
    return float(np.clip(max(value, 0.0) / vmax, 0.0, 1.0))


def verdict_colour(verdict: str, shade: float) -> tuple[float, float, float]:
    """RGB of a verdict at ``shade`` along its Q0 class ramp (flat for neutral and the baseline)."""
    flat = {NEUTRAL: NEUTRAL_CELL, BASELINE_VERDICT: BASELINE_CELL}
    if verdict in flat:
        return to_rgb(flat[verdict])
    light, dark = (np.array(to_rgb(c)) for c in CLASS_RAMPS[verdict])
    return tuple(light + shade * (dark - light))


def energy_text(joules: float) -> str:
    """Geometric-mean energy of the baseline cell in kJ or MJ."""
    return f"{joules / MEGAJOULE:.2f} MJ" if joules >= MEGAJOULE else f"{joules / 1e3:.1f} kJ"


def signed(value: float, digits: int) -> str:
    """``value`` with an explicit sign; a value that rounds to zero is written ``±0`` (no ``-0.0``)."""
    rounded = round(value, digits)
    return f"±{0:.{digits}f}" if rounded == 0 else f"{rounded:+.{digits}f}"


def kilo(value: int) -> str:
    """Grid value in thousands where it divides (``16384`` -> ``16k``)."""
    return f"{value // 1024}k" if value >= 1024 and value % 1024 == 0 else str(value)


@dataclass(frozen=True)
class VerdictGridFigure(ServingOptimumFigure):
    """Verdict grid of one KV-cache format (module docstring).

    Attributes:
        kv_cache_format: The KV-cache format drawn.
        tasks: Panel rows, in order.
        models: Panel columns, in order.
        seqs: ``max_num_seqs`` levels, top to bottom.
        tokens: ``max_num_batched_tokens`` levels, left to right.
        energy_vmax: Shade saturates at this energy change (%).
        f1_loss_vmax: Shade saturates at this F1 loss (pp) for ``F1 loss``.
    """

    kv_cache_format: str
    tasks: Sequence[str]
    models: Sequence[str]
    seqs: Sequence[int]
    tokens: Sequence[int]
    energy_vmax: float
    f1_loss_vmax: float

    def __post_init__(self) -> None:
        """Freeze the level orders and reject empty orders or non-positive scales."""
        for name in ("tasks", "models", "seqs", "tokens"):
            values = tuple(getattr(self, name))
            assert values and len(set(values)) == len(values), f"{name} must be non-empty and distinct"
            object.__setattr__(self, name, values)
        assert self.energy_vmax > 0 and self.f1_loss_vmax > 0, "non-positive verdict scale"

    def rows(self, table: pd.DataFrame) -> pd.DataFrame:
        """This figure's rows, keyed by (task, model, seqs, tokens); every row must have a panel slot."""
        rows = table[table[KV_COLUMN].astype(str) == self.kv_cache_format]
        assert not rows.empty, f"no rows for KV-cache format {self.kv_cache_format!r}"
        unknown = {
            column: sorted(set(rows[column].astype(str)) - {str(v) for v in levels})
            for column, levels in ((TASK_COLUMN, self.tasks), (MODEL_COLUMN, self.models),
                                   (SEQS_COLUMN, self.seqs), (TOKENS_COLUMN, self.tokens))
        }
        assert not any(unknown.values()), f"rows outside the configured levels: {unknown}"
        keyed = rows.astype({SEQS_COLUMN: int, TOKENS_COLUMN: int})
        return keyed.set_index([TASK_COLUMN, MODEL_COLUMN, SEQS_COLUMN, TOKENS_COLUMN])

    @staticmethod
    def baseline_text(rows: pd.DataFrame) -> str:
        """``<seqs> seqs / <tokens> tokens`` of the baseline cell, which every family must share."""
        cells = {key[2:] for key in rows.index[rows["baseline"].astype(bool)]}
        assert len(cells) == 1, f"families with different baseline cells: {sorted(cells)}"
        seqs, tokens = cells.pop()
        return f"{seqs} seqs / {kilo(tokens)} tokens"

    def effect(self, row: pd.Series) -> float:
        """Shade of one cell (``verdict_shade`` at this figure's scales)."""
        return verdict_shade(row, self.energy_vmax, self.f1_loss_vmax)

    @staticmethod
    def colour(verdict: str, shade: float) -> tuple[float, float, float]:
        """RGB of a verdict at ``shade`` (``verdict_colour``)."""
        return verdict_colour(verdict, shade)

    def draw(self, table: pd.DataFrame, style: FigureStyle) -> plt.Figure:
        """Panels of (model row, task column) grids above a verdict legend strip (the bottleneck slide's layout)."""
        rows = self.rows(table)
        fig, axes = plt.subplots(
            len(self.models), len(self.tasks), figsize=(style.width_in, style.max_height_in),
            layout="constrained", squeeze=False,
        )
        reserve = LEGEND_RESERVE_IN / style.max_height_in
        fig.get_layout_engine().set(rect=(0, reserve, 1, 1 - reserve), w_pad=0.04, h_pad=0.04, wspace=0.03, hspace=0.03)
        for (i, model), (j, task) in ((im, jt) for im in enumerate(self.models) for jt in enumerate(self.tasks)):
            self._panel(axes[i, j], rows, task, model, style)
            self._ticks(axes[i, j], i, j, task, model, style)
        fig.supylabel(style.label(SEQS_COLUMN), fontsize=style.font_pt, color=INK_MUTED)
        if style.titles:
            fig.suptitle(
                f"KV cache {style.label(self.kv_cache_format)}: verdict vs. {self.baseline_text(rows)} (same KV); "
                "shade and text = ΔE %", fontsize=style.font_pt + 1,
            )
        self._legend(fig, style, set(rows["verdict"]) - {BASELINE_VERDICT})
        return fig

    def _panel(self, ax: plt.Axes, rows: pd.DataFrame, task: str, model: str, style: FigureStyle) -> None:
        """One (task, model) grid: fills, texts, best-set boxes and the minimum's star."""
        img = np.ones((len(self.seqs), len(self.tokens), 3))
        for (y, seqs), (x, tokens) in ((ys, xt) for ys in enumerate(self.seqs) for xt in enumerate(self.tokens)):
            key = (task, model, seqs, tokens)
            if key not in rows.index:
                img[y, x] = to_rgb(MISSING_CELL)
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, hatch="////", ec=MISSING_HATCH, lw=0))
                continue
            img[y, x] = self._cell(ax, x, y, rows.loc[key], style)
        ax.imshow(img, aspect="auto", interpolation="nearest")
        ax.set_xlim(-0.5, len(self.tokens) - 0.5)
        ax.set_ylim(len(self.seqs) - 0.5, -0.5)

    def _cell(self, ax: plt.Axes, x: int, y: int, row: pd.Series, style: FigureStyle) -> tuple[float, float, float]:
        """Write one cell's ΔE (baseline: label and energy), box and star; return its fill."""
        verdict = str(row["verdict"])
        shade = 0.0 if verdict == BASELINE_VERDICT else self.effect(row)
        # Ink by contrast against the fill (as Q0's verdict heatmap); muted ink only on light fills.
        ink = ink_on(self.colour(verdict, shade))
        ink_muted = INK_ON_DARK if ink == INK_ON_DARK else INK_MUTED
        weight = "bold" if bool(row["minimum"]) else "normal"
        if verdict == BASELINE_VERDICT:
            ax.text(x + 0.04, y - 0.16, "baseline", ha="center", va="center", fontsize=style.annotation_pt,
                    color=ink, weight=weight)
            ax.text(x, y + 0.2, energy_text(float(row["energy_geomean"])), ha="center", va="center",
                    fontsize=style.annotation_pt - 1, color=ink_muted)
        else:
            ax.text(x + 0.04, y, f"{signed(float(row['e_estimate']), 1)} %", ha="center", va="center",
                    fontsize=style.font_pt, color=ink, weight=weight)
        if bool(row["in_best_set"]):
            size = 1.0 - 2 * BOX_INSET
            ax.add_patch(Rectangle((x - 0.5 + BOX_INSET, y - 0.5 + BOX_INSET), size, size,
                                   fill=False, ec=INK, lw=BOX_WIDTH_PT))
        if bool(row["minimum"]):
            ax.text(x + STAR_OFFSET[0], y + STAR_OFFSET[1], "★", ha="center", va="center",
                    fontsize=style.annotation_pt, color=ink)
        return self.colour(verdict, shade)

    def _ticks(self, ax: plt.Axes, i: int, j: int, task: str, model: str, style: FigureStyle) -> None:
        """Grid levels on the outer panels only; task titles on top, model names on the left."""
        ax.set_xticks(range(len(self.tokens)), [kilo(v) for v in self.tokens] if i == len(self.models) - 1 else [])
        ax.set_yticks(range(len(self.seqs)), [str(v) for v in self.seqs] if j == 0 else [])
        ax.tick_params(length=0, labelsize=style.annotation_pt, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i == len(self.models) - 1:
            ax.set_xlabel(style.label(TOKENS_COLUMN), fontsize=style.annotation_pt, color=INK_MUTED, labelpad=1)
        if i == 0:
            ax.set_title(style.label(task), fontsize=style.font_pt, color=INK)
        if j == 0:
            ax.set_ylabel(style.label(model), fontsize=style.font_pt, color=INK, weight="bold")

    def _legend(self, fig: plt.Figure, style: FigureStyle, drawn: set[str]) -> None:
        """Gradient bars of the verdicts drawn and the box/star/baseline keys in the reserved bottom strip."""
        catalogue = [
            (WIN, "saves energy · %", self.energy_vmax),
            (COSTS_ENERGY, "costs energy · %", self.energy_vmax),
            (NEUTRAL, "neutral", None),
        ]
        unknown = drawn - {verdict for verdict, _, _ in catalogue}
        assert not unknown, f"no legend entry for verdicts {sorted(unknown)}"
        items = [item for item in catalogue if item[0] in drawn]
        width_in, height_in = style.width_in, style.max_height_in
        bars_in = len(items) * LEGEND_BAR_IN + (len(items) - 1) * LEGEND_GAP_IN
        assert bars_in <= LEGEND_BARS_SHARE * width_in, f"verdict legend needs {bars_in:.1f} in of a {width_in} in figure"
        for k, (verdict, label, vmax) in enumerate(items):
            left = (LEGEND_LEFT_SHARE * width_in + k * (LEGEND_BAR_IN + LEGEND_GAP_IN)) / width_in
            ax = fig.add_axes((left, LEGEND_BOTTOM_IN / height_in, LEGEND_BAR_IN / width_in, LEGEND_HEIGHT_IN / height_in))
            ax.set_in_layout(False)
            ramp = CLASS_RAMPS.get(verdict, (NEUTRAL_CELL, NEUTRAL_CELL))
            ax.imshow(np.linspace(0, 1, 64)[None, :], cmap=LinearSegmentedColormap.from_list(verdict, list(ramp)),
                      aspect="auto", extent=(0, vmax or 1, 0, 1))
            ax.set_yticks([])
            ax.set_xticks([0, vmax] if vmax else [])
            ax.tick_params(length=0, labelsize=style.annotation_pt - 1, pad=1)
            ax.set_title(label, fontsize=style.annotation_pt - 1, pad=2)
            for spine in ax.spines.values():
                spine.set_visible(False)
        keys = [
            Patch(facecolor="none", edgecolor=INK, linewidth=BOX_WIDTH_PT, label="best set (lowest E)"),
            Line2D([], [], ls="none", marker="*", ms=style.annotation_pt + 1, color=INK, label="lowest mean E"),
            Patch(facecolor=BASELINE_CELL, edgecolor=MISSING_HATCH, label="baseline (geo. mean E)"),
        ]
        anchor = ((LEGEND_LEFT_SHARE * width_in + bars_in + LEGEND_KEYS_GAP_IN) / width_in, 0.0)
        fig.legend(handles=keys, loc="lower left", bbox_to_anchor=anchor, ncol=1, frameon=False,
                   fontsize=style.annotation_pt - 1, handlelength=1.2, labelspacing=0.25, borderaxespad=0.1)

    def caption(self, table: pd.DataFrame, facts: OptimumFacts, style: FigureStyle) -> str:
        """What the figure shows, both rules, the levels, and the per-family best-set sizes."""
        rows = self.rows(table).reset_index()
        families = rows.groupby([TASK_COLUMN, MODEL_COLUMN])
        sizes = families["in_best_set"].sum()
        baseline_kept = int(rows.loc[rows["baseline"], "in_best_set"].sum())
        levels = rows.groupby("family_size")["alpha_interval"].first().sort_index(ascending=False)
        level_text = ", ".join(f"m = {m}: each at {100 * (1 - a):.2f} %" for m, a in levels.items())
        reps = sorted({*rows["n_energy"].astype(int)})
        set_levels = rows.groupby(TASK_COLUMN)["best_set_level"].first()
        return (
            f"**Serving settings of {facts.study} against the baseline, KV cache {style.label(self.kv_cache_format)} "
            f"({facts.pinned}).** Panels are model × task, as on the bottleneck slide; each is the {style.label(SEQS_COLUMN)} (rows) × "
            f"{style.label(TOKENS_COLUMN)} (columns) grid, compared with its own baseline cell ({facts.baseline}, the "
            "study's serving baseline; white, with its geometric-mean energy). Hue is a reading of the cell's familywise intervals, not a "
            f"further test ({facts.verdict_sentence}). Shade is the effect size: energy saved or added up to "
            f"{self.energy_vmax:g} %, F1 lost up to {self.f1_loss_vmax:g} pp; neutral is flat. Text is ΔE %. "
            f"ΔE is the change in {facts.energy} per run in % of the baseline (Welch-t interval of the difference "
            f"of mean log energies, back-transformed: ratio of geometric means; {facts.exclusion}; "
            f"{reps[0]}–{reps[-1]} kept repetitions per cell). ΔF1 is not drawn: the serving knobs are assumed not to change the "
            "outputs; cells.tsv keeps it as a check (shared paired-F1 rule). Intervals are nominal simultaneous intervals at "
            f"{facts.familywise_level:g} % within each (task, model, KV) family: {facts.adjustment} over every non-baseline "
            f"cell and both metrics ({level_text}). The box marks the confidence set for the "
            f"lowest-energy cell of the family: {facts.best_set_sentence}. Box and hue spend separate error budgets ("
            f"{100 * (1 - set_levels.min()):g} % and {100 - facts.familywise_level:g} %), so 'boxed and saves energy' holds jointly "
            f"at ≥ {facts.familywise_level - 100 * (1 - set_levels.min()):g} % only; no level holds across families (this "
            "figure and its sibling KV figure are separate families each). The star marks the lowest geometric-mean "
            f"energy (bold text). Best-set sizes range {int(sizes.min())}–{int(sizes.max())} cells (median "
            f"{float(sizes.median()):g}); the baseline is in the set in {baseline_kept} of {len(sizes)} panels (a count "
            "of random sets, not a test). A hatched cell was not run.\n"
        )
