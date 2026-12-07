"""Figures of the bootstrap Pareto front, as Hydra-selected strategies.

Every energy-F1 panel shows units at their estimates (x = mean energy, kJ, log axis;
y = F1, %), with a cross of their per-axis percentile intervals, opacity = front frequency
(share of bootstrap iterations on the front; a floor keeps never-on-front units faintly
visible), and a dashed staircase through the front of the point estimates. Colour, marker
shape and hollow markers each encode one configurable key field (``UnitEncoding``). Colours
are the dataviz reference categorical slots of the shared figure style.

Several fields can share one channel: their combinations become the levels (e.g. markers for
(quantization, format), whose labels read ``BF16 · DST``).

Strategies (``FrontFigure``):
    TaskPanelsFigure      one energy-F1 panel per task (optionally each model's top-K configurations)
    TaskModelGridFigure   rows = tasks, columns = models, F1 shared per row

Opacity is the front frequency of a configured grouping (``fronts``), e.g. the cross-model task
front or each model's own front.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

from energy_ie_llm.analysis.figure_style import CATEGORICAL, TEXT, TEXT_MUTED, FigureStyle
from energy_ie_llm.analysis.pareto.front import StrictParetoFront
from energy_ie_llm.analysis.pareto.frontier import frequency_column
from energy_ie_llm.analysis.pareto.ranking import top_k

MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h")
# Colours after the four reference slots of the shared figure style.
EXTRA_COLOURS = ("#8e5cd0", "#d94a8c", "#5f6b7a")
COLOURS = (*CATEGORICAL, *EXTRA_COLOURS)
GRID_COLOUR = "#e4e3df"
# Opacity = ALPHA_FLOOR + (1 - ALPHA_FLOOR) * front frequency.
ALPHA_FLOOR = 0.08
LEGEND_FREQUENCIES = (1.0, 0.5, 0.1, 0.0)
FRONT_LINE = {"color": TEXT_MUTED, "linestyle": "--", "linewidth": 0.8, "zorder": 0.5}
ENERGY_LABEL = "Mean energy per test set (kJ, log scale)"
# Energy spans (decades) below this get linear "nice" ticks: 1-2-5 decade ticks would leave <= 1 label.
NARROW_SPAN_DECADES = 0.7


def ordered_levels(values: pd.Series, preferred: Sequence[str]) -> tuple[str, ...]:
    """Levels present in ``values``: configured order first, then the rest alphabetically."""
    present = set(values.astype(str))
    return tuple(v for v in preferred if v in present) + tuple(sorted(present - set(preferred)))


# Separator of the parts of a combined level (one value per encoded field).
LEVEL_SEPARATOR = "|"


def as_fields(fields: str | Sequence[str]) -> tuple[str, ...]:
    """One key field or several (encoded together as combined levels)."""
    return (fields,) if isinstance(fields, str) else tuple(fields)


def row_level(row: pd.Series, fields: Sequence[str]) -> str:
    """Combined level of one unit over ``fields``."""
    return LEVEL_SEPARATOR.join(str(row[name]) for name in fields)


def combined_levels(units: pd.DataFrame, fields: Sequence[str], orders: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Combined levels present in ``units``, ordered field by field by the configured orders."""
    ranks = [{level: i for i, level in enumerate(ordered_levels(units[name], orders.get(name, ())))} for name in fields]
    present = {tuple(str(v) for v in values) for values in units[list(fields)].itertuples(index=False, name=None)}
    ordered = sorted(present, key=lambda parts: tuple(rank[part] for rank, part in zip(ranks, parts, strict=True)))
    return tuple(LEVEL_SEPARATOR.join(parts) for parts in ordered)


def level_label(level: str, style: FigureStyle) -> str:
    """Display label of a combined level: the parts' labels joined by a middle dot."""
    return " · ".join(style.label(part) for part in level.split(LEVEL_SEPARATOR))


def opacity(frequency: float) -> float:
    """Marker opacity of a front frequency in [0, 1]."""
    assert 0.0 <= frequency <= 1.0, f"front frequency {frequency} outside [0, 1]"
    return ALPHA_FLOOR + (1.0 - ALPHA_FLOOR) * frequency


@dataclass(frozen=True)
class UnitEncoding:
    """Which key field drives colour, marker shape and hollow markers, with their level orders.

    Attributes:
        colour_by: Key field(s) mapped to colour (several: one colour per combination).
        colours: Combined levels of ``colour_by`` in colour order.
        marker_by: Key field(s) mapped to marker shape (several: one marker per combination).
        markers: Combined levels of ``marker_by`` in marker order.
        hollow_by: Key field whose ``hollow`` levels are drawn hollow (None: all filled).
        hollow: Levels of ``hollow_by`` drawn hollow.
    """

    colour_by: tuple[str, ...]
    colours: tuple[str, ...]
    marker_by: tuple[str, ...]
    markers: tuple[str, ...]
    hollow_by: str | None = None
    hollow: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject more levels than distinguishable encodings."""
        assert len(self.colours) <= len(COLOURS), f"too many {self.colour_by} levels {self.colours}"
        assert len(self.markers) <= len(MARKERS), f"too many {self.marker_by} levels {self.markers}"

    @classmethod
    def build(
        cls, units: pd.DataFrame, orders: Mapping[str, Sequence[str]], colour_by: str | Sequence[str],
        marker_by: str | Sequence[str], hollow_by: str | None, hollow: Sequence[str],
    ) -> UnitEncoding:
        """Encoding over the (combined) levels present in ``units``, in the configured ``orders``."""
        colour_fields, marker_fields = as_fields(colour_by), as_fields(marker_by)
        return cls(
            colour_by=colour_fields,
            colours=combined_levels(units, colour_fields, orders),
            marker_by=marker_fields,
            markers=combined_levels(units, marker_fields, orders),
            hollow_by=hollow_by,
            hollow=tuple(hollow),
        )

    def colour(self, row: pd.Series) -> str:
        """Colour of one unit."""
        return COLOURS[self.colours.index(row_level(row, self.colour_by))]

    def marker(self, row: pd.Series) -> str:
        """Marker of one unit."""
        return MARKERS[self.markers.index(row_level(row, self.marker_by))]

    def is_hollow(self, row: pd.Series) -> bool:
        """Whether one unit is drawn hollow."""
        return self.hollow_by is not None and str(row[self.hollow_by]) in self.hollow

    def draw_marker(self, ax: plt.Axes, x: float, y: float, row: pd.Series, size: float, frequency: float) -> None:
        """One unit's marker at the opacity of ``frequency``: filled with a dark edge, or hollow in its colour."""
        colour, alpha, hollow = self.colour(row), opacity(frequency), self.is_hollow(row)
        ax.scatter(
            x, y, s=size, marker=self.marker(row), facecolors="none" if hollow else colour,
            edgecolors=colour if hollow else TEXT, linewidths=0.9 if hollow else 0.4, alpha=alpha, zorder=2 + alpha,
        )

    def legend(self, style: FigureStyle, grouping: str) -> list[Line2D]:
        """Colour levels, marker levels, hollow levels, the opacity scale of ``grouping`` and the front line."""
        def handle(label: str, **kwargs: object) -> Line2D:
            return Line2D([], [], linestyle="none", label=label, **kwargs)

        handles = [handle(level_label(c, style), marker="o", markerfacecolor=COLOURS[i], markeredgecolor=TEXT,
                          markeredgewidth=0.4) for i, c in enumerate(self.colours)]
        handles += [handle(level_label(m, style), marker=MARKERS[i], markerfacecolor=TEXT_MUTED,
                           markeredgecolor=TEXT_MUTED) for i, m in enumerate(self.markers)]
        handles += [handle(f"{style.label(h)} (hollow)", marker="o", markerfacecolor="none",
                           markeredgecolor=TEXT_MUTED, markeredgewidth=0.9) for h in self.hollow]
        handles += [handle(f"on {grouping} front {f:.0%}", marker="o", markerfacecolor=TEXT_MUTED, markeredgecolor=TEXT,
                           markeredgewidth=0.4, alpha=opacity(f)) for f in LEGEND_FREQUENCIES]
        handles += [Line2D([], [], label="front of shown estimates", **FRONT_LINE)]
        return handles


def point_front(units: pd.DataFrame) -> pd.DataFrame:
    """Shown units on the Pareto front of their point estimates (mean energy, F1), sorted by energy."""
    mask = StrictParetoFront().non_dominated(units["energy_kj"].to_numpy()[None, :], units["f1"].to_numpy()[None, :])[0]
    return units[mask].sort_values("energy_kj")


def draw_energy_f1_panel(
    ax: plt.Axes, units: pd.DataFrame, encoding: UnitEncoding, marker_size: float, grouping: str
) -> None:
    """Units (most frequent on top) with CI crosses, the dashed front of the shown estimates, log-energy axis.

    Opacity is the front frequency of ``grouping`` (a ``units.tsv`` ``front_frequency_<grouping>`` column).
    """
    column = frequency_column(grouping)
    assert column in units, f"units.tsv has no {column!r}; configure grouping {grouping!r} under `fronts`"
    for _, row in units.sort_values(column).iterrows():
        x, y = row["energy_kj"], 100 * row["f1"]
        xerr = [[x - row["energy_kj_lb"]], [row["energy_kj_ub"] - x]]
        yerr = [[y - 100 * row["f1_lb"]], [100 * row["f1_ub"] - y]]
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=encoding.colour(row), elinewidth=0.6,
                    alpha=opacity(float(row[column])), zorder=1)
        encoding.draw_marker(ax, x, y, row, marker_size, float(row[column]))
    # Staircase boundary of the region the front of the shown estimates dominates, continued from the
    # top-F1 (most expensive) front point to the right edge: everything costlier and no better is dominated.
    front = point_front(units)
    ax.set_xscale("log")
    x_left, x_right = ax.get_xlim()
    x = [*front["energy_kj"], x_right]
    y = [*(100 * front["f1"]), 100 * front["f1"].iloc[-1]]
    ax.step(x, y, where="post", **FRONT_LINE)
    ax.set_xlim(x_left, x_right)
    span = np.log10(units["energy_kj_ub"].max() / units["energy_kj_lb"].min())
    narrow = span < NARROW_SPAN_DECADES
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4) if narrow else LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.grid(True, which="major", color=GRID_COLOUR, linewidth=0.5)
    ax.set_axisbelow(True)


class FrontFigure(ABC):
    """Interface: one figure of a front analysis."""

    @abstractmethod
    def draw(self, units: pd.DataFrame, orders: Mapping[str, Sequence[str]], style: FigureStyle, title: str | None) -> plt.Figure:
        """Return the figure of ``units.tsv`` rows; ``orders`` gives level orders per key field."""

    @abstractmethod
    def groupings(self) -> tuple[str, ...]:
        """Front groupings (``fronts`` names) the figure reads."""

    def stem(self, name: str) -> str:
        """File stem of the figure configured as ``name`` (strategies may append their parameters)."""
        return name


@dataclass(frozen=True)
class TaskPanelsFigure(FrontFigure):
    """One energy-F1 panel per task, two columns, shared legend on the right.

    With ``top_per_model`` only each model's ``k`` configurations with the highest front frequency
    of ``rank_by`` (ties: lower energy) are shown, and the file stem gets ``_top<k>``.

    Attributes:
        frequency: Grouping whose front frequency sets the opacity (``fronts`` name).
        top_per_model: Configurations shown per (task, model); None shows every unit.
        rank_by: Grouping whose front frequency ranks the configurations of a model.
        colour_by, marker_by, hollow_by, hollow: Encoding fields (see ``UnitEncoding``).
        panel_aspect: Panel height / width.
        legend_in: Width reserved for the legend (in).
        marker_size: Marker area (pt²).
    """

    frequency: str = "task"
    top_per_model: int | None = None
    rank_by: str = "task"
    colour_by: str | Sequence[str] = "model"
    marker_by: str | Sequence[str] = "quantization"
    hollow_by: str | None = None
    hollow: Sequence[str] = field(default_factory=tuple)
    panel_aspect: float = 0.72
    legend_in: float = 1.6
    marker_size: float = 30.0

    def groupings(self) -> tuple[str, ...]:
        """The opacity and the ranking grouping."""
        return (self.frequency, self.rank_by)

    def stem(self, name: str) -> str:
        """``<name>_top<k>`` when only the top-k per model are shown."""
        return name if self.top_per_model is None else f"{name}_top{self.top_per_model}"

    def draw(self, units: pd.DataFrame, orders: Mapping[str, Sequence[str]], style: FigureStyle, title: str | None) -> plt.Figure:
        """Grid of task panels; empty grid slots are hidden."""
        if self.top_per_model is not None:
            units = top_k(units, ["task", "model"], self.top_per_model, frequency_column(self.rank_by))
        encoding = UnitEncoding.build(units, orders, self.colour_by, self.marker_by, self.hollow_by, self.hollow)
        tasks = ordered_levels(units["task"], orders.get("task", ()))
        ncols = min(2, len(tasks))
        nrows = int(np.ceil(len(tasks) / ncols))
        height = nrows * (style.width_in - self.legend_in) / ncols * self.panel_aspect + 0.5
        fig, axes = plt.subplots(nrows, ncols, figsize=(style.width_in, height), squeeze=False, constrained_layout=True)
        for ax, task in zip(axes.flat, tasks, strict=False):
            draw_energy_f1_panel(ax, units[units["task"] == task], encoding, self.marker_size, self.frequency)
            ax.set_title(style.label(task), color=TEXT, loc="left")
        for ax in axes.flat[len(tasks):]:
            ax.set_visible(False)
        for ax in axes[-1, :]:
            ax.set_xlabel(ENERGY_LABEL)
        for ax in axes[:, 0]:
            ax.set_ylabel("F1 (%)")
        fig.legend(handles=encoding.legend(style, self.frequency), loc="outside right upper", frameon=False, fontsize=style.font_pt - 0.5)
        if title and style.titles:
            fig.suptitle(title, color=TEXT)
        return fig


@dataclass(frozen=True)
class TaskModelGridFigure(FrontFigure):
    """Rows = tasks, columns = models: one small energy-F1 panel per (task, model).

    Attributes:
        colour_by, marker_by, hollow_by, hollow: Encoding fields (see ``UnitEncoding``).
        frequency: Grouping whose front frequency sets the opacity, e.g. ``model`` (each model's own front).
        panel_aspect: Panel height / width.
        legend_in: Height reserved for the legend below the grid (in).
        marker_size: Marker area (pt²).
    """

    colour_by: str | Sequence[str] = "quantization"
    marker_by: str | Sequence[str] = "format"
    hollow_by: str | None = "kv_cache_format"
    hollow: Sequence[str] = ("fp8_static",)
    frequency: str = "model"
    panel_aspect: float = 0.62
    legend_in: float = 0.75
    marker_size: float = 14.0

    def groupings(self) -> tuple[str, ...]:
        """The opacity grouping."""
        return (self.frequency,)

    def draw(self, units: pd.DataFrame, orders: Mapping[str, Sequence[str]], style: FigureStyle, title: str | None) -> plt.Figure:
        """Task x model grid; F1 axes shared within a task row, energy axes per panel, legend below."""
        encoding = UnitEncoding.build(units, orders, self.colour_by, self.marker_by, self.hollow_by, self.hollow)
        tasks = ordered_levels(units["task"], orders.get("task", ()))
        models = ordered_levels(units["model"], orders.get("model", ()))
        height = len(tasks) * style.width_in / len(models) * self.panel_aspect + self.legend_in
        # One F1 axis per task row, so a task's models are read on the same scale.
        fig, axes = plt.subplots(len(tasks), len(models), figsize=(style.width_in, height), squeeze=False,
                                 sharey="row", constrained_layout=True)
        for (r, task), (c, model) in ((rt, cm) for rt in enumerate(tasks) for cm in enumerate(models)):
            ax = axes[r, c]
            cell = units[(units["task"] == task) & (units["model"] == model)]
            assert not cell.empty, f"no units for {task} / {model}"
            draw_energy_f1_panel(ax, cell, encoding, self.marker_size, self.frequency)
            ax.tick_params(labelsize=style.font_pt - 1.5, length=2, pad=1)
            if r == 0:
                ax.set_title(style.label(model), color=TEXT)
            if c == 0:
                ax.set_ylabel(f"{style.label(task)}\nF1 (%)")
        for ax in axes[-1, :]:
            ax.set_xlabel(ENERGY_LABEL if len(models) < 3 else "Energy (kJ, log)")
        fig.legend(handles=encoding.legend(style, self.frequency), loc="outside lower center", ncol=6, frameon=False,
                   fontsize=style.font_pt - 1, columnspacing=1.5, handletextpad=0.3)
        if title and style.titles:
            fig.suptitle(title, color=TEXT)
        return fig
