"""Shared figure style of the analysis workflow: reference palette, ``FigureStyle`` and ``save``.

Every analysis figure is sized by a ``FigureStyle``: a fixed width (7 in by default: a
double-column paper figure, or a 16:9 slide), a height budget, a base font size and the
display labels that map raw level names to short ones (``gemma-4-12B-it`` -> ``Gemma 12B``).
The workflow's top-level ``figures.style`` holds the shared labels and sizes; analyses add
their own on top. Colours are the dataviz reference palette on the light surface: a
sequential blue ramp, a blue-red diverging ramp around a gray midpoint, and four
categorical slots (CVD separation validated; the two light slots sit below 3:1 contrast,
so every colour is paired with a marker shape and a legend).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import matplotlib.pyplot as plt

# Bump on any behaviour change of this module (palette, FigureStyle, save): the analysis
# workflow passes it as a rule param, since Snakemake tracks only the rule scripts, not src/.
FIGURE_STYLE_SCHEMA_VERSION = 1

# Reference palette (dataviz skill, references/palette.md), light surface.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
NEUTRAL = "#f0efec"
SEQUENTIAL = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
DIVERGING = ("#184f95", "#3987e5", "#9ec5f4", NEUTRAL, "#f4a9a8", "#e34948", "#a32a2a")
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
MARKERS = ("o", "s", "^", "D")


@dataclass(frozen=True)
class FigureStyle:
    """Size, type and labels of every figure.

    Attributes:
        width_in: Figure width (7 in: double-column paper figure or 16:9 slide).
        max_height_in: Height budget of a figure.
        font_pt: Base font size; annotations are 1.5 pt smaller.
        dpi: Resolution of raster outputs.
        titles: Whether figures carry a title (off for paper figures with a caption).
        labels: Raw value -> display label (factor names, levels, models, tasks).
    """

    width_in: float = 7.0
    max_height_in: float = 3.9
    font_pt: float = 7.0
    dpi: int = 300
    titles: bool = True
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze the label map and reject sizes that cannot hold a figure."""
        object.__setattr__(
            self, "labels", MappingProxyType({str(k): str(v) for k, v in self.labels.items()})
        )
        assert self.width_in > 1 and self.max_height_in > 1, "figures need at least 1 in per side"
        assert self.font_pt >= 4 and self.dpi >= 72, "font or resolution too small to read"

    @property
    def annotation_pt(self) -> float:
        """Return the annotation font size."""
        return self.font_pt - 1.5

    def rc(self) -> dict[str, object]:
        """Return the matplotlib rc parameters; apply with ``plt.rc_context``."""
        return {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_MUTED,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "axes.edgecolor": NEUTRAL,
            "font.size": self.font_pt,
            "axes.titlesize": self.font_pt + 1,
            "pdf.fonttype": 42,
        }

    def label(self, value: object) -> str:
        """Return the display label of a raw value."""
        return self.labels.get(str(value), str(value))


def save(fig: plt.Figure, title: str, paths: Sequence[Path | str], style: FigureStyle) -> None:
    """Optionally title the figure, lay it out and write it to every path (format from the suffix)."""
    if style.titles:
        fig.suptitle(title, x=0.01, ha="left", fontsize=style.font_pt + 1)
    # Constrained-layout figures place their own title and legend.
    if fig.get_layout_engine() is None:
        fig.tight_layout(pad=0.3)
    for path in paths:
        fig.savefig(path, dpi=style.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
