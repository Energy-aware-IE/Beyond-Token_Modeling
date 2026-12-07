"""Workflow-side configuration of the quantization figures (``<section>.figures.figures``).

One configured entry holds a ``QuantizationFigure`` strategy (Hydra ``_target_``) plus workflow
options no strategy takes (``FIGURE_OPTION_KEYS``). An entry draws either one joint figure over
every scheme group, or, with ``split_by_scheme_group``, one figure per group named
``<entry>_<group slug>`` (e.g. ``quant_tradeoff_weight_only``). A section may declare extra rows
(Q0: Q1's calibrated methods); only entries with ``extra_rows: true`` draw them (``select_rows``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from energy_ie_llm.analysis.quantization.schema import SCHEME_COLUMN

# Keys of a figure entry that configure the workflow, not the strategy.
FIGURE_OPTION_KEYS = ("style", "split_by_scheme_group", "extra_rows")


def scheme_group_slug(group: str) -> str:
    """Lowercase identifier of a scheme group name: ``"weight + activation"`` -> ``weight_activation``."""
    slug = re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_")
    assert slug, f"scheme group {group!r} has no letter or digit to name its figure"
    return slug


@dataclass(frozen=True)
class FigureEntry:
    """One ``q0.figures.figures`` entry split into the strategy config and the workflow options.

    Attributes:
        target: Hydra config of the ``QuantizationFigure`` strategy (the entry without option keys).
        style: ``FigureStyle`` overrides of this figure, shallow over the shared style.
        split_by_scheme_group: Draw one figure per scheme group instead of one joint figure.
        extra_rows: Also draw the section's extra rows (dropped otherwise).
    """

    target: dict[str, Any]
    style: dict[str, Any]
    split_by_scheme_group: bool
    extra_rows: bool = False

    @classmethod
    def parse(cls, entry: Mapping[str, Any]) -> FigureEntry:
        """Split a configured entry; the flags must be real booleans and ``style`` a mapping."""
        split, extra = entry.get("split_by_scheme_group", False), entry.get("extra_rows", False)
        assert isinstance(split, bool), f"split_by_scheme_group must be true or false, got {split!r}"
        assert isinstance(extra, bool), f"extra_rows must be true or false, got {extra!r}"
        style = entry.get("style", {})
        assert isinstance(style, Mapping), f"style must be a mapping of FigureStyle fields, got {style!r}"
        target = {key: value for key, value in entry.items() if key not in FIGURE_OPTION_KEYS}
        return cls(target, dict(style), split, extra)


@dataclass(frozen=True)
class FigureOutput:
    """One drawn figure.

    Attributes:
        name: Output stem (``<name>.{formats}``, ``<name>_caption.md``).
        figure: The configured entry it draws.
        scheme_group: The one scheme group it draws; ``None`` draws every group jointly.
    """

    name: str
    figure: str
    scheme_group: str | None


def figure_outputs(figures: Mapping[str, Mapping[str, Any]], groups: Sequence[str]) -> dict[str, FigureOutput]:
    """Every figure the configured entries draw, keyed by output stem, in entry then group order.

    A split entry draws one figure per name of ``groups``; two outputs with one stem fail.
    """
    assert groups, "no scheme group to draw"
    outputs: dict[str, FigureOutput] = {}
    for figure, entry in figures.items():
        # A joint figure is the single "group" None.
        members: Sequence[str | None] = groups if FigureEntry.parse(entry).split_by_scheme_group else (None,)
        for group in members:
            name = figure if group is None else f"{figure}_{scheme_group_slug(group)}"
            assert name not in outputs, f"figure output {name!r} is drawn twice; rename a figure or scheme group"
            outputs[name] = FigureOutput(name, figure, group)
    return outputs


def select_scheme_group(
    wide: pd.DataFrame, groups: Mapping[str, Sequence[str]], group: str | None
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Rows and scheme groups one figure draws: those of ``group``, or everything for ``None``.

    The restricted table keeps its original index; a group without any contrast row fails.
    """
    if group is None:
        return wide, {name: list(members) for name, members in groups.items()}
    assert group in groups, f"unknown scheme group {group!r}; configured: {sorted(groups)}"
    rows = wide[wide[SCHEME_COLUMN].isin(groups[group])]
    assert not rows.empty, f"scheme group {group!r} has no contrast in the table"
    return rows, {group: list(groups[group])}


def select_rows(
    wide: pd.DataFrame, groups: Mapping[str, Sequence[str]], extra_rows: Sequence[str], keep_extra: bool
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Rows and scheme groups one entry draws: everything, or without the section's extra rows.

    A group left empty by dropping the extra rows disappears; the restricted table keeps its index.
    """
    unknown = sorted(set(extra_rows) - {row for members in groups.values() for row in members})
    assert not unknown, f"extra rows {unknown} are in no scheme group"
    if keep_extra or not extra_rows:
        return wide, {name: list(members) for name, members in groups.items()}
    kept = {name: [row for row in members if row not in extra_rows] for name, members in groups.items()}
    return wide[~wide[SCHEME_COLUMN].isin(extra_rows)], {name: members for name, members in kept.items() if members}
