"""Statements read off the per-cell intervals: which cells of a panel differ, and whether every cell is equivalent.

The plotted intervals are per-cell 95 % (no multiplicity adjustment). Two claims are made over a
panel (one scheme, metric and question: its task x model cells), each with its own rule:

    detection    "the format changes the quantization effect only in these cells": a selection out of
                 the panel, so the per-cell p-values are adjusted over it (``HolmDetection``,
                 step-down Holm; familywise level over the panel, never weaker than Bonferroni).
    equivalence  "every difference is practically zero": two one-sided tests per cell against a
                 configured margin (``TostEquivalence``: the cell's (1 - 2 alpha) interval inside
                 +-margin). "Every cell equivalent" is an intersection-union test, so it needs no
                 multiplicity adjustment. Only metrics with a declared margin are judged (energy has
                 none by user decision: no practically relevant energy margin is assumed).

A third claim needs a case where quantization actually costs quality: "the format protects quality
under quantization" is only testable in cells where F1 drops. ``DegradedCellProtection`` selects, on the
interaction table, the cells whose quantization loss averaged over both formats exceeds a threshold
(the mean of the two effects is uncorrelated with their difference ΔΔ under equal variances, so the
selection does not bias the test), Holm-adjusts ΔΔ over the selected cells of a panel and reports the
share of the reference format's loss the compared format recovers. A selected cell is *collapsed* when
quantization removes more than ``collapse_share`` of the BF16 metric under both formats (e.g. Llama 70B RE
under INT8 W8A8: 78 % of BF16 F1 lost): a recovered share there does not make the output usable, and the
statements say so instead of counting it as protection.

The strategies add columns to the long tables; the figures and captions read them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from scipy import stats

from energy_ie_llm.aggregation.schema import FORMAT_COLUMN, MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.factor_effect import METRIC_COLUMN
from energy_ie_llm.analysis.factor_effect.schema import TREATMENT_COLUMN

# Columns the detection strategy adds.
P_ADJUSTED_COLUMN, DETECTED_COLUMN = "p_adjusted", "detected"
DETECTION_COLUMNS = (P_ADJUSTED_COLUMN, DETECTED_COLUMN, "detection_method", "detection_alpha", "detection_family_size")
# Columns the equivalence strategy adds (NaN / None where the metric has no margin).
EQUIVALENT_COLUMN = "equivalent"
EQUIVALENCE_COLUMNS = ("eq_low", "eq_high", "eq_margin", "eq_alpha", EQUIVALENT_COLUMN)


def holm_adjusted(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1), in the input order."""
    p = np.asarray(p_values, dtype=float)
    assert p.ndim == 1 and p.size > 0 and np.isfinite(p).all(), "Holm needs finite p-values"
    assert ((p >= 0.0) & (p <= 1.0)).all(), "p-values outside [0, 1]"
    order = np.argsort(p, kind="stable")
    scaled = (p.size - np.arange(p.size)) * p[order]
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


class PanelDetection(ABC):
    """Interface: which cells of a panel show an effect, adjusted over the panel."""

    @abstractmethod
    def annotate(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return the table with ``DETECTION_COLUMNS`` added (one panel = one group of ``panel`` columns)."""


@dataclass(frozen=True)
class HolmDetection(PanelDetection):
    """Holm step-down over every cell of a panel; a cell is detected when its adjusted p is below alpha.

    Attributes:
        alpha: Familywise level over one panel.
        panel: Columns identifying one panel (e.g. scheme, metric and the compared format).
    """

    alpha: float
    panel: tuple[str, ...]

    def __post_init__(self) -> None:
        """Coerce the panel columns (Hydra passes a list); reject a level outside (0, 1) and an empty panel key."""
        object.__setattr__(self, "panel", tuple(str(c) for c in self.panel))
        assert 0.0 < self.alpha < 1.0, f"alpha {self.alpha} outside (0, 1)"
        assert self.panel and len(set(self.panel)) == len(self.panel), f"panel columns {self.panel}"

    def annotate(self, table: pd.DataFrame) -> pd.DataFrame:
        """Add the Holm-adjusted p-value, the decision and the panel size per row."""
        missing = sorted({*self.panel, "p_value"} - set(table.columns))
        assert not missing, f"table lacks {missing}"
        out = table.copy()
        groups = out.groupby(list(self.panel), sort=False).indices
        adjusted = np.empty(len(out))
        sizes = np.empty(len(out), dtype=int)
        for indices in groups.values():
            adjusted[indices] = holm_adjusted(out["p_value"].to_numpy(float)[indices])
            sizes[indices] = len(indices)
        return out.assign(**{
            P_ADJUSTED_COLUMN: adjusted,
            DETECTED_COLUMN: adjusted < self.alpha,
            "detection_method": "holm",
            "detection_alpha": self.alpha,
            "detection_family_size": sizes,
        })


class Equivalence(ABC):
    """Interface: whether each cell's difference is practically zero within a declared margin."""

    @abstractmethod
    def annotate(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return the table with ``EQUIVALENCE_COLUMNS`` added (empty where a metric has no margin)."""


@dataclass(frozen=True)
class TostEquivalence(Equivalence):
    """Two one-sided tests per cell: equivalent when the (1 - 2 alpha) t interval lies inside +-margin.

    Only additive (linear-scale) metrics are judged: the interval is ``estimate +- t_{1 - alpha, dof} se``,
    which a back-transformed log-scale estimate (unit ``%``) would not satisfy.

    Attributes:
        alpha: Level of each one-sided test (the interval is 1 - 2 alpha, e.g. 90 %).
        margins: ``metric -> margin`` in the metric's unit; metrics without a margin are not judged.
    """

    alpha: float
    margins: Mapping[str, float]

    def __post_init__(self) -> None:
        """Freeze the margins; reject a level outside (0, 0.5) and non-positive margins."""
        object.__setattr__(self, "margins", MappingProxyType({str(k): float(v) for k, v in self.margins.items()}))
        assert 0.0 < self.alpha < 0.5, f"one-sided alpha {self.alpha} outside (0, 0.5)"
        assert all(m > 0 for m in self.margins.values()), f"non-positive margin in {dict(self.margins)}"

    def annotate(self, table: pd.DataFrame) -> pd.DataFrame:
        """Add the (1 - 2 alpha) interval, margin and decision for the judged metrics; NaN / None elsewhere."""
        out = table.copy()
        judged = out[METRIC_COLUMN].astype(str).isin(self.margins)
        assert not (judged & (out["unit"].astype(str) == "%")).any(), "TOST here needs an additive metric, not a % ratio"
        half = stats.t.ppf(1.0 - self.alpha, out["dof"].to_numpy(float)) * out["se"].to_numpy(float)
        margin = out[METRIC_COLUMN].astype(str).map(self.margins).to_numpy(float)
        low, high = out["estimate"].to_numpy(float) - half, out["estimate"].to_numpy(float) + half
        equivalent = pd.Series((low > -margin) & (high < margin), index=out.index, dtype=object)
        return out.assign(
            eq_low=np.where(judged, low, np.nan),
            eq_high=np.where(judged, high, np.nan),
            eq_margin=margin,
            eq_alpha=np.where(judged, self.alpha, np.nan),
            equivalent=equivalent.where(judged, None),
        )


# Columns the protection strategy adds to the interaction table (NaN / False outside the selection).
DEGRADED_COLUMN = "degraded"
COLLAPSED_COLUMN = "collapsed"
PROTECTION_COLUMNS = (DEGRADED_COLUMN, "mean_effect", "p_adjusted_degraded", "detected_degraded",
                      "recovered_share", "protection_threshold", "protection_family_size", "relative_loss_reference",
                      "relative_loss_format", COLLAPSED_COLUMN, "collapse_share")
# Keys joining an interaction row to the effect rows of its two formats.
EFFECT_JOIN = (TASK_COLUMN, MODEL_COLUMN, TREATMENT_COLUMN, METRIC_COLUMN)


class Protection(ABC):
    """Interface: whether the compared format changes the quantization loss where quantization costs quality."""

    @abstractmethod
    def annotate(self, interactions: pd.DataFrame, effects: pd.DataFrame) -> pd.DataFrame:
        """Return the interaction table with ``PROTECTION_COLUMNS`` added (``effects`` gives each format's cell means)."""


@dataclass(frozen=True)
class DegradedCellProtection(Protection):
    """Holm over the degraded cells of a panel: cells whose mean quantization effect is below ``-threshold``.

    Attributes:
        alpha: Familywise level over the selected cells of one panel.
        threshold: Loss (metric unit, e.g. pp) the mean of the two formats' effects must exceed.
        metric: The judged metric (e.g. ``F1``); other metrics' rows are not selected.
        panel: Columns identifying one panel among the selected cells (e.g. metric and compared format:
            every scheme together, since the degraded cells are few and spread over schemes).
        collapse_share: Relative loss of the BF16 metric (0..1) above which, under both formats, a selected
            cell counts as collapsed (a project choice: more than half of the quality is gone).
    """

    alpha: float
    threshold: float
    metric: str
    panel: tuple[str, ...]
    collapse_share: float = 0.5

    def __post_init__(self) -> None:
        """Coerce the panel columns; reject a level outside (0, 1), a non-positive threshold, an empty panel key."""
        object.__setattr__(self, "panel", tuple(str(c) for c in self.panel))
        assert 0.0 < self.alpha < 1.0, f"alpha {self.alpha} outside (0, 1)"
        assert self.threshold > 0.0, f"threshold {self.threshold} must be positive"
        assert self.panel and len(set(self.panel)) == len(self.panel), f"panel columns {self.panel}"
        assert 0.0 < self.collapse_share < 1.0, f"collapse_share {self.collapse_share} outside (0, 1)"

    def annotate(self, interactions: pd.DataFrame, effects: pd.DataFrame) -> pd.DataFrame:
        """Select the degraded cells, Holm-adjust their p-values per panel, add the recovered share."""
        needed = {"effect_format", "effect_reference_format", "p_value", "estimate", *self.panel}
        missing = sorted(needed - set(interactions.columns))
        assert not missing, f"interaction table lacks {missing}"
        out = interactions.copy()
        mean_effect = (out["effect_format"] + out["effect_reference_format"]) / 2.0
        degraded = (out[METRIC_COLUMN].astype(str) == self.metric) & (mean_effect < -self.threshold)
        adjusted = pd.Series(np.nan, index=out.index)
        sizes = pd.Series(np.nan, index=out.index)
        for _, rows in out[degraded].groupby(list(self.panel), sort=False):
            adjusted[rows.index] = holm_adjusted(rows["p_value"].to_numpy(float))
            sizes[rows.index] = len(rows)
        # The compared format recovers this share of the reference format's loss (negative: it loses more).
        recovered = (out["estimate"] / -out["effect_reference_format"]).where(degraded)
        loss_reference = relative_losses(out, effects, "reference_format")
        loss_format = relative_losses(out, effects, "format")
        collapsed = degraded & (loss_reference > self.collapse_share) & (loss_format > self.collapse_share)
        return out.assign(**{
            DEGRADED_COLUMN: degraded,
            "mean_effect": mean_effect.where(out[METRIC_COLUMN].astype(str) == self.metric),
            "p_adjusted_degraded": adjusted,
            "detected_degraded": degraded & (adjusted < self.alpha),
            "recovered_share": recovered,
            "protection_threshold": self.threshold,
            "protection_family_size": sizes,
            "relative_loss_reference": loss_reference.where(degraded),
            "relative_loss_format": loss_format.where(degraded),
            COLLAPSED_COLUMN: collapsed,
            "collapse_share": self.collapse_share,
        })


def relative_losses(interactions: pd.DataFrame, effects: pd.DataFrame, format_column: str) -> pd.Series:
    """Per interaction row: ``1 - quantized / BF16`` mean of the metric under the row's ``format_column`` format.

    Read from the effect rows (``mean_treatment``, ``mean_reference``) of the same (task, model, scheme,
    metric) and format; every interaction row must find exactly one.
    """
    keys = [*EFFECT_JOIN, FORMAT_COLUMN]
    means = effects[[*keys, "mean_treatment", "mean_reference"]]
    assert not means.duplicated(keys).any(), "an effect cell appears twice"
    lookup = interactions[[*EFFECT_JOIN, format_column]].rename(columns={format_column: FORMAT_COLUMN})
    joined = lookup.merge(means, on=keys, how="left", validate="many_to_one")
    assert joined["mean_reference"].notna().all(), f"interaction rows without an effect row for {format_column}"
    assert (joined["mean_reference"] > 0).all(), "a relative loss needs a positive BF16 mean"
    loss = 1.0 - joined["mean_treatment"].to_numpy(float) / joined["mean_reference"].to_numpy(float)
    return pd.Series(loss, index=interactions.index)


def assert_annotated(table: pd.DataFrame, columns: Sequence[str]) -> None:
    """Fail unless every annotation column is present (the figures read them)."""
    missing = sorted(set(columns) - set(table.columns))
    assert not missing, f"table lacks annotation columns {missing}; run the detection and equivalence strategies"


__all__ = [
    "COLLAPSED_COLUMN",
    "DEGRADED_COLUMN",
    "PROTECTION_COLUMNS",
    "DegradedCellProtection",
    "Protection",
    "DETECTED_COLUMN",
    "DETECTION_COLUMNS",
    "EQUIVALENCE_COLUMNS",
    "EQUIVALENT_COLUMN",
    "P_ADJUSTED_COLUMN",
    "Equivalence",
    "HolmDetection",
    "PanelDetection",
    "TostEquivalence",
    "assert_annotated",
    "holm_adjusted",
]
