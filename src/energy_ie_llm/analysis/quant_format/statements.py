"""Caption sentences of the panel statements: which cells a panel's detection rule names, and its equivalence.

A panel is one scheme, metric and question (format comparison): its task x model cells. The tables
carry the detection columns (``inference.HolmDetection``) and the equivalence columns
(``inference.TostEquivalence``); ``PanelStatement`` reads one panel's rows back into the two
sentences a paper would write ("the format changes the effect only in ...", "every difference is
equivalent to 0 within ±margin").
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energy_ie_llm.aggregation.schema import MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.factor_effect.schema import TREATMENT_COLUMN
from energy_ie_llm.analysis.figure_style import FigureStyle
from energy_ie_llm.analysis.paired_contrast.caption import single_value as single
from energy_ie_llm.analysis.quant_format.inference import (
    COLLAPSED_COLUMN,
    DEGRADED_COLUMN,
    DETECTED_COLUMN,
    DETECTION_COLUMNS,
    EQUIVALENCE_COLUMNS,
    EQUIVALENT_COLUMN,
    P_ADJUSTED_COLUMN,
    PROTECTION_COLUMNS,
    assert_annotated,
)


@dataclass(frozen=True)
class CellNote:
    """One named cell of a statement.

    Attributes:
        task, model: The cell.
        estimate: Its ΔΔ (or Δ).
        low, high: The interval quoted with it (detection: none; equivalence: the TOST interval).
        p_adjusted: Its adjusted p-value (detection only).
    """

    task: str
    model: str
    estimate: float
    low: float = float("nan")
    high: float = float("nan")
    p_adjusted: float = float("nan")


@dataclass(frozen=True)
class PanelStatement:
    """The detection and equivalence statements of one panel.

    Attributes:
        n_cells: Cells of the panel.
        unit: Reporting unit.
        method, alpha, family_size: Detection rule, its level and the cells it adjusts over.
        detected: Cells the rule names, by ascending adjusted p-value.
        margin: Equivalence margin, or None when the metric has none (not judged).
        eq_alpha: One-sided level of the equivalence tests (None when not judged).
        not_equivalent: Cells whose TOST interval leaves ±margin (empty when every cell is equivalent).
    """

    n_cells: int
    unit: str
    method: str
    alpha: float
    family_size: int
    detected: tuple[CellNote, ...]
    margin: float | None
    eq_alpha: float | None
    not_equivalent: tuple[CellNote, ...]

    @classmethod
    def from_rows(cls, rows: pd.DataFrame) -> PanelStatement:
        """Read one panel's annotated rows (one scheme, metric and compared format)."""
        assert not rows.empty, "empty panel"
        assert_annotated(rows, (*DETECTION_COLUMNS, *EQUIVALENCE_COLUMNS))
        hits = rows[rows[DETECTED_COLUMN].astype(bool)].sort_values(P_ADJUSTED_COLUMN)
        detected = tuple(CellNote(str(r[TASK_COLUMN]), str(r[MODEL_COLUMN]), float(r["estimate"]),
                                  p_adjusted=float(r[P_ADJUSTED_COLUMN])) for _, r in hits.iterrows())
        judged = rows["eq_margin"].notna().all()
        assert judged or rows["eq_margin"].isna().all(), "a panel is judged for equivalence in some cells only"
        failing = rows[~rows[EQUIVALENT_COLUMN].map(truthy)] if judged else rows.iloc[:0]
        return cls(
            n_cells=len(rows),
            unit=str(single(rows, "unit")),
            method=str(single(rows, "detection_method")),
            alpha=float(single(rows, "detection_alpha")),
            family_size=int(single(rows, "detection_family_size")),
            detected=detected,
            margin=float(single(rows, "eq_margin")) if judged else None,
            eq_alpha=float(single(rows, "eq_alpha")) if judged else None,
            not_equivalent=tuple(CellNote(str(r[TASK_COLUMN]), str(r[MODEL_COLUMN]), float(r["estimate"]),
                                          float(r["eq_low"]), float(r["eq_high"])) for _, r in failing.iterrows()),
        )

    def detection_sentence(self, style: FigureStyle) -> str:
        """``Holm over 16 cells detects 1: ...`` (or none)."""
        head = f"{self.method.capitalize()} over {self.family_size} cells (α = {self.alpha:g}) detects {len(self.detected)}"
        if not self.detected:
            return head
        cells = ", ".join(f"{style.label(c.task)} {style.label(c.model)} {c.estimate:+.2f} {self.unit} "
                          f"(p_adj {p_text(c.p_adjusted)})" for c in self.detected)
        return f"{head}: {cells}"

    def equivalence_sentence(self, style: FigureStyle) -> str:
        """``all 16 equivalent within ±1 pp`` or the cells that are not shown equivalent; empty when not judged."""
        if self.margin is None or self.eq_alpha is None:
            return ""
        level = f"TOST, {100 * (1 - 2 * self.eq_alpha):g} % interval inside ±{self.margin:g} {self.unit}"
        if not self.not_equivalent:
            return f"all {self.n_cells} equivalent to 0 ({level})"
        cells = ", ".join(f"{style.label(c.task)} {style.label(c.model)} [{c.low:+.2f}, {c.high:+.2f}]"
                          for c in self.not_equivalent)
        return (f"{self.n_cells - len(self.not_equivalent)} of {self.n_cells} equivalent to 0 ({level}); "
                f"not shown for {cells}")


@dataclass(frozen=True)
class ProtectedCell:
    """One cell of the protection test.

    Attributes:
        scheme, task, model: The cell.
        delta_delta: ΔΔ of the metric (compared minus reference format's quantization effect).
        reference_loss: The quantization effect under the reference format (negative: a loss).
        recovered_share: ``ΔΔ / -reference_loss`` (negative: the compared format loses more).
        relative_loss_reference, relative_loss_format: Share of the BF16 metric quantization removes under each format.
        collapsed: Whether both relative losses exceed the collapse share.
        p_adjusted: Holm-adjusted p over the selected cells.
        detected: Whether the change is detected.
    """

    scheme: str
    task: str
    model: str
    delta_delta: float
    reference_loss: float
    recovered_share: float
    relative_loss_reference: float
    relative_loss_format: float
    collapsed: bool
    p_adjusted: float
    detected: bool

    @classmethod
    def from_row(cls, row: pd.Series) -> ProtectedCell:
        """Read one annotated interaction row."""
        return cls(
            str(row[TREATMENT_COLUMN]), str(row[TASK_COLUMN]), str(row[MODEL_COLUMN]), float(row["estimate"]),
            float(row["effect_reference_format"]), float(row["recovered_share"]),
            float(row["relative_loss_reference"]), float(row["relative_loss_format"]), truthy(row[COLLAPSED_COLUMN]),
            float(row["p_adjusted_degraded"]), truthy(row["detected_degraded"]),
        )

    def text(self, style: FigureStyle, unit: str, compared: str, reference: str) -> str:
        """``Llama 70B RE +0.63 pp (recovers 3 % of its 18.6 pp JSON loss, p_adj < 0.0001; collapsed: ...)``."""
        recovers = self.delta_delta > 0
        what = (f"{'recovers' if recovers else 'loses'} {abs(100 * self.recovered_share):.0f} % "
                f"{'of' if recovers else 'more than'} its {-self.reference_loss:.1f} {unit} {reference} loss")
        collapse = (
            f"; collapsed: quantization already removes {100 * self.relative_loss_reference:.0f} % of BF16 quality "
            f"under {reference} and {100 * self.relative_loss_format:.0f} % under {compared}, so the output stays "
            "unusable and the recovery is practically irrelevant"
            if self.collapsed else ""
        )
        return (f"{style.label(self.scheme)} {style.label(self.task)} {style.label(self.model)} {self.delta_delta:+.2f} "
                f"{unit} ({what}, p_adj {p_text(self.p_adjusted)}{collapse})")


@dataclass(frozen=True)
class ProtectionStatement:
    """The protection test of one question: the cells where quantization costs quality, and what the format does there.

    Attributes:
        unit: Reporting unit (pp).
        threshold: Loss the mean of the two formats' effects must exceed for a cell to be selected.
        collapse_share: Relative loss of BF16 quality above which (both formats) a cell counts as collapsed.
        cells: Every selected cell, by ascending adjusted p-value.
    """

    unit: str
    threshold: float
    collapse_share: float
    cells: tuple[ProtectedCell, ...]

    @classmethod
    def from_rows(cls, rows: pd.DataFrame) -> ProtectionStatement:
        """Read one question's annotated interaction rows of the judged metric (every scheme)."""
        assert_annotated(rows, PROTECTION_COLUMNS)
        selected = rows[rows[DEGRADED_COLUMN].map(truthy)].sort_values("p_adjusted_degraded")
        return cls(
            str(single(rows, "unit")), float(single(rows, "protection_threshold")),
            float(single(rows, "collapse_share")), tuple(ProtectedCell.from_row(r) for _, r in selected.iterrows()),
        )

    @property
    def recoveries(self) -> tuple[ProtectedCell, ...]:
        """Detected cells where the compared format loses less than the reference format."""
        return tuple(c for c in self.cells if c.detected and c.delta_delta > 0)

    def sentence(self, style: FigureStyle, compared: str, reference: str) -> str:
        """Which selected cells change, how much of the loss is recovered, and whether a recovery is practically relevant."""
        head = (f"Protection test, {compared} vs. {reference}: quantization costs more than {self.threshold:g} {self.unit} "
                f"(mean over both formats) in {len(self.cells)} cells")
        if not self.cells:
            return head + ", so protection cannot be tested."
        detected = [c for c in self.cells if c.detected]
        listed = "; ".join(c.text(style, self.unit, compared, reference) for c in detected)
        found = f"Holm over them detects {len(detected)}" + (f": {listed}" if detected else "")
        relevant = [c for c in self.recoveries if not c.collapsed]
        verdict = (
            f" Outside collapsed cells (more than {100 * self.collapse_share:.0f} % of BF16 quality lost under both "
            f"formats) {compared} recovers no quantization loss." if self.recoveries and not relevant else ""
        )
        return f"{head}. {found}; no change detected in the other {len(self.cells) - len(detected)}.{verdict}"


def p_text(p: float) -> str:
    """``= 0.015`` or ``< 0.0001`` (far-tail p-values are not meaningful beyond that)."""
    return "< 0.0001" if p < 1e-4 else f"= {p:.2g}"


def truthy(value: object) -> bool:
    """A table's boolean read back from TSV (True / "True"); anything else is False."""
    return value is True or str(value) == "True"


__all__ = ["CellNote", "PanelStatement", "ProtectedCell", "ProtectionStatement", "p_text", "truthy"]
