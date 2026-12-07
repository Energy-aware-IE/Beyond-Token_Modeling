"""Cross-study quantization contrasts: the contrast table, its figures and verdicts (README "q0", "calibration").

The workflow scripts ``scripts/q0/compute.py`` (Q0 schemes, and optionally Q1's calibrated
methods, against BF16 weights) and ``scripts/calibration/compute.py`` (calibrated methods against
RTN) build the contrast table with the shared engine (``contrast``: ``CellContrast`` row
identities, pairing, per-family familywise level; ``labels``: cell labelling) from the
``paired_contrast`` estimators; this package reads the table (``schema``), judges each row
(``verdict``) and draws it (``plotting``).
"""

from energy_ie_llm.analysis.quantization.contrast import (
    CellContrast,
    ContrastDesign,
    EnergySample,
    FamilywiseLevel,
    contrast_table,
    designed_family_sizes,
    row_label,
)
from energy_ie_llm.analysis.quantization.figure_entries import (
    FigureEntry,
    FigureOutput,
    figure_outputs,
    select_rows,
    select_scheme_group,
)
from energy_ie_llm.analysis.quantization.plotting import (
    Levels,
    QuantizationFigure,
    TradeoffScatterFigure,
    TwoSidedHeatmapFigure,
    VerdictHeatmapFigure,
)
from energy_ie_llm.analysis.quantization.schema import (
    ComparisonWording,
    ContrastFacts,
    wide_contrasts,
)
from energy_ie_llm.analysis.quantization.verdict import (
    VERDICTS,
    NonInferiorityVerdictRule,
    Verdict,
    VerdictRule,
    verdicts,
)

# Bump on behaviour changes of this package: the workflow passes it as a param (rerun trigger).
# 4: merge of this branch (split figures, (eq) notation, F1 x energy classes) with the KV-effect branch (3:
# HeatmapGrid layout, generalised wide_contrasts; its old verdict rule and heatmap moved to kv_effect).
# 5: shared contrast engine (per-family sizes), ComparisonWording in captions, y_tick_step, calibrated rows.
QUANTIZATION_SCHEMA_VERSION = 6

__all__ = [
    "CellContrast",
    "ComparisonWording",
    "ContrastDesign",
    "ContrastFacts",
    "EnergySample",
    "FamilywiseLevel",
    "contrast_table",
    "designed_family_sizes",
    "row_label",
    "NonInferiorityVerdictRule",
    "FigureEntry",
    "FigureOutput",
    "Levels",
    "QUANTIZATION_SCHEMA_VERSION",
    "QuantizationFigure",
    "TradeoffScatterFigure",
    "TwoSidedHeatmapFigure",
    "VERDICTS",
    "Verdict",
    "VerdictHeatmapFigure",
    "VerdictRule",
    "figure_outputs",
    "select_rows",
    "select_scheme_group",
    "verdicts",
    "wide_contrasts",
]
