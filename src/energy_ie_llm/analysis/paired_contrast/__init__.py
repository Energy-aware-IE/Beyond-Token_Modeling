"""Paired cell contrasts: the shared rule for paired F1 differences, plus tests, power, MDE.

The rule (docs/statistical_concept_summary.md, README "Paired F1 differences"): two cells are
compared on run-table repetitions plus units-only test-set bootstrap draws that share one unit
resample (``cells``: loading and the pairing/join checks), and the difference
``mean_num - mean_ref`` gets ``SE^2 = SE_doc^2 + s_num^2/R_num + s_ref^2/R_ref``, the bootstrap SE
of the paired draw differences plus the Welch variance of the repetition means, with a t
reference at Welch-Satterthwaite df (``PropagatedVariance``).

Users: the G3 KV-cache-format analysis (``PairedContrastAnalysis`` with
``PropagatedVarianceInference``: interval, difference test, non-inferiority, TOST, power/MDE,
Holm within a task) and the Q0 analysis (``CellDifferenceEstimator`` per metric: F1 by
``PropagatedVarianceEstimator``, energy by a log-scale Welch interval; familywise interval levels
by ``IntervalLevelAdjustment``), and the B0 KV-effect analysis (k-cell ``LinearContrastEstimator``
of ``linear_contrast``: the same two rules for a KV difference and for its format interaction).
"""

from energy_ie_llm.analysis.paired_contrast.adjustment import (
    BonferroniIntervalLevel,
    HolmAdjustment,
    IntervalLevelAdjustment,
    PerComparisonIntervalLevel,
    PValueAdjustment,
    UnadjustedPValues,
)
from energy_ie_llm.analysis.paired_contrast.analysis import (
    ContrastResult,
    PairedContrastAnalysis,
    TaskDraws,
    design_columns,
    load_task_draws,
    pair,
)
from energy_ie_llm.analysis.paired_contrast.cell_difference import (
    CellDifference,
    CellDifferenceEstimator,
    CellSamples,
    LogRatioWelchEstimator,
    PairedBootstrapDifferenceEstimator,
    PropagatedVariance,
    PropagatedVarianceEstimator,
    WelchRatioEstimator,
    propagated_variance,
)
from energy_ie_llm.analysis.paired_contrast.cells import (
    AllRowsLabeler,
    CellLabeler,
    CellTable,
    PinnedRowsLabeler,
    StudyCells,
    StudyConstantPinsLabeler,
    StudyFiles,
    load_cell_table,
)
from energy_ie_llm.analysis.paired_contrast.inference import (
    PairedInference,
    PropagatedVarianceInference,
)
from energy_ie_llm.analysis.paired_contrast.linear_contrast import (
    LinearContrastEstimator,
    LogLinearWelchEstimator,
    PropagatedLinearEstimator,
)
from energy_ie_llm.analysis.paired_contrast.power import (
    NormalPowerApproximation,
    PowerApproximation,
    StudentPowerApproximation,
)
from energy_ie_llm.analysis.paired_contrast.schema import (
    Contrast,
    DifferenceInference,
    Interval,
    PairedSamples,
    PowerEstimate,
)
from energy_ie_llm.analysis.paired_contrast.task_sources import (
    SOURCE_STUDY_COLUMN,
    TaskSliceLabeler,
    TaskSource,
    load_task_cells,
    merge_runs,
    study_of_task,
    task_cells,
    task_files,
    with_source_study,
)

# Bump on behaviour changes of this package: the workflow passes it as a param (rerun trigger).
PAIRED_CONTRAST_SCHEMA_VERSION = 9

__all__ = [
    "AllRowsLabeler",
    "load_task_cells",
    "merge_runs",
    "SOURCE_STUDY_COLUMN",
    "study_of_task",
    "task_cells",
    "task_files",
    "TaskSliceLabeler",
    "TaskSource",
    "with_source_study",
    "BonferroniIntervalLevel",
    "CellDifference",
    "CellDifferenceEstimator",
    "CellLabeler",
    "CellSamples",
    "CellTable",
    "Contrast",
    "ContrastResult",
    "design_columns",
    "DifferenceInference",
    "HolmAdjustment",
    "Interval",
    "IntervalLevelAdjustment",
    "LinearContrastEstimator",
    "load_cell_table",
    "load_task_draws",
    "LogLinearWelchEstimator",
    "LogRatioWelchEstimator",
    "NormalPowerApproximation",
    "pair",
    "PAIRED_CONTRAST_SCHEMA_VERSION",
    "PairedBootstrapDifferenceEstimator",
    "PairedContrastAnalysis",
    "PairedInference",
    "PairedSamples",
    "PerComparisonIntervalLevel",
    "PinnedRowsLabeler",
    "PowerApproximation",
    "StudentPowerApproximation",
    "PowerEstimate",
    "propagated_variance",
    "PropagatedLinearEstimator",
    "PropagatedVariance",
    "PropagatedVarianceEstimator",
    "PropagatedVarianceInference",
    "PValueAdjustment",
    "StudyCells",
    "StudyConstantPinsLabeler",
    "StudyFiles",
    "TaskDraws",
    "UnadjustedPValues",
    "WelchRatioEstimator",
]
