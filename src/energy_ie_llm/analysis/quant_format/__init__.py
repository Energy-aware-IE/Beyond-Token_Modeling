"""Format x quantization (Q3, Q4): is the quantization effect on energy and F1 the same in every output format?

Q3 runs each RTN weight scheme, Q4 RTN and GPTQ W4A16, in three output formats (JSON, schema-constrained
JSON via xgrammar, DST) at one serving cell; neither has a BF16 arm. The B0 family holds the BF16-weight
cell of every (task, model, format) at the same serving point, per task from one study (B0, or a post-fix
rerun of its task slice). ``cells`` labels both studies' rows with the factor ``weights``
(scheme or ``BF16``), the ``factor_effect`` engine estimates each scheme's effect within every
format and its interaction with the format (each other format against JSON), and ``plotting`` draws
one heatmap figure per metric (``schema`` reads the tables back); ``strip`` draws the paper-body
figure over several analyses (their format interactions side by side). Each question (constrained decoding:
JSON+schema vs JSON; output format: DST vs JSON) is its own analysis with its own formats and families. See the README section "Format x
quantization (Q3)".
"""

from energy_ie_llm.analysis.quant_format.cells import (
    BF16_WEIGHTS,
    CELL_KEY_COLUMNS,
    QUANTIZATION_FAMILY,
    UNQUANTIZED_LABEL,
    BaselineSource,
    BaselineWeightsLabeler,
    ExcludedCell,
    QuantizedWeightsLabeler,
    ServingSlice,
    ServingSliceLabeler,
    SideRowsLabeler,
    TaskSliceLabeler,
    assert_full_grid,
    assert_grid_except,
    assert_one_parallelism,
    drop_blocks,
    load_task_cells,
    task_files,
    task_sources,
)
from energy_ie_llm.analysis.quant_format.inference import (
    DegradedCellProtection,
    Equivalence,
    HolmDetection,
    PanelDetection,
    Protection,
    TostEquivalence,
    holm_adjusted,
)
from energy_ie_llm.analysis.quant_format.plotting import (
    CaptionText,
    QuantFormatFigure,
    QuantFormatHeatmapFigure,
)
from energy_ie_llm.analysis.quant_format.schema import (
    ORDER_KEYS,
    Metric,
    MetricFacts,
    QuantFormatLevels,
    QuantFormatTables,
)
from energy_ie_llm.analysis.quant_format.strip import (
    AnalysisPanels,
    InteractionStripFigure,
    QuantFormatSummaryFigure,
)

# Bump on behaviour changes of this package: the workflow passes it as a param (rerun trigger).
# 2: per-cell intervals, Holm detection over a panel and TOST equivalence columns; strips draw one bar.
# 3: protection test over degraded cells (interaction table) and its caption statement.
# 4: the BF16 reference per task from its own study (BaselineSource), cells loaded and paired per task; named
#    (task, model) blocks may be excluded (drop_blocks), figures leave them blank.
QUANT_FORMAT_SCHEMA_VERSION = 4

__all__ = [
    "BF16_WEIGHTS",
    "CELL_KEY_COLUMNS",
    "ORDER_KEYS",
    "QUANTIZATION_FAMILY",
    "QUANT_FORMAT_SCHEMA_VERSION",
    "UNQUANTIZED_LABEL",
    "AnalysisPanels",
    "BaselineSource",
    "BaselineWeightsLabeler",
    "ExcludedCell",
    "CaptionText",
    "DegradedCellProtection",
    "Protection",
    "Equivalence",
    "HolmDetection",
    "PanelDetection",
    "TostEquivalence",
    "InteractionStripFigure",
    "Metric",
    "MetricFacts",
    "QuantFormatFigure",
    "QuantFormatHeatmapFigure",
    "QuantFormatLevels",
    "QuantFormatSummaryFigure",
    "QuantFormatTables",
    "QuantizedWeightsLabeler",
    "ServingSlice",
    "ServingSliceLabeler",
    "SideRowsLabeler",
    "TaskSliceLabeler",
    "assert_full_grid",
    "assert_grid_except",
    "holm_adjusted",
    "assert_one_parallelism",
    "drop_blocks",
    "load_task_cells",
    "task_files",
    "task_sources",
]
