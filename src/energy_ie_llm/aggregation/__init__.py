"""Statistical aggregation package for study outputs."""

from energy_ie_llm.aggregation.aggregate import (
    CorrectedRatioDerivation,
    NestedMetricSerialization,
    PromptAveragedMetricSummary,
    PromptAveragedRealization,
    PromptAveragedStatisticalAggregation,
    StatisticalAggregation,
)
from energy_ie_llm.aggregation.reader import StudyReader
from energy_ie_llm.aggregation.schema import (
    DEFAULT_ALPHA,
    StatisticalSettings,
    StudyTable,
    TableSpec,
)

__all__ = [
    "CorrectedRatioDerivation",
    "DEFAULT_ALPHA",
    "NestedMetricSerialization",
    "PromptAveragedMetricSummary",
    "PromptAveragedRealization",
    "PromptAveragedStatisticalAggregation",
    "StatisticalAggregation",
    "StatisticalSettings",
    "StudyReader",
    "StudyTable",
    "TableSpec",
]
