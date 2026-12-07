"""Optimum serving settings (README, analysis workflow, ``serving_optimum``): every grid cell against the baseline.

``table`` compares every (max_num_seqs, max_num_batched_tokens) cell of a (task, model, KV) family
with the family's baseline cell (ΔE %, ΔF1 pp, a ``ServingVerdictRule``; B0 reads energy only, ``verdict``) and marks the confidence set for the
lowest-energy cell (``selection``: Gupta's subset); ``plotting`` draws it as verdict heatmaps.
"""

from energy_ie_llm.analysis.serving_optimum.plotting import (
    OptimumFacts,
    ServingOptimumFigure,
    VerdictGridFigure,
)
from energy_ie_llm.analysis.serving_optimum.selection import (
    BestSubsetRule,
    SubsetMembership,
    WelchGuptaSubset,
)
from energy_ie_llm.analysis.serving_optimum.table import (
    CELL_COLUMNS,
    OptimumSettings,
    PinnedCellLabeler,
    family_summary,
    optimum_table,
)
from energy_ie_llm.analysis.serving_optimum.verdict import (
    SERVING_VERDICTS,
    EnergyOnlyVerdictRule,
    ServingVerdictRule,
)

# Bump on behaviour changes of this package: the workflow passes it as a param (rerun trigger).
SERVING_OPTIMUM_SCHEMA_VERSION = 1

__all__ = [
    "BestSubsetRule",
    "CELL_COLUMNS",
    "EnergyOnlyVerdictRule",
    "SERVING_VERDICTS",
    "ServingVerdictRule",
    "OptimumFacts",
    "OptimumSettings",
    "PinnedCellLabeler",
    "SERVING_OPTIMUM_SCHEMA_VERSION",
    "ServingOptimumFigure",
    "SubsetMembership",
    "VerdictGridFigure",
    "WelchGuptaSubset",
    "family_summary",
    "optimum_table",
]
