"""Effect of one factor per output format and its format interaction (energy and F1 per (task, model, format)).

The engine behind the B0 KV-effect analysis (factor ``kv_cache_format``: FP8 against BF16 KV) and
the Q3 format x quantization analysis (factor ``weights``: every quantized scheme against BF16
weights): each treatment level is contrasted with the factor's reference level within every
(task, model, output format) cell pair, for the device-corrected energy (ratio of geometric means
in %) and F1 (paired units-only test-set bootstrap, pp), and the format dependence of each effect
is the four-cell interaction contrast against a reference format. Familywise intervals per
question and per ``FamilyScope`` (``analysis``); the long tables' rows and the facts read back
from them are in ``schema``.
"""

from energy_ie_llm.analysis.factor_effect.analysis import (
    EFFECT_COEFFICIENTS,
    ENERGY_KEY,
    INTERACTION_COEFFICIENTS,
    FactorContrast,
    Family,
    FamilyScope,
    FormatEffectAnalysis,
    assert_one_cell_per_key,
    cell_counts,
    kept_energy_counts,
    summarise,
)
from energy_ie_llm.analysis.factor_effect.schema import (
    BLOCK_COLUMNS,
    EFFECT_KEYS,
    INTERACTION_FAMILY,
    INTERACTION_KEYS,
    MDE_POWER,
    METRIC_COLUMN,
    REFERENCE_FORMAT_COLUMN,
    SPLIT_COLUMNS,
    ContrastRow,
    FamilywiseLevel,
    InteractionRow,
    designed_intervals,
    family_level,
)

# Bump on behaviour changes of this package: the workflow passes it as a param (rerun trigger).
# 1: engine moved out of kv_effect (several treatment levels, any factor column; interaction columns
# effect_format / effect_reference_format, formerly kv_effect_format / kv_effect_reference_format).
# 2: family_split (one family per treatment level and/or metric) and its table column. 3: p_value column.
FACTOR_EFFECT_SCHEMA_VERSION = 3

__all__ = [
    "BLOCK_COLUMNS",
    "EFFECT_COEFFICIENTS",
    "EFFECT_KEYS",
    "ENERGY_KEY",
    "FACTOR_EFFECT_SCHEMA_VERSION",
    "INTERACTION_COEFFICIENTS",
    "INTERACTION_FAMILY",
    "INTERACTION_KEYS",
    "MDE_POWER",
    "METRIC_COLUMN",
    "REFERENCE_FORMAT_COLUMN",
    "SPLIT_COLUMNS",
    "ContrastRow",
    "FactorContrast",
    "Family",
    "FamilyScope",
    "FamilywiseLevel",
    "FormatEffectAnalysis",
    "InteractionRow",
    "assert_one_cell_per_key",
    "cell_counts",
    "designed_intervals",
    "family_level",
    "kept_energy_counts",
    "summarise",
]
