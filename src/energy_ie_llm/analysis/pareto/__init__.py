"""Bootstrap Pareto front of energy vs F1 across models and quantization schemes.

Units (task x model x quantization scheme x format x KV of a selected design slice) are
resampled jointly, and the front is computed for each configured grouping (e.g. per task,
and per task and model) on the same draws: F1 by the shared test-set bootstrap draws (same document indices for every
configuration), energy by resampling each unit's runs with replacement and averaging.
The front is computed in every iteration; each unit's *front frequency* is the share of
iterations it is non-dominated. See the README section "Bootstrap Pareto front".

The F1 draws come from a tag that also resamples repetitions, not from the units-only draws of the
shared paired-F1 rule (``energy_ie_llm.analysis.paired_contrast``): each iteration needs one joint
draw of every unit, not an interval of a pairwise difference.
"""

from energy_ie_llm.analysis.pareto.caption import front_caption, task_sources_sentence
from energy_ie_llm.analysis.pareto.front import FrontDefinition, StrictParetoFront
from energy_ie_llm.analysis.pareto.frontier import (
    BootstrapFrontier,
    FrontierTables,
    GroupDraws,
    frequency_column,
)
from energy_ie_llm.analysis.pareto.ranking import top_k
from energy_ie_llm.analysis.pareto.resampling import EnergyResampling, RepetitionMeanBootstrap
from energy_ie_llm.analysis.pareto.schema import Interval, UnitKey, UnitSample
from energy_ie_llm.analysis.pareto.units import (
    FirstSegmentScheme,
    SchemeNaming,
    UnitBuilder,
    UnitSource,
    assert_shared_test_set,
    logical_config_ids,
)

# Bump on any behaviour change of this package: the analysis workflow passes it as a rule
# param, since Snakemake tracks only the rule scripts, not src/.
# 11: sources are [{study, tasks, where}] entries (a study contributes some tasks); figure captions.
PARETO_SCHEMA_VERSION = 11

__all__ = [
    "PARETO_SCHEMA_VERSION",
    "front_caption",
    "task_sources_sentence",
    "BootstrapFrontier",
    "EnergyResampling",
    "FirstSegmentScheme",
    "FrontDefinition",
    "FrontierTables",
    "GroupDraws",
    "Interval",
    "RepetitionMeanBootstrap",
    "SchemeNaming",
    "StrictParetoFront",
    "UnitBuilder",
    "UnitKey",
    "UnitSample",
    "UnitSource",
    "assert_shared_test_set",
    "frequency_column",
    "logical_config_ids",
    "top_k",
]
