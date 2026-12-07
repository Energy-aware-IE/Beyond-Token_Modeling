"""Test-set bootstrap draws of F1 and energy ratios per sweep configuration.

For each task, every configuration gets ``n_boot`` draws. Draw ``bootstrap_i``
resamples the test units (documents / sentences) within each stratum
(language), with one draw shared by every configuration of the task, and
resamples the configuration's repetitions from a stream specific to it. Each
draw evaluates the pipeline's run-level metrics (``F1``,
``F1_per_kJ_corrected``): per stratum, macro-averaged
over strata, then averaged over prompts and the resampled repetitions.
Measured energy is not attributable to units and varies only through the
repetition resample. Specified in ``docs/bootstrap_test_set_uncertainty.md``.
"""

from energy_ie_llm.analysis.bootstrap.cli import main
from energy_ie_llm.analysis.bootstrap.estimation import ConfigEstimator, require_resample_support
from energy_ie_llm.analysis.bootstrap.layouts import EeLayout, MasakhaNerLayout, ReLayout, TaskLayout, XtremeNerLayout
from energy_ie_llm.analysis.bootstrap.loading import CachedConfigLoader, ConfigLoader, CountsCache
from energy_ie_llm.analysis.bootstrap.metrics import (
    DrawMetric,
    F1Metric,
    F1PerKilojouleMetric,
    JoulesPerTruePositiveMetric,
)
from energy_ie_llm.analysis.bootstrap.resampling import (
    ConfigRepetitionBootstrap,
    FixedRepetitions,
    RepetitionResampling,
    SharedStratifiedUnitBootstrap,
    UnitResampling,
)

__all__ = [
    "CachedConfigLoader",
    "ConfigEstimator",
    "ConfigLoader",
    "ConfigRepetitionBootstrap",
    "CountsCache",
    "DrawMetric",
    "EeLayout",
    "F1Metric",
    "F1PerKilojouleMetric",
    "FixedRepetitions",
    "JoulesPerTruePositiveMetric",
    "MasakhaNerLayout",
    "ReLayout",
    "RepetitionResampling",
    "SharedStratifiedUnitBootstrap",
    "TaskLayout",
    "UnitResampling",
    "XtremeNerLayout",
    "main",
    "require_resample_support",
]
