"""Idle (static) GPU power of completed runs and the dynamic part of their corrected energy.

``P_idle`` is the median GPU power over the idle gaps around a run's request groups,
with the model loaded and the KV cache allocated; ``E_dyn = energy_corrected -
P_idle * latency_corrected`` per prompt style. See the README section "Idle power and
dynamic energy".
"""

from energy_ie_llm.analysis.idle_power.dynamic import (
    PromptDynamicEnergy,
    PromptEnergy,
    read_prompt_energies,
    split_energy,
)
from energy_ie_llm.analysis.idle_power.estimator import (
    GpuIdlePower,
    IdlePowerEstimator,
    MedianIdlePowerEstimator,
    read_gpu_samples,
    samples_within,
)
from energy_ie_llm.analysis.idle_power.run import (
    IdlePowerAnalyzer,
    RunIdlePower,
    build_analyzer,
    write_run_idle_power,
)
from energy_ie_llm.analysis.idle_power.windows import (
    GapsBetweenGroupsSelector,
    IdleWindow,
    IdleWindowSelector,
    merge_busy_intervals,
)

__all__ = [
    "GapsBetweenGroupsSelector",
    "GpuIdlePower",
    "IdlePowerAnalyzer",
    "IdlePowerEstimator",
    "IdleWindow",
    "IdleWindowSelector",
    "MedianIdlePowerEstimator",
    "PromptDynamicEnergy",
    "PromptEnergy",
    "RunIdlePower",
    "build_analyzer",
    "merge_busy_intervals",
    "read_gpu_samples",
    "read_prompt_energies",
    "samples_within",
    "split_energy",
    "write_run_idle_power",
]
