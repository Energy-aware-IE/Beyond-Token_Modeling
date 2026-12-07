"""Column names of the per-run energy table that every energy analysis reads."""

from energy_ie_llm.aggregation.schema import ENERGY_COLUMN
from energy_ie_llm.analysis.run_inputs import RUN_ID_COLUMN

# Idle (static) power of the run, summed over its GPUs like the corrected energy.
P_IDLE_COLUMN = "p_idle_w"
# Prompt-averaged active-window duration ``T`` (``latency_corrected``), seconds.
DURATION_COLUMN = "duration_s"
# ``E_dyn = E - P_idle_run * T``, the record's prompt-averaged dynamic energy (J).
DYNAMIC_ENERGY_COLUMN = "energy_dynamic_j"
# The run's GPUs as sorted UUIDs joined by ``+``, and how many there are.
GPU_KEY_COLUMN = "gpu_key"
N_GPUS_COLUMN = "n_gpus"
# ``P_static_ref`` of the run: the universal per-GPU reference times the run's GPU count (W).
P_STATIC_REF_COLUMN = "p_static_ref_w"
# Device-corrected energy ``E_norm = E_dyn + P_static_ref * T`` (J).
ENERGY_NORM_COLUMN = "energy_norm"
# Per-(run, GPU) idle-power readings.
UUID_COLUMN = "uuid"
GPU_POWER_COLUMN = "p_gpu_w"

__all__ = [
    "DURATION_COLUMN",
    "DYNAMIC_ENERGY_COLUMN",
    "ENERGY_COLUMN",
    "ENERGY_NORM_COLUMN",
    "GPU_KEY_COLUMN",
    "GPU_POWER_COLUMN",
    "N_GPUS_COLUMN",
    "P_IDLE_COLUMN",
    "P_STATIC_REF_COLUMN",
    "RUN_ID_COLUMN",
    "UUID_COLUMN",
]
