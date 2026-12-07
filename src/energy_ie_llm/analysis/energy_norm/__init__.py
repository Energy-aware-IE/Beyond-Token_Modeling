"""Device-corrected energy ``E_norm``, shared by every energy analysis of the workflow.

A run's corrected energy ``E`` contains its GPUs' idle draw over the active window ``T``;
that draw is mainly a property of the GPU the run landed on (README "Variance pilot (G1)"), so
runs of one configuration spread with the GPU lottery. "Static" means loaded-idle power (model
resident, no kernel running), not the CMOS leakage/switching split. The correction replaces the run's
own idle energy by that of one reference GPU:

    E_norm = E - P_idle_run * T + P_static_ref * T

The formula is fixed; only the estimate of ``P_static_ref`` is a strategy. ``P_idle_run`` is the run's loaded-idle power (:mod:`energy_ie_llm.analysis.idle_power`);
``P_static_ref`` is one per-GPU value for one GPU type, estimated once from the reference study (B0)
by a :class:`StaticPowerReference` strategy and stored as ``p_static_ref.json``
(:mod:`.reference`). Per study, :func:`energy_norm_table` joins the run table with its
anomaly classes, idle power, GPU identity and ``E_norm`` (:mod:`.table`); the energy
analyses (variance pilot, Pareto front, every contrast) read that table instead of joining the sources themselves.
See the README section "Device-corrected energy (E_norm)".
"""

from energy_ie_llm.analysis.energy_norm.columns import (
    DURATION_COLUMN,
    DYNAMIC_ENERGY_COLUMN,
    ENERGY_COLUMN,
    ENERGY_NORM_COLUMN,
    GPU_KEY_COLUMN,
    GPU_POWER_COLUMN,
    N_GPUS_COLUMN,
    P_IDLE_COLUMN,
    P_STATIC_REF_COLUMN,
    RUN_ID_COLUMN,
    UUID_COLUMN,
)
from energy_ie_llm.analysis.energy_norm.records import (
    GpuReading,
    IdleRecords,
    IdleRun,
    read_idle_record,
    read_idle_records,
)
from energy_ie_llm.analysis.energy_norm.reference import (
    P_STATIC_REF_SCHEMA_VERSION,
    MedianGpuReference,
    PStaticRef,
    StaticPowerReference,
    build_reference,
    estimate_reference,
    read_p_static_ref,
    write_p_static_ref,
)
from energy_ie_llm.analysis.energy_norm.table import (
    add_energy_norm,
    energy_norm_table,
    join_idle_records,
)

# Bump on any behaviour change of this package: the analysis workflow passes it as a rule
# param, since Snakemake tracks only the rule scripts, not src/.
ENERGY_NORM_SCHEMA_VERSION = 1

__all__ = [
    "DURATION_COLUMN",
    "DYNAMIC_ENERGY_COLUMN",
    "ENERGY_COLUMN",
    "ENERGY_NORM_COLUMN",
    "ENERGY_NORM_SCHEMA_VERSION",
    "GPU_KEY_COLUMN",
    "GPU_POWER_COLUMN",
    "GpuReading",
    "IdleRecords",
    "IdleRun",
    "MedianGpuReference",
    "N_GPUS_COLUMN",
    "P_IDLE_COLUMN",
    "P_STATIC_REF_COLUMN",
    "P_STATIC_REF_SCHEMA_VERSION",
    "PStaticRef",
    "RUN_ID_COLUMN",
    "StaticPowerReference",
    "UUID_COLUMN",
    "add_energy_norm",
    "build_reference",
    "energy_norm_table",
    "estimate_reference",
    "join_idle_records",
    "read_idle_record",
    "read_idle_records",
    "read_p_static_ref",
    "write_p_static_ref",
]
