"""The per-run energy table of one study: run table, anomaly class, idle power, GPU identity, ``E_norm``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_norm.columns import (
    DURATION_COLUMN,
    DYNAMIC_ENERGY_COLUMN,
    ENERGY_COLUMN,
    ENERGY_NORM_COLUMN,
    GPU_KEY_COLUMN,
    N_GPUS_COLUMN,
    P_IDLE_COLUMN,
    P_STATIC_REF_COLUMN,
    RUN_ID_COLUMN,
    UUID_COLUMN,
)
from energy_ie_llm.analysis.energy_norm.records import RECORD_ENERGY_COLUMN, IdleRecords
from energy_ie_llm.analysis.energy_norm.reference import PStaticRef
from energy_ie_llm.analysis.run_inputs import join_anomalies

# Relative tolerance of the consistency checks between idle-power records and the run table.
RTOL = 1e-6


def gpu_identity(gpus: pd.DataFrame) -> pd.DataFrame:
    """Return per run its GPUs as one sorted ``+``-joined UUID key and their count."""
    run_gpus = gpus.groupby(RUN_ID_COLUMN)[UUID_COLUMN]
    identity = pd.DataFrame(
        {
            GPU_KEY_COLUMN: run_gpus.agg(lambda uuids: "+".join(sorted(uuids))),
            N_GPUS_COLUMN: run_gpus.size(),
        }
    )
    return identity.reset_index()


def assert_only_key_shared(left: pd.DataFrame, right: pd.DataFrame, what: str) -> None:
    """Fail when a merge would suffix columns (``_x``/``_y``) instead of joining on ``run_id`` only."""
    shared = sorted(set(left.columns) & set(right.columns) - {RUN_ID_COLUMN})
    assert not shared, f"the run table already has {what} columns {shared}"


def join_idle_records(runs: pd.DataFrame, records: IdleRecords) -> pd.DataFrame:
    """Add idle power, duration, dynamic energy and GPU identity to a per-run table.

    The record and the run table describe the same prompt-averaged window, so the record's
    energy must equal the table's; the dynamic energy must be ``E - P_idle T``.
    """
    identity = gpu_identity(records.gpus)
    assert_only_key_shared(runs, records.runs, "idle-record")
    assert_only_key_shared(runs, identity, "GPU-identity")
    frame = runs.merge(records.runs, on=RUN_ID_COLUMN, how="left", validate="one_to_one")
    assert frame[DURATION_COLUMN].notna().all(), "runs without an idle-power record"
    assert np.allclose(frame[RECORD_ENERGY_COLUMN], frame[ENERGY_COLUMN], rtol=RTOL), (
        "record energy differs from the run table"
    )
    assert np.allclose(
        frame[DYNAMIC_ENERGY_COLUMN],
        frame[ENERGY_COLUMN] - frame[P_IDLE_COLUMN] * frame[DURATION_COLUMN],
        rtol=RTOL,
    ), "dynamic energy is not E - P_idle T"
    assert (frame[DYNAMIC_ENERGY_COLUMN] > 0).all(), "idle energy exceeds a run's energy"
    frame = frame.merge(identity, on=RUN_ID_COLUMN, how="left", validate="one_to_one")
    assert frame[N_GPUS_COLUMN].notna().all(), "runs without GPU readings"
    return frame.drop(columns=RECORD_ENERGY_COLUMN)


def add_energy_norm(frame: pd.DataFrame, reference: PStaticRef) -> pd.DataFrame:
    """Add ``P_static_ref`` (times the run's GPU count) and ``E_norm = E_dyn + P_static_ref T``.

    The formula is fixed by design; only how ``P_static_ref`` is estimated is a strategy. It is
    valid because ``P_idle_run`` is the sum of the run's per-GPU readings (``IdleRecords`` asserts it).
    """
    p_static_ref = reference.p_static_ref_gpu_w * frame[N_GPUS_COLUMN].astype(float)
    energy_norm = frame[DYNAMIC_ENERGY_COLUMN] + p_static_ref * frame[DURATION_COLUMN]
    assert np.isfinite(energy_norm).all() and (energy_norm > 0).all(), (
        "E_norm must be finite and positive"
    )
    return frame.assign(**{P_STATIC_REF_COLUMN: p_static_ref, ENERGY_NORM_COLUMN: energy_norm})


def energy_norm_table(
    designs: pd.DataFrame,
    run_table: pd.DataFrame,
    anomalies: pd.DataFrame,
    records: IdleRecords,
    reference: PStaticRef,
) -> pd.DataFrame:
    """Build the per-run energy table of one study.

    Args:
        designs: :func:`~energy_ie_llm.analysis.run_inputs.run_designs` output.
        run_table: Prompt-averaged study table (``read_study_table``).
        anomalies: ``classify-anomalies`` output.
        records: Every ``idle_power.json`` of the study.
        reference: The workflow's ``P_static_ref``.

    Returns:
        The run table with ``run_id``, the anomaly columns, ``p_idle_w``, ``duration_s``,
        ``energy_dynamic_j``, ``gpu_key``, ``n_gpus``, ``p_static_ref_w`` and ``energy_norm``.
    """
    frame = join_idle_records(join_anomalies(designs, run_table, anomalies), records)
    return add_energy_norm(frame, reference)
