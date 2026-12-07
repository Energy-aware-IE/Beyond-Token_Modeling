"""Per-run inputs shared by the analyses: the run-table row of every run joined with its ``run_id`` and anomaly class.

The prompt-averaged run table has no run identifier, while the anomaly table and the
idle-power JSONs are keyed by ``run_id``. The bridge is the study design of the run
records (``StudyReader.design``), which yields the run table's design columns per
``run_id``; together with the repetition index they identify one run-table row.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import pandas as pd

from energy_ie_llm.aggregation.reader import StudyReader
from energy_ie_llm.aggregation.schema import NODE_COLUMN, REPETITION_COLUMN
from energy_ie_llm.workflow.aggregate_results import (
    KeyValueDoneMarkerReader,
    missing_done_policy,
    read_run_records,
)

RUN_ID_COLUMN = "run_id"
# Anomaly-table columns carried into the per-run table.
ANOMALY_COLUMNS = (
    "anomaly_class",
    "edge_undercount",
    "host_slowdown",
    "energy_outlier",
    "energy_z",
    "node",
)


def run_designs(manifest: Path, run_ids: Collection[str]) -> pd.DataFrame:
    """Return ``run_id``, the run-table design columns and the repetition of the given finished runs.

    The design is derived over exactly ``run_ids`` (the run set the workflow fixed at parse
    time), so a run finishing while the analysis is queued cannot change the varied columns
    or the row count.
    """
    runs = read_run_records(manifest, KeyValueDoneMarkerReader(), missing_done_policy("warn"))
    chosen = [run for run in runs if run.run_id in run_ids]
    assert len(chosen) == len(run_ids), (
        f"{len(run_ids) - len(chosen)} expected runs are not finished in {manifest}"
    )
    design = StudyReader().design({run.run_id: run for run in chosen})
    rows = [
        {
            RUN_ID_COLUMN: run.run_id,
            **design.rows[run.run_id],
            REPETITION_COLUMN: int(run.repetition_index),
        }
        for run in chosen
    ]
    return pd.DataFrame(rows)


def join_anomalies(
    designs: pd.DataFrame, run_table: pd.DataFrame, anomalies: pd.DataFrame
) -> pd.DataFrame:
    """Join the run table with ``run_id`` and the anomaly classes, one row per run.

    Every join must be one-to-one and complete: a run missing from any source, or two
    sources disagreeing on its node, fails instead of silently dropping the run.

    Args:
        designs: :func:`run_designs` output.
        run_table: Prompt-averaged study table (``read_study_table``).
        anomalies: ``classify-anomalies`` output.

    Returns:
        The run table with ``run_id`` and the anomaly columns added.
    """
    keys = [column for column in designs.columns if column != RUN_ID_COLUMN]
    missing = sorted(set(keys) - set(run_table.columns))
    assert not missing, f"run table lacks design columns {missing}"
    assert len(designs) == len(run_table), (
        f"{len(designs)} finished runs but {len(run_table)} run-table rows"
    )
    frame = run_table.merge(designs, on=keys, how="left", validate="one_to_one")
    assert frame[RUN_ID_COLUMN].notna().all(), "run-table rows without a matching run record"
    anomaly = anomalies[[RUN_ID_COLUMN, *ANOMALY_COLUMNS]].rename(
        columns={NODE_COLUMN: "anomaly_node"}
    )
    frame = frame.merge(anomaly, on=RUN_ID_COLUMN, how="left", validate="one_to_one")
    assert frame["anomaly_class"].notna().all(), "runs without an anomaly class"
    # The run table reads the node from the inference manifest, the anomaly table from selected_gpus.json.
    mismatch = frame[frame[NODE_COLUMN].astype(str) != frame["anomaly_node"].astype(str)]
    assert mismatch.empty, f"node disagrees for runs {mismatch[RUN_ID_COLUMN].head().tolist()}"
    return frame.drop(columns="anomaly_node")
