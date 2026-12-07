"""Draws table and sidecar outputs of the test-set bootstrap."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.schema import MODEL_COLUMN
from energy_ie_llm.analysis.bootstrap.schema import BOOTSTRAP_COLUMN, BootstrapSettings, ConfigResult

OVERVIEW_METRICS = ("F1", "F1_per_kJ_corrected")


def draws_frame(
    results: list[ConfigResult], design: Mapping[str, Mapping[str, Any]], columns: tuple[str, ...]
) -> pd.DataFrame:
    """Long table: design columns, ``bootstrap_i`` and one column per metric (categorical design strings)."""
    frames = []
    for result in results:
        n_boot = len(next(iter(result.draws.values())))
        frame = pd.DataFrame({BOOTSTRAP_COLUMN: np.arange(n_boot, dtype=np.int32), **result.draws})
        for column in reversed(columns):
            frame.insert(0, column, design[result.logical_config_id][column])
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    strings = [c for c in columns if table[c].dtype == object]
    return table.astype({c: "category" for c in strings})


def summary_rows(result: ConfigResult, design_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Sidecar rows: one per metric."""
    return [dict(design_row) | asdict(s) for s in result.summaries]


def stratum_rows(result: ConfigResult, design_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Sidecar rows: one per stratum (F1 only)."""
    return [dict(design_row) | {"stratum": s.stratum, "n_units": s.n_units} | asdict(s.summary) for s in result.stratum_f1]


def write_tsv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write rows to a TSV file, asserting a uniform column set."""
    columns = list(rows[0])
    assert all(list(r) == columns for r in rows), f"inconsistent columns in {path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def overview(summary: pd.DataFrame) -> pd.DataFrame:
    """Per model and metric: median estimate, relative crossed SE and repetition variance share."""
    main = summary[summary.metric.isin(OVERVIEW_METRICS)].assign(rel_se=lambda f: f.se_total / f.estimate)
    return main.groupby([MODEL_COLUMN, "metric"]).agg(
        estimate=("estimate", "median"), rel_se=("rel_se", "median"), rep_share=("rep_var_share", "median")
    )


def write_settings(task: str, settings: BootstrapSettings, output_dir: Path) -> Path:
    """Write the settings the draws were produced with as ``<task>_bootstrap_settings.json`` (atomically)."""
    path = output_dir / f"{task}_bootstrap_settings.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(asdict(settings), sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def write_task_outputs(
    task: str,
    results: list[ConfigResult],
    design: Mapping[str, Mapping[str, Any]],
    columns: tuple[str, ...],
    output_dir: Path,
) -> pd.DataFrame:
    """Write the draws Parquet file and both sidecar TSVs of one task; return the overview."""
    output_dir.mkdir(parents=True, exist_ok=True)
    draws_frame(results, design, columns).to_parquet(output_dir / f"{task}_bootstrap_draws.parquet", index=False)
    summary = [row for r in results for row in summary_rows(r, design[r.logical_config_id])]
    write_tsv(summary, output_dir / f"{task}_bootstrap_summary.tsv")
    strata = [row for r in results for row in stratum_rows(r, design[r.logical_config_id])]
    write_tsv(strata, output_dir / f"{task}_bootstrap_f1_by_stratum.tsv")
    return overview(pd.DataFrame(summary))
