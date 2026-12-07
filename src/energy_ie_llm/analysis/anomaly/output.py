"""Typed output row of the anomaly table and its CSV writer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.anomaly.cells import CellComparison
from energy_ie_llm.analysis.anomaly.classifier import AnomalyLabel, AnomalyThresholds
from energy_ie_llm.analysis.anomaly.telemetry import RunTelemetry

# Design columns a run can be pooled by for the energy z (``--pool-by``).
DESIGN_COLUMNS = ("task", "model", "quantization", "format", "kv_cache_format")


@dataclass(frozen=True)
class RunDesign:
    """Design columns identifying one repetition.

    Attributes:
        run_id: Manifest identifier of the repetition.
        logical_config_id: Identifier the repetitions of one configuration share (the cell).
        task: Benchmark task.
        model: Unquantized model key.
        quantization: ``scheme__algorithm__calibration_dataset`` or ``none``.
        format: Decoding format mode of the run.
        kv_cache_format: Study-facing KV-cache format.
        param_changed: Manifest ``param_changed`` (``GRID`` for a serving-grid cell).
        param_value: Manifest ``param_value``; for a grid cell the varied parameters.
        repetition: Repetition index inside the configuration.
    """

    run_id: str
    logical_config_id: str
    task: str
    model: str
    quantization: str
    format: str
    kv_cache_format: str
    param_changed: str
    param_value: str
    repetition: int

    def pool_key(self, columns: Sequence[str]) -> str:
        """Return the key of the group this run's residual scale is pooled over."""
        return "|".join(str(getattr(self, column)) for column in pool_columns(columns))


def pool_columns(columns: Sequence[str]) -> tuple[str, ...]:
    """Validate pooling columns against :data:`DESIGN_COLUMNS`."""
    unknown = [column for column in columns if column not in DESIGN_COLUMNS]
    assert columns, "pooling needs at least one column"
    assert not unknown, f"cannot pool by unknown columns {unknown}; choose from {DESIGN_COLUMNS}"
    return tuple(columns)


@dataclass(frozen=True)
class AnomalyRow:
    """One classified run: who it is, what it measured, how it compares, and its class.

    Attributes:
        design: Design columns of the repetition.
        telemetry: Run-level decomposition and edge evidence.
        comparison: Differences from the other repetitions of the cell.
        label: The anomaly decision.
    """

    design: RunDesign
    telemetry: RunTelemetry
    comparison: CellComparison
    label: AnomalyLabel

    def columns(self) -> dict[str, object]:
        """Flatten the row into the output table's columns."""
        telemetry = asdict(self.telemetry)
        telemetry["start"] = self.telemetry.start.isoformat(timespec="seconds")
        label = {
            "anomaly_class": str(self.label.anomaly_class),
            "edge_undercount": self.label.edge_undercount,
            "host_slowdown": self.label.host_slowdown,
            "energy_outlier": self.label.energy_outlier,
        }
        parts = (asdict(self.design), label, telemetry, asdict(self.comparison))
        # A shared field name would silently overwrite a column.
        assert sum(len(part) for part in parts) == len({name for part in parts for name in part}), (
            "output column names collide"
        )
        return {name: value for part in parts for name, value in part.items()}


def anomaly_frame(
    rows: Sequence[AnomalyRow], thresholds: AnomalyThresholds, settings: Mapping[str, str]
) -> pd.DataFrame:
    """Build the output frame, appending the thresholds and settings that produced it.

    Args:
        rows: Classified runs, in manifest order.
        thresholds: The decision thresholds of the pass.
        settings: Non-threshold choices of the pass (edge fill, pooling), echoed as columns.

    Returns:
        One row per run, with the rules carried alongside the results.
    """
    assert rows, "no classified runs to write"
    frame = pd.DataFrame([row.columns() for row in rows])
    assert frame["run_id"].is_unique, "a run was classified twice"
    echoed = {f"threshold_{name}": value for name, value in asdict(thresholds).items()} | dict(settings)
    echoed_frame = pd.DataFrame({name: [value] * len(frame) for name, value in echoed.items()}, index=frame.index)
    return pd.concat([frame, echoed_frame], axis=1)


def write_anomaly_table(
    rows: Sequence[AnomalyRow], thresholds: AnomalyThresholds, settings: Mapping[str, str], path: Path
) -> pd.DataFrame:
    """Write the anomaly table as CSV and return the frame that was written."""
    frame = anomaly_frame(rows, thresholds, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
