"""Typed payloads for statistical aggregation outputs and the study table contract."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import pandas as pd

DEFAULT_ALPHA = 0.10


@dataclass(frozen=True)
class StatisticalSettings:
    """Statistical assumptions attached to one materialized study task."""

    alpha: float = DEFAULT_ALPHA
    sd_caps: Mapping[str, float] = MappingProxyType({})

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> StatisticalSettings:
        """Build validated settings from a materialized run config mapping.

        Args:
            config: Optional ``statistics`` mapping from a run YAML.

        Returns:
            Validated statistical settings.
        """
        values = dict(config or {})
        alpha = float(values.get("alpha", DEFAULT_ALPHA))
        assert math.isfinite(alpha) and 0.0 < alpha < 1.0, "statistics.alpha must be in (0, 1)"
        raw_caps = values.get("sd_caps", {})
        assert isinstance(raw_caps, Mapping), "statistics.sd_caps must be a mapping"
        caps: dict[str, float] = {}
        for metric, value in raw_caps.items():
            assert isinstance(metric, str) and metric, "statistics.sd_caps keys must be non-empty metric names"
            assert not any(char in metric for char in "*?[]"), (
                "statistics.sd_caps keys must be exact metric names, not patterns"
            )
            cap = float(value)
            assert math.isfinite(cap) and cap >= 0.0, f"statistics.sd_caps.{metric} must be finite and >= 0"
            caps[metric] = cap
        return cls(alpha=alpha, sd_caps=MappingProxyType(caps))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {"alpha": self.alpha, "sd_caps": dict(self.sd_caps)}


@dataclass(frozen=True)
class MetricInterval:
    """One interval branch for a metric."""

    mean: float
    alpha: float
    lower: float
    upper: float
    sd: float
    n: int
    method: str

    def to_dict(self) -> dict[str, float | int | str]:
        """Return a JSON-serializable mapping."""
        return {
            "mean": self.mean,
            "alpha": self.alpha,
            "lower": self.lower,
            "upper": self.upper,
            "sd": self.sd,
            "n": self.n,
            "method": self.method,
        }


@dataclass(frozen=True)
class PromptRepetitionSummary:
    """Descriptive prompt/repetition branch for multi-prompt studies."""

    mean: float
    prompt_sd: float
    repetition_sd: float

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable mapping."""
        return {
            "mean": self.mean,
            "prompt_sd": self.prompt_sd,
            "repetition_sd": self.repetition_sd,
        }


MetricBranches = dict[str, dict[str, Any]]


# Column contract of the study table produced by ``aggregation.reader``.
TASK_COLUMN = "task"
MODEL_COLUMN = "model"
QUANTIZATION_COLUMN = "quantization"
FORMAT_COLUMN = "format"
REPETITION_COLUMN = "repetition"
PROMPT_COLUMN = "prompt"
NODE_COLUMN = "node"
F1_COLUMN = "F1"
ENERGY_COLUMN = "energy_corrected"
J_PER_TP_COLUMN = "J_per_TP_corrected"
FIXED_DESIGN_COLUMNS = (TASK_COLUMN, MODEL_COLUMN, QUANTIZATION_COLUMN, FORMAT_COLUMN)
FIXED_METRIC_COLUMNS = (ENERGY_COLUMN, F1_COLUMN, J_PER_TP_COLUMN)
RESERVED_COLUMNS = frozenset(
    {*FIXED_DESIGN_COLUMNS, REPETITION_COLUMN, PROMPT_COLUMN, NODE_COLUMN, *FIXED_METRIC_COLUMNS}
)


@dataclass(frozen=True)
class TableSpec:
    """What a study table should contain beyond the always-present columns.

    Attributes:
        by_prompt: Keep one row per prompt style (adds the ``prompt`` column)
            instead of averaging prompt styles within each repetition.
        metrics: Additional metric names read verbatim from every
            ``mean_metrics_prompt*.json`` file.
    """

    by_prompt: bool = False
    metrics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject metric requests that would collide with or duplicate fixed columns."""
        assert all(isinstance(name, str) and name for name in self.metrics), "metric names must be non-empty strings"
        assert len(set(self.metrics)) == len(self.metrics), f"duplicate metric requests: {list(self.metrics)}"
        reserved = sorted(set(self.metrics) & RESERVED_COLUMNS)
        assert not reserved, f"metrics {reserved} are always present and must not be requested"


def design_columns_for(varied_parameters: tuple[str, ...], by_prompt: bool) -> tuple[str, ...]:
    """Return the ordered columns that identify one study table row.

    Args:
        varied_parameters: Leaf names of the parameters the study varied.
        by_prompt: Whether rows are per prompt style rather than per repetition.

    Returns:
        Fixed design columns, varied parameters, repetition, and optionally prompt.
    """
    prompt = (PROMPT_COLUMN,) if by_prompt else ()
    return (*FIXED_DESIGN_COLUMNS, *varied_parameters, REPETITION_COLUMN, *prompt)


@dataclass(frozen=True)
class StudyDesign:
    """Design values of every repetition: the fixed columns plus the varied parameters.

    Attributes:
        varied_parameters: Leaf parameter names that take more than one value
            inside at least one task.
        rows: ``run_id -> {column: value}`` over ``columns``, in column order.
    """

    varied_parameters: tuple[str, ...]
    rows: Mapping[str, Mapping[str, Any]]

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the fixed design columns followed by the varied parameters."""
        return (*FIXED_DESIGN_COLUMNS, *self.varied_parameters)

    def __post_init__(self) -> None:
        """Verify every row carries exactly the design columns in order."""
        for run_id, row in self.rows.items():
            assert tuple(row) == self.columns, f"design row of {run_id} has columns {tuple(row)}, expected {self.columns}"


@dataclass(frozen=True)
class StudyTable:
    """One analysis-ready table of a study plus the column roles inside it.

    Attributes:
        frame: Flat table, one row per repetition (or per repetition and prompt).
        varied_parameters: Leaf parameter names that take more than one value
            inside at least one task; each is a column of ``frame``.
        metric_columns: Metric columns, fixed ones first, then requested extras.
        by_prompt: Whether ``frame`` carries the ``prompt`` column.
    """

    frame: pd.DataFrame
    varied_parameters: tuple[str, ...]
    metric_columns: tuple[str, ...]
    by_prompt: bool

    @property
    def design_columns(self) -> tuple[str, ...]:
        """Return the columns that identify one row: factors, repetition, and prompt."""
        return design_columns_for(self.varied_parameters, self.by_prompt)

    def __post_init__(self) -> None:
        """Verify the frame carries exactly the contract columns in order."""
        expected = [*self.design_columns, NODE_COLUMN, *self.metric_columns]
        assert list(self.frame.columns) == expected, (
            f"study table columns {list(self.frame.columns)} differ from contract {expected}"
        )
