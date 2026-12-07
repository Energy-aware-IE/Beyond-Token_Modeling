"""Interfaces for statistical aggregation strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.schema import MetricInterval, StatisticalSettings


class IntervalStrategy(ABC):
    """Interface for producing one interval branch."""

    @abstractmethod
    def interval(
        self,
        *,
        values: np.ndarray,
        metric: str,
        settings: StatisticalSettings,
    ) -> MetricInterval | None:
        """Return an interval branch for one metric."""


class MetricSummaryStrategy(ABC):
    """Interface for summarizing metric observations."""

    @abstractmethod
    def summarize(
        self,
        *,
        frame: pd.DataFrame,
        metric: str,
        settings: StatisticalSettings,
    ) -> dict[str, Any]:
        """Return nested branches for one metric."""


class PromptRealizationStrategy(ABC):
    """Interface for constructing repetition-level realizations."""

    @abstractmethod
    def realize(
        self,
        *,
        frame: pd.DataFrame,
        value_columns: list[str],
        group_columns: list[str],
    ) -> pd.DataFrame:
        """Return repetition-level realizations for one configuration."""


class RatioDerivationStrategy(ABC):
    """Interface for deriving aggregate ratios from component means."""

    @abstractmethod
    def derive(
        self,
        *,
        group_frame: pd.DataFrame,
        realization_frame: pd.DataFrame,
        metrics: Mapping[str, dict[str, Any]],
        settings: StatisticalSettings,
    ) -> dict[str, dict[str, Any]]:
        """Return derived ratio metric branches."""


class SerializationStrategy(ABC):
    """Interface for flattening nested aggregate records."""

    @abstractmethod
    def flatten(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Return a flat mapping suitable for TSV output."""


class MetricObservationProtocol(Protocol):
    """Structural interface for one aggregate input observation."""

    run: Any
    prompt_style: str
    metric_path: Any
    values: Mapping[str, float]

    def grouping_key(self) -> Mapping[str, Any]:
        """Return grouping dimensions for this observation."""


class StudyRunProtocol(Protocol):
    """Structural interface for one physical repetition as the study reader needs it."""

    run_id: str
    task: str
    languages: str
    split: str
    repetition_index: int
    format_mode: str
    artifacts_dir: Path
    axes: Mapping[str, str]
    params: Mapping[str, Any]
    kv_cache_format: str | None


class StudyObservationProtocol(Protocol):
    """Structural interface for one per-prompt observation as the study reader needs it."""

    run: StudyRunProtocol
    prompt_style: str
    metric_path: Path
    values: Mapping[str, float]


class NodeResolver(ABC):
    """Interface for recovering the compute node one repetition executed on."""

    @abstractmethod
    def resolve(self, run: StudyRunProtocol) -> str:
        """Return the node name recorded by one repetition."""


class StudyParameterView(ABC):
    """Interface for the study-facing flat parameter mapping of one repetition."""

    @abstractmethod
    def parameters(self, run: StudyRunProtocol) -> Mapping[str, Any]:
        """Return ``leaf name -> value`` for every scalar parameter a study can vary."""


class VariedParameterDetector(ABC):
    """Interface for deciding which parameters a study actually varied."""

    @abstractmethod
    def detect(self, parameters_by_task: Mapping[str, list[Mapping[str, Any]]]) -> tuple[str, ...]:
        """Return the sorted leaf names that count as factors of the study.

        Args:
            parameters_by_task: Flat parameter mappings of every repetition,
                grouped by task.
        """


class PromptReduction(ABC):
    """Interface for reducing per-prompt observation rows to table rows."""

    @property
    @abstractmethod
    def by_prompt(self) -> bool:
        """Whether the reduced table keeps one row per prompt style."""

    @abstractmethod
    def reduce(
        self,
        *,
        frame: pd.DataFrame,
        design_columns: list[str],
        metric_columns: list[str],
    ) -> pd.DataFrame:
        """Return the reduced table with exactly ``design_columns``, ``node``, and ``metric_columns``.

        Args:
            frame: One row per (repetition, prompt style) observation, carrying
                a ``_run_id`` provenance column in addition to the contract columns.
            design_columns: Columns that identify one output row.
            metric_columns: Numeric columns to carry (and, if reducing, average).
        """
