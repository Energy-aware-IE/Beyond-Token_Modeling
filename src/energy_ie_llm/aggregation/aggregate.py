"""High-level statistical aggregation strategy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.interfaces import (
    MetricObservationProtocol,
    MetricSummaryStrategy,
    PromptRealizationStrategy,
    RatioDerivationStrategy,
    SerializationStrategy,
)
from energy_ie_llm.aggregation.legacy import prompt_repetition_summary
from energy_ie_llm.aggregation.ratios import (
    CORRECTED_RATIO_NAMES,
    TASK_F1_METRICS,
    ratio_interval,
    ratio_specs_for_task,
)
from energy_ie_llm.aggregation.schema import MetricInterval, StatisticalSettings
from energy_ie_llm.aggregation.statistics import (
    chebyshev_interval,
    finite_values,
    sample_sd,
    student_t_interval,
)

GROUP_COLUMNS = (
    "task",
    "model",
    "languages",
    "split",
    "param_changed",
    "param_value",
    "format_mode",
)


@dataclass(frozen=True)
class PromptAveragedMetricSummary(MetricSummaryStrategy):
    """Summarize one metric from prompt-averaged repetition realizations."""

    def summarize(
        self,
        *,
        frame: pd.DataFrame,
        metric: str,
        settings: StatisticalSettings,
    ) -> dict[str, Any]:
        """Return nested branches for one metric.

        Args:
            frame: Observations for one logical configuration.
            metric: Metric column to summarize.
            settings: Statistical settings for this configuration.

        Returns:
            Nested metric branches.
        """
        values = finite_values(frame[metric].to_numpy(dtype=float))
        assert values.size > 0, f"{metric} has no finite observations"
        branches: dict[str, Any] = {}
        primary = primary_interval(values, metric, settings, settings.alpha)
        if primary is not None:
            branches["t_cheb"] = primary.to_dict()
        secondary = secondary_interval(values, metric, str(frame["task"].iloc[0]), settings.alpha)
        if secondary is not None:
            branches["t_t"] = secondary.to_dict()
        return branches


@dataclass(frozen=True)
class PromptAveragedRealization(PromptRealizationStrategy):
    """Build repetition-level realizations by averaging prompt observations."""

    def realize(
        self,
        *,
        frame: pd.DataFrame,
        value_columns: list[str],
        group_columns: list[str],
    ) -> pd.DataFrame:
        """Return one prompt-averaged row per physical repetition."""
        return prompt_averaged_realizations(frame, value_columns, group_columns)


@dataclass(frozen=True)
class CorrectedRatioDerivation(RatioDerivationStrategy):
    """Derive known corrected ratios from prompt-averaged components."""

    def derive(
        self,
        *,
        group_frame: pd.DataFrame,
        realization_frame: pd.DataFrame,
        metrics: Mapping[str, dict[str, Any]],
        settings: StatisticalSettings,
    ) -> dict[str, dict[str, Any]]:
        """Return corrected ratio branches for one logical configuration."""
        return derived_ratios_for_group(group_frame, realization_frame, metrics, settings)


@dataclass(frozen=True)
class NestedMetricSerialization(SerializationStrategy):
    """Flatten nested aggregate records for tabular output."""

    def flatten(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Return a deterministic dotted-key mapping.

        Args:
            record: Nested aggregate record.

        Returns:
            Flat mapping suitable for TSV output.
        """
        flat: dict[str, Any] = {}
        flatten_mapping("", record, flat)
        return flat


@dataclass(frozen=True)
class PromptAveragedStatisticalAggregation:
    """Aggregate prompt means over physical repetitions into nested records."""

    summary_strategy: MetricSummaryStrategy = field(default_factory=PromptAveragedMetricSummary)
    realization_strategy: PromptRealizationStrategy = field(default_factory=PromptAveragedRealization)
    ratio_derivation_strategy: RatioDerivationStrategy = field(default_factory=CorrectedRatioDerivation)

    def aggregate(self, observations: list[MetricObservationProtocol]) -> pd.DataFrame:
        """Aggregate observations into one nested row per logical configuration.

        Args:
            observations: Objects with ``run``, ``prompt_style``, ``metric_path``,
                and numeric ``values`` attributes.

        Returns:
            DataFrame whose rows contain nested ``configuration``, ``counts``,
            ``statistical_settings``, and ``metrics`` mappings.
        """
        long_df = observations_to_frame(observations)
        value_columns = numeric_metric_columns(long_df)
        assert value_columns, "none of the configured metrics were found in observations"
        group_columns = group_columns_for(long_df)
        rows: list[dict[str, Any]] = []
        for group_values, group_df in long_df.groupby(group_columns, dropna=False):
            configuration = dict(zip(group_columns, force_tuple(group_values), strict=True))
            settings = settings_for_group(group_df)
            realization_df = self.realization_strategy.realize(
                frame=group_df,
                value_columns=value_columns,
                group_columns=group_columns,
            )
            metrics = self._metrics_for_group(group_df, realization_df, value_columns, settings)
            metrics.update(
                self.ratio_derivation_strategy.derive(
                    group_frame=group_df,
                    realization_frame=realization_df,
                    metrics=metrics,
                    settings=settings,
                )
            )
            rows.append(
                {
                    "configuration": configuration,
                    "counts": counts_for_group(group_df),
                    "statistical_settings": settings.to_dict(),
                    "metrics": metrics,
                    "repetitions": repetitions_for_group(group_df),
                }
            )
        assert rows, "aggregation produced no rows"
        return sorted_frame(rows)

    def _metrics_for_group(
        self,
        group_df: pd.DataFrame,
        realization_df: pd.DataFrame,
        value_columns: list[str],
        settings: StatisticalSettings,
    ) -> dict[str, dict[str, Any]]:
        """Return summaries for directly observed numeric metrics."""
        task = str(group_df["task"].iloc[0])
        require_core_metrics(task, value_columns)
        require_exact_caps(value_columns, settings)
        metrics: dict[str, dict[str, Any]] = {}
        for metric in value_columns:
            if metric not in realization_df or finite_values(realization_df[metric].to_numpy(dtype=float)).size == 0:
                continue
            summary = self.summary_strategy.summarize(
                frame=realization_df,
                metric=metric,
                settings=settings,
            )
            prompt_summary = prompt_repetition_summary(group_df, metric)
            if prompt_summary is not None:
                summary["prompt_repetition"] = prompt_summary.to_dict()
            if not summary:
                point = point_branch(realization_df[metric].to_numpy(dtype=float))
                if point is not None:
                    summary["point"] = point
            if summary:
                metrics[metric] = summary
        return metrics


StatisticalAggregation = PromptAveragedStatisticalAggregation


def primary_interval(
    values: np.ndarray,
    metric: str,
    settings: StatisticalSettings,
    alpha: float,
) -> MetricInterval | None:
    """Return the primary branch interval for one metric."""
    if is_energy_metric(metric) or is_runtime_metric(metric):
        return student_t_interval(values, metric, alpha)
    if metric in settings.sd_caps:
        return chebyshev_interval(values, metric, alpha, settings.sd_caps[metric])
    if metric in CORRECTED_RATIO_NAMES:
        return student_t_interval(values, metric, alpha)
    return None


def secondary_interval(values: np.ndarray, metric: str, task: str, alpha: float) -> MetricInterval | None:
    """Return the secondary Student-t branch for supported metrics."""
    if not is_energy_metric(metric) and not is_runtime_metric(metric) and metric != TASK_F1_METRICS.get(task):
        return None
    return student_t_interval(values, metric, alpha)


def derived_ratios_for_group(
    group_df: pd.DataFrame,
    realization_df: pd.DataFrame,
    metrics: Mapping[str, dict[str, Any]],
    settings: StatisticalSettings,
) -> dict[str, dict[str, Any]]:
    """Return ratio-of-means metrics for known efficiency ratios."""
    assert metrics is not None, "direct metrics must be computed before derived ratios"
    task = str(group_df["task"].iloc[0])
    derived: dict[str, dict[str, Any]] = {}
    component_means = {
        metric: float(finite_values(realization_df[metric].to_numpy(dtype=float)).mean())
        for metric in numeric_metric_columns(realization_df)
        if finite_values(realization_df[metric].to_numpy(dtype=float)).size > 0
    }
    for spec in ratio_specs_for_task(task):
        if spec.metric in metrics:
            continue
        mean = spec.mean(component_means)
        if mean is None:
            continue
        branches: dict[str, Any] = {}
        legacy = ratio_prompt_repetition_summary(group_df, realization_df, spec)
        if legacy is not None:
            branches["prompt_repetition"] = legacy
        primary = derived_ratio_interval(realization_df, spec.numerator, spec.denominator, settings, "t_cheb")
        if primary is not None:
            interval = ratio_interval(spec, primary[0], primary[1])
            if interval is not None:
                branches["t_cheb"] = interval.to_dict()
        if is_f1_energy_ratio(spec):
            secondary = derived_ratio_interval(realization_df, spec.numerator, spec.denominator, settings, "t_t")
            if secondary is not None:
                interval = ratio_interval(spec, secondary[0], secondary[1])
                if interval is not None:
                    branches["t_t"] = interval.to_dict()
        if not branches:
            point = ratio_point_branch(realization_df, spec)
            if point is not None:
                branches["point"] = point
        if branches:
            derived[spec.metric] = branches
    return derived


def point_branch(values: np.ndarray) -> dict[str, float | int | str] | None:
    """Return a mean-only branch for exactly one finite realization.

    Args:
        values: Candidate metric values.

    Returns:
        Point branch payload, or ``None`` when multiple observations need a
        statistical branch.
    """
    finite = finite_values(values)
    if finite.size != 1:
        return None
    return {
        "mean": float(finite[0]),
        "n": 1,
        "sd": 0.0,
        "method": "point",
    }


def ratio_point_branch(realization_df: pd.DataFrame, spec: Any) -> dict[str, float | int | str] | None:
    """Return a point branch for exactly one finite derived ratio realization."""
    values = finite_ratio_repetition_values(realization_df, spec)
    return point_branch(values)


def derived_ratio_interval(
    group_df: pd.DataFrame,
    numerator: str,
    denominator: str,
    settings: StatisticalSettings,
    branch: str,
) -> tuple[MetricInterval, MetricInterval] | None:
    """Return component intervals for a ratio branch using split alpha."""
    if numerator not in group_df or denominator not in group_df:
        return None
    alpha = settings.alpha / 2.0
    numerator_values = finite_values(group_df[numerator].to_numpy(dtype=float))
    denominator_values = finite_values(group_df[denominator].to_numpy(dtype=float))
    if numerator_values.size == 0 or denominator_values.size == 0:
        return None
    if branch == "t_t":
        task = str(group_df["task"].iloc[0])
        numerator_interval = secondary_interval(numerator_values, numerator, task, alpha)
        denominator_interval = secondary_interval(denominator_values, denominator, task, alpha)
    else:
        numerator_interval = primary_interval(numerator_values, numerator, settings, alpha)
        denominator_interval = primary_interval(denominator_values, denominator, settings, alpha)
    if numerator_interval is None or denominator_interval is None:
        return None
    return numerator_interval, denominator_interval


def is_f1_energy_ratio(spec: Any) -> bool:
    """Return whether a ratio has exactly one task-F1 and one energy component."""
    components = {spec.numerator, spec.denominator}
    return "energy_corrected" in components and any(metric in components for metric in TASK_F1_METRICS.values())


def ratio_prompt_repetition_summary(
    group_df: pd.DataFrame,
    realization_df: pd.DataFrame,
    spec: Any,
) -> dict[str, float] | None:
    """Return a descriptive prompt branch for a derived ratio metric."""
    if int(group_df["prompt_style"].nunique()) <= 1:
        return None
    component_means = {
        metric: float(finite_values(realization_df[metric].to_numpy(dtype=float)).mean())
        for metric in (spec.numerator, spec.denominator)
        if metric in realization_df and finite_values(realization_df[metric].to_numpy(dtype=float)).size > 0
    }
    value = spec.mean(component_means)
    if value is None:
        return None
    return {
        "mean": float(value),
        "prompt_sd": mean_within_repetition_ratio_sd(group_df, spec),
        "repetition_sd": sample_sd(finite_ratio_repetition_values(realization_df, spec)),
    }


def finite_ratio_repetition_values(realization_df: pd.DataFrame, spec: Any) -> np.ndarray:
    """Return one finite ratio value per prompt-averaged repetition."""
    ratio_values: list[float] = []
    for row in realization_df.itertuples(index=False):
        component_values = {
            metric: float(getattr(row, metric))
            for metric in (spec.numerator, spec.denominator)
            if metric in realization_df and np.isfinite(float(getattr(row, metric, np.nan)))
        }
        value = spec.mean(component_values)
        if value is not None:
            ratio_values.append(value)
    return finite_values(ratio_values)


def mean_within_repetition_ratio_sd(group_df: pd.DataFrame, spec: Any) -> float:
    """Return average within-repetition prompt SD for a derived ratio."""
    prompt_sds = [
        sample_sd(finite_prompt_ratio_values(repetition_df, spec))
        for _, repetition_df in group_df.groupby("repetition_index", dropna=False)
    ]
    values = finite_values(prompt_sds)
    if values.size == 0:
        return 0.0
    return float(values.mean())


def finite_prompt_ratio_values(repetition_df: pd.DataFrame, spec: Any) -> np.ndarray:
    """Return finite prompt-level ratio values inside one repetition."""
    ratio_values: list[float] = []
    for _, prompt_df in repetition_df.groupby("prompt_style", dropna=False):
        component_means = {
            metric: float(finite_values(prompt_df[metric].to_numpy(dtype=float)).mean())
            for metric in (spec.numerator, spec.denominator)
            if metric in prompt_df and finite_values(prompt_df[metric].to_numpy(dtype=float)).size > 0
        }
        value = spec.mean(component_means)
        if value is not None:
            ratio_values.append(value)
    return finite_values(ratio_values)


def observations_to_frame(observations: list[MetricObservationProtocol]) -> pd.DataFrame:
    """Convert observations into a wide frame."""
    rows: list[dict[str, Any]] = []
    for observation in observations:
        row: dict[str, Any] = observation.grouping_key()
        row.update(
            {
                "run_id": observation.run.run_id,
                "prompt_style": observation.prompt_style,
                "repetition_index": observation.run.repetition_index,
                "metric_path": str(observation.metric_path),
                "_statistics_json": json.dumps(observation.run.statistics, sort_keys=True),
                "_statistics": observation.run.statistics,
            }
        )
        row.update(observation.values)
        rows.append(row)
    assert rows, "cannot build frame from zero observations"
    return pd.DataFrame(rows)


def numeric_metric_columns(frame: pd.DataFrame) -> list[str]:
    """Return finite numeric observation columns, excluding identifiers."""
    excluded = set(GROUP_COLUMNS) | {
        "run_id",
        "prompt_style",
        "repetition_index",
        "metric_path",
        "_statistics_json",
        "_statistics",
    }
    value_columns: list[str] = []
    for column in frame.columns:
        if column in excluded or column.startswith("axis_"):
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if finite_values(values).size > 0:
            value_columns.append(column)
    return sorted(value_columns)


def prompt_averaged_realizations(
    group_df: pd.DataFrame,
    value_columns: list[str],
    group_columns: list[str],
) -> pd.DataFrame:
    """Return one prompt-averaged realization row per repetition.

    Args:
        group_df: Per-prompt observations for one logical configuration.
        value_columns: Numeric metric columns to average across prompt styles.
        group_columns: Logical grouping columns to preserve on every realization.

    Returns:
        DataFrame where each row is one physical repetition.
    """
    realization_rows: list[dict[str, Any]] = []
    for repetition_index, repetition_df in group_df.groupby("repetition_index", dropna=False):
        run_ids = sorted(set(repetition_df["run_id"].astype(str)))
        assert len(run_ids) == 1, f"repetition {repetition_index} maps to multiple run ids: {run_ids}"
        row = {column: repetition_df[column].iloc[0] for column in group_columns}
        row.update(
            {
                "run_id": run_ids[0],
                "repetition_index": int(repetition_index),
                "_statistics_json": str(repetition_df["_statistics_json"].iloc[0]),
                "_statistics": repetition_df["_statistics"].iloc[0],
            }
        )
        for metric in value_columns:
            values = finite_values(repetition_df[metric].to_numpy(dtype=float))
            if values.size > 0:
                row[metric] = float(values.mean())
        realization_rows.append(row)
    assert realization_rows, "prompt averaging produced no repetition realizations"
    return pd.DataFrame(realization_rows)


def group_columns_for(frame: pd.DataFrame) -> list[str]:
    """Return stable group columns including dynamic axes."""
    axis_columns = sorted(column for column in frame.columns if column.startswith("axis_"))
    return [*GROUP_COLUMNS, *axis_columns]


def counts_for_group(group_df: pd.DataFrame) -> dict[str, int]:
    """Return aggregate counts for one group."""
    return {
        "n_prompts": int(group_df["prompt_style"].nunique()),
        "n_repetitions": int(group_df["repetition_index"].nunique()),
        "n_observations": int(len(group_df)),
    }


def repetitions_for_group(group_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return observation-level repetition provenance for nested JSON."""
    rows = group_df[["run_id", "repetition_index", "prompt_style", "metric_path"]].drop_duplicates()
    rows = rows.sort_values(by=["repetition_index", "prompt_style", "run_id", "metric_path"])
    return [
        {
            "run_id": str(row.run_id),
            "repetition_index": int(row.repetition_index),
            "prompt_style": str(row.prompt_style),
            "metric_path": str(row.metric_path),
        }
        for row in rows.itertuples(index=False)
    ]


def settings_for_group(group_df: pd.DataFrame) -> StatisticalSettings:
    """Return validated settings shared by all observations in a group."""
    settings_json = sorted(set(group_df["_statistics_json"].astype(str)))
    assert len(settings_json) == 1, "all repetitions in a logical configuration must share statistics"
    raw = group_df["_statistics"].iloc[0]
    assert isinstance(raw, Mapping), "materialized statistics must be a mapping"
    return StatisticalSettings.from_config(raw)


def require_exact_caps(metrics: list[str], settings: StatisticalSettings) -> None:
    """Fail when SD caps name metrics that are absent from the aggregate inputs."""
    missing = sorted(set(settings.sd_caps) - set(metrics))
    assert not missing, f"statistics.sd_caps references unknown metric names: {missing}"


def require_core_metrics(task: str, metrics: list[str]) -> None:
    """Fail when known task aggregates lack their canonical F1 metric."""
    required = TASK_F1_METRICS.get(task)
    if required is None:
        return
    assert required in metrics, f"{task} aggregate is missing required metric: {required}"


def is_energy_metric(metric: str) -> bool:
    """Return whether a metric should use Student-t in the primary branch."""
    lowered = metric.lower()
    return lowered.startswith("energy") or ("energy" in lowered and lowered.startswith("csv_"))


def is_runtime_metric(metric: str) -> bool:
    """Return whether a runtime metric should use Student-t intervals."""
    return metric == "total_seconds"


def flatten_mapping(prefix: str, value: Any, output: dict[str, Any]) -> None:
    """Flatten nested mappings into dotted keys."""
    if isinstance(value, Mapping):
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else str(key)
            flatten_mapping(child, value[key], output)
        return
    output[prefix] = value


def force_tuple(value: Any) -> tuple[Any, ...]:
    """Normalize pandas group keys to a tuple."""
    if isinstance(value, tuple):
        return value
    return (value,)


def sorted_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return a DataFrame sorted by configuration fields."""
    sorted_rows = sorted(
        rows,
        key=lambda row: tuple(str(row["configuration"].get(column, "")) for column in GROUP_COLUMNS),
    )
    return pd.DataFrame(sorted_rows)
