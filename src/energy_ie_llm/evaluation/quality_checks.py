"""Quality-gate checks run on per-repetition ``mean_metrics`` before aggregation."""

from __future__ import annotations

import json
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

from energy_ie_llm.aggregation.ratios import TASK_F1_METRICS

# A floor of 0.0 admits every finite F1 (the check rejects F1 < floor): a
# quantized model that collapses to F1=0 is a measured result, not a broken run.
_DEFAULT_MIN_F1_BY_TASK: Mapping[str, float] = {
    "re": 0.0,
    "ee": 0.0,
    "ner": 0.0,
    "masakha": 0.0,
    "bfcl": 0.0,
}
_DEFAULT_MAX_ENERGY_CORRECTED_BY_TASK: Mapping[str, float] = {
    "re": 400000.0,
    "ner": 120000.0,
    "masakha": 120000.0,
    "ee": 100000.0,
    "bfcl": 100000.0,
}


class QualityCheckError(RuntimeError):
    """Raised when a repetition's mean_metrics fail a quality gate.

    Always fatal, independent of ``runtime.failure_policy.fail_fast``.
    """


class QualityCheckConfigurationError(QualityCheckError):
    """Raised when quality-check threshold configuration is invalid."""


@dataclass(frozen=True)
class QualityCheckConfig:
    """Runtime thresholds for gating a repetition's mean_metrics."""

    min_energy_corrected_j: float = 0.0
    min_total_tokens: float = 0.0
    min_f1_by_task: Mapping[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_MIN_F1_BY_TASK)
    )
    max_energy_corrected_by_task: Mapping[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_MAX_ENERGY_CORRECTED_BY_TASK)
    )

    def __post_init__(self) -> None:
        """Validate quality-check thresholds."""
        assert math.isfinite(self.min_energy_corrected_j), (
            "min_energy_corrected_j must be finite"
        )
        assert self.min_energy_corrected_j >= 0.0, (
            "min_energy_corrected_j must be non-negative"
        )
        assert math.isfinite(self.min_total_tokens), "min_total_tokens must be finite"
        assert self.min_total_tokens >= 0.0, "min_total_tokens must be non-negative"
        assert set(self.min_f1_by_task) == set(self.max_energy_corrected_by_task), (
            "min_f1_by_task and max_energy_corrected_by_task must cover the same tasks"
        )
        unknown_tasks = sorted(set(self.min_f1_by_task) - set(TASK_F1_METRICS))
        assert not unknown_tasks, (
            f"min_f1_by_task/max_energy_corrected_by_task has unknown tasks: {unknown_tasks} "
            f"(known tasks: {sorted(TASK_F1_METRICS)})"
        )
        for task, f1_floor in self.min_f1_by_task.items():
            assert math.isfinite(f1_floor), f"min_f1_by_task[{task}] must be finite"
            assert 0.0 <= f1_floor <= 1.0, f"min_f1_by_task[{task}] must be in [0, 1]"
        for task, energy_ceiling in self.max_energy_corrected_by_task.items():
            assert math.isfinite(energy_ceiling), (
                f"max_energy_corrected_by_task[{task}] must be finite"
            )
            assert energy_ceiling > 0.0, (
                f"max_energy_corrected_by_task[{task}] must be positive"
            )

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> QualityCheckConfig:
        """Build threshold config from a runtime YAML mapping.

        Args:
            values: Optional ``runtime.failure_policy.quality_checks`` mapping.

        Returns:
            Validated quality-check config.
        """
        if values is None:
            return cls()
        assert isinstance(values, dict), "runtime.failure_policy.quality_checks must be a mapping"
        expected_keys = {
            "min_energy_corrected_j",
            "min_total_tokens",
            "min_f1_by_task",
            "max_energy_corrected_by_task",
        }
        unknown_keys = sorted(set(values) - expected_keys)
        assert not unknown_keys, (
            f"runtime.failure_policy.quality_checks has unknown keys: {unknown_keys}"
        )
        defaults = cls()
        return cls(
            min_energy_corrected_j=_mapping_float(
                values, "min_energy_corrected_j", defaults.min_energy_corrected_j
            ),
            min_total_tokens=_mapping_float(
                values, "min_total_tokens", defaults.min_total_tokens
            ),
            min_f1_by_task=_mapping_task_float_map(
                values, "min_f1_by_task", defaults.min_f1_by_task
            ),
            max_energy_corrected_by_task=_mapping_task_float_map(
                values,
                "max_energy_corrected_by_task",
                defaults.max_energy_corrected_by_task,
            ),
        )

    @classmethod
    def from_env(cls) -> QualityCheckConfig:
        """Build threshold config from process environment variables."""
        defaults = cls()
        try:
            return cls(
                min_energy_corrected_j=_env_float(
                    "ENERGY_IE_QUALITY_MIN_ENERGY_CORRECTED_J",
                    defaults.min_energy_corrected_j,
                ),
                min_total_tokens=_env_float(
                    "ENERGY_IE_QUALITY_MIN_TOTAL_TOKENS",
                    defaults.min_total_tokens,
                ),
                min_f1_by_task=_env_task_float_map(
                    "ENERGY_IE_QUALITY_MIN_F1_BY_TASK_JSON",
                    defaults.min_f1_by_task,
                ),
                max_energy_corrected_by_task=_env_task_float_map(
                    "ENERGY_IE_QUALITY_MAX_ENERGY_CORRECTED_BY_TASK_JSON",
                    defaults.max_energy_corrected_by_task,
                ),
            )
        except AssertionError as exc:
            raise QualityCheckConfigurationError(str(exc)) from exc

    def as_env(self) -> dict[str, str]:
        """Return shell environment variables for this quality-check config."""
        return {
            "ENERGY_IE_QUALITY_MIN_ENERGY_CORRECTED_J": str(self.min_energy_corrected_j),
            "ENERGY_IE_QUALITY_MIN_TOTAL_TOKENS": str(self.min_total_tokens),
            "ENERGY_IE_QUALITY_MIN_F1_BY_TASK_JSON": json.dumps(dict(self.min_f1_by_task)),
            "ENERGY_IE_QUALITY_MAX_ENERGY_CORRECTED_BY_TASK_JSON": json.dumps(
                dict(self.max_energy_corrected_by_task)
            ),
        }

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serializable threshold values."""
        return {
            "min_energy_corrected_j": self.min_energy_corrected_j,
            "min_total_tokens": self.min_total_tokens,
            "min_f1_by_task": dict(self.min_f1_by_task),
            "max_energy_corrected_by_task": dict(self.max_energy_corrected_by_task),
        }


class QualityCheck(ABC):
    """Interface for a single quality gate on one repetition's mean_metrics."""

    @abstractmethod
    def run(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Raise ``QualityCheckError`` if ``mean_metrics`` fails this gate."""


class EnergyCorrectedPositiveCheck(QualityCheck):
    """Reject a repetition with non-positive corrected energy."""

    def run(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Raise unless ``energy_corrected`` exceeds the configured floor."""
        value = _require_numeric(mean_metrics, "energy_corrected")
        if value <= config.min_energy_corrected_j:
            raise QualityCheckError(
                f"task={task!r}: energy_corrected={value!r} is not greater than "
                f"the required floor {config.min_energy_corrected_j!r}"
            )


class TotalTokensPositiveCheck(QualityCheck):
    """Reject a repetition with non-positive total token count."""

    def run(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Raise unless ``total_tokens`` exceeds the configured floor."""
        value = _require_numeric(mean_metrics, "total_tokens")
        if value <= config.min_total_tokens:
            raise QualityCheckError(
                f"task={task!r}: total_tokens={value!r} is not greater than "
                f"the required floor {config.min_total_tokens!r}"
            )


class TaskF1ThresholdCheck(QualityCheck):
    """Reject a repetition whose task F1 is below the task-specific floor."""

    def run(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Raise when the task's F1 metric is below its configured floor.

        The floor itself passes, so a floor of ``0.0`` accepts an F1 of exactly
        zero.
        """
        f1_metric = TASK_F1_METRICS.get(task)
        assert f1_metric is not None, f"no F1 metric known for task {task!r}"
        floor = config.min_f1_by_task.get(task)
        assert floor is not None, f"no min_f1_by_task threshold configured for task {task!r}"
        value = _require_numeric(mean_metrics, f1_metric)
        if value < floor:
            raise QualityCheckError(
                f"task={task!r}: {f1_metric}={value!r} is below the required floor {floor!r}"
            )


class TaskEnergyCorrectedBoundCheck(QualityCheck):
    """Reject a repetition whose corrected energy exceeds the task ceiling."""

    def run(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Raise unless ``energy_corrected`` stays under the task ceiling."""
        ceiling = config.max_energy_corrected_by_task.get(task)
        assert ceiling is not None, (
            f"no max_energy_corrected_by_task threshold configured for task {task!r}"
        )
        value = _require_numeric(mean_metrics, "energy_corrected")
        if value >= ceiling:
            raise QualityCheckError(
                f"task={task!r}: energy_corrected={value!r} is not less than "
                f"the required ceiling {ceiling!r}"
            )


class QualityCheckStrategy(ABC):
    """Interface for running the full quality-gate suite on one repetition."""

    @abstractmethod
    def check(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Raise ``QualityCheckError`` on the first failing gate."""


class StandardQualityCheckStrategy(QualityCheckStrategy):
    """Default quality-gate suite for energy-aware IE evaluation runs.

    To add a new check, write a ``QualityCheck`` subclass and append it to
    ``checks`` — no call sites need to change.
    """

    checks: tuple[QualityCheck, ...] = (
        EnergyCorrectedPositiveCheck(),
        TotalTokensPositiveCheck(),
        TaskF1ThresholdCheck(),
        TaskEnergyCorrectedBoundCheck(),
    )

    def check(
        self,
        *,
        mean_metrics: Mapping[str, Any],
        task: str,
        config: QualityCheckConfig,
    ) -> None:
        """Run every configured check in order, raising on the first failure."""
        for one_check in self.checks:
            one_check.run(mean_metrics=mean_metrics, task=task, config=config)


def run_quality_checks(
    *,
    mean_metrics: Mapping[str, Any],
    task: str,
    config: QualityCheckConfig,
) -> None:
    """Run the standard quality-gate suite, failing the repetition immediately.

    Args:
        mean_metrics: Finalized per-repetition mean_metrics mapping, as written
            to ``mean_metrics_prompt*.json``.
        task: Materialized task name (``"re"``, ``"ee"``, ``"ner"``, ``"masakha"``, ``"bfcl"``).
        config: Quality-check thresholds.

    Raises:
        QualityCheckError: If any configured check fails.
    """
    StandardQualityCheckStrategy().check(mean_metrics=mean_metrics, task=task, config=config)


def _require_numeric(mean_metrics: Mapping[str, Any], key: str) -> float:
    """Return a finite numeric mean_metrics value, raising if absent or invalid."""
    if key not in mean_metrics:
        raise QualityCheckError(f"mean_metrics is missing required key {key!r}")
    value = mean_metrics[key]
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise QualityCheckError(f"mean_metrics[{key!r}]={value!r} is not a finite number")
    return float(value)


def _mapping_float(values: dict[str, Any], key: str, default: float) -> float:
    """Return a strictly numeric YAML float config value."""
    if key not in values:
        return default
    value = values[key]
    assert isinstance(value, Real) and not isinstance(value, bool), (
        f"runtime.failure_policy.quality_checks.{key} must be numeric"
    )
    return float(value)


def _mapping_task_float_map(
    values: dict[str, Any], key: str, default: Mapping[str, float]
) -> dict[str, float]:
    """Return a task-keyed float mapping config value."""
    if key not in values:
        return dict(default)
    raw = values[key]
    assert isinstance(raw, dict), f"runtime.failure_policy.quality_checks.{key} must be a mapping"
    result: dict[str, float] = {}
    for task, value in raw.items():
        assert isinstance(task, str), (
            f"runtime.failure_policy.quality_checks.{key} keys must be task strings"
        )
        assert isinstance(value, Real) and not isinstance(value, bool), (
            f"runtime.failure_policy.quality_checks.{key}[{task}] must be numeric"
        )
        result[task] = float(value)
    return result


def _env_float(name: str, default: float) -> float:
    """Return a quality-check threshold float from the process environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise QualityCheckConfigurationError(f"{name} must be a finite float") from exc


def _env_task_float_map(name: str, default: Mapping[str, float]) -> dict[str, float]:
    """Return a task-keyed float mapping from a JSON-encoded environment variable."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return dict(default)
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise QualityCheckConfigurationError(f"{name} must be valid JSON") from exc
    assert isinstance(parsed, dict), f"{name} must decode to a JSON object"
    result: dict[str, float] = {}
    for task, value in parsed.items():
        assert isinstance(task, str), f"{name} keys must be task strings"
        assert isinstance(value, Real) and not isinstance(value, bool), (
            f"{name}[{task}] must be numeric"
        )
        result[task] = float(value)
    return result
