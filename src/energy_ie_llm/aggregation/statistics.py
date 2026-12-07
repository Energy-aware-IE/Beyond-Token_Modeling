"""Statistical interval helpers for seed-level aggregation."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from energy_ie_llm.aggregation.schema import MetricInterval


def finite_values(values: list[float] | np.ndarray) -> np.ndarray:
    """Return finite values as a NumPy float array.

    Args:
        values: Raw numeric observations.

    Returns:
        Finite values only.
    """
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def sample_sd(values: np.ndarray) -> float:
    """Return sample standard deviation, or zero for fewer than two values."""
    assert values.size >= 0, "values size must be non-negative"
    if values.size <= 1:
        return 0.0
    return float(values.std(ddof=1))


def student_t_interval(values: np.ndarray, metric: str, alpha: float) -> MetricInterval | None:
    """Return a Student-t mean interval when at least two observations exist.

    Args:
        values: Finite seed-level observations.
        metric: Metric name used for clipping.
        alpha: Tail probability for the two-sided interval.

    Returns:
        Interval branch, or ``None`` when undefined.
    """
    if values.size < 2:
        return None
    mean = float(values.mean())
    sd = sample_sd(values)
    width = float(stats.t.ppf(1.0 - alpha / 2.0, values.size - 1) * sd / math.sqrt(values.size))
    lower, upper = clipped_interval(metric, mean - width, mean + width)
    return MetricInterval(
        mean=mean,
        alpha=alpha,
        lower=lower,
        upper=upper,
        sd=sd,
        n=int(values.size),
        method="student_t",
    )


def chebyshev_interval(values: np.ndarray, metric: str, alpha: float, sd_cap: float) -> MetricInterval:
    """Return a Chebyshev mean interval using a validated SD cap.

    Args:
        values: Finite seed-level observations.
        metric: Metric name used for clipping.
        alpha: Tail probability.
        sd_cap: Declared upper bound on the metric's seed-level SD.

    Returns:
        Chebyshev interval branch.
    """
    assert values.size >= 1, f"{metric} needs at least one finite value"
    assert math.isfinite(sd_cap) and sd_cap >= 0.0, f"{metric} SD cap must be finite and >= 0"
    mean = float(values.mean())
    width = float(sd_cap / math.sqrt(values.size * alpha))
    lower, upper = clipped_interval(metric, mean - width, mean + width)
    return MetricInterval(
        mean=mean,
        alpha=alpha,
        lower=lower,
        upper=upper,
        sd=sd_cap,
        n=int(values.size),
        method="chebyshev",
    )


def clipped_interval(metric: str, lower: float, upper: float) -> tuple[float, float]:
    """Clip interval endpoints to known natural metric bounds.

    Args:
        metric: Metric name.
        lower: Raw lower endpoint.
        upper: Raw upper endpoint.

    Returns:
        Clipped lower and upper endpoints.
    """
    clipped_lower = max(lower, 0.0) if has_nonnegative_lower_bound(metric) else lower
    clipped_upper = min(upper, 1.0) if has_unit_upper_bound(metric) else upper
    return float(clipped_lower), float(max(clipped_lower, clipped_upper))


def has_unit_upper_bound(metric: str) -> bool:
    """Return whether a metric is naturally bounded above by one."""
    lowered = metric.lower()
    return (
        lowered == "f1"
        or lowered.endswith("_f1")
        or lowered.endswith("_precision")
        or lowered.endswith("_recall")
        or lowered.endswith("_rate")
    )


def has_nonnegative_lower_bound(metric: str) -> bool:
    """Return whether a metric is naturally non-negative."""
    lowered = metric.lower()
    return (
        has_unit_upper_bound(metric)
        or lowered.startswith(("energy", "latency", "csv_", "total_", "n_", "avg_"))
        or "true_positive" in lowered
        or lowered.startswith(("pred_", "predicted_"))
        or "_per_" in lowered
        or lowered.endswith(("_sum", "_count", "_tokens", "_seconds"))
    )
