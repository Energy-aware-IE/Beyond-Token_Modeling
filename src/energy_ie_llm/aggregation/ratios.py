"""Known ratio-of-means metric specifications."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from energy_ie_llm.aggregation.schema import MetricInterval

TASK_F1_METRICS = {
    "ner": "ner_f1",
    "masakha": "ner_f1",
    "re": "re_f1",
    "ee": "ee_arg_c_f1",
    # BFCL's quality metric is the leaderboard-style AST accuracy, not an F1.
    "bfcl": "bfcl_accuracy",
}
TASK_TP_METRICS = {
    "ner": "true_positive_entities_per_language",
    "masakha": "true_positive_entities_per_language",
    "re": "tp",
    "ee": "tp_arg_c",
    # Correct AST calls; irrelevance is excluded like in bfcl_accuracy.
    "bfcl": "bfcl_ast_correct",
}
TASK_PREDICTED_METRICS = {
    "ner": ("pred_entities_per_language", "entity", "entities"),
    "masakha": ("pred_entities_per_language", "entity", "entities"),
    "re": ("total_pred_triples", "triple", "triples"),
    "ee": ("total_pred_args", "entity", "entities"),
    "bfcl": ("bfcl_requests", "request", "requests"),
}
CORRECTED_RATIO_NAMES = (
    "F1_per_J_corrected",
    "F1_per_kJ_corrected",
    "J_per_F1_corrected",
    "TP_per_J_corrected",
    "J_per_TP_corrected",
    "TP_per_s_corrected",
    "s_per_TP_corrected",
    "entities_per_J_corrected",
    "J_per_entity_corrected",
    "triples_per_J_corrected",
    "J_per_triple_corrected",
    "requests_per_J_corrected",
    "J_per_request_corrected",
)


@dataclass(frozen=True)
class RatioSpec:
    """Definition for one derived ratio metric."""

    metric: str
    numerator: str
    denominator: str
    scale: float = 1.0

    def mean(self, component_means: Mapping[str, float]) -> float | None:
        """Return ratio-of-means value when components are available."""
        if self.numerator not in component_means or self.denominator not in component_means:
            return None
        denominator = component_means[self.denominator]
        if denominator <= 0.0:
            return None
        return self.scale * component_means[self.numerator] / denominator


def ratio_specs_for_task(task: str) -> tuple[RatioSpec, ...]:
    """Return known ratio specs for a task.

    Args:
        task: Materialized task name.

    Returns:
        Ratio specifications using canonical component metric names.
    """
    specs: list[RatioSpec] = []
    f1_metric = TASK_F1_METRICS.get(task)
    tp_metric = TASK_TP_METRICS.get(task)
    predicted = TASK_PREDICTED_METRICS.get(task)
    if f1_metric is not None:
        specs.extend(
            [
                RatioSpec("F1_per_J_corrected", f1_metric, "energy_corrected"),
                RatioSpec("F1_per_kJ_corrected", f1_metric, "energy_corrected", scale=1000.0),
                RatioSpec("J_per_F1_corrected", "energy_corrected", f1_metric),
            ]
        )
    if tp_metric is not None:
        specs.extend(
            [
                RatioSpec("TP_per_J_corrected", tp_metric, "energy_corrected"),
                RatioSpec("J_per_TP_corrected", "energy_corrected", tp_metric),
                RatioSpec("TP_per_s_corrected", tp_metric, "latency_corrected"),
                RatioSpec("s_per_TP_corrected", "latency_corrected", tp_metric),
            ]
        )
    if predicted is not None:
        predicted_metric, singular, plural = predicted
        specs.extend(
            [
                RatioSpec(f"{plural}_per_J_corrected", predicted_metric, "energy_corrected"),
                RatioSpec(f"J_per_{singular}_corrected", "energy_corrected", predicted_metric),
            ]
        )
    return tuple(specs)


def ratio_interval(
    spec: RatioSpec,
    numerator: MetricInterval,
    denominator: MetricInterval,
) -> MetricInterval | None:
    """Propagate a ratio interval from component intervals.

    Args:
        spec: Ratio metric definition.
        numerator: Numerator component interval.
        denominator: Denominator component interval.

    Returns:
        Endpoint-propagated ratio interval, or ``None`` for invalid denominator.
    """
    if denominator.lower <= 0.0 or denominator.mean <= 0.0:
        return None
    lower = spec.scale * numerator.lower / denominator.upper
    upper = spec.scale * numerator.upper / denominator.lower
    mean = spec.scale * numerator.mean / denominator.mean
    return MetricInterval(
        mean=float(mean),
        alpha=float(numerator.alpha + denominator.alpha),
        lower=float(lower),
        upper=float(max(lower, upper)),
        sd=0.0,
        n=min(numerator.n, denominator.n),
        method=f"ratio_endpoint_{numerator.method}_{denominator.method}",
    )
