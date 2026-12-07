"""Per-configuration bootstrap estimation: pooled counts, macro over strata, prompts x resampled repetitions."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from energy_ie_llm.analysis.bootstrap.metrics import DrawMetric, F1Metric
from energy_ie_llm.analysis.bootstrap.resampling import DRAW_CHUNK, FixedRepetitions, RepetitionResampling
from energy_ie_llm.analysis.bootstrap.schema import (
    TP,
    BootstrapSettings,
    ConfigData,
    ConfigResult,
    MetricSummary,
    StratumData,
    StratumSummary,
)

RATIO_RTOL = 1e-9
# Minimum units with TP > 0 per (prompt, rep, stratum): a resample has zero TP
# with probability (1 - k/n)^n <= exp(-k), i.e. <= 1e-13 per cell at k = 30.
MIN_TP_UNITS = 30


def pooled_counts(counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-draw pooled counts ``(n_boot, n_prompts, n_reps, 3)`` of one stratum.

    BLAS matmul over the unit axis in draw chunks: (b, u) @ (u, p*r*k);
    float32 is exact for these integer sums.
    """
    n_prompts, n_reps, n_units, n_counts = counts.shape
    flat = counts.transpose(2, 0, 1, 3).reshape(n_units, -1).astype(np.float32)
    pooled = np.concatenate(
        [weights[start : start + DRAW_CHUNK].astype(np.float32) @ flat for start in range(0, len(weights), DRAW_CHUNK)]
    )
    return pooled.astype(np.float64).reshape(-1, n_prompts, n_reps, n_counts)


def macro(metric: DrawMetric, pooled: list[np.ndarray], strata: tuple[StratumData, ...]) -> np.ndarray:
    """Macro average over strata of a per-stratum metric: ``(..., n_prompts, n_reps)``."""
    return np.mean([metric.per_stratum(p, s.energy) for p, s in zip(pooled, strata, strict=True)], axis=0)


def rep_average(values: np.ndarray, rep_w: np.ndarray) -> np.ndarray:
    """Prompt mean of the weighted repetition mean: ``(b, p, r)`` x ``(b, r)`` -> ``(b,)``."""
    return (np.einsum("bpr,br->bp", values, rep_w) / rep_w.sum(axis=1, keepdims=True)).mean(axis=1)


def require_resample_support(config: ConfigData) -> None:
    """Fail before estimation when a zero-TP resample (undefined J_per_TP) is not negligible."""
    for stratum in config.strata:
        support = (stratum.counts[..., TP] > 0).sum(axis=2)  # (n_prompts, n_reps)
        assert support.min() >= MIN_TP_UNITS, (
            f"{config.logical_config_id}, stratum {stratum.name}: only {support.min()} units with TP > 0 "
            f"(< {MIN_TP_UNITS}); J_per_TP draws could hit TP = 0"
        )


def check_observed(config: ConfigData, metric: DrawMetric, observed: np.ndarray) -> None:
    """Assert identity weights reproduce the pipeline's per-prompt run-level values."""
    assert metric.name in config.stored, f"no stored {metric.name} for {config.logical_config_id}"
    assert np.allclose(observed, config.stored[metric.name], rtol=RATIO_RTOL, atol=0.0), (
        f"{metric.name} of {config.logical_config_id} does not reproduce mean_metrics: "
        f"{observed.ravel()[:3]} vs {config.stored[metric.name].ravel()[:3]}"
    )


def summarize(metric: str, observed: np.ndarray, crossed: np.ndarray, doc_only: np.ndarray, alpha: float) -> MetricSummary:
    """Sidecar summary: point estimate, crossed SE and percentile interval, unit-only SE, rep SD/share."""
    n_reps = observed.shape[1]
    se_total = float(crossed.std(ddof=1))
    sd_rep = float(observed.mean(axis=0).std(ddof=1))
    low, high = np.quantile(crossed, [alpha / 2, 1 - alpha / 2])
    return MetricSummary(
        metric=metric,
        estimate=float(observed.mean()),
        se_total=se_total,
        ci_low=float(low),
        ci_high=float(high),
        se_doc=float(doc_only.std(ddof=1)),
        sd_rep=sd_rep,
        rep_var_share=sd_rep**2 / n_reps / se_total**2 if se_total > 0 else float("nan"),
    )


class ConfigEstimator:
    """Compute the metric draws of one configuration with injected metrics and repetition resampling."""

    def __init__(self, metrics: tuple[DrawMetric, ...], repetitions: RepetitionResampling, settings: BootstrapSettings) -> None:
        """Bind the metrics (first must be F1), the crossed repetition strategy and the settings."""
        assert metrics and isinstance(metrics[0], F1Metric), "the first draw metric must be F1"
        self._metrics = metrics
        self._repetitions = repetitions
        self._fixed = FixedRepetitions()
        self._settings = settings

    def estimate(self, config: ConfigData, unit_weights: Mapping[str, np.ndarray]) -> ConfigResult:
        """Return per-draw metrics, sidecar summaries and per-stratum F1 summaries.

        The zero-TP guard runs only for metrics undefined at TP = 0; F1 and F1/kJ stay
        defined (gold > 0), so a collapsed configuration (F1 ~ 0) still gets draws.
        """
        if any(metric.requires_positive_tp for metric in self._metrics):
            require_resample_support(config)
        n_boot, n_reps = self._settings.n_boot, config.strata[0].counts.shape[1]
        rep_w = self._repetitions.weights(n_boot, n_reps, config.logical_config_id)
        fixed_w = self._fixed.weights(n_boot, n_reps, config.logical_config_id)
        pooled = [pooled_counts(s.counts, unit_weights[s.name]) for s in config.strata]
        observed_pooled = [s.counts.sum(axis=2, dtype=np.int64).astype(np.float64) for s in config.strata]

        # Metric draws: macro over strata per (b, p, r), then prompts x resampled repetitions.
        draws: dict[str, np.ndarray] = {}
        summaries: list[MetricSummary] = []
        for metric in self._metrics:
            observed = macro(metric, observed_pooled, config.strata)
            check_observed(config, metric, observed)
            per_draw = macro(metric, pooled, config.strata)
            draws[metric.name] = rep_average(per_draw, rep_w)
            doc_only = rep_average(per_draw, fixed_w)
            summaries.append(summarize(metric.name, observed, draws[metric.name], doc_only, self._settings.alpha))

        # Per-stratum F1 sidecar.
        stratum_f1 = tuple(
            self._stratum_summary(s, p, o, rep_w, fixed_w)
            for s, p, o in zip(config.strata, pooled, observed_pooled, strict=True)
        )
        return ConfigResult(config.logical_config_id, draws, tuple(summaries), stratum_f1)

    def _stratum_summary(
        self, stratum: StratumData, pooled: np.ndarray, observed: np.ndarray, rep_w: np.ndarray, fixed_w: np.ndarray
    ) -> StratumSummary:
        """F1 summary of one stratum."""
        f1 = self._metrics[0]
        per_draw = f1.per_stratum(pooled, stratum.energy)
        summary = summarize(
            f1.name,
            f1.per_stratum(observed, stratum.energy),
            rep_average(per_draw, rep_w),
            rep_average(per_draw, fixed_w),
            self._settings.alpha,
        )
        return StratumSummary(stratum=stratum.name, n_units=stratum.n_units, summary=summary)
