"""Which ``L̄_ctx`` proxy fits the recompute after a preemption (tokens recomputed per preemption).

vLLM 0.26 preempts by recomputation: ``num_computed_tokens`` is reset to 0 and the request is
prefilled again over prompt + tokens generated so far, minus the blocks still in the prefix cache.
No exported counter carries the recomputed tokens (``prompt_tokens`` tracks only the first prefill,
``prefix_cache_queries`` skips preempted requests), so ``L̄_ctx`` is not observed. This module tests
proxies against the energy data in three ways:

1. **Fixed-effects test (main).** Window energy is regressed on the recomputed tokens
   ``N_pre · L̄_ctx`` within identical request sets (fixed effects per LLM x task x prompt x language x
   format x backend x study), using variation across serving cells and repetitions (three designs).
   Recompute is a prefill, so the slope ``c_pre`` divided by the energy of one computed prompt token
   ``c_in`` is ≈ 1 for a proxy at the right scale. Descriptively, ``L* = e_pre / c_in`` (energy of one
   preemption over ``c_in``) is the number of tokens one preemption costs.
2. **Recompute cost ratio (pooled).** The option-2 core model with ``c_pre · N_pre · L̄_ctx`` is fitted per
   proxy on all windows of an LLM; ``c_pre / c_in`` ≈ 1 if recompute costs as much per token as
   prefill and the proxy has the right scale (with and without the KV-read term).
3. **Held-out fit.** The same model scored on held-out serving cells and tasks (a proxy only rescales
   ``c_pre`` within a task, so this test is expected to be weak).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr

from energy_ie_llm.analysis.energy_model.cached_share import CACHED_SHARE_SOURCE, MISSING
from energy_ie_llm.analysis.energy_model.estimators import (
    Estimator,
    NonNegativeRelativeLeastSquares,
)
from energy_ie_llm.analysis.energy_model.evaluation import PREDICTION, cross_validate
from energy_ie_llm.analysis.energy_model.features import (
    Attention,
    BatchSharedDecode,
    Column,
    ContextProxy,
    Intercept,
    PreemptionRecompute,
    PromptOutputContext,
    Rung,
    UnitContext,
)
from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    DECODING,
    ENERGY_J,
    FILE_TYPE,
    GROUP,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    N_GEN_TOKENS,
    N_PREEMPTIONS,
    N_PROMPT_COMPUTED,
    N_PROMPT_TOKENS,
    N_REQUESTS,
    OUT_PER_RUNNING,
    PREEMPT_RECOMPUTE,
    PROMPT,
    REPETITION,
    STUDY,
    TASK,
    TIME_S,
)
from energy_ie_llm.analysis.energy_model.splits import LeaveOneGroupOut, Splitter

# Windows with identical requests: everything but the serving cell and the repetition.
REQUEST_SET = (MODEL, TASK, PROMPT, GROUP, FILE_TYPE, DECODING, STUDY)
# One server run: windows of a run share the server and are clustered for standard errors.
RUN = (STUDY, CELL, REPETITION)
# The tested regressor of a fixed-effects fit (preemption count or recomputed tokens).
TESTED = "tested"
# Share of the tested regressor's within-group variance the controls may explain before it counts as unidentified.
MAX_EXPLAINED_SHARE = 0.999


@dataclass(frozen=True)
class FixedEffectsDesign:
    """Fixed-effects regression of window energy (or time) on one tested regressor.

    ``keys`` define the fixed effects (window values are demeaned within them); ``controls`` are
    further regressors; ``cell_effects`` adds one additive dummy per serving cell (two-way fixed
    effects: request set + cell; a per-token cell effect is not absorbed, only D3 removes it).
    """

    name: str
    keys: tuple[str, ...]
    controls: tuple[str, ...]
    cell_effects: bool = False


def default_designs() -> tuple[FixedEffectsDesign, ...]:
    """Return the three designs, from most variation used (D1) to least confounding (D3)."""
    return (
        FixedEffectsDesign(
            "D1 across cells, controls", REQUEST_SET, (OUT_PER_RUNNING, N_PROMPT_COMPUTED, N_GEN_TOKENS)
        ),
        FixedEffectsDesign("D2 two-way (request set + cell)", REQUEST_SET, (N_GEN_TOKENS,), cell_effects=True),
        FixedEffectsDesign("D3 within run config (repetitions)", (*REQUEST_SET, CELL), (N_GEN_TOKENS,)),
    )


def default_proxies() -> tuple[ContextProxy, ...]:
    """Return the candidate ``L̄_ctx`` proxies, from smallest to largest."""
    return (
        UnitContext(),
        PromptOutputContext(N_PROMPT_COMPUTED, 0.0),
        PromptOutputContext(N_PROMPT_COMPUTED, 0.5),
        PromptOutputContext(N_PROMPT_COMPUTED, 1.0),
        PromptOutputContext(N_PROMPT_TOKENS, 0.0),
        PromptOutputContext(N_PROMPT_TOKENS, 0.5),
        PromptOutputContext(N_PROMPT_TOKENS, 1.0),
    )


@dataclass(frozen=True)
class Slope:
    """Coefficient of the tested regressor and its run-clustered (CR1) standard error."""

    value: float
    se: float

    @property
    def z(self) -> float:
        """Return ``value / se``."""
        return self.value / self.se


@dataclass(frozen=True)
class PreemptionEnergy:
    """Energy and time of one preemption for one LLM x task under one design (NaN: not identified)."""

    model: str
    task: str
    design: str
    e_pre_j: float
    e_pre_se_j: float
    t_pre_s: float
    t_pre_se_s: float
    n_windows: int
    n_preemption_windows: int
    preemptions: float


@dataclass(frozen=True)
class ProxyTest:
    """Fixed-effects fit of energy on ``N_pre · L̄_ctx`` for one LLM x task x design x proxy.

    ``ratio = c_pre / c_in``: energy per recomputed token (proxy scale) over energy per computed
    prompt token; 1 when the proxy counts the recomputed tokens at the right scale.
    """

    model: str
    task: str
    design: str
    proxy: str
    c_pre_j_per_token: float
    c_pre_se: float
    c_in_j_per_token: float
    ratio: float
    z: float


@dataclass(frozen=True)
class ProxySummary:
    """Agreement of one proxy with the energy data over the resolved LLM x task rows of one design."""

    design: str
    proxy: str
    n_rows: int
    geo_mean_ratio: float
    mean_abs_log_ratio: float
    ratio_min: float
    ratio_max: float


def with_controls(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the windows usable for the study, with the ``N_out / B̄`` control column.

    Windows without a cached share (``missing``) have no computed prompt tokens and are dropped.
    """
    usable = windows[windows[CACHED_SHARE_SOURCE] != MISSING]
    assert (usable[N_REQUESTS] > 0).all(), "every window needs requests"
    return usable.join(BatchSharedDecode().columns(usable))


def _regressors(windows: pd.DataFrame, design: FixedEffectsDesign, tested: pd.Series) -> pd.DataFrame:
    """Return the tested regressor (first column), the controls and optional cell dummies."""
    columns = windows[list(design.controls)].astype(float)
    columns.insert(0, TESTED, tested.astype(float))
    if not design.cell_effects:
        return columns
    dummies = pd.get_dummies(windows[CELL].astype(str), prefix="cell", drop_first=True).astype(float)
    return columns.join(dummies)


def _within(values: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """Return ``values`` demeaned within the groups of ``keys`` (no key may be missing)."""
    assert keys.notna().all().all(), "fixed-effect keys contain missing values"
    grouped = values.groupby([keys[column] for column in keys.columns], sort=False)
    return values - grouped.transform("mean")


def _drop_absorbed(x: np.ndarray) -> np.ndarray:
    """Drop controls without within-group variation (e.g. a cell dummy absorbed by the keys); keep column 0."""
    scale = np.abs(x).max(axis=0)
    keep = scale > 1e-9 * max(float(scale.max()), 1.0)
    keep[0] = True
    reduced = x[:, keep]
    # Redundant controls (e.g. cell dummies spanned by others after demeaning) are dropped by pivoted
    # QR; a tested column collinear with the controls is caught by _identified, not dropped here.
    controls = reduced[:, 1:]
    if controls.shape[1] == 0:
        return reduced
    _, r, pivot = qr(controls / np.abs(controls).max(axis=0), mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(r)) > 1e-8 * np.abs(r[0, 0])).sum())
    independent = np.sort(pivot[:rank])
    return np.column_stack([reduced[:, 0], controls[:, independent]])


def _identified(x: np.ndarray) -> bool:
    """Return whether the tested column keeps variation once the controls are partialled out."""
    tested, controls = x[:, 0], x[:, 1:]
    total = float(tested @ tested)
    if total == 0.0:
        return False
    if controls.shape[1] == 0:
        return True
    fitted = controls @ np.linalg.lstsq(controls, tested, rcond=None)[0]
    residual = tested - fitted
    return float(residual @ residual) > (1.0 - MAX_EXPLAINED_SHARE) * total


def _cluster_se(x: np.ndarray, residual: np.ndarray, clusters: np.ndarray, n_params: int) -> float:
    """Return the CR1 cluster-robust standard error of coefficient 0.

    ``n_params`` counts the regressors and the absorbed fixed effects (they are not nested in the
    clusters, so they are counted as in ``areg``).
    """
    bread = np.linalg.inv(x.T @ x)
    scores = pd.DataFrame(x * residual[:, None]).groupby(clusters).sum().to_numpy()
    n, g = len(residual), len(scores)
    assert g > 1 and n > n_params, "too few clusters or windows for a standard error"
    correction = g / (g - 1) * (n - 1) / (n - n_params)
    covariance = correction * bread @ scores.T @ scores @ bread
    return float(np.sqrt(covariance[0, 0]))


def fixed_effects_slope(
    windows: pd.DataFrame, design: FixedEffectsDesign, target: str, tested: pd.Series | None = None
) -> Slope | None:
    """Return the slope of ``target`` on ``tested`` within the design's fixed effects, or None.

    Args:
        windows: Windows of one LLM x task (with control columns).
        design: Fixed effects and controls.
        target: ``energy_j`` or ``time_s``.
        tested: Regressor to test (default: the preemption count).

    Returns:
        Slope with its run-clustered (CR1) standard error; None when the tested regressor has no
        variation left after the fixed effects and controls (not identified in this design).
    """
    tested = windows[N_PREEMPTIONS] if tested is None else tested
    regressors = _regressors(windows, design, tested)
    demeaned = _within(regressors.join(windows[[target]]), windows[list(design.keys)])
    x = _drop_absorbed(demeaned[regressors.columns].to_numpy(float))
    y = demeaned[target].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all(), "non-finite values in the fixed-effects fit"
    if not _identified(x):
        return None
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    clusters = windows[list(RUN)].astype(str).agg("|".join, axis=1).to_numpy()
    n_params = x.shape[1] + windows.groupby(list(design.keys)).ngroups
    return Slope(float(beta[0]), _cluster_se(x, y - x @ beta, clusters, n_params))


def _preempting_tasks(windows: pd.DataFrame, min_preemption_windows: int) -> list[tuple[str, str, pd.DataFrame]]:
    """Return the LLM x task parts with at least ``min_preemption_windows`` preempted windows."""
    parts = [
        (str(model), str(task), part)
        for (model, task), part in windows.groupby([MODEL, TASK], sort=True)
        if int((part[N_PREEMPTIONS] > 0).sum()) >= min_preemption_windows
    ]
    assert parts, "no LLM x task has enough windows with preemptions"
    return parts


def _values(slope: Slope | None) -> tuple[float, float]:
    """Return ``(value, se)`` or NaNs for an unidentified slope."""
    return (np.nan, np.nan) if slope is None else (slope.value, slope.se)


def preemption_energy(
    windows: pd.DataFrame, designs: Sequence[FixedEffectsDesign], min_preemption_windows: int = 20
) -> pd.DataFrame:
    """Return ``e_pre`` and ``t_pre`` per LLM x task x design (NaN where the design cannot identify them)."""
    rows = [
        PreemptionEnergy(
            model, task, design.name,
            *_values(fixed_effects_slope(part, design, ENERGY_J)),
            *_values(fixed_effects_slope(part, design, TIME_S)),
            len(part), int((part[N_PREEMPTIONS] > 0).sum()), float(part[N_PREEMPTIONS].sum()),
        )
        for model, task, part in _preempting_tasks(windows, min_preemption_windows)
        for design in designs
    ]
    return pd.DataFrame([asdict(row) for row in rows])


def prefill_cost(windows: pd.DataFrame, estimator: Estimator) -> pd.Series:
    """Return ``c_in`` [J per computed prompt token] per LLM from ``c0 + c_in·N_in^comp + c_out·N_out``.

    Fitted on all tasks (one task's prompt-length range cannot separate ``c_in`` from the fixed
    cost), on windows without preemptions only, so that recompute energy does not load onto ``c_in``.
    """
    rung = Rung("prefill", (Intercept(), Column(N_PROMPT_COMPUTED), Column(N_GEN_TOKENS)))
    clean = windows[windows[N_PREEMPTIONS] == 0]
    costs = pd.Series(
        {
            model: estimator.fit(rung.design(part), part[ENERGY_J]).coefficients[N_PROMPT_COMPUTED]
            for model, part in clean.groupby(MODEL, sort=True)
        },
        name="c_in_j_per_token",
    )
    assert (costs > 0).all(), f"non-positive prefill cost: {costs[costs <= 0].to_dict()}"
    return costs


def proxy_tests(
    windows: pd.DataFrame,
    designs: Sequence[FixedEffectsDesign],
    proxies: Sequence[ContextProxy],
    c_in: pd.Series,
    min_preemption_windows: int = 20,
) -> pd.DataFrame:
    """Return ``c_pre / c_in`` per LLM x task x design x proxy from fixed-effects fits on ``N_pre · L̄_ctx``.

    Regressing on the recomputed tokens directly weights each window's proxy exactly as the slope
    does (a ratio of ``e_pre`` to a preemption-weighted mean of the proxy would not).
    """
    rows = []
    for model, task, part in _preempting_tasks(windows, min_preemption_windows):
        for design in designs:
            for proxy in proxies:
                tokens = part[N_PREEMPTIONS] * proxy.tokens(part)
                slope = fixed_effects_slope(part, design, ENERGY_J, tokens)
                if slope is None:
                    continue
                cost = c_in[model]
                rows.append(
                    ProxyTest(model, task, design.name, proxy.label, slope.value, slope.se, cost,
                              slope.value / cost, slope.z)
                )
    return pd.DataFrame([asdict(row) for row in rows])


def implied_tokens(energies: pd.DataFrame, c_in: pd.Series) -> pd.DataFrame:
    """Return ``L* = e_pre / c_in`` [tokens per preemption] with its standard error (descriptive)."""
    cost = energies[MODEL].map(c_in)
    return energies.assign(
        c_in_j_per_token=cost, implied_tokens=energies["e_pre_j"] / cost, implied_tokens_se=energies["e_pre_se_j"] / cost
    )


def proxy_summary(tests: pd.DataFrame, min_z: float = 2.0) -> pd.DataFrame:
    """Return per design x proxy the agreement ``c_pre / c_in ≈ 1`` over the resolved LLM x task rows.

    A row counts when ``z >= min_z`` (its recompute energy is resolved from zero); the selection is
    per proxy, and positive by construction. Designs are summarised separately because they reuse the
    same windows. ``mean_abs_log_ratio`` = mean |ln ratio| (0 = perfect). The z filter keeps only
    resolved positive slopes, so the absolute level is biased upward alike for all proxies.
    """
    resolved = tests[tests["z"] >= min_z]
    assert not resolved.empty, "no resolved recompute energy"
    rows = [
        ProxySummary(
            str(design), str(proxy), len(part), float(np.exp(np.log(part["ratio"]).mean())),
            float(np.abs(np.log(part["ratio"])).mean()), float(part["ratio"].min()), float(part["ratio"].max()),
        )
        for (design, proxy), part in resolved.groupby(["design", "proxy"], sort=False)
    ]
    table = pd.DataFrame([asdict(row) for row in rows])
    return table.sort_values(["design", "mean_abs_log_ratio"]).reset_index(drop=True)


def core_rung(proxy: ContextProxy, kv_reads: bool = False) -> Rung:
    """Return the option-2 core ``c0 + c_in·N_in^comp + (a + b/B̄)·N_out [+ c_kv·S_kv] + c_pre·N_pre·L̄_ctx``.

    Without the KV-read term ``c_pre`` also absorbs the other costs of RE (long outputs over long
    contexts), because preemptions occur almost only in RE.
    """
    kv = (Attention(),) if kv_reads else ()
    terms = (Intercept(), Column(N_PROMPT_COMPUTED), Column(N_GEN_TOKENS), BatchSharedDecode(), *kv)
    return Rung(f"core{' + KV' if kv_reads else ''} + {proxy.label}", (*terms, PreemptionRecompute(proxy)))


def recompute_cost_ratio(
    windows: pd.DataFrame, proxies: Sequence[ContextProxy], estimator: Estimator, c_in: pd.Series
) -> pd.DataFrame:
    """Return ``c_pre / c_in`` per proxy x KV term x LLM, fitted on all windows of the LLM.

    Recomputing a token is a prefill of that token, so ``c_pre / c_in ≈ 1`` when the proxy counts the
    recomputed tokens at the right scale (PagedAttention §4.5: recomputation = one prefill).
    """
    rows = []
    preempting = sorted(windows.loc[windows[N_PREEMPTIONS] > 0, MODEL].unique())
    for proxy in proxies:
        for kv_reads in (False, True):
            rung = core_rung(proxy, kv_reads)
            for model in preempting:
                part = windows[windows[MODEL] == model]
                c_pre = estimator.fit(rung.design(part), part[ENERGY_J]).coefficients[PREEMPT_RECOMPUTE]
                rows.append({"proxy": proxy.label, "kv_term": kv_reads, MODEL: model, "c_pre": c_pre,
                             "c_pre_over_c_in": c_pre / c_in[model]})
    return pd.DataFrame(rows)


def heldout_fit(
    windows: pd.DataFrame,
    proxies: Sequence[ContextProxy],
    estimator: Estimator,
    splitters: Sequence[Splitter],
) -> pd.DataFrame:
    """Return held-out MAPE (all and preempted windows) of the core model per proxy x split x LLM."""
    rows = []
    for proxy in proxies:
        rung = core_rung(proxy)
        for splitter in splitters:
            predicted = cross_validate(windows, rung, estimator, splitter)
            error = 100 * np.abs(predicted[PREDICTION] - predicted[ENERGY_J]) / predicted[ENERGY_J]
            for model, part in predicted.groupby(MODEL, sort=True):
                preempted = part[N_PREEMPTIONS] > 0
                rows.append(
                    {
                        "proxy": proxy.label, "split": splitter.label, MODEL: model,
                        "mape": float(error[part.index].mean()),
                        "mape_preempted": float(error[part.index[preempted]].mean()) if preempted.any() else np.nan,
                        "n_preempted": int(preempted.sum()),
                    }
                )
    return pd.DataFrame(rows)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv written by energy-model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-preemption-windows", type=int, default=20)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the three tests and write their tables (see the module docstring) to ``--output-dir``."""
    args = parse_args(argv)
    windows = with_controls(pd.read_csv(args.windows_from))
    estimator = NonNegativeRelativeLeastSquares()
    c_in = prefill_cost(windows, estimator)
    energies = preemption_energy(windows, default_designs(), args.min_preemption_windows)
    tests = proxy_tests(windows, default_designs(), default_proxies(), c_in, args.min_preemption_windows)
    splitters = (LeaveOneGroupOut((MAX_NUM_SEQS, MAX_BATCHED_TOKENS)), LeaveOneGroupOut((TASK,)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "prefill_cost.csv": c_in.rename_axis(MODEL).reset_index(),
        "preemption_energy.csv": implied_tokens(energies, c_in),
        "proxy_tests.csv": tests,
        "proxy_summary.csv": proxy_summary(tests),
        "recompute_cost_ratio.csv": recompute_cost_ratio(windows, default_proxies(), estimator, c_in),
        "heldout_fit.csv": heldout_fit(windows, default_proxies(), estimator, splitters),
    }
    for name, table in tables.items():
        table.to_csv(args.output_dir / name, index=False)
    print(tables["proxy_summary.csv"].to_string(index=False))


if __name__ == "__main__":
    main()
