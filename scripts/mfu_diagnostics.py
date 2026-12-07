"""Diagnostics of the B2 MFU windows (energy-model plan A4): flag overhead, L̄_ctx, KV reads, steps.

Reads the ``windows.csv`` written by ``energy-model --config-override config/analysis/energy_model_mfu.yaml``
(columns ``mfu_*`` from ``energy_model.mfu_windows``) and writes into ``<output-dir>``:

* ``overhead.csv``: flag-on vs flag-off twin at the baseline cell, per task x LLM (energy, time, the
  repetitions' coefficient of variation as the noise scale);
* ``recompute.csv``: recomputed prefill tokens (MFU prefill tokens - computed prompt tokens) per
  preemption (``L̄_ctx``) per LLM x task x serving cell, against the ladder's proxies; ``control``
  rows give the same difference in windows without preemptions (must be ~0);
* ``decode_counts.csv``: MFU decode tokens vs generated tokens, the window KV approximation vs MFU
  decode context, realised decode batch (decode request-steps / engine steps) vs ``running_mean``,
  ``n_gen / running_mean`` (rung L2's step proxy) vs MFU engine steps, MFU steps vs the
  ``iteration_tokens`` counter;
* ``leave_one_task_out.csv``: per LLM, fit on three tasks, predict the fourth; signed cell error of
  window-approximated and measured design variants (``VARIANTS``), with the coefficients.

    uv run python scripts/mfu_diagnostics.py --windows data/energy_model/2026-11-17_mfu/windows.csv \
        --output-dir data/energy_model/2026-11-17_mfu/diagnostics
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.estimators import (
    Estimator,
    NonNegativeRelativeLeastSquares,
)

BASELINE_CELL = (512, 16384)
CELL = ["max_num_seqs", "max_num_batched_tokens"]


@dataclass(frozen=True)
class Variant:
    """One design of the leave-one-task-out comparison: a name and its feature columns."""

    name: str
    columns: tuple[str, ...]


# Window approximations (ladder L3 / L4c-a) against measured MFU inputs, swapped in one at a time.
VARIANTS = (
    Variant("L3 (approximated)", ("one", "n_gen_tokens", "n_prompt_tokens_computed", "step_proxy", "kv_approx")),
    Variant("L4c-a (approximated)", ("one", "n_gen_tokens", "prefill_l4ca", "step_proxy", "kv_approx")),
    Variant("L3, measured KV", ("one", "n_gen_tokens", "n_prompt_tokens_computed", "step_proxy", "mfu_decode_context")),
    Variant("L3, measured steps", ("one", "n_gen_tokens", "n_prompt_tokens_computed", "mfu_steps", "kv_approx")),
    Variant("L3, counter steps", ("one", "n_gen_tokens", "n_prompt_tokens_computed", "engine_steps", "kv_approx")),
    Variant("L4c-a, measured steps", ("one", "n_gen_tokens", "prefill_l4ca", "mfu_steps", "kv_approx")),
    Variant("measured prefill + steps", ("one", "n_gen_tokens", "mfu_prefill_tokens", "mfu_steps", "kv_approx")),
    Variant("measured prefill + KV", ("one", "n_gen_tokens", "mfu_prefill_tokens", "step_proxy", "mfu_decode_context")),
    Variant("all measured", ("one", "n_gen_tokens", "mfu_prefill_tokens", "mfu_steps", "mfu_decode_context")),
)


def with_derived(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the flag-on windows with the ladder's approximations and the measured recompute."""
    on = windows[windows["mfu_switch"].astype(bool)].copy()
    assert len(on) and (on["n_requests"] > 0).all() and (on["running_mean"] > 0).all(), "empty or degenerate windows"
    per_request_prompt = on["n_prompt_tokens_computed"] / on["n_requests"]
    return on.assign(
        one=1.0,
        kv_approx=on["n_prompt_tokens"] * on["n_gen_tokens"] / on["n_requests"] + on["out_sq_half"],
        step_proxy=on["n_gen_tokens"] / on["running_mean"],
        prefill_l4ca=on["n_prompt_tokens_computed"] + on["preemptions"] * per_request_prompt,
        recomputed=on["mfu_prefill_tokens"] - on["n_prompt_tokens_computed"],
    )


def overhead(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the flag-on / flag-off ratio of energy and time at the baseline cell, per task x LLM."""
    cell = windows[(windows["max_num_seqs"] == BASELINE_CELL[0]) & (windows["max_num_batched_tokens"] == BASELINE_CELL[1])]
    runs = cell.groupby(["task", "model", "mfu_switch", "repetition"])[["energy_j", "time_s"]].sum()
    assert runs.index.get_level_values("mfu_switch").nunique() == 2, "baseline cell needs flag-on and flag-off runs"
    mean = runs.groupby(["task", "model", "mfu_switch"]).mean().unstack("mfu_switch")
    cv = runs["energy_j"].groupby(["task", "model", "mfu_switch"]).agg(lambda s: 100 * s.std() / s.mean()).unstack("mfu_switch")
    return pd.DataFrame({
        "energy_on_vs_off_pct": 100 * (mean["energy_j"][True] / mean["energy_j"][False] - 1),
        "time_on_vs_off_pct": 100 * (mean["time_s"][True] / mean["time_s"][False] - 1),
        "rep_cv_on_pct": cv[True],
        "rep_cv_off_pct": cv[False],
    }).reset_index()


def _lctx(group: pd.DataFrame) -> pd.Series:
    """Return ``L̄_ctx`` and the per-request token counts of one group of preempted windows."""
    requests, preemptions = group["n_requests"].sum(), group["preemptions"].sum()
    assert preemptions > 0, "L̄_ctx needs preemptions"
    lctx = group["recomputed"].sum() / preemptions
    computed = group["n_prompt_tokens_computed"].sum() / requests
    output = group["n_gen_tokens"].sum() / requests
    return pd.Series({
        "windows": len(group), "preemptions": preemptions, "preemptions_per_request": preemptions / requests,
        "lctx_tokens": lctx, "prompt_per_request": group["n_prompt_tokens"].sum() / requests,
        "computed_prompt_per_request": computed, "output_per_request": output,
        "lctx_over_computed_prompt": lctx / computed,
        "lctx_over_computed_prompt_half_output": lctx / (computed + 0.5 * output),
    })


def recompute(on: pd.DataFrame) -> pd.DataFrame:
    """Return ``L̄_ctx`` per LLM x task (all cells) and per serving cell, plus the no-preemption control."""
    preempted = on[on["preemptions"] > 0]
    pooled = preempted.groupby(["model", "task"]).apply(_lctx, include_groups=False).reset_index().assign(scope="all cells")
    cells = preempted.groupby(["model", "task", *CELL]).apply(_lctx, include_groups=False).reset_index().assign(scope="cell")
    quiet = on[on["preemptions"] == 0]
    control = quiet.groupby(["model", "task"]).apply(
        lambda g: pd.Series({"windows": len(g), "recomputed_over_computed_pct": 100 * g["recomputed"].sum() / g["n_prompt_tokens_computed"].sum()}),
        include_groups=False,
    ).reset_index().assign(scope="control (no preemptions)")
    return pd.concat([pooled, cells, control], ignore_index=True)


def decode_counts(on: pd.DataFrame) -> pd.DataFrame:
    """Return decode-side MFU counts against the window inputs, per LLM x task."""
    def one(group: pd.DataFrame) -> pd.Series:
        """Return the ratios of one LLM x task."""
        return pd.Series({
            "mfu_decode_minus_generated_per_request": (group["mfu_decode_tokens"].sum() - group["n_gen_tokens"].sum()) / group["n_requests"].sum(),
            "kv_approx_vs_mfu_pct": 100 * (group["kv_approx"].sum() / group["mfu_decode_context"].sum() - 1),
            "realised_decode_batch": group["mfu_decode_requests"].sum() / group["mfu_steps"].sum(),
            "running_mean_time_weighted": np.average(group["running_mean"], weights=group["time_s"]),
            "step_proxy_over_mfu_steps": group["step_proxy"].sum() / group["mfu_steps"].sum(),
            "mfu_steps_vs_counter_pct": 100 * (group["mfu_steps"].sum() / group["engine_steps"].sum() - 1),
        })
    return on.groupby(["model", "task"]).apply(one, include_groups=False).reset_index()


def held_out_cells(train: pd.DataFrame, test: pd.DataFrame, variant: Variant, estimator: Estimator) -> list[dict[str, object]]:
    """Fit one variant on the training tasks; return the signed error per test cell and the coefficients."""
    columns = list(variant.columns)
    fitted = estimator.fit(train[columns], train["energy_j"])
    predicted = test.assign(predicted_j=fitted.predict(test[columns]))
    cells = predicted.groupby(CELL)[["energy_j", "predicted_j"]].sum()
    coefficients = {f"c_{name}": value for name, value in fitted.coefficients.items()}
    return [
        {**dict(zip(CELL, cell, strict=True)), "variant": variant.name,
         "signed_error_pct": 100 * (row.predicted_j / row.energy_j - 1), **coefficients}
        for cell, row in cells.iterrows()
    ]


def leave_one_task_out(on: pd.DataFrame, variants: Sequence[Variant], estimator: Estimator) -> pd.DataFrame:
    """Return the signed cell errors of every variant, per LLM, with each task held out once."""
    rows = [
        {"model": model, "held_out_task": task, **row}
        for model, windows in on.groupby("model")
        for task in sorted(windows["task"].unique())
        for variant in variants
        for row in held_out_cells(windows[windows["task"] != task], windows[windows["task"] == task], variant, estimator)
    ]
    return pd.DataFrame(rows)


def summary(errors: pd.DataFrame) -> pd.DataFrame:
    """Return median and max absolute cell error per variant (all held-out tasks) and on held-out RE."""
    absolute = errors.assign(abs_error_pct=errors["signed_error_pct"].abs())
    overall = absolute.groupby("variant", sort=False)["abs_error_pct"].agg(median_pct="median", max_pct="max")
    re = absolute[absolute["held_out_task"] == "re"].groupby("variant", sort=False)["abs_error_pct"].agg(re_median_pct="median", re_max_pct="max")
    return overall.join(re).reset_index()


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the diagnostic tables."""
    args = parse_args(argv)
    windows = pd.read_csv(args.windows)
    assert "mfu_switch" in windows.columns, f"{args.windows} has no MFU columns"
    on = with_derived(windows)
    errors = leave_one_task_out(on, VARIANTS, NonNegativeRelativeLeastSquares())
    tables: dict[str, Callable[[], pd.DataFrame]] = {
        "overhead.csv": lambda: overhead(windows),
        "recompute.csv": lambda: recompute(on),
        "decode_counts.csv": lambda: decode_counts(on),
        "leave_one_task_out.csv": lambda: errors,
        "leave_one_task_out_summary.csv": lambda: summary(errors),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, build in tables.items():
        build().to_csv(args.output_dir / name, index=False)
    print(summary(errors).round(1).to_string(index=False))
    print(f"mfu diagnostics -> {args.output_dir}")


if __name__ == "__main__":
    main()
