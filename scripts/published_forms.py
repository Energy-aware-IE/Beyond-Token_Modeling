"""RQ1: the published energy forms refitted on our windows, next to the final equation (L4c-a).

Every form is fitted per LLM on the same windows, splits and estimator as the ladder, so only the terms differ:

* token-product (Wilkins 2024, p. 5, Eq. 6): all prompt tokens, output tokens and their product (config rung);
* decode-token (Vellaisamy 2026 per output token, the rung used so far): requests and output tokens (config rung);
* decode-step (Vellaisamy 2026, p. 1, Eq. 1): the paper's per-step price: requests and decode steps;
  ``linear in batch`` lets the step price grow with the batch (the paper fits each batch size separately);
* work-time (Niu 2026, p. 6): output tokens, steps, KV reads and the measured time. The paper covers decode only,
  so ``+ prompt`` adds the computed prompt tokens; ``no time`` leaves out the measured time (unknown before a run);
* step-sharing (Luo 2026, p. 6, Eq. 2-3): steps, prompt, squared prompt, output, KV reads, every token computed as in
  the main setup; ``+ prefix cache`` counts computed prompt tokens only (p. 10, 6.7), and ``+ c_pre`` adds our recompute.

Steps are ``N_out / B`` as in our equation; ``measured steps`` uses the engine counter instead (a check). Each form
runs without and with an intercept ``c0``. Time-using forms read an outcome of the predicted run and are marked.
Writes mean cell errors with 90 % LLM x task cluster intervals, per-task errors, paired changes against L4c-a,
coefficients, and the frozen transfer to BFCL.

    uv run python scripts/published_forms.py --ie-b0 <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --bfcl <data>/energy_model/2026-11-18_bfcl/windows.csv --output-dir <data>/energy_model/<date>_published_forms
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from bfcl_transfer import BFCL_OVERRIDE, Source, frozen_transfer, prepared

from energy_ie_llm.analysis.energy_model.cli import ServingReference, evaluations, instantiate_spec
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import (
    ActiveTime,
    BatchSharedDecode,
    Column,
    FeatureTerm,
    Intercept,
    KvReads,
    Ladder,
    PrefillAttention,
    PrefillWithRecompute,
    Rung,
    rung_named,
)
from energy_ie_llm.analysis.energy_model.report import ladder_results
from energy_ie_llm.env import load_environment

DRAWS, SEED = 2000, 0
BASELINE = (512, 16384)
CONFIG_FORMS = ("B Wilkins", "B Vellaisamy", "L3 KV reads (H8)", "X2 L3 + prefill attention")
CELL = ["model", "task", "study", "cell"]


@dataclasses.dataclass(frozen=True)
class PromptSquared(FeatureTerm):
    """Luo's ``sum_r p_r^2`` without cache, with the window's mean prompt length: ``N_in^2 / N_req``."""

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the squared prompt tokens per request, summed."""
        values = windows["n_prompt_tokens"] ** 2 / windows["n_requests"]
        return pd.DataFrame({"prompt_sq": values.astype(float)}, index=windows.index)


def published_rungs(final: Rung) -> tuple[Rung, ...]:
    """Return the forms not yet in the config, without intercept."""
    requests, output = Column("n_requests"), Column("n_gen_tokens")
    prompt, computed = Column("n_prompt_tokens"), Column("n_prompt_tokens_computed")
    steps, kv, time, measured = BatchSharedDecode(), KvReads(), ActiveTime(), Column("engine_steps")
    recompute = next(term for term in final.terms if isinstance(term, PrefillWithRecompute))
    forms: dict[str, tuple[FeatureTerm, ...]] = {
        "Vellaisamy step": (requests, steps),
        "Vellaisamy step (measured steps)": (requests, measured),
        "Vellaisamy step, linear in batch": (requests, steps, output),
        "Niu": (output, steps, kv, time),
        "Niu + prompt": (output, steps, kv, time, computed),
        "Niu, no time": (output, steps, kv),
        "Niu, time only": (output, time),
        "Luo": (steps, prompt, PromptSquared(), output, kv),
        "Luo (measured steps)": (measured, prompt, PromptSquared(), output, kv),
        "Luo + prefix cache": (steps, computed, PrefillAttention(), output, kv),
        "Luo + prefix cache (measured steps)": (measured, computed, PrefillAttention(), output, kv),
        "Luo + prefix cache + recompute": (steps, recompute, PrefillAttention(), output, kv),
        "Ours + time": (output, steps, kv, recompute, time),
    }
    return tuple(Rung(f"P {name}", terms, family="baseline") for name, terms in forms.items())


def with_intercepts(rungs: Sequence[Rung]) -> tuple[Rung, ...]:
    """Return every form without and with ``c0`` (forms that already have one are kept as they are)."""
    plain = [r for r in rungs if not any(isinstance(t, Intercept) for t in r.terms)]
    extra = [dataclasses.replace(r, name=f"{r.name} + c0", terms=(Intercept(), *r.terms)) for r in plain]
    return (*rungs, *extra)


def cluster_interval(cells: pd.DataFrame, column: str, rng: np.random.Generator) -> dict[str, float]:
    """Mean of ``column`` over cells with its 90 % LLM x task cluster bootstrap interval."""
    clusters = [part[column].to_numpy() for _, part in cells.groupby(["model", "task"])]
    size = len(clusters)
    draws = [np.concatenate([clusters[i] for i in rng.integers(0, size, size)]).mean() for _ in range(DRAWS)]
    low, high = np.percentile(draws, [5, 95])
    return {"mean": cells[column].mean(), "low": low, "high": high,
            "clusters_lower": sum(c.mean() < 0 for c in clusters), "n_clusters": size}


def error_table(cells: pd.DataFrame, final: str, timed: frozenset[str]) -> pd.DataFrame:
    """Return per evaluation x estimator x rung the mean cell error, the per-task errors and the change against L4c-a."""
    rng, rows = np.random.default_rng(SEED), []
    for (evaluation, estimator), part in cells.groupby(["evaluation", "estimator"], sort=False):
        wide = part.pivot_table(index=CELL, columns="rung", values="cell_ape_pct")
        assert wide.notna().all().all(), f"{evaluation}: forms are not scored on the same cells"
        for rung in wide.columns:
            frame = wide[rung].rename("ape").reset_index()
            frame["change"] = (wide[rung] - wide[final]).to_numpy()
            score, change = cluster_interval(frame, "ape", rng), cluster_interval(frame, "change", rng)
            rows.append({"evaluation": evaluation, "estimator": estimator, "rung": rung, "n_cells": len(frame),
                         "mean": score["mean"], "low": score["low"], "high": score["high"],
                         "median": frame["ape"].median(), "max": frame["ape"].max(),
                         "uses_measured_time": rung in timed,
                         "minus_ours": change["mean"], "minus_ours_low": change["low"], "minus_ours_high": change["high"],
                         "clusters_better_than_ours": change["clusters_lower"], "n_clusters": change["n_clusters"],
                         **{f"mean_{t}": v for t, v in frame.groupby("task")["ape"].mean().items()},
                         **{f"mean_{m}": v for m, v in frame.groupby("model")["ape"].mean().items()}})
    return pd.DataFrame(rows)


def coefficients(windows: pd.DataFrame, rungs: Sequence[Rung], estimator: Estimator) -> pd.DataFrame:
    """Return each form's coefficients per LLM, fitted on all windows."""
    rows = []
    for rung in rungs:
        for model, part in windows.groupby("model"):
            fitted = estimator.fit(rung.design(part), part["energy_j"])
            rows += [{"rung": rung.name, "model": model, "term": k, "value": v} for k, v in fitted.coefficients.items()]
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    """Score all forms on the IE evaluations and on BFCL, and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ie-b0", type=Path, required=True)
    parser.add_argument("--bfcl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    load_environment()
    config = load_config(DEFAULT_CONFIG)
    rungs = instantiate_spec(config.ladder, Ladder).rungs
    final = rung_named(rungs, config.final_rung)
    forms = with_intercepts((*(rung_named(rungs, name) for name in CONFIG_FORMS), *published_rungs(final)))
    windows = prepared(args.ie_b0, config)
    main_estimator = instantiate_spec(config.estimator, Estimator)
    estimators = (main_estimator, instantiate_spec(config.reference_estimator, Estimator))
    print("windows", len(windows), "missing engine_steps", int(windows["engine_steps"].isna().sum()))
    ratio = windows["engine_steps"] / (windows["n_gen_tokens"] / windows["running_mean"])
    print("engine_steps / (N_out/B):", ratio.groupby([windows["model"], windows["task"]]).median().round(2).to_dict())
    scored = [e for e in evaluations(windows, ServingReference(*BASELINE), 10, 0)]
    _, cells = ladder_results(scored, (final, *forms), estimators)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timed = frozenset(r.name for r in forms if any(isinstance(t, ActiveTime) for t in r.terms))
    errors = error_table(cells, final.name, timed)
    errors.to_csv(args.output_dir / "form_errors.csv", index=False)
    coefficients(windows, (final, *forms), main_estimator).to_csv(args.output_dir / "coefficients.csv", index=False)
    bfcl_config = load_config(DEFAULT_CONFIG, (BFCL_OVERRIDE,))
    bfcl = prepared(args.bfcl, bfcl_config)
    transfer = pd.concat([frozen_transfer(r, Source("B0", windows), bfcl, main_estimator) for r in (final, *forms)])
    transfer["ape"] = transfer["signed_error_pct"].abs()
    transfer.to_csv(args.output_dir / "bfcl_cells.csv", index=False)
    by_model = transfer.pivot_table(index="rung", columns="model", values="ape", aggfunc="median")
    by_model["all_median"], by_model["all_max"] = transfer.groupby("rung")["ape"].median(), transfer.groupby("rung")["ape"].max()
    by_model.to_csv(args.output_dir / "bfcl_summary.csv")
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    shown = errors[errors["estimator"] == type(main_estimator).__name__]
    print(shown.drop(columns=["estimator", "n_cells", "n_clusters"]).round(2).to_string(index=False))
    print(by_model.round(2).to_string())


if __name__ == "__main__":
    main()
