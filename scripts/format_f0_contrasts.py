"""RQ2 format contrasts on F0_format_order: do output formats act only through token counts?

F0's BF16 arms differ from plain JSON by one thing each (decisions register 2026-11-17): A = JSON+schema with
xgrammar (the grammar), C = DST (the format); B = plain JSON without the stop string is the reference. The final
rung (L4c-a, no format term) is fitted per LLM on all B0 IE windows and **frozen**; it predicts every F0 window.
Per run (repetition) the measured and predicted energies are summed over the run's windows. Per LLM x task x arm:

* measured effect: Welch t on log run energy, arm vs B (ratio of geometric means, 90 % t interval);
* predicted effect: the same ratio of the frozen predictions (what the token counts alone imply);
* residual effect: Welch t on log(measured / predicted), arm vs B — the format's cost beyond its token counts.
  Holm-adjusted p-values within one family (all arm x LLM x task contrasts), statistics rules 1-4
  (``docs/handoff/ics2027_statistics_rules.md``);
* time / power split: log energy ratio = log time ratio + log mean-power ratio (time = summed window time);
* quality: F1 change from the maintainer's paired document bootstrap of F0 (``repetitions: fixed``, so draw b of
  every arm scores the same document resample; rule 7): 95 % percentile interval, and equivalence (TOST) when the
  90 % interval lies inside +-1 pp; F1 per joule change = F1 ratio / energy ratio, 90 % interval from the
  bootstrap variance of log F1 ratio plus the Welch variance of log energy ratio. The plug-in F1 is asserted equal
  to the rescored run F1 of ``data/quality`` (issue #18 re-scoring).

A cross-campaign contrast adds the stop string: B0's plain JSON (stop string ``}``) at the post-fix baseline cell
vs F0's B, labelled as such (another campaign and week). Outputs (``<output-dir>``): ``f0_runs.csv`` (per run, with
each term's predicted energy), ``f0_contrasts.csv``, ``f0_terms.csv`` (each F0 arm's predicted change split by
equation term, in % of the reference's predicted energy).

    uv run python scripts/format_f0_contrasts.py --ie-b0 data/energy_model/2026-11-14_ladder2/windows.csv \
        --f0 data/energy_model/2026-11-27_f0/windows.csv --quality data/quality/2026-11-27_run_quality.csv \
        --f1-draws $MAIN_DATA_ROOT/agent/outputs/analysis/F0_format_order/bootstrap/n10k_s20260925_units \
        --output-dir data/energy_model/2026-11-27_f0/contrasts
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from energy_ie_llm.analysis.energy_model.cli import (
    instantiate_spec,
    ladder_windows,
    reused_windows,
    usable_windows,
)
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import (
    DEFAULT_CONFIG,
    EnergyModelConfig,
    load_config,
)
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, rung_named
from energy_ie_llm.analysis.quant_format.inference import holm_adjusted
from energy_ie_llm.env import load_environment

F0_OVERRIDE = Path("config/analysis/energy_model_f0.yaml")
F0_STUDY = "F0_format_order"
REFERENCE = "json/none"
BASELINE = (512, 16384)
CONFIDENCE = 0.90
F1_MARGIN_PP = 1.0
# F0's format labels in the bootstrap draws -> our file_type/decoding label.
DRAW_FORMATS = {"json__none__none__no_stop": REFERENCE, "json__json_schema__xgrammar__fewshot_order": "json/xgrammar",
                "dst__none__none__fewshot_order": "dst/none"}
F0_PAIRING = "F0 arm vs F0 plain JSON"
RUN_KEY = ["study", "model", "task", "fmt", "cell", "repetition"]


@dataclass(frozen=True)
class Contrast:
    """One arm vs reference comparison: the arm's runs, the reference's runs and how it was paired."""

    model: str
    task: str
    arm: str
    pairing: str
    runs: pd.DataFrame
    reference: pd.DataFrame


def prepared(path: Path, config: EnergyModelConfig) -> pd.DataFrame:
    """Return a written ``windows.csv`` as the ladder sees it (filter, cached share, flag-off twins), with ``fmt``."""
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = ladder_windows(usable_windows(reused_windows(path, config, keep)), config)
    return windows.assign(fmt=windows["file_type"] + "/" + windows["decoding"])


def frozen_contributions(rung: Rung, train: pd.DataFrame, target: pd.DataFrame, estimator: Estimator) -> pd.DataFrame:
    """Fit ``rung`` per LLM on ``train``; return per ``target`` window each term's predicted energy (no refit).

    Columns are the rung's terms (coefficient x feature); their row sum is the frozen prediction.
    """
    parts = []
    for model, windows in target.groupby("model"):
        source = train[train["model"] == model]
        assert len(source), f"no training windows of {model}"
        fitted = estimator.fit(rung.design(source), source["energy_j"])
        design = rung.design(windows)[fitted.coefficients.index]
        parts.append(design.astype(float).mul(fitted.coefficients.astype(float), axis=1))
    contributions = pd.concat(parts)
    assert contributions.index.equals(contributions.index.unique()) and len(contributions) == len(target), \
        "prediction misses windows"
    assert contributions.notna().all().all(), "a term is missing for an LLM"
    return contributions


def run_table(windows: pd.DataFrame, contributions: pd.DataFrame) -> pd.DataFrame:
    """Return per run the summed measured and predicted energy, each term's predicted energy and the token counts."""
    terms = {f"term_{name}": windows.index.map(contributions[name]) for name in contributions.columns}
    framed = windows.assign(predicted_j=contributions.sum(axis=1), **terms)
    runs = framed.groupby(RUN_KEY, sort=True).agg(
        energy_j=("energy_j", "sum"), predicted_j=("predicted_j", "sum"), time_s=("time_s", "sum"),
        n_gen_tokens=("n_gen_tokens", "sum"),
        n_prompt_tokens_computed=("n_prompt_tokens_computed", "sum"), n_windows=("energy_j", "size"),
        **{column: (column, "sum") for column in terms},
    ).reset_index()
    assert (runs["energy_j"] > 0).all() and (runs["predicted_j"] > 0).all(), "non-positive run energy"
    return runs


def term_rows(contrast: Contrast) -> list[dict[str, object]]:
    """Return each term's share of the predicted change: (mean arm term - mean reference term) / mean reference total.

    Arithmetic means of run sums, so the terms add up exactly to the arithmetic predicted change (close to the
    geometric ``predicted_pct`` of ``f0_contrasts.csv``; the figure sets the stack next to the measured geometric change).
    """
    a, r = contrast.runs, contrast.reference
    total = r["predicted_j"].mean()
    rows = [{"model": contrast.model, "task": contrast.task, "arm": contrast.arm,
             "term": column.removeprefix("term_"), "delta_pct_of_reference": 100 * (a[column].mean() - r[column].mean()) / total}
            for column in a.columns if column.startswith("term_")]
    assert abs(sum(row["delta_pct_of_reference"] for row in rows)
               - 100 * (a["predicted_j"].mean() / total - 1)) < 1e-6, "terms do not add up to the predicted change"
    return rows


def f1_draws(directory: Path) -> pd.DataFrame:
    """Return the BF16 F1 bootstrap draws of F0 (task, model, fmt, bootstrap_i, F1) from the maintainer's output."""
    parts = []
    for task in ("ner", "masakha"):
        draws = pd.read_parquet(directory / f"{task}_bootstrap_draws.parquet", columns=["task", "model", "quantization", "format", "bootstrap_i", "F1"])
        draws = draws[draws["quantization"].astype(str) == "none"].astype({"task": str, "model": str, "format": str})
        parts.append(draws.assign(fmt=draws["format"].map(DRAW_FORMATS)))
    out = pd.concat(parts, ignore_index=True)
    assert out["fmt"].notna().all(), "unknown F0 format label in the draws"
    settings = [json.loads((directory / f"{task}_bootstrap_settings.json").read_text()) for task in ("ner", "masakha")]
    assert all(entry.get("repetitions") == "fixed" for entry in settings), "draws are not paired (repetitions != fixed)"
    return out[["task", "model", "fmt", "bootstrap_i", "F1"]]


def assert_draws_match_quality(draws: pd.DataFrame, quality: pd.DataFrame, runs: pd.DataFrame) -> None:
    """Assert that the plug-in (draw mean) F1 of every F0 cell equals its rescored run F1 (to 1e-3)."""
    f0 = quality[(quality["study"] == F0_STUDY)].merge(runs[["cell", "fmt", "model", "task"]].drop_duplicates(), on=["cell", "model", "task"])
    assert f0["ner_rescored"].all(), "F0 run F1 is not rescored (issue #18)"
    run_f1 = f0.groupby(["task", "model", "fmt"])["ner_f1"].mean()
    plug_in = draws.groupby(["task", "model", "fmt"])["F1"].mean()
    joined = pd.concat([run_f1, plug_in], axis=1, join="inner")
    assert len(joined) == len(run_f1), "draws miss F0 cells"
    assert np.allclose(joined["ner_f1"], joined["F1"], atol=1e-3), "bootstrap F1 differs from the rescored run F1"


def f1_effect(draws: pd.DataFrame, model: str, task: str, arm: str) -> dict[str, float]:
    """Return the paired-bootstrap F1 change (pp) of ``arm`` vs plain JSON, its intervals, and log-ratio draws' spread."""
    part = draws[(draws["model"] == model) & (draws["task"] == task)].pivot(index="bootstrap_i", columns="fmt", values="F1")
    assert {arm, REFERENCE} <= set(part.columns) and part.notna().all().all(), f"{model} {task}: missing F1 draws"
    diff = 100 * (part[arm] - part[REFERENCE])
    log_ratio = np.log(part[arm] / part[REFERENCE])
    low90, high90 = np.percentile(diff, [5, 95])
    return {"f1_ref": float(part[REFERENCE].mean()), "f1_delta_pp": float(diff.mean()),
            "f1_low95": float(np.percentile(diff, 2.5)), "f1_high95": float(np.percentile(diff, 97.5)),
            "f1_equivalent": bool(-F1_MARGIN_PP < low90 and high90 < F1_MARGIN_PP),
            "f1_log_ratio": float(np.log(part[arm].mean() / part[REFERENCE].mean())), "f1_log_sd": float(log_ratio.std(ddof=1))}


def welch_log(arm: np.ndarray, reference: np.ndarray) -> tuple[float, float, float, float]:
    """Return the ratio of geometric means (%), its 90 % Welch t interval (%) and the two-sided p-value."""
    assert len(arm) >= 2 and len(reference) >= 2, "Welch needs two repetitions per side"
    test = stats.ttest_ind(np.log(arm), np.log(reference), equal_var=False)
    low, high = test.confidence_interval(CONFIDENCE)
    diff = np.log(arm).mean() - np.log(reference).mean()
    return 100 * np.expm1(diff), 100 * np.expm1(low), 100 * np.expm1(high), float(test.pvalue)


def log_se(arm: np.ndarray, reference: np.ndarray) -> float:
    """Return the Welch standard error of the difference of mean logs."""
    return float(np.sqrt(np.var(np.log(arm), ddof=1) / len(arm) + np.var(np.log(reference), ddof=1) / len(reference)))


def quality_columns(contrast: Contrast, draws: pd.DataFrame | None) -> dict[str, object]:
    """Return the F1 and F1-per-joule change of an F0 contrast (empty for the cross-campaign rows)."""
    if draws is None or contrast.pairing != F0_PAIRING:
        return {}
    a, r = contrast.runs["energy_j"].to_numpy(), contrast.reference["energy_j"].to_numpy()
    f1 = f1_effect(draws, contrast.model, contrast.task, contrast.arm)
    log_eff = f1["f1_log_ratio"] - (np.log(a).mean() - np.log(r).mean())
    half = stats.norm.ppf(0.5 + CONFIDENCE / 2) * np.hypot(f1["f1_log_sd"], log_se(a, r))
    return {**{k: v for k, v in f1.items() if not k.startswith("f1_log")},
            "f1_per_j_pct": 100 * np.expm1(log_eff), "f1_per_j_low": 100 * np.expm1(log_eff - half),
            "f1_per_j_high": 100 * np.expm1(log_eff + half)}


def contrast_row(contrast: Contrast, draws: pd.DataFrame | None = None) -> dict[str, object]:
    """Return the measured, predicted and residual effects, the time / power split and the quality change."""
    a, r = contrast.runs, contrast.reference
    measured = welch_log(a["energy_j"].to_numpy(), r["energy_j"].to_numpy())
    log_time = np.log(a["time_s"]).mean() - np.log(r["time_s"]).mean()
    log_energy = np.log(a["energy_j"]).mean() - np.log(r["energy_j"]).mean()
    residual = welch_log((a["energy_j"] / a["predicted_j"]).to_numpy(), (r["energy_j"] / r["predicted_j"]).to_numpy())
    predicted = 100 * np.expm1(np.log(a["predicted_j"]).mean() - np.log(r["predicted_j"]).mean())
    return {
        "pairing": contrast.pairing, "model": contrast.model, "task": contrast.task, "arm": contrast.arm,
        "n_arm": len(a), "n_reference": len(r),
        "output_tokens_pct": 100 * (a["n_gen_tokens"].mean() / r["n_gen_tokens"].mean() - 1),
        "measured_pct": measured[0], "measured_low": measured[1], "measured_high": measured[2], "measured_p": measured[3],
        "predicted_pct": predicted,
        "residual_pct": residual[0], "residual_low": residual[1], "residual_high": residual[2], "residual_p": residual[3],
        "time_pct": 100 * np.expm1(log_time), "power_pct": 100 * np.expm1(log_energy - log_time),
        "time_share_of_log_energy": log_time / log_energy if abs(log_energy) > 1e-9 else np.nan,
        **quality_columns(contrast, draws),
    }


def f0_contrasts(runs: pd.DataFrame) -> list[Contrast]:
    """Return every F0 arm vs F0's plain JSON (B) within LLM x task."""
    f0 = runs[runs["study"] == F0_STUDY]
    out = []
    for (model, task), part in f0.groupby(["model", "task"], sort=True):
        reference = part[part["fmt"] == REFERENCE]
        assert reference["cell"].nunique() == 1, f"{model} {task}: F0 needs one plain-JSON cell"
        for arm, runs_arm in part[part["fmt"] != REFERENCE].groupby("fmt", sort=True):
            out.append(Contrast(model, task, arm, F0_PAIRING, runs_arm, reference))
    return out


def stop_string_contrasts(runs: pd.DataFrame) -> list[Contrast]:
    """Return B0's plain JSON with the stop string vs F0's plain JSON without it (cross-campaign, baseline cell)."""
    out = []
    for (model, task), f0 in runs[(runs["study"] == F0_STUDY) & (runs["fmt"] == REFERENCE)].groupby(["model", "task"]):
        b0 = runs[(runs["study"] != F0_STUDY) & (runs["model"] == model) & (runs["task"] == task) & (runs["fmt"] == REFERENCE)]
        assert b0["study"].nunique() == 1, f"{model} {task}: expected one B0 post-fix baseline study, got {b0['study'].unique()}"
        out.append(Contrast(model, task, "json/none with stop string (B0)", "B0 vs F0, cross-campaign", b0, f0))
    return out


def baseline_b0(windows: pd.DataFrame) -> pd.DataFrame:
    """Return B0's post-fix plain-JSON windows at the baseline cell of the F0 tasks."""
    chosen = windows[(windows["max_num_seqs"] == BASELINE[0]) & (windows["max_num_batched_tokens"] == BASELINE[1])
                     & (windows["client_protocol"] == "post") & (windows["fmt"] == REFERENCE)]
    return chosen


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ie-b0", type=Path, required=True, help="windows.csv of the B0 ladder run (training)")
    parser.add_argument("--f0", type=Path, required=True, help="windows.csv of the F0 energy-model run")
    parser.add_argument("--quality", type=Path, required=True, help="per-run quality table (rescored NER F1)")
    parser.add_argument("--f1-draws", type=Path, required=True, help="maintainer's F0 bootstrap output directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-run table and the contrasts."""
    load_environment()
    args = parse_args(argv)
    config = load_config(DEFAULT_CONFIG)
    assert config.final_rung, "config has no final_rung"
    rung = rung_named(instantiate_spec(config.ladder, Ladder).rungs, config.final_rung)
    estimator = instantiate_spec(config.estimator, Estimator)
    b0 = prepared(args.ie_b0, config)
    f0 = prepared(args.f0, load_config(DEFAULT_CONFIG, [F0_OVERRIDE]))
    assert set(f0["study"]) == {F0_STUDY}, f"unexpected studies in --f0: {set(f0['study'])}"
    # The B0 reference runs of the stop-string contrast are predicted by the same frozen fit.
    reference = baseline_b0(b0[b0["task"].isin(f0["task"].unique())])
    target = pd.concat([f0, reference], ignore_index=True)
    runs = run_table(target, frozen_contributions(rung, b0, target, estimator))
    draws = f1_draws(args.f1_draws)
    assert_draws_match_quality(draws, pd.read_csv(args.quality, low_memory=False), runs)
    table = pd.DataFrame([contrast_row(c, draws) for c in f0_contrasts(runs) + stop_string_contrasts(runs)])
    # Holm within the F0 family (all arm x LLM x task contrasts); the cross-campaign rows form their own family.
    for _pairing, part in table.groupby("pairing"):
        for column in ("measured", "residual"):
            table.loc[part.index, f"{column}_p_holm"] = holm_adjusted(part[f"{column}_p"].to_numpy())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "f0_runs.csv", index=False)
    table.to_csv(args.output_dir / "f0_contrasts.csv", index=False)
    # Decomposition of each F0 arm's predicted change by equation term (format figure).
    pd.DataFrame([row for c in f0_contrasts(runs) for row in term_rows(c)]).to_csv(
        args.output_dir / "f0_terms.csv", index=False)
    shown = ["pairing", "model", "task", "arm", "output_tokens_pct", "measured_pct", "time_pct", "power_pct",
             "predicted_pct", "residual_pct", "residual_p_holm", "f1_ref", "f1_delta_pp", "f1_low95", "f1_high95",
             "f1_equivalent", "f1_per_j_pct", "f1_per_j_low", "f1_per_j_high"]
    print(table[shown].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
