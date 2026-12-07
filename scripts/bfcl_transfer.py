"""RQ4: does the energy equation fitted on the IE tasks predict BFCL energy with frozen coefficients?

Fits each rung per LLM on all IE windows of one generation (B0: the ladder's windows; B2: the post-fix
MFU grid) and predicts every BFCL window of ``B3_bfcl_grid`` (one window per run: 1240 requests),
without refitting. Writes into ``<output-dir>``:

* ``transfer_cells.csv``: signed error per rung x source x LLM x protocol x serving cell (mean over the
  repetitions of measured and predicted energy);
* ``transfer_summary.csv``: median / max absolute cell error per rung x source x LLM and whether the
  thresholds fixed before the BFCL runs hold (median <= 10 %, max <= 20 % per LLM; decisions register
  2026-11-17);
* ``within_bfcl.csv``: the same rungs fitted on BFCL itself, scored on held-out serving cells (leave one
  cell out per LLM): the accuracy ceiling for this equation on BFCL;
* ``token_profile.csv``: per LLM x protocol and per IE task the per-request prompt, computed prompt,
  output tokens and preemptions per 1000 requests (RQ4 wording: similar token profile);
* ``transfer_intervals.csv``: per rung x source x cell the signed error as the mean over repetitions of
  log(predicted / measured) with its 90 % t interval (3 repetitions; statistics rules 1-3), and whether the
  interval covers 0 (error not resolved from repetition noise); ``transfer_interval_summary.csv`` per rung x
  source x LLM. The threshold verdict stays a point statement (thresholds fixed before the runs);
* ``protocol_cells.csv``: per LLM serving both protocols x serving cell, fc vs pycall (final rung, B0 fit): measured
  change (Welch t on log run energy, 90 % interval, Holm within the LLM), the change the frozen equation predicts
  from the token counts, the residual (Welch on log(measured / predicted)), the time / power split and the token
  changes; ``protocol_summary.csv`` per LLM (median and range over the cells, Holm detections);
* with ``--bfcl-runs-root``: ``predictive_transfer_cells.csv`` / ``predictive_transfer_summary.csv``, the final rung
  fitted on B0 IE (measured inputs) predicting BFCL **before its runs**: output length and prefix-cache share from a
  50-request pilot (another BFCL run of the same LLM x protocol), preemptions from KV overload (slope learned on the
  LLM's IE windows), running requests from the KV capacity (calibrated on the LLM's IE windows); capacity from the
  BFCL runs' server start (``predictive.py`` estimates, A5). Thresholds as above, for orientation (not pre-set for
  the predictive use).

    uv run python scripts/bfcl_transfer.py --ie-b0 data/energy_model/2026-11-14_ladder2/windows.csv \
        --ie-b2 data/energy_model/2026-11-17_mfu/windows.csv \
        --bfcl data/energy_model/2026-11-18_bfcl/windows.csv --output-dir data/energy_model/2026-11-18_bfcl/transfer
"""

from __future__ import annotations

import argparse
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
from energy_ie_llm.analysis.energy_model.predictive import (
    KV_BLOCKS,
    CapacityParallelism,
    CapacityPreemptions,
    Combined,
    InputEstimate,
    PilotCachedShare,
    PilotOutputLength,
    PredictiveInputs,
    PredictiveSettings,
    block_sizes,
    kv_capacity,
    pilot_draw,
    pilot_lengths,
    read_template,
    with_pilot_shares,
)
from energy_ie_llm.analysis.quant_format.inference import holm_adjusted
from energy_ie_llm.env import load_environment

MFU_OVERRIDE = Path("config/analysis/energy_model_mfu.yaml")
BFCL_OVERRIDE = Path("config/analysis/energy_model_bfcl.yaml")
SERVING = ["max_num_seqs", "max_num_batched_tokens"]
CELL_KEY = ["model", "file_type", *SERVING]
MEDIAN_LIMIT, MAX_LIMIT = 10.0, 20.0
CONFIDENCE = 0.90
# Rungs whose terms exist on both task families (no IE format shifts); the final rung is L4c-a.
DEFAULT_RUNGS = ("L1 computed prompt (H5)", "L2 batch-shared decode (H7)", "L3 KV reads (H8)",
                 "L4c-a recompute as prefill, ours", "B Wilkins", "B Vellaisamy", "B option 1")


@dataclass(frozen=True)
class Source:
    """IE windows one transfer is fitted on."""

    name: str
    windows: pd.DataFrame


def prepared(path: Path, config: EnergyModelConfig) -> pd.DataFrame:
    """Return a written ``windows.csv`` as the ladder sees it (filter, cached share, flag-off twins)."""
    keep = instantiate_spec(config.filter, WindowFilter)
    return ladder_windows(usable_windows(reused_windows(path, config, keep)), config)


def cell_errors(windows: pd.DataFrame, predicted: pd.Series) -> pd.DataFrame:
    """Return the signed error of mean predicted vs mean measured energy per BFCL cell."""
    cells = windows.assign(predicted_j=predicted).groupby(CELL_KEY)[["energy_j", "predicted_j"]].mean().reset_index()
    return cells.assign(signed_error_pct=100 * (cells["predicted_j"] / cells["energy_j"] - 1))


def frozen_predictions(rung: Rung, source: Source, bfcl: pd.DataFrame, estimator: Estimator) -> pd.Series:
    """Fit ``rung`` per LLM on the source's IE windows and return the prediction of every BFCL window."""
    parts = []
    for model, target in bfcl.groupby("model"):
        train = source.windows[source.windows["model"] == model]
        assert len(train), f"{source.name} has no windows of {model}"
        fitted = estimator.fit(rung.design(train), train["energy_j"])
        parts.append(pd.Series(fitted.predict(rung.design(target)[fitted.coefficients.index]), index=target.index))
    predicted = pd.concat(parts)
    assert len(predicted) == len(bfcl) and predicted.index.is_unique, "a BFCL window lacks a prediction"
    return predicted


def frozen_transfer(rung: Rung, source: Source, bfcl: pd.DataFrame, estimator: Estimator) -> pd.DataFrame:
    """Return the signed cell errors of ``rung`` fitted on the source and frozen on BFCL."""
    return cell_errors(bfcl, frozen_predictions(rung, source, bfcl, estimator)).assign(rung=rung.name, source=source.name)


def interval_errors(rung: Rung, source: Source, bfcl: pd.DataFrame, estimator: Estimator) -> pd.DataFrame:
    """Return per BFCL cell the mean log(predicted / measured) over repetitions with its 90 % t interval (in %)."""
    ratio = np.log(frozen_predictions(rung, source, bfcl, estimator) / bfcl["energy_j"])
    runs = bfcl.assign(log_ratio=ratio).groupby([*CELL_KEY, "repetition"])["log_ratio"].sum(min_count=1)
    assert bfcl.groupby([*CELL_KEY, "repetition"]).size().max() == 1, "BFCL runs must be one window each"
    rows = []
    for key, values in runs.groupby(level=CELL_KEY):
        assert len(values) >= 2, f"{key}: fewer than two repetitions"
        mean, sem = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
        half = stats.t.ppf(0.5 + CONFIDENCE / 2, len(values) - 1) * sem
        rows.append({**dict(zip(CELL_KEY, key, strict=True)), "n_reps": len(values),
                     "signed_error_pct": 100 * np.expm1(mean), "error_low_pct": 100 * np.expm1(mean - half),
                     "error_high_pct": 100 * np.expm1(mean + half), "covers_zero": bool(mean - half <= 0 <= mean + half)})
    return pd.DataFrame(rows).assign(rung=rung.name, source=source.name)


def interval_summary(intervals: pd.DataFrame) -> pd.DataFrame:
    """Return per rung x source x LLM the median / max |error|, the largest |bound| and the cells resolved from noise."""
    bounds = intervals[["error_low_pct", "error_high_pct"]].abs().max(axis=1)
    table = intervals.assign(abs_error_pct=intervals["signed_error_pct"].abs(), abs_bound_pct=bounds)
    return table.groupby(["rung", "source", "model"], sort=False).agg(
        cells=("abs_error_pct", "size"), median_abs_error_pct=("abs_error_pct", "median"),
        max_abs_error_pct=("abs_error_pct", "max"), max_abs_bound_pct=("abs_bound_pct", "max"),
        cells_covering_zero=("covers_zero", "sum")).reset_index()


def welch_log(arm: np.ndarray, reference: np.ndarray) -> tuple[float, float, float, float]:
    """Return the ratio of geometric means (%), its 90 % Welch t interval (%) and the p-value."""
    test = stats.ttest_ind(np.log(arm), np.log(reference), equal_var=False)
    low, high = test.confidence_interval(CONFIDENCE)
    diff = np.log(arm).mean() - np.log(reference).mean()
    return 100 * np.expm1(diff), 100 * np.expm1(low), 100 * np.expm1(high), float(test.pvalue)


def protocol_cell(fc: pd.DataFrame, pycall: pd.DataFrame) -> dict[str, float]:
    """Return fc vs pycall of one LLM x serving cell: measured, predicted, residual, time / power, tokens."""
    measured = welch_log(fc["energy_j"].to_numpy(), pycall["energy_j"].to_numpy())
    residual = welch_log((fc["energy_j"] / fc["predicted_j"]).to_numpy(),
                         (pycall["energy_j"] / pycall["predicted_j"]).to_numpy())
    log_e = np.log(fc["energy_j"]).mean() - np.log(pycall["energy_j"]).mean()
    log_t = np.log(fc["time_s"]).mean() - np.log(pycall["time_s"]).mean()
    return {"n_fc": len(fc), "n_pycall": len(pycall),
            "measured_pct": measured[0], "measured_low": measured[1], "measured_high": measured[2], "measured_p": measured[3],
            "predicted_pct": 100 * np.expm1(np.log(fc["predicted_j"]).mean() - np.log(pycall["predicted_j"]).mean()),
            "residual_pct": residual[0], "residual_low": residual[1], "residual_high": residual[2], "residual_p": residual[3],
            "time_pct": 100 * np.expm1(log_t), "power_pct": 100 * np.expm1(log_e - log_t),
            "output_tokens_pct": 100 * (fc["n_gen_tokens"].mean() / pycall["n_gen_tokens"].mean() - 1),
            "computed_prompt_pct": 100 * (fc["n_prompt_tokens_computed"].mean() / pycall["n_prompt_tokens_computed"].mean() - 1)}


def protocol_contrasts(rung: Rung, source: Source, bfcl: pd.DataFrame, estimator: Estimator) -> pd.DataFrame:
    """Return fc vs pycall per serving cell of every LLM that serves both protocols, Holm within the LLM."""
    assert bfcl.groupby([*CELL_KEY, "repetition"]).size().max() == 1, "BFCL runs must be one window each"
    runs = bfcl.assign(predicted_j=frozen_predictions(rung, source, bfcl, estimator))
    rows = []
    for model, part in runs.groupby("model", sort=True):
        # An LLM serving one protocol only (Llama 70B: pycall) has no protocol contrast.
        if set(part["file_type"]) != {"fc", "pycall"}:
            continue
        cells = []
        for cell, both in part.groupby(SERVING, sort=True):
            fc, pycall = both[both["file_type"] == "fc"], both[both["file_type"] == "pycall"]
            assert len(fc) >= 2 and len(pycall) >= 2, f"{model} {cell}: fewer than two runs per protocol"
            cells.append({"model": model, **dict(zip(SERVING, cell, strict=True)), **protocol_cell(fc, pycall)})
        table = pd.DataFrame(cells)
        for column in ("measured", "residual"):
            table[f"{column}_p_holm"] = holm_adjusted(table[f"{column}_p"].to_numpy())
        rows.append(table)
    assert rows, "no LLM serves both protocols"
    return pd.concat(rows, ignore_index=True).assign(rung=rung.name, source=source.name)


def protocol_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM the median and range over cells of each fc vs pycall effect and the Holm detections."""
    columns = ["measured_pct", "predicted_pct", "residual_pct", "time_pct", "power_pct", "output_tokens_pct",
               "computed_prompt_pct"]
    grouped = cells.groupby("model")
    table = grouped[columns].agg(["median", "min", "max"])
    table.columns = [f"{column}_{stat}" for column, stat in table.columns]
    detected = grouped.agg(n_cells=("measured_pct", "size"),
                           measured_detected=("measured_p_holm", lambda p: int((p < 1 - CONFIDENCE).sum())),
                           residual_detected=("residual_p_holm", lambda p: int((p < 1 - CONFIDENCE).sum())))
    return detected.join(table).reset_index()


# Before-run estimates of the BFCL inputs (A5): pilot output length and cache share, then KV-capacity preemptions
# and parallelism; the order respects Combined's rule (an estimate reads only inputs not replaced later).
PREDICTIVE = Combined((PilotCachedShare(), PilotOutputLength(), CapacityPreemptions(), CapacityParallelism(calibrated=True)))
TEMPLATE_PREFIX = Path("data/energy_model/2026-11-28_template_share/template_prefix.csv")
# KV capacity of the IE training windows (written by energy-model-predictive on the B0 windows).
IE_CAPACITY = Path("data/energy_model/2026-11-28_predictive/kv_capacity.csv")


def bfcl_predictive_inputs(bfcl: pd.DataFrame, runs_root: Path, workers: int,
                           settings: PredictiveSettings) -> dict[int, PredictiveInputs]:
    """Return per pilot draw the pilots (with their measured cache share) and the KV pool of the BFCL runs."""
    pilots = pilot_lengths(bfcl, runs_root, settings.pilot_size, settings.pilot_seeds, workers, settings.sampler)
    assert IE_CAPACITY.is_file(), f"missing {IE_CAPACITY} (run energy-model-predictive first)"
    capacity = pd.concat([pd.read_csv(IE_CAPACITY), kv_capacity(bfcl, runs_root, workers)], ignore_index=True)
    assert not capacity.duplicated(["model", "task", "max_num_batched_tokens"]).any(), "overlapping capacity keys"
    assert KV_BLOCKS in capacity.columns and capacity[KV_BLOCKS].notna().all(), \
        f"{IE_CAPACITY} lacks {KV_BLOCKS} (rerun energy-model-predictive)"
    blocks = block_sizes(read_template(TEMPLATE_PREFIX))
    return {seed: PredictiveInputs(with_pilot_shares(pilot_draw(pilots, seed), bfcl), capacity, None, blocks,
                                   settings.state_groups)
            for seed in settings.pilot_seeds}


def draw_table(summaries: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM the mean, minimum and maximum over pilot draws of the median and maximum cell error."""
    grouped = summaries.groupby(["rung", "source", "model"], sort=False)
    table = grouped[["median_pct", "max_pct"]].agg(["mean", "min", "max"])
    table.columns = [f"{column}_{statistic}" for column, statistic in table.columns]
    return table.join(grouped["pilot_seed"].nunique().rename("n_draws")).join(
        grouped["passes"].mean().rename("passing_share")).reset_index()


def predictive_transfer(rung: Rung, source: Source, bfcl: pd.DataFrame, estimator: Estimator,
                        estimate: InputEstimate, inputs: PredictiveInputs) -> pd.DataFrame:
    """Return the signed cell errors of the frozen rung on BFCL inputs estimated before the runs."""
    parts = []
    for model, target in bfcl.groupby("model"):
        train = source.windows[source.windows["model"] == model]
        fitted = estimator.fit(rung.design(train), train["energy_j"])
        # Estimates learn only from the LLM's IE windows (slope, calibration); the BFCL inputs come from pilots.
        estimated = estimate.apply(train, target, inputs)
        parts.append(pd.Series(fitted.predict(rung.design(estimated)[fitted.coefficients.index]), index=target.index))
    predicted = pd.concat(parts)
    assert len(predicted) == len(bfcl) and predicted.index.is_unique, "a BFCL window lacks a prediction"
    return cell_errors(bfcl, predicted).assign(rung=rung.name, source=source.name, scenario=estimate.label)


def within_bfcl(rung: Rung, bfcl: pd.DataFrame, estimator: Estimator) -> pd.DataFrame:
    """Fit ``rung`` on BFCL per LLM leaving one serving cell out at a time; return held-out cell errors."""
    parts = []
    for _model, windows in bfcl.groupby("model"):
        design = rung.design(windows)
        for _cell, held in windows.groupby(SERVING):
            train = ~windows.index.isin(held.index)
            fitted = estimator.fit(design[train], windows.loc[train, "energy_j"])
            predicted = pd.Series(fitted.predict(design.loc[held.index]), index=held.index)
            parts.append(cell_errors(held, predicted))
    return pd.concat(parts).assign(rung=rung.name, source="BFCL (held-out serving cell)")


def summary(errors: pd.DataFrame) -> pd.DataFrame:
    """Return per rung x source x LLM the median / max absolute cell error and the threshold verdict."""
    absolute = errors.assign(abs_error_pct=errors["signed_error_pct"].abs())
    table = absolute.groupby(["rung", "source", "model"], sort=False).agg(
        cells=("abs_error_pct", "size"), median_pct=("abs_error_pct", "median"), max_pct=("abs_error_pct", "max"),
        median_signed_pct=("signed_error_pct", "median"),
    ).reset_index()
    return table.assign(passes=(table["median_pct"] <= MEDIAN_LIMIT) & (table["max_pct"] <= MAX_LIMIT))


def token_profile(ie: pd.DataFrame, bfcl: pd.DataFrame) -> pd.DataFrame:
    """Return per-request token counts and preemptions per 1000 requests per LLM x task / protocol."""
    def one(group: pd.DataFrame) -> pd.Series:
        """Return the profile of one group of windows."""
        requests = group["n_requests"].sum()
        return pd.Series({
            "prompt_per_request": group["n_prompt_tokens"].sum() / requests,
            "computed_prompt_per_request": group["n_prompt_tokens_computed"].sum() / requests,
            "output_per_request": group["n_gen_tokens"].sum() / requests,
            "preemptions_per_1000_requests": 1000 * group["preemptions"].sum() / requests,
        })
    ie_json = ie[(ie["file_type"] == "json") & (ie["decoding"] == "none")]
    rows = [ie_json.groupby(["model", "task"]).apply(one, include_groups=False).reset_index().assign(family="IE (json)"),
            bfcl.groupby(["model", "file_type"]).apply(one, include_groups=False).reset_index()
            .rename(columns={"file_type": "task"}).assign(family="BFCL")]
    return pd.concat(rows, ignore_index=True)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ie-b0", type=Path, required=True, help="windows.csv of the B0 ladder run")
    parser.add_argument("--ie-b2", type=Path, required=True, help="windows.csv of the B2 MFU run")
    parser.add_argument("--bfcl", type=Path, required=True, help="windows.csv of the B3_bfcl_grid run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rungs", nargs="*", default=list(DEFAULT_RUNGS))
    parser.add_argument("--bfcl-runs-root", type=Path, default=None,
                        help="runs of B3_bfcl_grid (pilots, KV capacity) for the predictive transfer")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the transfer, within-BFCL and token-profile tables."""
    load_environment()
    args = parse_args(argv)
    config = load_config(DEFAULT_CONFIG)
    sources = [Source("IE B0", prepared(args.ie_b0, config)),
               Source("IE B2 (post-fix)", prepared(args.ie_b2, load_config(DEFAULT_CONFIG, [MFU_OVERRIDE])))]
    bfcl = prepared(args.bfcl, load_config(DEFAULT_CONFIG, [BFCL_OVERRIDE]))
    assert set(bfcl["model"]) <= set(sources[0].windows["model"]), "a BFCL LLM has no IE windows"
    estimator = instantiate_spec(config.estimator, Estimator)
    rungs = [rung_named(instantiate_spec(config.ladder, Ladder).rungs, name) for name in args.rungs]
    transfer = pd.concat([frozen_transfer(rung, source, bfcl, estimator) for rung in rungs for source in sources],
                         ignore_index=True)
    within = pd.concat([within_bfcl(rung, bfcl, estimator) for rung in rungs], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    transfer.to_csv(args.output_dir / "transfer_cells.csv", index=False)
    table = summary(pd.concat([transfer, within], ignore_index=True))
    table.to_csv(args.output_dir / "transfer_summary.csv", index=False)
    within.to_csv(args.output_dir / "within_bfcl.csv", index=False)
    token_profile(sources[0].windows, bfcl).to_csv(args.output_dir / "token_profile.csv", index=False)
    intervals = pd.concat([interval_errors(rung, source, bfcl, estimator) for rung in rungs for source in sources],
                          ignore_index=True)
    intervals.to_csv(args.output_dir / "transfer_intervals.csv", index=False)
    interval_summary(intervals).to_csv(args.output_dir / "transfer_interval_summary.csv", index=False)
    # Protocol (fc vs pycall) beyond tokens: final rung fitted on B0 only (the paper's main source).
    assert config.final_rung, "config has no final_rung"
    final = rung_named(instantiate_spec(config.ladder, Ladder).rungs, config.final_rung)
    protocols = protocol_contrasts(final, sources[0], bfcl, estimator)
    protocols.to_csv(args.output_dir / "protocol_cells.csv", index=False)
    protocol_summary(protocols).to_csv(args.output_dir / "protocol_summary.csv", index=False)
    if args.bfcl_runs_root is not None:
        settings = PredictiveSettings.of(config.predictive)
        by_seed = bfcl_predictive_inputs(bfcl, args.bfcl_runs_root, args.workers, settings)
        # Every pilot draw (decisions register 2026-11-28: report the mean over draws with its range).
        cells = pd.concat([predictive_transfer(final, sources[0], bfcl, estimator, PREDICTIVE, inputs).assign(pilot_seed=seed)
                           for seed, inputs in by_seed.items()], ignore_index=True)
        main_draw = cells[cells["pilot_seed"] == settings.pilot_seed].drop(columns=["pilot_seed"])
        main_draw.to_csv(args.output_dir / "predictive_transfer_cells.csv", index=False)
        summary(main_draw).to_csv(args.output_dir / "predictive_transfer_summary.csv", index=False)
        cells.to_csv(args.output_dir / "predictive_transfer_draws.csv", index=False)
        summaries = pd.concat([summary(part.drop(columns=["pilot_seed"])).assign(pilot_seed=seed)
                               for seed, part in cells.groupby("pilot_seed")], ignore_index=True)
        draw_table(summaries).to_csv(args.output_dir / "predictive_transfer_draw_summary.csv", index=False)
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
