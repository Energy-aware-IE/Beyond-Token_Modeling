"""Predict the GPU energy of a new offline job at candidate serving settings, before it runs (Section 6.2).

This is the operator-facing counterpart of ``energy-model-predictive`` and ``few_runs.py``: those score the
prediction on held-out cells of measured studies, this script predicts a job that has not run yet.

Steps (Table "Situations where an operator predicts a job's energy before running it"):

1. **Fit the coefficients** of Eq. 1 (the final rung of the configured ladder, ``predictive.rung``) per LLM on
   measured windows (``--training-windows``: historical runs of the LLM on this GPU, two measured partial runs of the
   job itself, or both). Besides the coefficients, the training windows give two per-LLM factors of the
   before-run estimates: the preemption slope (``CapacityPreemptions``) and the parallelism calibration
   (``CapacityParallelism(calibrated=True)``). Both need the KV pool of every training run (``--training-capacity``).
2. **Describe the job** (``--job``): one row per window (e.g. one language) with the request count and prompt
   tokens (known before the run: tokenise the rendered prompts), the pilot's mean output length and mean squared
   output length, and the prefix-cache share (from the pilot's vLLM counters or from the prompt template,
   ``template_share.py``).
3. **Start vLLM at every candidate setting** without requests and record its KV pool (``--settings``): either the
   numbers ``kv_cache_size_tokens`` / ``num_gpu_blocks`` (labels of ``vllm:cache_config_info`` on ``/metrics``) or,
   with ``--capacity-from metrics``, the path of a saved ``/metrics`` scrape per setting.
4. **Predict and choose**: the running requests and preemptions of every setting follow from the KV pool and the
   estimated tokens (``predictive.predicted_parallelism``, ``predictive.kv_overload``); Eq. 1 gives the energy; the
   setting with the lowest predicted job energy is marked.

Input tables (CSV):

``--job``        model, task, group, n_requests, n_prompt_tokens, pilot_t_out, pilot_t_out_sq, cached_share
``--settings``   model, task, max_num_seqs, max_num_batched_tokens, block_tokens, and either
                 kv_cache_size_tokens + num_gpu_blocks (``--capacity-from columns``) or metrics_file
                 (``--capacity-from metrics``; a relative path is read relative to the settings CSV)
``--training-capacity``  model, task, max_num_batched_tokens, kv_cache_size_tokens, num_gpu_blocks
                 (``energy-model-predictive`` writes it as ``kv_capacity.csv``)

Outputs in ``--output-dir``: ``coefficients.csv`` (per LLM: Eq. 1 coefficients, preemption slope, parallelism
factor, training windows), ``job_windows.csv`` (estimated inputs and predicted energy per window and setting),
``settings.csv`` (predicted job energy per setting, its rank and the chosen setting).

The windows of the job should have the size of the training windows (one language group of a run), because the
intercept ``c0`` is a fixed energy per window.

    uv run python scripts/predict_job.py \\
        --training-windows data/energy_model/2026-11-14_ladder2/windows.csv.gz \\
        --training-capacity data/energy_model/2026-11-28_predictive/kv_capacity.csv \\
        --job examples/predict_job/job.csv --settings examples/predict_job/settings.csv \\
        --output-dir data/energy_model/predict_job_example
"""

from __future__ import annotations

import argparse
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.cli import instantiate_spec, reused_windows, usable_windows
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import EnergyModelConfig, load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator, FittedModel
from energy_ie_llm.analysis.energy_model.evaluation import RelativeErrorWeighting
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, rung_named
from energy_ie_llm.analysis.energy_model.predictive import (
    CAPACITY_KEY,
    KV_BLOCKS,
    KV_TOKENS,
    CapacityParallelism,
    CapacityPreemptions,
    PredictiveInputs,
    PredictiveSettings,
    kv_overload,
    predicted_parallelism,
)
from energy_ie_llm.analysis.energy_model.schema import (
    ENERGY_J,
    GROUP,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    N_GEN_TOKENS,
    N_PREEMPTIONS,
    N_PROMPT_COMPUTED,
    N_PROMPT_TOKENS,
    N_REQUESTS,
    OUT_SQ_HALF,
    RUNNING_MEAN,
    TASK,
)
from energy_ie_llm.analysis.run_telemetry.counters import CACHE_CONFIG

JOB_COLUMNS = (MODEL, TASK, GROUP, N_REQUESTS, N_PROMPT_TOKENS, "pilot_t_out", "pilot_t_out_sq", "cached_share")
SETTING_KEY = (MODEL, TASK, MAX_NUM_SEQS, MAX_BATCHED_TOKENS)
BLOCK_TOKENS = "block_tokens"
PREDICTED_J = "predicted_j"
# Default serving setting of vLLM in our studies (the paper compares the chosen setting with it).
DEFAULT_SETTING = {MAX_NUM_SEQS: 512, MAX_BATCHED_TOKENS: 16384}


# --- KV pool of the candidate settings ------------------------------------------------------------------------------


class CapacitySource(ABC):
    """Interface: the KV pool (``kv_cache_size_tokens``, ``num_gpu_blocks``) of every candidate setting."""

    @abstractmethod
    def capacity(self, settings: pd.DataFrame, base: Path) -> pd.DataFrame:
        """Return the settings with ``kv_cache_size_tokens`` and ``num_gpu_blocks`` columns."""


@dataclass(frozen=True)
class ColumnCapacity(CapacitySource):
    """The settings table already holds the two numbers (copied from vLLM's ``/metrics`` after start-up)."""

    def capacity(self, settings: pd.DataFrame, base: Path) -> pd.DataFrame:
        """Return the settings unchanged after checking the two columns."""
        missing = {KV_TOKENS, KV_BLOCKS} - set(settings.columns)
        assert not missing, f"settings lack {sorted(missing)} (or use --capacity-from metrics)"
        return settings


@dataclass(frozen=True)
class MetricsScrapeCapacity(CapacitySource):
    """Each setting names a saved Prometheus scrape of vLLM's ``/metrics`` (``curl <server>/metrics > file``)."""

    column: str = "metrics_file"

    @staticmethod
    def read(path: Path) -> tuple[float, float]:
        """Return ``kv_cache_size_tokens`` and ``num_gpu_blocks`` from the ``vllm:cache_config_info`` line."""
        assert path.is_file(), f"metrics scrape not found: {path}"
        line = next((row for row in path.read_text().splitlines() if row.startswith(CACHE_CONFIG + "{")), None)
        assert line is not None, f"{path}: no {CACHE_CONFIG} line (is this a vLLM /metrics scrape?)"
        labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
        values = labels.get(KV_TOKENS), labels.get(KV_BLOCKS)
        assert all(value not in (None, "", "None") for value in values), f"{path}: {CACHE_CONFIG} without capacity"
        return float(values[0]), float(values[1])

    def capacity(self, settings: pd.DataFrame, base: Path) -> pd.DataFrame:
        """Return the settings with the two numbers read from each scrape."""
        assert self.column in settings.columns, f"settings lack the {self.column} column"
        paths = [Path(text) if Path(text).is_absolute() else base / text for text in settings[self.column]]
        read = [self.read(path) for path in paths]
        return settings.assign(**{KV_TOKENS: [tokens for tokens, _ in read], KV_BLOCKS: [blocks for _, blocks in read]})


CAPACITY_SOURCES: dict[str, CapacitySource] = {"columns": ColumnCapacity(), "metrics": MetricsScrapeCapacity()}


# --- Inputs ---------------------------------------------------------------------------------------------------------


def read_job(path: Path) -> pd.DataFrame:
    """Return the job windows, checked: positive counts, mean square >= square of the mean, share in [0, 1]."""
    job = pd.read_csv(path)
    missing = set(JOB_COLUMNS) - set(job.columns)
    assert not missing, f"{path}: job table lacks {sorted(missing)}"
    assert (job[[N_REQUESTS, N_PROMPT_TOKENS, "pilot_t_out"]] > 0).all().all(), f"{path}: non-positive counts"
    assert (job["pilot_t_out_sq"] >= job["pilot_t_out"] ** 2 * (1 - 1e-9)).all(), (
        f"{path}: pilot_t_out_sq must be the mean of squared output lengths (>= pilot_t_out²)")
    assert job["cached_share"].between(0, 1).all(), f"{path}: cached_share outside [0, 1]"
    assert not job.duplicated([MODEL, TASK, GROUP]).any(), f"{path}: duplicate job windows"
    return job


def read_settings(path: Path, source: CapacitySource) -> pd.DataFrame:
    """Return the candidate settings with their KV pool, checked: positive pool and block size, unique keys."""
    settings = source.capacity(pd.read_csv(path), path.parent)
    missing = {*SETTING_KEY, BLOCK_TOKENS} - set(settings.columns)
    assert not missing, f"{path}: settings table lacks {sorted(missing)}"
    assert (settings[[KV_TOKENS, KV_BLOCKS, BLOCK_TOKENS]] > 0).all().all(), f"{path}: non-positive KV pool"
    assert not settings.duplicated(list(SETTING_KEY)).any(), f"{path}: duplicate settings"
    assert settings.groupby(MODEL)[BLOCK_TOKENS].nunique().eq(1).all(), f"{path}: an LLM has several block sizes"
    return settings


def estimated_windows(job: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    """Return one row per job window and setting with the token inputs known before the run.

    Output tokens ``N_req · mean T_out`` and ``N_req · mean T_out² / 2`` from the pilot; computed prompt tokens
    ``N_in · (1 − cached share)``.
    """
    windows = job.merge(settings, on=[MODEL, TASK], how="inner", validate="many_to_many")
    uncovered = set(map(tuple, job[[MODEL, TASK]].to_numpy())) - set(map(tuple, windows[[MODEL, TASK]].to_numpy()))
    assert not uncovered, f"no candidate setting for {sorted(uncovered)}"
    return windows.assign(**{
        N_GEN_TOKENS: windows[N_REQUESTS] * windows["pilot_t_out"],
        OUT_SQ_HALF: windows[N_REQUESTS] * windows["pilot_t_out_sq"] / 2,
        N_PROMPT_COMPUTED: windows[N_PROMPT_TOKENS] * (1.0 - windows["cached_share"]),
    }).reset_index(drop=True)


# --- Fit and predict ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LlmFit:
    """What the training windows of one LLM give: Eq. 1 coefficients and the two factors of the estimates."""

    model: str
    fitted: FittedModel
    preemption_slope: float
    parallelism_factor: float
    n_windows: int

    def row(self) -> dict[str, object]:
        """Return one flat table row."""
        return {MODEL: self.model, "n_training_windows": self.n_windows, "preemption_slope": self.preemption_slope,
                "parallelism_factor": self.parallelism_factor, "unfitted": ";".join(self.fitted.unfitted),
                **{f"c[{name}]": value for name, value in self.fitted.coefficients.items()}}


def fit_llm(train: pd.DataFrame, rung: Rung, estimator: Estimator, inputs: PredictiveInputs) -> LlmFit:
    """Fit Eq. 1 on the measured inputs of one LLM's training windows and the two estimate factors."""
    assert train[MODEL].nunique() == 1, "fit one LLM at a time"
    fitted = estimator.fit(rung.design(train), train[ENERGY_J], RelativeErrorWeighting().weight_by(train))
    return LlmFit(model=str(train[MODEL].iloc[0]), fitted=fitted,
                  preemption_slope=CapacityPreemptions().slope(train, inputs),
                  parallelism_factor=CapacityParallelism(calibrated=True).factor(train, inputs),
                  n_windows=len(train))


def predict_llm(windows: pd.DataFrame, fit: LlmFit, rung: Rung, inputs: PredictiveInputs) -> pd.DataFrame:
    """Return one LLM's job windows with estimated preemptions, running requests and predicted energy.

    Order as in the paper's before-run scenario: tokens first, then preemptions from the KV overload, then the
    calibrated capacity-bound parallelism.
    """
    preempted = windows.assign(**{N_PREEMPTIONS: fit.preemption_slope * kv_overload(windows, inputs)
                                  * windows[N_REQUESTS]})
    estimated = preempted.assign(**{RUNNING_MEAN: fit.parallelism_factor * predicted_parallelism(preempted, inputs)})
    design = rung.design(estimated)
    # A term without training data must not carry weight in the job.
    unfitted = list(fit.fitted.unfitted)
    assert not unfitted or not (design[unfitted] != 0).any().any(), f"{fit.model}: job uses unfitted terms {unfitted}"
    predicted = fit.fitted.predict(design)
    assert np.isfinite(predicted).all() and (predicted > 0).all(), f"{fit.model}: non-positive predicted energy"
    return estimated.assign(**{PREDICTED_J: predicted})


def setting_table(predicted: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM × task × setting the predicted job energy, the rank and the chosen (lowest) setting."""
    table = (predicted.groupby(list(SETTING_KEY))
             .agg(**{PREDICTED_J: (PREDICTED_J, "sum"), "n_windows": (PREDICTED_J, "size"),
                     "predicted_preemptions": (N_PREEMPTIONS, "sum"), "predicted_running_mean": (RUNNING_MEAN, "mean")})
             .reset_index())
    group = table.groupby([MODEL, TASK])[PREDICTED_J]
    table["rank"] = group.rank(method="first").astype(int)
    table["chosen"] = table["rank"] == 1
    # Saving against vLLM's default setting, where it is among the candidates.
    is_default = (table[MAX_NUM_SEQS] == DEFAULT_SETTING[MAX_NUM_SEQS]) & (
        table[MAX_BATCHED_TOKENS] == DEFAULT_SETTING[MAX_BATCHED_TOKENS])
    default = table[is_default].set_index([MODEL, TASK])[PREDICTED_J].rename("_default")
    table = table.join(default, on=[MODEL, TASK])
    table["vs_default_pct"] = 100 * (table[PREDICTED_J] / table["_default"] - 1)
    return table.drop(columns="_default").sort_values([MODEL, TASK, "rank"])


# --- Command line ---------------------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--training-windows", type=Path, action="append", required=True,
                        help="windows.csv of measured runs (repeat for several tables)")
    parser.add_argument("--training-capacity", type=Path, action="append", required=True,
                        help="KV pool of the training runs per LLM × task × max_num_batched_tokens (kv_capacity.csv)")
    parser.add_argument("--exclude-task", action="append", default=[],
                        help="drop a task from the training windows (to rehearse a new task on measured data)")
    parser.add_argument("--job", type=Path, required=True, help="job windows (see the module docstring)")
    parser.add_argument("--settings", type=Path, required=True, help="candidate serving settings with their KV pool")
    parser.add_argument("--capacity-from", choices=sorted(CAPACITY_SOURCES), default="columns")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/analysis/energy_model.yaml"))
    parser.add_argument("--config-override", type=Path, action="append", default=[])
    return parser.parse_args(argv)


def training_windows(args: argparse.Namespace, config: EnergyModelConfig, job: pd.DataFrame) -> pd.DataFrame:
    """Return the usable measured windows of the job's LLMs, without the excluded tasks."""
    keep = instantiate_spec(config.filter, WindowFilter)
    windows = pd.concat([usable_windows(reused_windows(path, config, keep)) for path in args.training_windows],
                        ignore_index=True)
    windows = windows[windows[MODEL].isin(job[MODEL].unique()) & ~windows[TASK].isin(args.exclude_task)]
    absent = set(job[MODEL]) - set(windows[MODEL])
    assert not absent, f"no training windows for {sorted(absent)}"
    return windows.reset_index(drop=True)


def capacity_table(paths: Sequence[Path]) -> pd.DataFrame:
    """Return the training runs' KV pool, one row per LLM × task × max_num_batched_tokens."""
    table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    assert not table.duplicated(list(CAPACITY_KEY)).any(), "training capacity: duplicate LLM × task × budget"
    return table[[*CAPACITY_KEY, KV_TOKENS, KV_BLOCKS]]


def main(argv: Sequence[str] | None = None) -> None:
    """Fit per LLM, estimate the job's inputs at every setting, predict and write the three tables."""
    args = parse_args(argv)
    config = load_config(args.config, args.config_override)
    settings_cfg = PredictiveSettings.of(config.predictive)
    rung = rung_named(instantiate_spec(config.ladder, Ladder).rungs, settings_cfg.rung)
    estimator = instantiate_spec(config.estimator, Estimator)
    job = read_job(args.job)
    settings = read_settings(args.settings, CAPACITY_SOURCES[args.capacity_from])
    train = training_windows(args, config, job)
    blocks = {str(model): int(size) for model, size in settings.groupby(MODEL)[BLOCK_TOKENS].first().items()}
    # Training and job windows read their KV pool from different tables (a job setting may share a training key).
    train_inputs = PredictiveInputs(pilots=pd.DataFrame(), capacity=capacity_table(args.training_capacity),
                                    blocks=blocks, state_groups=settings_cfg.state_groups)
    job_inputs = PredictiveInputs(pilots=pd.DataFrame(), capacity=settings[[*CAPACITY_KEY, KV_TOKENS, KV_BLOCKS]]
                                  .drop_duplicates(list(CAPACITY_KEY)), blocks=blocks,
                                  state_groups=settings_cfg.state_groups)
    windows = estimated_windows(job, settings)
    fits = {model: fit_llm(part, rung, estimator, train_inputs) for model, part in train.groupby(MODEL)}
    predicted = pd.concat([predict_llm(part, fits[model], rung, job_inputs) for model, part in windows.groupby(MODEL)])
    # Write the three tables and print the chosen settings.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([fit.row() for fit in fits.values()]).to_csv(args.output_dir / "coefficients.csv", index=False)
    predicted.to_csv(args.output_dir / "job_windows.csv", index=False)
    table = setting_table(predicted)
    table.to_csv(args.output_dir / "settings.csv", index=False)
    (args.output_dir / "run.json").write_text(json.dumps({
        "rung": rung.name, "estimator": type(estimator).__name__, "training_windows": [str(p) for p in args.training_windows],
        "excluded_tasks": args.exclude_task, "n_training_windows": len(train)}, indent=2))
    print(table.round({PREDICTED_J: 0, "vs_default_pct": 1, "predicted_running_mean": 1}).to_string(index=False))


if __name__ == "__main__":
    main()
