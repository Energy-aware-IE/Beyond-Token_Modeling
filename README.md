# Beyond Token Counts: Scheduler-Aware Energy Modeling for LLM Inference

Code and results accompanying the paper (anonymous submission). The repository contains the
scheduler-aware energy equation, its fitting and evaluation, the prediction of a job's energy
before it runs, and the result tables behind every number and figure of the paper.

## Contents

| Path | What it holds |
|---|---|
| `src/energy_ie_llm/analysis/energy_model/` | The energy equation (Eq. 1): window table collection, features (computed prompt tokens, output tokens, shared decode steps, KV-cache reads, recomputation after preemption), non-negative relative least squares fit, held-out evaluation (cells, serving settings, tasks), cluster bootstrap, published baseline forms, prediction before the run (`predictive.py`, `few_runs.py`, `cached_share.py`, `template_share.py`), performance / trade-off analysis (`performance*.py`). |
| `src/energy_ie_llm/analysis/node_power/` | Node and allocation boundary: joins per-window GPU energy with node-level BMC power. |
| `src/energy_ie_llm/` (other packages) | Modules the analysis imports: run telemetry readers (DCGM, vLLM metrics), idle-power estimation, aggregation, task evaluation helpers. |
| `scripts/` | One script per paper analysis or figure (e.g. `ics2027_figures.py`, `term_shares.py`, `model_error_intervals.py`, `published_forms.py`, `setting_selection.py`, `prediction_action_cost.py`, `short_pilot_comparison.py`). Each script's docstring gives its inputs and outputs. |
| `config/analysis/energy_model*.yaml` | Hydra configurations: study selection, estimator, filters and inputs of every analysis. |
| `data/energy_model/<date>_<name>/` | Result tables (CSV/TSV/JSON) of every analysis used in the paper, e.g. `2026-11-14_ladder2` (window table and term ladder), `2026-11-30_published_forms` (baselines), `2026-11-28_model_error` (errors with CIs), `2026-12-01_predictive_cells`, `2026-12-03_few_runs*`, `2026-12-06_history_plus_own` (prediction before the run), `2026-12-02_term_shares` (prefill shares), `2026-11-26_rq3_sets` (energy-performance trade-off), `2026-11-18_bfcl`, `2026-11-28_bfcl_*` (function calling), `2026-11-26_boundary` (GPU / allocation / node boundary). |
| `data/node_power/` | Node-level power of whole-node runs and idle nodes (measurement boundary). |
| `data/quality/` | Per-run quality checks. |
| `examples/predict_job/` | Example inputs of `scripts/predict_job.py` (EE rehearsed as a new task) and the measured energy per setting. |

Files larger than 25 MB are stored gzip-compressed (`*.csv.gz`); decompress them in place with
`gunzip -k <file>` before running a script that expects the `.csv`.

Raw per-run telemetry (DCGM samples, vLLM metric scrapes, model responses) is not included because
of its size; the window tables in `data/energy_model/` are the aggregated inputs of all analyses.
Paths to raw run directories appear as `<RUNS_ROOT>` and `<DATA_ROOT>` placeholders.

## Setup

Python >= 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
cp .env.example .env   # set DATA_ROOT to the directory that contains data/
```

## Main entry points

```bash
uv run energy-model --help              # collect windows, fit Eq. 1, held-out evaluation
uv run energy-model-predictive --help   # predict energy before the run (pilot, vLLM start, measured runs)
uv run energy-model-bootstrap --help    # cluster bootstrap of model errors
uv run energy-model-performance --help  # energy vs throughput / TPOT trade-off
uv run node-power --help                # node / allocation boundary
uv run python scripts/ics2027_figures.py --help
```

## Predicting the energy of a new job (Section 6.2 of the paper)

1. **Fit the coefficients** of Eq. 1 on two measured partial runs of the job at two values of
   `max_num_seqs` (or reuse coefficients of the LLM on this GPU).
2. **Run a pilot** of 50 random requests per language; take the answer lengths and the prefix-cache
   share from it (`cached_share.py`, `template_share.py`). One pilot serves all candidate settings.
3. **Start vLLM** at every candidate setting without requests and read the KV block pool from its
   start-up log; derive the running requests and preemptions (`predictive.py`).
4. **Predict and choose** the setting with the lowest predicted energy.

`scripts/predict_job.py` runs these steps for a job that has not run yet. It fits Eq. 1 per LLM on measured
windows (history and/or the job's own measured partial runs), estimates the running requests and preemptions of
every candidate setting from its KV pool, and writes the predicted job energy per setting with the chosen one:

```bash
uv run python scripts/predict_job.py \
    --training-windows data/energy_model/2026-11-14_ladder2/windows.csv.gz \
    --training-capacity data/energy_model/2026-11-28_predictive/kv_capacity.csv \
    --exclude-task ee \
    --job examples/predict_job/job.csv --settings examples/predict_job/settings.csv \
    --output-dir outputs/predict_job_ee
```

| Input | Columns | Where the values come from |
|---|---|---|
| `--job` | `model, task, group, n_requests, n_prompt_tokens, pilot_t_out, pilot_t_out_sq, cached_share` | one row per window (e.g. language); prompt tokens from tokenising the rendered prompts; mean and mean squared output length and the prefix-cache share from the pilot (or the share from `template_share.py`) |
| `--settings` | `model, task, max_num_seqs, max_num_batched_tokens, block_tokens` + `kv_cache_size_tokens, num_gpu_blocks` | one row per candidate setting; the two KV numbers are labels of `vllm:cache_config_info` on vLLM's `/metrics` after start-up; with `--capacity-from metrics` give a `metrics_file` column with a saved scrape instead |
| `--training-windows` | window table of `energy-model` | measured runs the coefficients are fitted on |
| `--training-capacity` | `model, task, max_num_batched_tokens, kv_cache_size_tokens, num_gpu_blocks` | KV pool of the training runs (`kv_capacity.csv` of `energy-model-predictive`) |

Outputs: `coefficients.csv` (Eq. 1 coefficients, preemption slope and parallelism factor per LLM),
`job_windows.csv` (estimated inputs and predicted energy per window and setting) and `settings.csv` (predicted job
energy per setting, rank, `chosen`, difference to the default setting 512 / 16,384).

The example in `examples/predict_job/` rehearses a new task on measured data: EE (one prompt, plain JSON) is
excluded from the fit, the job table holds the 50-request pilot's output lengths and the cache share of another run,
and `measured.csv` gives the measured energy per setting for comparison (mean error over the 33 settings 2.0 %).

`few_runs.py` evaluates these scenarios; its outputs are in `data/energy_model/2026-12-03_few_runs*`
and `data/energy_model/2026-12-06_history_plus_own`.
