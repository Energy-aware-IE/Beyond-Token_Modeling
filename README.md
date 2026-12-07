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

`few_runs.py` evaluates these scenarios; its outputs are in `data/energy_model/2026-12-03_few_runs*`
and `data/energy_model/2026-12-06_history_plus_own`.
