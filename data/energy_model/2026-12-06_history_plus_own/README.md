# Known LLM, new task: history of other tasks plus two measured parts of the new task (2026-12-06)

Question (colleague R2 / user): does an LLM's history of other tasks improve the before-run prediction when the new task
can also be measured with two partial runs (2M + P + S)?

Command (run from a scratch dir with `data -> /data/backup_ics2027/repo/data`, `config -> repo config`):

    uv run python -m energy_ie_llm.analysis.energy_model.few_runs \
      --config-override config/analysis/energy_model_short_pilot.yaml \
      --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \
      --pilot-windows data/energy_model/2026-12-03_p1_windows/windows.csv \
      --pilot-config-override config/analysis/energy_model_p1.yaml \
      --inputs-dir data/energy_model/2026-12-03_short_pilot_share \
      --output-dir <out> --draws 20 --experiment-set history

Strategy `few_runs.HistoryPlusOwnPartialRuns(k, fit)`: k = 0 (all other-task runs) or 10 (partial other-task runs);
fit = history / own (2 own parts) / both; the three fits of one draw predict the same held-out cells (132 JSON cells).
Files: `few_runs_summary.csv` (module output), `few_runs_cells.csv`, `paired_differences.csv` (computed in the session
from the cells file, no script). Summary in `docs/handoff/ics2027_prediction_scenarios.md`.
