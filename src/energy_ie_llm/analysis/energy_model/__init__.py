"""Energy model of structured LLM inference: one row per measurement window, a ladder of linear models.

The unit of observation is one **measurement window**: one request group of one prompt style of one
repetition. EE and RE have one window per prompt style; the multilingual tasks (NER, MasakhaNER) have
one per language. Each window carries its own corrected energy, active time, token counts and request
count (``artifacts/telemetry/telemetry_<prompt>.json``), so energy and tokens always refer to the same
requests. The run-level ``mean_metrics`` files are not used: for NER and MasakhaNER they hold the
unweighted mean over languages of energy and tokens, while ``n_requests_sum`` is the total.

Modules:
    schema       column names and the window record.
    collect      read windows of selected studies and filter them (strategy).
    features     feature terms and the ladder of cumulative models.
    estimators   fitting strategies (relative least squares, non-negative variant).
    splits       held-out splitting strategies (group k-fold, leave one group out).
    evaluation   cross-validated predictions, scores and the ladder table.
    paired       format / backend contrasts against a reference format within model x task.
    cli          ``energy-model`` entry point.
"""
