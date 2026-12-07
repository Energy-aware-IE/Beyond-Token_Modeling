"""Command-line entry point ``energy-model``: window table, ladder scores, thresholds, coefficients.

The study selection, the strategies (filter, estimators, serving metrics, request-token reader) and
the ladder come from ``config/analysis/energy_model.yaml`` (``--config``), whose study entries carry
their reason and decision date (docs/handoff/decisions.md). Reads the studies from ``$MAIN_DATA_ROOT``
(else ``$DATA_ROOT``) ``/outputs/runs`` and writes under ``$ANALYSIS_DATA_ROOT/outputs/analysis/energy_model``:

    windows.csv           one row per measurement window (unit of observation), all windows.
    coverage.csv          per LLM x task: serving cells, formats, studies, client protocols.
    ladder_scores.csv     per evaluation x rung x estimator: window and cell-mean held-out errors,
                          error on preempted windows, unfitted / negative counts.
    cell_errors.csv       per evaluation x rung x estimator x cell: mean measured / predicted energy, APE.
    thresholds.csv        per held-out-task evaluation x rung x estimator x LLM x task: median / max
                          cell APE against the configured limits, worst cell, pass.
    rung_changes.csv      per rung with a parent: change of the mean cell APE, judged evaluations,
                          whether the added term stays (any decrease).
    coefficients.csv      every rung x estimator x LLM fitted on all usable windows (long format).
    static_split.csv      for the configured rungs: energy and time coefficients per term and LLM, P_idle,
                          static share of each coefficient (P_idle · t_k / c_k).
    static_share.csv      per LLM x task: static energy share (P_idle · time / energy), mean and idle power.
    mechanism_serving.csv, mechanism_serving_summary.csv, mechanism_formats.csv
                          RQ2: dlog E = dlog T + dlog P and the static / dynamic split of the energy change,
                          per serving cell (vs the baseline cell) and per output format (vs JSON).
    optimal_cells.csv     H4: energy-best vs time-best serving cell per LLM x task x format x study.
    format_contrasts.csv  format / backend contrasts against JSON at the baseline cell.

Windows without a cached share (``cached_share_source == missing``) stay in ``windows.csv`` but are
dropped from every rung, so all rungs are scored on the same windows. Evaluations: held-out cells
(k-fold over cells), held-out task (all serving cells), held-out task (baseline serving cell) and
held-out serving cell (LLM x task with a serving grid).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path

import pandas as pd
from hydra.utils import instantiate

from energy_ie_llm.analysis.energy_model.cached_share import CACHED_SHARE_SOURCE, MISSING
from energy_ie_llm.analysis.energy_model.collect import (
    StudySelection,
    UnquantisedBf16Filter,
    WindowFilter,
    add_derived,
    collect_windows,
)
from energy_ie_llm.analysis.energy_model.config import (
    DEFAULT_CONFIG,
    EnergyModelConfig,
    load_config,
)
from energy_ie_llm.analysis.energy_model.coverage import (
    assert_protocols,
    coverage_table,
    coverage_warnings,
)
from energy_ie_llm.analysis.energy_model.estimators import (
    Estimator,
)
from energy_ie_llm.analysis.energy_model.features import (
    Ladder,
    LegacyLadder,
    Rung,
    ServingReference,
)
from energy_ie_llm.analysis.energy_model.mechanism import (
    LEVEL,
    ComparisonFactor,
    ServingCellFactor,
    contrasts,
    optimal_cells,
    summarise,
)
from energy_ie_llm.analysis.energy_model.mfu_windows import MFU_SWITCH, MfuLogReader, add_mfu_sums
from energy_ie_llm.analysis.energy_model.paired import FormatContrast
from energy_ie_llm.analysis.energy_model.report import (
    Evaluation,
    Thresholds,
    coefficient_table,
    ladder_results,
    rung_changes,
    threshold_report,
)
from energy_ie_llm.analysis.energy_model.request_tokens import (
    RequestTokenReader,
    add_request_tokens,
)
from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    ENERGY_J,
    KV_DTYPE,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    N_GEN_TOKENS,
    N_REQUESTS,
    OUT_SQ_HALF,
    P_IDLE_W,
    SCHEME,
    STUDY,
    TASK,
    TIME_S,
    Window,
)
from energy_ie_llm.analysis.energy_model.serving_metrics import ServingMetricsReader
from energy_ie_llm.analysis.energy_model.splits import GroupKFold, LeaveOneGroupOut
from energy_ie_llm.analysis.energy_model.static_power import (
    IdlePowerReader,
    add_idle_power,
    derive_static_energy,
    static_share,
    static_split,
    static_split_rungs,
)
from energy_ie_llm.env import analysis_root_from_env, load_environment, read_data_root_from_env

OUTPUT_NAME = "energy_model"
HELD_OUT_CELLS = "held-out cells"
HELD_OUT_TASK = "held-out task"
HELD_OUT_TASK_BASELINE = "held-out task (baseline cell)"
HELD_OUT_SERVING = "held-out serving cell"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(prog="energy-model", description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="study selection (with reasons) and strategies; the single source of the data selection")
    parser.add_argument("--config-override", type=Path, action="append", default=[], dest="config_overrides",
                        help="config file merged over --config (repeatable), e.g. config/analysis/energy_model_mfu.yaml")
    source.add_argument("--study", action="append", dest="studies", metavar="STUDY[:TASK,...]",
                        help="override the configured studies (exploration only: no protocol check)")
    source.add_argument("--windows-from", type=Path,
                        help="reuse a windows.csv of an earlier run instead of reading the studies (~10 min)")
    parser.add_argument("--runs-root", type=Path, help="default: $MAIN_DATA_ROOT (else $DATA_ROOT)/outputs/runs")
    parser.add_argument("--output-dir", type=Path, help=f"default: $ANALYSIS_DATA_ROOT/outputs/analysis/{OUTPUT_NAME}")
    parser.add_argument("--estimator", help="override the configured Estimator (dotted target or JSON node)")
    parser.add_argument("--filter", help="override the configured WindowFilter (dotted target or JSON node)")
    parser.add_argument("--ladder", help="override the configured Ladder (dotted target or JSON node), "
                        "e.g. energy_ie_llm.analysis.energy_model.features.LegacyLadder")
    parser.add_argument("--serving-metrics", help="override the configured ServingMetricsReader "
                        "(e.g. energy_ie_llm.analysis.energy_model.serving_metrics.NoServingMetrics)")
    parser.add_argument("--folds", type=int, default=10, help="folds of the held-out-cell split")
    parser.add_argument("--seed", type=int, default=0, help="seed of the held-out-cell split")
    parser.add_argument("--windows-only", action="store_true",
                        help="write windows.csv and coverage.csv and stop (studies without a serving grid, e.g. X0)")
    parser.add_argument("--baseline-seqs", type=int, default=512,
                        help="max_num_seqs of the baseline cell and reference of the serving shifts")
    parser.add_argument("--baseline-batched", type=int, default=16384,
                        help="max_num_batched_tokens of the baseline cell and reference of the serving shifts")
    return parser.parse_args(argv)


def instantiate_spec(spec: str | Mapping[str, object], interface: type) -> object:
    """Instantiate a strategy from a config node, a dotted target or a JSON ``_target_`` node."""
    if isinstance(spec, Mapping):
        node = dict(spec)
    else:
        node = json.loads(spec) if spec.lstrip().startswith("{") else {"_target_": spec}
    strategy = instantiate(node)
    assert isinstance(strategy, interface), f"{node['_target_']} is not a {interface.__name__}"
    return strategy


def validate_windows(windows: pd.DataFrame, keep: WindowFilter) -> pd.DataFrame:
    """Assert a reused window table has every ``Window`` field, positive energy/time and passes the filter."""
    missing = sorted({field.name for field in fields(Window)} - set(windows.columns))
    assert not missing, f"window table lacks columns {missing}"
    assert (windows[ENERGY_J] > 0).all() and (windows[TIME_S] > 0).all(), "non-positive energy or time"
    if OUT_SQ_HALF in windows.columns:
        # A reused per-request sum must be complete and at least the equal-length bound N_out^2 / (2 N_req).
        values, bound = windows[OUT_SQ_HALF], windows[N_GEN_TOKENS] ** 2 / (2 * windows[N_REQUESTS])
        assert values.notna().all() and (values >= bound * (1 - 1e-9)).all(), f"invalid {OUT_SQ_HALF} in the reused table"
    if isinstance(keep, UnquantisedBf16Filter):
        assert (windows[SCHEME] == "none").all() and (windows[KV_DTYPE] == keep.kv_dtype).all(), "filter violated"
    return windows


def baseline_cell(windows: pd.DataFrame, reference: ServingReference) -> pd.DataFrame:
    """Return the windows of the baseline serving cell."""
    chosen = windows[(windows[MAX_NUM_SEQS] == reference.max_num_seqs)
                     & (windows[MAX_BATCHED_TOKENS] == reference.max_num_batched_tokens)]
    assert not chosen.empty, f"no window at the baseline cell {reference}"
    return chosen


def serving_grid_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the windows of LLM x task pairs measured at more than one serving cell."""
    cells = windows.groupby([MODEL, TASK])[[MAX_NUM_SEQS, MAX_BATCHED_TOKENS]].apply(lambda part: len(part.drop_duplicates()))
    pairs = set(cells[cells > 1].index)
    assert pairs, "no LLM x task has a serving grid"
    return windows[[pair in pairs for pair in zip(windows[MODEL], windows[TASK], strict=True)]]


def read_window_table(path: Path, keep: WindowFilter) -> pd.DataFrame:
    """Read a written ``windows.csv``, validate it and recompute its derived columns."""
    # Derived columns are recomputed so a reused table gets the current definitions.
    return add_derived(validate_windows(pd.read_csv(path, keep_default_na=False, na_values=[""]), keep))


def reused_windows(path: Path, config: EnergyModelConfig, keep: WindowFilter) -> pd.DataFrame:
    """Return a complete written ``windows.csv`` (idle power, output lengths) checked as on a fresh load."""
    windows = read_window_table(path, keep)
    assert P_IDLE_W in windows.columns and OUT_SQ_HALF in windows.columns, f"{path}: not a complete window table"
    assert_protocols(windows, {study: config.declared_protocol(study) for study in windows[STUDY].unique()})
    return derive_static_energy(windows)


def load_windows(
    args: argparse.Namespace, config: EnergyModelConfig, keep: WindowFilter, idle: IdlePowerReader
) -> pd.DataFrame:
    """Read the windows from the configured studies (or an override, or a reused table)."""
    if args.windows_from:
        windows = read_window_table(args.windows_from, keep)
    else:
        runs_root = args.runs_root or read_data_root_from_env() / "outputs" / "runs"
        selections = (
            [StudySelection.parse(text) for text in args.studies]
            if args.studies
            else [entry.selection for entry in config.studies]
        )
        reader = instantiate_spec(args.serving_metrics or config.serving_metrics, ServingMetricsReader)
        windows = collect_windows(runs_root, selections, keep, reader)
    # The configured selection declares each study's client protocol; the data must agree.
    if not args.studies:
        assert_protocols(windows, {study: config.declared_protocol(study) for study in windows[STUDY].unique()})
    # Loaded-idle power of every run (idle_power rule outputs); read once and kept in windows.csv, a
    # reused value is checked and the static energy is recomputed on every load.
    windows = derive_static_energy(windows) if P_IDLE_W in windows.columns else add_idle_power(windows, idle)
    if OUT_SQ_HALF not in windows.columns:
        # Per-request output lengths (KV term); read once, then kept in the written windows.csv.
        runs_root = args.runs_root or read_data_root_from_env() / "outputs" / "runs"
        windows = add_request_tokens(windows, runs_root, instantiate_spec(config.request_tokens, RequestTokenReader))
    if config.mfu_details is not None and MFU_SWITCH not in windows.columns:
        # Per-window sums of vLLM's MFU details (B2_mfu_* studies); kept in the written windows.csv.
        runs_root = args.runs_root or read_data_root_from_env() / "outputs" / "runs"
        reader = instantiate_spec(config.mfu_details["reader"], MfuLogReader)
        windows = add_mfu_sums(windows, runs_root, reader)
    return windows


def ladder_windows(windows: pd.DataFrame, config: EnergyModelConfig) -> pd.DataFrame:
    """Return the windows the ladder is scored on: without the flag-off twins when configured so."""
    if config.mfu_details is None:
        return windows
    choice = config.mfu_details["ladder_windows"]
    assert choice in ("switched_on", "all"), f"mfu_details.ladder_windows must be switched_on or all: {choice}"
    if choice == "all":
        return windows
    kept = windows[windows[MFU_SWITCH].astype(bool)]
    print(f"energy-model: {len(windows) - len(kept)} flag-off twin windows kept out of the ladder (overhead check only)")
    return kept


def usable_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the windows every rung is scored on: those with a cached share (computed prompt tokens)."""
    usable = windows[windows[CACHED_SHARE_SOURCE] != MISSING]
    assert usable["n_prompt_tokens_computed"].notna().all(), "a usable window lacks computed prompt tokens"
    print(f"energy-model: {len(windows) - len(usable)} windows without a cached share dropped from every rung")
    return usable


def report_coverage(windows: pd.DataFrame, config: EnergyModelConfig, output: Path) -> None:
    """Write coverage.csv and print the coverage warnings."""
    table = coverage_table(windows)
    table.to_csv(output / "coverage.csv", index=False)
    for message in coverage_warnings(table, config.expected_serving_cells):
        print(f"energy-model: coverage warning: {message}")


def evaluations(windows: pd.DataFrame, reference: ServingReference, folds: int, seed: int) -> tuple[Evaluation, ...]:
    """Return the four evaluations: held-out cells, held-out task (all / baseline cell), held-out serving cell."""
    return (
        Evaluation(HELD_OUT_CELLS, windows, GroupKFold((CELL,), folds, seed)),
        Evaluation(HELD_OUT_TASK, windows, LeaveOneGroupOut((TASK,))),
        Evaluation(HELD_OUT_TASK_BASELINE, baseline_cell(windows, reference), LeaveOneGroupOut((TASK,)), single_serving_cell=True),
        Evaluation(HELD_OUT_SERVING, serving_grid_windows(windows), LeaveOneGroupOut((MAX_NUM_SEQS, MAX_BATCHED_TOKENS))),
    )


EVALUATION_NAMES = (HELD_OUT_CELLS, HELD_OUT_TASK, HELD_OUT_TASK_BASELINE, HELD_OUT_SERVING)


def check_setup(rungs: Sequence[Rung], estimators: Sequence[Estimator], thresholds: Thresholds, ladder: Ladder,
                reference: ServingReference, final_rung: str | None = None) -> None:
    """Fail before reading data when names, estimators, the final rung or the legacy reference cell are inconsistent."""
    assert final_rung is None or isinstance(ladder, LegacyLadder) or final_rung in {rung.name for rung in rungs}, (
        f"final_rung {final_rung!r} is not a rung of the ladder")
    names = set(EVALUATION_NAMES)
    for rung in rungs:
        named = set(rung.judged_on) | set(rung.explored_on)
        assert named <= names, f"{rung.name}: unknown evaluations {sorted(named - names)}"
    assert set(thresholds.evaluations) <= names, f"thresholds: unknown evaluations {sorted(set(thresholds.evaluations) - names)}"
    labels = [type(estimator).__name__ for estimator in estimators]
    assert len(set(labels)) == len(labels), f"estimators must differ (results are keyed by class name): {labels}"
    if isinstance(ladder, LegacyLadder):
        own = ServingReference(ladder.max_num_seqs, ladder.max_num_batched_tokens)
        assert own == reference, f"LegacyLadder reference {own} differs from the baseline cell {reference}"


def mechanism_factors(config: EnergyModelConfig, reference: ServingReference) -> tuple[ServingCellFactor, ComparisonFactor]:
    """Return the configured serving and format factors (checked before data are read)."""
    serving = instantiate_spec(config.mechanism["serving"], ServingCellFactor)
    formats = instantiate_spec(config.mechanism["formats"], ComparisonFactor)
    own = ServingReference(serving.max_num_seqs, serving.max_num_batched_tokens)
    assert own == reference, f"mechanism serving reference {own} differs from the baseline cell {reference}"
    return serving, formats


def write_mechanism(windows: pd.DataFrame, reference: ServingReference, factors: tuple[ServingCellFactor, ComparisonFactor],
                    output: Path) -> None:
    """Write the RQ2 power/time and static/dynamic splits for serving cells and formats, and H4 cells.

    Serving cells are compared on the serving grid, formats at the baseline cell, each within its
    factor's key and on strata of identical requests; the summary is per LLM x task x study x cell.
    """
    serving, formats = factors
    grid = serving_grid_windows(windows)
    serving_table = contrasts(grid, serving)
    serving_table.to_csv(output / "mechanism_serving.csv", index=False)
    summarise(serving_table, [MODEL, TASK, STUDY, LEVEL]).to_csv(output / "mechanism_serving_summary.csv", index=False)
    contrasts(baseline_cell(windows, reference), formats).to_csv(output / "mechanism_formats.csv", index=False)
    optimal_cells(grid, serving).to_csv(output / "optimal_cells.csv", index=False)


def split_rungs_for(rungs: Sequence[Rung], config: EnergyModelConfig, args: argparse.Namespace,
                    idle: IdlePowerReader) -> list[Rung]:
    """Return the rungs to split into static and dynamic parts, checked before any data is read.

    With the configured ladder every name in ``static_split_rungs`` must exist; with ``--ladder`` (e.g.
    ``LegacyLadder``) the split covers the names it has, and none is skipped with a notice. The idle-power
    reader must cover every study that will be read.
    """
    studies = [StudySelection.parse(text).study for text in args.studies] if args.studies else [entry.study for entry in config.studies]
    missing = idle.covers(studies)
    assert not missing, f"idle_power has no root for studies {missing}"
    if not args.ladder:
        return static_split_rungs(rungs, config.static_split_rungs)
    chosen = [rung for rung in rungs if rung.name in config.static_split_rungs]
    if not chosen:
        print("energy-model: --ladder has none of static_split_rungs; static_split.csv is not written")
    return chosen


def run(args: argparse.Namespace) -> Path:
    """Build every output table and return the output directory."""
    output = args.output_dir or analysis_root_from_env() / OUTPUT_NAME
    config = load_config(args.config, args.config_overrides)
    estimator = instantiate_spec(args.estimator or config.estimator, Estimator)
    estimators = (estimator, instantiate_spec(config.reference_estimator, Estimator))
    keep = instantiate_spec(args.filter or config.filter, WindowFilter)
    ladder = instantiate_spec(args.ladder or config.ladder, Ladder)
    rungs = ladder.rungs
    thresholds = Thresholds(**config.thresholds)
    reference = ServingReference(args.baseline_seqs, args.baseline_batched)
    check_setup(rungs, estimators, thresholds, ladder, reference, config.final_rung)
    idle = instantiate_spec(config.idle_power, IdlePowerReader)
    split_rungs = split_rungs_for(rungs, config, args, idle)
    factors = mechanism_factors(config, reference)
    # Create the output first: reading the studies takes minutes, an unwritable target should fail now.
    output.mkdir(parents=True, exist_ok=True)

    windows = load_windows(args, config, keep, idle)
    windows.to_csv(output / "windows.csv", index=False)
    report_coverage(windows, config, output)
    if args.windows_only:
        return output
    usable = ladder_windows(usable_windows(windows), config)
    # The mechanism tables are cheap and fail on coverage problems: write them before the ladder.
    write_mechanism(usable, reference, factors, output)
    scored = evaluations(usable, reference, args.folds, args.seed)
    assert tuple(evaluation.name for evaluation in scored) == EVALUATION_NAMES, "evaluation names drifted"

    results, cells = ladder_results(scored, rungs, estimators)
    results.to_csv(output / "ladder_scores.csv", index=False)
    cells.to_csv(output / "cell_errors.csv", index=False)
    threshold_report(cells, results, thresholds).to_csv(output / "thresholds.csv", index=False)
    rung_changes(results, rungs).to_csv(output / "rung_changes.csv", index=False)
    coefficient_table(usable, rungs, estimators).to_csv(output / "coefficients.csv", index=False)
    if split_rungs:
        static_split(usable, split_rungs, estimators).to_csv(output / "static_split.csv", index=False)
    static_share(usable).to_csv(output / "static_share.csv", index=False)
    FormatContrast().table(baseline_cell(usable, reference)).to_csv(output / "format_contrasts.csv", index=False)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    load_environment()
    output = run(parse_args(argv))
    print(f"energy-model: wrote {output}")
