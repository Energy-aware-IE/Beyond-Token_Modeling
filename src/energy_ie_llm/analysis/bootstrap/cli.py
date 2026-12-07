"""Command-line entry point ``bootstrap-test-set``: write bootstrap draws per task of a sweep manifest."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hydra.utils import instantiate

from energy_ie_llm.aggregation.reader import StudyReader
from energy_ie_llm.analysis.bootstrap.estimation import ConfigEstimator
from energy_ie_llm.analysis.bootstrap.layouts import TaskLayout
from energy_ie_llm.analysis.bootstrap.loading import CachedConfigLoader, ConfigLoader
from energy_ie_llm.analysis.bootstrap.metrics import DrawMetric
from energy_ie_llm.analysis.bootstrap.output import write_settings, write_task_outputs
from energy_ie_llm.analysis.bootstrap.resampling import (
    ConfigRepetitionBootstrap,
    FixedRepetitions,
    SharedStratifiedUnitBootstrap,
    UnitResampling,
)
from energy_ie_llm.analysis.bootstrap.schema import (
    BOOTSTRAP_COLUMN,
    REPETITION_MODES,
    BootstrapSettings,
    ConfigData,
    ConfigResult,
)
from energy_ie_llm.env import analysis_study_dir
from energy_ie_llm.workflow.aggregate_results import (
    KeyValueDoneMarkerReader,
    RunRecord,
    missing_done_policy,
    read_run_records,
)

_LAYOUT_TARGETS = {
    "ee": "energy_ie_llm.analysis.bootstrap.layouts.EeLayout",
    "ner": "energy_ie_llm.analysis.bootstrap.layouts.XtremeNerLayout",
    "masakha": "energy_ie_llm.analysis.bootstrap.layouts.MasakhaNerLayout",
    "re": "energy_ie_llm.analysis.bootstrap.layouts.ReLayout",
    "bfcl": "energy_ie_llm.analysis.bootstrap.layouts.BfclLayout",
}
_METRIC_TARGETS = (
    "energy_ie_llm.analysis.bootstrap.metrics.F1Metric",
    "energy_ie_llm.analysis.bootstrap.metrics.F1PerKilojouleMetric",
)


@dataclass(frozen=True)
class ConfigDesign:
    """Study-table design columns and the design row of every logical configuration."""

    columns: tuple[str, ...]
    rows: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class TaskRun:
    """Everything one task's bootstrap needs besides the task name."""

    runs: tuple[RunRecord, ...]
    design: ConfigDesign
    output_dir: Path
    cache_dir: Path | None
    refresh_cache: bool
    max_configs: int | None
    settings: BootstrapSettings
    workers: int


def build_layout(task: str) -> TaskLayout:
    """Instantiate the task layout strategy."""
    assert task in _LAYOUT_TARGETS, f"unsupported task {task!r}; supported: {sorted(_LAYOUT_TARGETS)}"
    return instantiate({"_target_": _LAYOUT_TARGETS[task]})


def build_metrics() -> tuple[DrawMetric, ...]:
    """Instantiate the draw metrics in output column order (F1 first)."""
    return tuple(instantiate({"_target_": target}) for target in _METRIC_TARGETS)


def config_design(runs: Sequence[RunRecord], metrics: tuple[DrawMetric, ...]) -> ConfigDesign:
    """Derive study-table design rows per logical configuration via ``StudyReader.design``.

    Varied parameters are detected over the whole manifest, as in ``final_results.tsv``.
    """
    design = StudyReader().design({run.run_id: run for run in runs})
    clashes = set(design.varied_parameters) & {BOOTSTRAP_COLUMN, *(m.name for m in metrics)}
    assert not clashes, f"varied parameters collide with draw columns: {sorted(clashes)}"

    rows: dict[str, Mapping[str, Any]] = {}
    for run in runs:
        row = design.rows[run.run_id]
        assert rows.setdefault(run.logical_config_id, row) == row, f"design differs across reps of {run.logical_config_id}"
    keys = [tuple(row.values()) for row in rows.values()]
    assert len(set(keys)) == len(keys), "design columns do not identify logical configurations uniquely"
    return ConfigDesign(columns=design.columns, rows=rows)


def task_groups(runs: Sequence[RunRecord], task: str, max_configs: int | None) -> list[tuple[RunRecord, ...]]:
    """Group a task's repetitions by logical configuration, sorted, optionally truncated."""
    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        if run.task == task:
            grouped[run.logical_config_id].append(run)
    assert grouped, f"no completed {task} runs in the manifest"
    groups = [tuple(sorted(grouped[key], key=lambda r: r.repetition_index)) for key in sorted(grouped)[:max_configs]]
    for group in groups:
        indices = [r.repetition_index for r in group]
        assert len(set(indices)) == len(indices) >= 2, f"need >= 2 distinct repetitions: {group[0].logical_config_id}"
    return groups


def load_in_windows(loader: CachedConfigLoader, groups: list[tuple[RunRecord, ...]], workers: int) -> Iterator[ConfigData]:
    """Yield loaded configurations in order, with at most ``2 * workers`` in flight (memory cap)."""
    window = 2 * workers
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(groups), window):
            yield from pool.map(loader, groups[start : start + window])


def estimate_stream(
    configs: Iterator[ConfigData], estimator: ConfigEstimator, units: UnitResampling, n_boot: int
) -> list[ConfigResult]:
    """Estimate each configuration as it arrives; unit weights are drawn once and shared by all."""
    first = next(configs)
    weights = {s.name: units.weights(n_boot, s.name, s.n_units) for s in first.strata}
    results = [estimator.estimate(first, weights)]
    for config in configs:
        assert config.unit_signature == first.unit_signature, f"different test units: {config.logical_config_id}"
        results.append(estimator.estimate(config, weights))
    return results


def run_task(task: str, request: TaskRun) -> None:
    """Load, bootstrap and write the draws table and sidecars of one task."""
    metrics = build_metrics()
    loader = CachedConfigLoader(ConfigLoader(build_layout(task), metrics), request.cache_dir, request.refresh_cache)
    repetitions = FixedRepetitions() if request.settings.repetitions == "fixed" else ConfigRepetitionBootstrap(request.settings.seed)
    estimator = ConfigEstimator(metrics, repetitions, request.settings)
    units = SharedStratifiedUnitBootstrap(request.settings.seed)

    groups = task_groups(request.runs, task, request.max_configs)
    configs = load_in_windows(loader, groups, request.workers)
    results = sorted(estimate_stream(configs, estimator, units, request.settings.n_boot), key=lambda r: r.logical_config_id)
    overview = write_task_outputs(task, results, request.design.rows, request.design.columns, request.output_dir)
    # Written last: its presence marks a complete task output under these settings.
    write_settings(task, request.settings, request.output_dir)
    print(f"[{task}] median over configurations:\n{overview.round(4).to_string()}")
    print(f"[{task}] {len(results)} configurations x {request.settings.n_boot} draws -> {request.output_dir}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Write test-set bootstrap draws of F1 and F1_per_kJ_corrected per sweep configuration."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Sweep manifest sweep.tsv.")
    parser.add_argument("--tasks", nargs="+", default=None, help="Tasks to analyse (default: every supported task with runs in the manifest).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: $ANALYSIS_DATA_ROOT/outputs/analysis/<study>/bootstrap).")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Per-configuration count cache (default: <output-dir>/cache).")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write the count cache.")
    parser.add_argument("--refresh-cache", action="store_true", help="Rebuild cached counts from the response files.")
    parser.add_argument("--max-configs", type=int, default=None, help="Only the first N configurations per task (smoke tests).")
    parser.add_argument("--n-boot", type=int, default=10_000, help="Number of bootstrap draws.")
    parser.add_argument("--seed", type=int, default=20260925, help="Seed of the shared unit draws and per-config repetition streams.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Two-sided alpha of the sidecar percentile intervals.")
    parser.add_argument(
        "--repetitions",
        choices=REPETITION_MODES,
        default="resample",
        help="resample: draw repetitions with replacement per configuration; fixed: keep every repetition once (units-only draws).",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel processes for loading responses.")
    parser.add_argument(
        "--missing-done",
        choices=("fail", "warn", "ignore"),
        default="fail",
        help="Manifest runs without a done marker (still running or failed): abort, skip with a warning, or skip silently.",
    )
    args = parser.parse_args(argv)
    unsupported = sorted(set(args.tasks or ()) - set(_LAYOUT_TARGETS))
    assert not unsupported, f"unsupported tasks {unsupported}; supported: {sorted(_LAYOUT_TARGETS)}"
    assert args.workers >= 1, "--workers must be positive"
    assert args.max_configs is None or args.max_configs >= 1, "--max-configs must be positive"
    return args


def selected_tasks(runs: Sequence[RunRecord], requested: Sequence[str] | None) -> tuple[str, ...]:
    """Return the requested tasks, or every supported task that has completed runs in the manifest."""
    if requested is not None:
        return tuple(requested)
    present = {run.task for run in runs}
    tasks = tuple(task for task in _LAYOUT_TARGETS if task in present)
    assert tasks, f"no completed runs of a supported task {sorted(_LAYOUT_TARGETS)} in the manifest"
    return tasks


def default_output_dir(manifest: Path) -> Path:
    """Default output directory under the analysis root (ANALYSIS_DATA_ROOT), keyed by study name."""
    return analysis_study_dir(manifest) / "bootstrap"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the bootstrap for every requested task of the manifest."""
    args = parse_args(argv)
    output_dir = args.output_dir or default_output_dir(args.manifest)
    runs = tuple(read_run_records(args.manifest, KeyValueDoneMarkerReader(), missing_done_policy(args.missing_done)))
    request = TaskRun(
        runs=runs,
        design=config_design(runs, build_metrics()),
        output_dir=output_dir,
        cache_dir=None if args.no_cache else (args.cache_dir or output_dir / "cache"),
        refresh_cache=args.refresh_cache,
        max_configs=args.max_configs,
        settings=BootstrapSettings(n_boot=args.n_boot, seed=args.seed, alpha=args.alpha, repetitions=args.repetitions),
        workers=args.workers,
    )
    for task in selected_tasks(runs, args.tasks):
        run_task(task, request)
    return 0
