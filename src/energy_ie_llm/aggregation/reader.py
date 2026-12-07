"""Read a completed study into one flat, analysis-ready table.

The reader turns per-prompt metric observations into the table every downstream
analysis starts from: one row per physical repetition (optionally per prompt
style), the fixed design columns ``task | model | quantization | format``, one
column per parameter the study actually varied, the compute ``node`` the
repetition ran on, and the canonical metrics ``energy_corrected | F1 |
J_per_TP_corrected`` plus any metric requested on demand.

Metric policy: ``energy_corrected`` and the task F1 must be present in every
per-prompt file. Every other metric follows the nested aggregation's
finite-values contract: a value absent from one file (``J_per_TP_corrected`` is
not written for a zero-TP prompt) is ``NaN`` in by-prompt rows and ignored by
the prompt mean, while a metric absent from every file of the study is a
request error.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from energy_ie_llm.aggregation.interfaces import (
    NodeResolver,
    PromptReduction,
    StudyObservationProtocol,
    StudyParameterView,
    StudyRunProtocol,
    VariedParameterDetector,
)
from energy_ie_llm.aggregation.ratios import TASK_F1_METRICS
from energy_ie_llm.aggregation.schema import (
    ENERGY_COLUMN,
    F1_COLUMN,
    FIXED_METRIC_COLUMNS,
    FORMAT_COLUMN,
    J_PER_TP_COLUMN,
    MODEL_COLUMN,
    NODE_COLUMN,
    PROMPT_COLUMN,
    QUANTIZATION_COLUMN,
    REPETITION_COLUMN,
    RESERVED_COLUMNS,
    TASK_COLUMN,
    StudyDesign,
    StudyTable,
    TableSpec,
    design_columns_for,
)

RUN_ID_COLUMN = "_run_id"
NO_QUANTIZATION = "none"
QUANTIZATION_AXES = ("scheme", "algorithm", "calibration_dataset")
# ``decoding.format`` is the ``format`` column and ``prompt_styles`` is the prompt
# axis, so neither is a scalar parameter candidate.
NON_SCALAR_PARAMETERS = frozenset({"format", "prompt_styles"})
# Materialization replaces the study-facing ``vllm.kv_cache_format`` with these
# derived runner parameters and records the format name on the run instead.
KV_CACHE_FORMAT_PARAMETER = "kv_cache_format"
KV_CACHE_DERIVED_PARAMETERS = frozenset({"kv_cache_dtype", "calculate_kv_scales"})
# Run-level dimensions that are not parameters but can still differ between
# logical configurations of one task; they are offered to the detector under
# these leaf names.
LANGUAGES_DIMENSION = "languages"
SPLIT_DIMENSION = "split"
# Metrics every per-prompt file must carry; all others may be absent per file.
REQUIRED_METRIC_COLUMNS = (ENERGY_COLUMN, F1_COLUMN)


@dataclass(frozen=True)
class OutInferenceNodeResolver(NodeResolver):
    """Read the node name the inference stage recorded in ``out_inference.json``."""

    def resolve(self, run: StudyRunProtocol) -> str:
        """Return the node name recorded by one repetition.

        Args:
            run: Physical repetition with a resolved artifacts directory.

        Returns:
            Slurm node name such as ``c125``.
        """
        path = run.artifacts_dir / "out_inference.json"
        assert path.is_file(), f"inference manifest is missing for {run.run_id}: {path}"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(payload, Mapping), f"inference manifest must be a mapping: {path}"
        node = payload.get("node_name")
        assert isinstance(node, str) and node, f"inference manifest of {run.run_id} lacks node_name: {path}"
        return node


@dataclass(frozen=True)
class StudyFacingParameterView(StudyParameterView):
    """Flatten grouped run parameters back to the names a study config varies."""

    def parameters(self, run: StudyRunProtocol) -> Mapping[str, Any]:
        """Return ``leaf name -> value`` for every scalar parameter of one repetition.

        Args:
            run: Physical repetition carrying its materialized ``params``.

        Returns:
            Flat mapping of scalar parameters plus the ``languages`` and
            ``split`` run dimensions; derived KV-cache parameters are replaced
            by the study-facing ``kv_cache_format`` when the run records one.
        """
        assert run.params, f"run {run.run_id} carries no materialized parameters"
        flat: dict[str, Any] = {}
        for group, leaves in run.params.items():
            assert isinstance(leaves, Mapping), f"params.{group} of {run.run_id} must be a mapping"
            for leaf, value in leaves.items():
                if leaf in NON_SCALAR_PARAMETERS:
                    continue
                assert leaf not in flat, f"parameter leaf {leaf!r} appears in more than one group of {run.run_id}"
                assert value is None or isinstance(value, str | int | float | bool), (
                    f"params.{group}.{leaf} of {run.run_id} is not a scalar: {value!r}"
                )
                flat[leaf] = value
        flat = self._with_study_facing_kv_cache(flat, run)
        for dimension in (LANGUAGES_DIMENSION, SPLIT_DIMENSION):
            assert dimension not in flat, f"parameter leaf {dimension!r} collides with a run dimension"
        return {**flat, LANGUAGES_DIMENSION: run.languages, SPLIT_DIMENSION: run.split}

    def _with_study_facing_kv_cache(self, flat: dict[str, Any], run: StudyRunProtocol) -> dict[str, Any]:
        """Swap derived vLLM KV-cache parameters for the recorded format name."""
        if run.kv_cache_format is None:
            return flat
        assert KV_CACHE_FORMAT_PARAMETER not in flat, (
            f"{run.run_id} records kv_cache_format both on the run and in params"
        )
        kept = {leaf: value for leaf, value in flat.items() if leaf not in KV_CACHE_DERIVED_PARAMETERS}
        return {**kept, KV_CACHE_FORMAT_PARAMETER: run.kv_cache_format}


@dataclass(frozen=True)
class WithinTaskVariationDetector(VariedParameterDetector):
    """A parameter is a factor when it takes more than one value inside some task.

    Parameters that only differ between tasks (``max_model_len``,
    ``max_new_tokens``, ``sample_limit``) are task constants, not factors.
    """

    def detect(self, parameters_by_task: Mapping[str, list[Mapping[str, Any]]]) -> tuple[str, ...]:
        """Return the sorted leaf names varied within at least one task.

        Args:
            parameters_by_task: Flat parameter mappings of every repetition,
                grouped by task.

        Returns:
            Sorted leaf names that count as factors.
        """
        assert parameters_by_task, "cannot detect varied parameters without runs"
        varied: set[str] = set()
        for task, mappings in parameters_by_task.items():
            leaves = self._shared_leaves(task, mappings)
            varied.update(leaf for leaf in leaves if len({mapping[leaf] for mapping in mappings}) > 1)
        return tuple(sorted(varied))

    def _shared_leaves(self, task: str, mappings: list[Mapping[str, Any]]) -> set[str]:
        """Return the leaf names every repetition of one task defines."""
        assert mappings, f"task {task} has no repetitions"
        leaf_sets = [set(mapping) for mapping in mappings]
        differing = sorted(set.union(*leaf_sets) - set.intersection(*leaf_sets))
        assert not differing, (
            f"repetitions of task {task} disagree on parameter leaves {differing}; they cannot form one "
            "design (runs materialized before and after the kv_cache_format migration cannot be mixed)"
        )
        return leaf_sets[0]


@dataclass(frozen=True)
class KeepPromptsReduction(PromptReduction):
    """Keep one row per (repetition, prompt style) observation."""

    @property
    def by_prompt(self) -> bool:
        """Rows stay per prompt style."""
        return True

    def reduce(
        self,
        *,
        frame: pd.DataFrame,
        design_columns: list[str],
        metric_columns: list[str],
    ) -> pd.DataFrame:
        """Return the observation rows restricted to the contract columns."""
        assert PROMPT_COLUMN in design_columns, "by-prompt tables must keep the prompt column"
        require_unique_design(frame, design_columns)
        return frame[[*design_columns, NODE_COLUMN, *metric_columns]]


@dataclass(frozen=True)
class MeanOverPromptsReduction(PromptReduction):
    """Average metrics over prompt styles inside each physical repetition.

    Ratio metrics present in the per-prompt files (``J_per_TP_corrected``) are
    averaged like any other metric, matching ``prompt_averaged_realizations``:
    the row value is the mean of per-prompt ratios, not the ratio of the row's
    prompt-averaged components. Missing (``NaN``) prompt values are skipped.
    """

    @property
    def by_prompt(self) -> bool:
        """Rows are per repetition."""
        return False

    def reduce(
        self,
        *,
        frame: pd.DataFrame,
        design_columns: list[str],
        metric_columns: list[str],
    ) -> pd.DataFrame:
        """Return one row per repetition with prompt-averaged metrics."""
        assert PROMPT_COLUMN not in design_columns, "prompt-averaged tables must not keep the prompt column"
        duplicated = frame[frame.duplicated([RUN_ID_COLUMN, PROMPT_COLUMN], keep=False)]
        assert duplicated.empty, (
            "one run observed the same prompt style twice: " + ", ".join(sorted(set(duplicated[RUN_ID_COLUMN])))
        )
        # Each repetition is one run id; a design key covering several run ids
        # means a varied dimension is missing from the table.
        require_unique_design(frame.drop_duplicates(RUN_ID_COLUMN), design_columns)
        grouped = frame.groupby([*design_columns, NODE_COLUMN], sort=False, dropna=False)
        assert (grouped[RUN_ID_COLUMN].nunique() == 1).all(), "prompt observations of one design key span several runs"
        reduced = grouped[metric_columns].mean().reset_index()
        return reduced[[*design_columns, NODE_COLUMN, *metric_columns]]


@dataclass(frozen=True)
class StudyReader:
    """Assemble the study table from per-prompt metric observations.

    ``quantization`` folds the calibration dataset into the label, so a
    task-calibrated arm (``...__kv_calibration__ner``) has one level per task.
    """

    node_resolver: NodeResolver = field(default_factory=OutInferenceNodeResolver)
    parameter_view: StudyParameterView = field(default_factory=StudyFacingParameterView)
    varied_detector: VariedParameterDetector = field(default_factory=WithinTaskVariationDetector)
    by_prompt_reduction: PromptReduction = field(default_factory=KeepPromptsReduction)
    prompt_averaged_reduction: PromptReduction = field(default_factory=MeanOverPromptsReduction)

    def __post_init__(self) -> None:
        """Verify each injected reduction produces the granularity it is used for."""
        assert self.by_prompt_reduction.by_prompt, "by_prompt_reduction must keep prompt rows"
        assert not self.prompt_averaged_reduction.by_prompt, "prompt_averaged_reduction must average prompts"

    def read(self, observations: list[StudyObservationProtocol], spec: TableSpec) -> StudyTable:
        """Build the study table.

        Args:
            observations: One entry per (repetition, prompt style) with the
                numeric values of its ``mean_metrics_prompt*.json``.
            spec: Row granularity and extra metrics to include.

        Returns:
            Analysis-ready table with fixed, varied, node, and metric columns.
        """
        assert observations, "cannot read a study from zero observations"
        runs = unique_runs(observations)
        design = self.design(runs)
        varied = design.varied_parameters
        nodes = {run_id: self.node_resolver.resolve(run) for run_id, run in runs.items()}
        metric_columns = [*FIXED_METRIC_COLUMNS, *spec.metrics]
        rows = [
            observation_row(observation, design.rows[observation.run.run_id], nodes, spec.metrics)
            for observation in observations
        ]
        observed = pd.DataFrame(rows)
        require_metrics_observed(observed, metric_columns)
        design_columns = list(design_columns_for(varied, spec.by_prompt))
        reduction = self.by_prompt_reduction if spec.by_prompt else self.prompt_averaged_reduction
        frame = reduction.reduce(frame=observed, design_columns=design_columns, metric_columns=metric_columns)
        frame = frame.sort_values(by=design_columns, key=sort_key).reset_index(drop=True)
        return StudyTable(
            frame=frame,
            varied_parameters=varied,
            metric_columns=tuple(metric_columns),
            by_prompt=spec.by_prompt,
        )

    def design(self, runs: Mapping[str, StudyRunProtocol]) -> StudyDesign:
        """Return the design values of every repetition, as the study table uses them.

        The varied parameters are detected over all given runs, so callers
        that need study-table-compatible columns must pass the whole study.

        Args:
            runs: ``run_id -> repetition`` for every repetition of the study.

        Returns:
            Varied parameters and ``run_id -> design row``.
        """
        assert runs, "cannot derive a study design from zero runs"
        parameters = {run_id: self.parameter_view.parameters(run) for run_id, run in runs.items()}
        varied = self.varied_detector.detect(parameters_by_task(runs, parameters))
        require_no_reserved_names(varied)
        rows = {run_id: design_row(run, parameters[run_id], varied) for run_id, run in runs.items()}
        textual = [name for name in varied if numeric_with_text(pd.Series([row[name] for row in rows.values()]))]
        rows = {run_id: {**row, **{name: str(row[name]) for name in textual}} for run_id, row in rows.items()}
        return StudyDesign(varied_parameters=varied, rows=rows)


def unique_runs(observations: list[StudyObservationProtocol]) -> dict[str, StudyRunProtocol]:
    """Return the distinct physical repetitions behind a list of observations."""
    runs: dict[str, StudyRunProtocol] = {}
    for observation in observations:
        run = observation.run
        runs.setdefault(run.run_id, run)
        assert runs[run.run_id] is run, f"run id {run.run_id} maps to different run records"
    return runs


def parameters_by_task(
    runs: Mapping[str, StudyRunProtocol],
    parameters: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    """Group flat parameter mappings by task for varied-parameter detection."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for run_id, run in runs.items():
        grouped.setdefault(run.task, []).append(parameters[run_id])
    return grouped


def require_no_reserved_names(varied: tuple[str, ...]) -> None:
    """Fail when a varied parameter would shadow a contract column."""
    clashes = sorted(set(varied) & RESERVED_COLUMNS)
    assert not clashes, f"varied parameters {clashes} collide with fixed study table columns"


def numeric_with_text(values: pd.Series) -> bool:
    """Whether a design column mixes a string with numbers (a bool is not counted as a number).

    ``num_gpu_blocks_override`` holds ``none`` or a block count: an object column of str and int that Parquet
    cannot store, so ``StudyReader.design`` writes such a parameter as ``str``. A bool next to a string
    (``async_scheduling``: ``auto`` / ``False``) keeps its values.
    """
    kinds = set(values.map(type))
    return str in kinds and any(issubclass(k, (int, float)) and not issubclass(k, bool) for k in kinds)


def design_row(run: StudyRunProtocol, parameters: Mapping[str, Any], varied: tuple[str, ...]) -> dict[str, Any]:
    """Return the fixed design columns and varied parameter values of one repetition."""
    return {
        TASK_COLUMN: run.task,
        MODEL_COLUMN: base_model(run),
        QUANTIZATION_COLUMN: quantization_label(run),
        FORMAT_COLUMN: run.format_mode,
        **{name: parameters[name] for name in varied},
    }


def observation_row(
    observation: StudyObservationProtocol,
    design: Mapping[str, Any],
    nodes: Mapping[str, str],
    extra_metrics: tuple[str, ...],
) -> dict[str, Any]:
    """Return one flat row for a (repetition, prompt style) observation."""
    run = observation.run
    row: dict[str, Any] = {
        **design,
        REPETITION_COLUMN: int(run.repetition_index),
        PROMPT_COLUMN: str(observation.prompt_style),
        NODE_COLUMN: nodes[run.run_id],
        RUN_ID_COLUMN: run.run_id,
    }
    row.update(metric_values(observation, extra_metrics))
    return row


def base_model(run: StudyRunProtocol) -> str:
    """Return the unquantized model key of one repetition."""
    model = run.axes.get("base_model")
    assert isinstance(model, str) and model, f"run {run.run_id} lacks the base_model axis"
    return model


def quantization_label(run: StudyRunProtocol) -> str:
    """Return ``scheme__algorithm__calibration_dataset`` or ``none`` for unquantized runs."""
    missing = [axis for axis in QUANTIZATION_AXES if not run.axes.get(axis)]
    assert not missing, f"run {run.run_id} lacks quantization axes {missing}"
    parts = tuple(str(run.axes[axis]) for axis in QUANTIZATION_AXES)
    if all(part == NO_QUANTIZATION for part in parts):
        return NO_QUANTIZATION
    return "__".join(parts)


def metric_sources(task: str, extra_metrics: tuple[str, ...]) -> dict[str, str]:
    """Return ``column -> mean-metrics field`` for the fixed and requested metrics."""
    assert task in TASK_F1_METRICS, f"task {task!r} has no canonical F1 metric"
    return {
        ENERGY_COLUMN: ENERGY_COLUMN,
        F1_COLUMN: TASK_F1_METRICS[task],
        J_PER_TP_COLUMN: J_PER_TP_COLUMN,
        **{name: name for name in extra_metrics},
    }


def metric_values(observation: StudyObservationProtocol, extra_metrics: tuple[str, ...]) -> dict[str, float]:
    """Return the metric values of one observation, ``NaN`` for optional metrics it lacks."""
    sources = metric_sources(observation.run.task, extra_metrics)
    missing_required = sorted(sources[column] for column in REQUIRED_METRIC_COLUMNS if sources[column] not in observation.values)
    assert not missing_required, (
        f"{observation.metric_path} lacks or has non-finite required metrics {missing_required}"
    )
    return {column: float(observation.values.get(source, math.nan)) for column, source in sources.items()}


def require_metrics_observed(frame: pd.DataFrame, metric_columns: list[str]) -> None:
    """Fail when a metric is absent from every per-prompt file, which is a request error."""
    unobserved = [column for column in metric_columns if frame[column].isna().all()]
    assert not unobserved, f"metrics {unobserved} are absent from every mean-metrics file of the study"


def require_unique_design(frame: pd.DataFrame, design_columns: list[str]) -> None:
    """Fail when two runs share one design key, naming the colliding run ids."""
    duplicated = frame[frame.duplicated(design_columns, keep=False)]
    assert duplicated.empty, (
        "design columns do not identify rows uniquely; a varied dimension is missing. Colliding runs: "
        + ", ".join(sorted(set(duplicated[RUN_ID_COLUMN].astype(str))))
    )


def sort_key(column: pd.Series) -> pd.Series:
    """Sort object columns by their string form so mixed-type levels never raise."""
    if column.dtype == object:
        return column.astype(str)
    return column
