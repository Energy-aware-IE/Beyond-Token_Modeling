"""Read completed Snakemake metrics into logical summaries and the study table."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from omegaconf import OmegaConf

from energy_ie_llm.aggregation import (
    NestedMetricSerialization,
    PromptAveragedStatisticalAggregation,
)
from energy_ie_llm.aggregation.reader import StudyReader
from energy_ie_llm.aggregation.schema import StudyTable, TableSpec
from energy_ie_llm.evaluation.request_dispatch import LEGACY_CLIENT_PROTOCOL
from energy_ie_llm.telemetry.dcgm import read_gpu_metrics_csv_schema
from energy_ie_llm.workflow.cpu_pinning import LEGACY_CORE_ORDERING, LEGACY_CORE_PINNING_MODE
from energy_ie_llm.workflow.env_builder import grouped_params, prompt_styles_tuple
from energy_ie_llm.workflow.run_config_layout import MEASUREMENT_RELEVANT_SLURM_FIELDS
from energy_ie_llm.workflow.sweep_model import as_plain, format_label


@dataclass(frozen=True)
class RunRecord:
    """One materialized Snakemake run and its resolved output locations."""

    run_id: str
    logical_config_id: str
    config_path: Path
    done_path: Path
    task: str
    model: str
    languages: str
    param_changed: str
    param_value: str
    repetition_index: int
    repetition_count: int
    prompt_styles: tuple[str, ...]
    artifacts_dir: Path
    format_mode: str
    axes: dict[str, str]
    split: str = ""
    statistics: dict[str, Any] = field(default_factory=dict)
    # Materialized ``params`` groups and the study-facing KV-cache format name
    # (``None`` for runs materialized before the format migration); the study
    # reader derives the varied-parameter columns from them.
    params: dict[str, Any] = field(default_factory=dict)
    kv_cache_format: str | None = None


@dataclass(frozen=True)
class MetricObservation:
    """Metric values for one prompt style inside one physical repetition."""

    run: RunRecord
    prompt_style: str
    metric_path: Path
    values: dict[str, float]

    def grouping_key(self) -> dict[str, str]:
        """Return fields that define one logical model-format configuration.

        Returns:
            String mapping used by pandas group-by operations.
        """
        return {
            "task": self.run.task,
            "model": self.run.model,
            "languages": self.run.languages,
            "split": self.run.split,
            "param_changed": self.run.param_changed,
            "param_value": self.run.param_value,
            "format_mode": self.run.format_mode,
            **{f"axis_{key}": value for key, value in self.run.axes.items()},
        }


class DoneMarkerReader(ABC):
    """Interface for reading Snakemake completion markers."""

    @abstractmethod
    def read(self, path: Path) -> dict[str, str]:
        """Read a done marker into a string mapping.

        Args:
            path: Done marker path.

        Returns:
            Key-value mapping stored in the marker.
        """


@dataclass(frozen=True)
class KeyValueDoneMarkerReader(DoneMarkerReader):
    """Read ``key=value`` completion markers written by ``slurm_runner``."""

    def read(self, path: Path) -> dict[str, str]:
        """Read a done marker into a string mapping.

        Args:
            path: Done marker path.

        Returns:
            Key-value mapping stored in the marker.
        """
        assert path.exists(), f"done marker is missing: {path}"
        values: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            key, value = line.split("=", maxsplit=1)
            values[key] = value
        assert "slurm_job_id" in values, f"done marker lacks slurm_job_id: {path}"
        return values


MissingDoneMode = Literal["ignore", "warn", "fail"]


class MissingDonePolicy(ABC):
    """Interface for handling manifest runs whose done marker is absent."""

    @abstractmethod
    def handle(self, manifest: Path, missing: list[Path]) -> None:
        """React to manifest runs that have not completed yet.

        Callers drop the missing runs afterwards; a policy can only abort or report.

        Args:
            manifest: Manifest the runs were read from.
            missing: Done-marker paths that do not exist.
        """


@dataclass(frozen=True)
class FailOnMissingDonePolicy(MissingDonePolicy):
    """Abort when any manifest run is incomplete (the default)."""

    def handle(self, manifest: Path, missing: list[Path]) -> None:
        """Fail listing the absent done markers."""
        assert not missing, (
            f"done marker is missing for {len(missing)} run(s) of {manifest}: "
            + ", ".join(str(path) for path in missing[:5])
            + (" ..." if len(missing) > 5 else "")
        )


@dataclass(frozen=True)
class WarnOnMissingDonePolicy(MissingDonePolicy):
    """Skip incomplete runs and emit one warning summarizing them."""

    def handle(self, manifest: Path, missing: list[Path]) -> None:
        """Warn once with the count and the first absent done markers."""
        if not missing:
            return
        warnings.warn(
            f"skipping {len(missing)} run(s) of {manifest} without a done marker: "
            + ", ".join("/".join(path.parts[-3:-1]) for path in missing[:5])
            + (" ..." if len(missing) > 5 else ""),
            stacklevel=2,
        )


@dataclass(frozen=True)
class IgnoreMissingDonePolicy(MissingDonePolicy):
    """Silently skip incomplete runs."""

    def handle(self, manifest: Path, missing: list[Path]) -> None:
        """Do nothing; the caller drops the missing runs."""


def missing_done_policy(mode: MissingDoneMode) -> MissingDonePolicy:
    """Return the missing-done-marker policy for a notebook-facing mode name.

    Args:
        mode: ``"ignore"``, ``"warn"``, or ``"fail"``.

    Returns:
        Matching policy instance.
    """
    policies: dict[str, MissingDonePolicy] = {
        "ignore": IgnoreMissingDonePolicy(),
        "warn": WarnOnMissingDonePolicy(),
        "fail": FailOnMissingDonePolicy(),
    }
    assert mode in policies, f"missing_done must be one of {sorted(policies)}, got {mode!r}"
    return policies[mode]


class MetricFileLocator(ABC):
    """Interface for locating per-prompt metric JSON files."""

    @abstractmethod
    def locate(self, run: RunRecord, prompt_style: str) -> Path:
        """Return the metric JSON for one run/prompt pair.

        Args:
            run: Completed run metadata.
            prompt_style: Prompt style identifier.

        Returns:
            Path to the unique metric JSON.
        """


@dataclass(frozen=True)
class MeanMetricsLocator(MetricFileLocator):
    """Locate stable prompt mean metric artifacts."""

    def locate(self, run: RunRecord, prompt_style: str) -> Path:
        """Return the metric JSON for one run/prompt pair.

        Args:
            run: Completed run metadata.
            prompt_style: Prompt style identifier.

        Returns:
            Path to the unique metric JSON.
        """
        prompt_pattern = re.compile(
            rf"^mean_metrics_prompt{re.escape(prompt_style)}(?:_[A-Za-z][A-Za-z0-9._-]*)?\.json$"
        )
        matches = sorted(
            path
            for path in run.artifacts_dir.glob("mean_metrics_prompt*.json")
            if prompt_pattern.match(path.name)
        )
        assert len(matches) == 1, f"expected one metric file for {run.run_id} prompt {prompt_style}, found {len(matches)}"
        return matches[0]


class ObservationLoader(ABC):
    """Interface for loading metric observations from completed runs."""

    @abstractmethod
    def load(self, runs: list[RunRecord]) -> list[MetricObservation]:
        """Load all prompt observations for completed runs.

        Args:
            runs: Completed run records.

        Returns:
            Metric observations.
        """


@dataclass(frozen=True)
class JsonObservationLoader(ObservationLoader):
    """Load metric observations from JSON artifacts."""

    locator: MetricFileLocator

    def load(self, runs: list[RunRecord]) -> list[MetricObservation]:
        """Load all prompt observations for completed runs.

        Args:
            runs: Completed run records.

        Returns:
            Metric observations.
        """
        observations: list[MetricObservation] = []
        for run in runs:
            for prompt_style in run.prompt_styles:
                metric_path = self.locator.locate(run, prompt_style)
                payload = json.loads(metric_path.read_text(encoding="utf-8"))
                assert isinstance(payload, dict), f"metric JSON must contain an object: {metric_path}"
                observations.append(
                    MetricObservation(
                        run=run,
                        prompt_style=prompt_style,
                        metric_path=metric_path,
                        values=numeric_values(payload),
                    )
                )
        assert observations, "no metric observations loaded"
        return observations


class AggregationStrategy(ABC):
    """Interface for reducing observations into report rows."""

    @abstractmethod
    def aggregate(self, observations: list[MetricObservation]) -> pd.DataFrame:
        """Aggregate prompt/repetition observations.

        Args:
            observations: Per-prompt, per-repetition metric observations.

        Returns:
            Final aggregate table.
        """


@dataclass(frozen=True)
class PromptAveragedAggregation(AggregationStrategy):
    """Adapter for prompt-averaged repetition aggregation."""

    delegate: PromptAveragedStatisticalAggregation = field(
        default_factory=PromptAveragedStatisticalAggregation
    )

    def aggregate(self, observations: list[MetricObservation]) -> pd.DataFrame:
        """Aggregate prompt-averaged repetitions into the nested contract.

        Args:
            observations: Per-prompt, per-repetition metric observations.

        Returns:
            Final aggregate table.
        """
        return self.delegate.aggregate(observations)


PromptThenRepetitionAggregation = PromptAveragedAggregation


def numeric_values(payload: dict[str, Any]) -> dict[str, float]:
    """Extract finite numeric scalar values from a metric payload.

    Args:
        payload: Raw JSON object.

    Returns:
        Numeric scalar values keyed by metric name, plus ``F1_per_kJ_corrected``
        derived from the active-window ``F1_per_J_corrected`` when present.
    """
    result: dict[str, float] = {}
    for key, value in payload.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            result[key] = numeric
    # Per-kJ scaling uses corrected (active-window) energy, never raw energy_j.
    if "F1_per_J_corrected" in result and "F1_per_kJ_corrected" not in result:
        result["F1_per_kJ_corrected"] = result["F1_per_J_corrected"] * 1000.0
    return result


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read Snakemake sweep manifest rows.

    Args:
        path: TSV manifest path.

    Returns:
        Manifest rows.
    """
    assert path.exists(), f"manifest is missing: {path}"
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows, f"manifest has no rows: {path}"
    return rows


def load_config(path: Path) -> dict[str, Any]:
    """Load one materialized YAML config.

    Args:
        path: YAML config path.

    Returns:
        Resolved config mapping.
    """
    cfg = as_plain(OmegaConf.load(path))
    assert isinstance(cfg, dict), f"config must resolve to a mapping: {path}"
    return cfg


def read_run_records(
    manifest: Path,
    done_reader: DoneMarkerReader,
    missing_done: MissingDonePolicy = FailOnMissingDonePolicy(),
) -> list[RunRecord]:
    """Build completed run records from the manifest and done markers.

    Args:
        manifest: Snakemake manifest path.
        done_reader: Strategy for reading done markers.
        missing_done: Strategy for manifest runs without a done marker.

    Returns:
        Completed run records.
    """
    return read_run_records_for_logical_config(manifest, done_reader, None, missing_done)


def read_run_records_for_logical_config(
    manifest: Path,
    done_reader: DoneMarkerReader,
    logical_config_id: str | None,
    missing_done: MissingDonePolicy = FailOnMissingDonePolicy(),
) -> list[RunRecord]:
    """Build completed run records, optionally filtering one logical config.

    Args:
        manifest: Snakemake manifest path.
        done_reader: Strategy for reading done markers.
        logical_config_id: Optional logical configuration identifier to select.
        missing_done: Strategy for selected runs without a done marker.

    Returns:
        Completed run records.
    """
    return read_selected_run_records(
        manifest,
        done_reader,
        lambda row: logical_config_id is None or row["logical_config_id"] == logical_config_id,
        missing_done,
    )


def read_selected_run_records(
    manifest: Path,
    done_reader: DoneMarkerReader,
    keep: Callable[[Mapping[str, str]], bool],
    missing_done: MissingDonePolicy,
) -> list[RunRecord]:
    """Build completed run records of the manifest rows ``keep`` accepts.

    Rows are filtered before any config or done marker is read, so selecting a small slice
    of a large study (thousands of runs on a shared filesystem) reads only that slice.

    Args:
        manifest: Snakemake manifest path.
        done_reader: Strategy for reading done markers.
        keep: Predicate on a manifest row (column -> value).
        missing_done: Strategy for selected runs without a done marker.

    Returns:
        Completed run records.
    """
    rows = [row for row in read_manifest(manifest) if keep(row)]
    # Let the policy abort or report before incomplete runs are dropped.
    done_exists = [Path(row["done_path"]).exists() for row in rows]
    completed = [row for row, exists in zip(rows, done_exists, strict=True) if exists]
    missing_done.handle(
        manifest,
        [Path(row["done_path"]) for row, exists in zip(rows, done_exists, strict=True) if not exists],
    )
    records = [run_record(row, done_reader) for row in completed]
    assert records, "no completed runs found"
    return records


def run_record(row: dict[str, str], done_reader: DoneMarkerReader) -> RunRecord:
    """Build one completed run record from its manifest row and done marker.

    Args:
        row: Manifest row of a completed run.
        done_reader: Strategy for reading done markers.

    Returns:
        Completed run record.
    """
    config_path = Path(row["config_path"])
    done_path = Path(row["done_path"])
    cfg = load_config(config_path)
    done = done_reader.read(done_path)
    run = cfg["run"]
    languages = run_languages(run, cfg.get("runtime_env", {}))
    params = grouped_params(cfg["params"])
    prompt_styles = prompt_styles_tuple(params["inference"]["prompt_styles"])
    repetition_index = int(run.get("repetition_index", done.get("repetition_index", 1)))
    repetition_count = int(run.get("repetition_count", done.get("repetition_count", 1)))
    artifacts_dir = configured_artifact_dir(row, cfg)
    assert artifacts_dir.exists(), f"artifact directory is missing: {artifacts_dir}"
    return RunRecord(
        run_id=row["run_id"],
        logical_config_id=row["logical_config_id"],
        config_path=config_path,
        done_path=done_path,
        task=str(cfg["task"]),
        model=str(run["model"]),
        languages=languages,
        param_changed=str(run["param_changed"]),
        param_value=str(run["param_value"]),
        repetition_index=repetition_index,
        repetition_count=repetition_count,
        prompt_styles=prompt_styles,
        artifacts_dir=artifacts_dir,
        format_mode=format_label(params["decoding"]["format"]),
        axes={key: str(value) for key, value in dict(run.get("axes", {})).items()},
        split=str(cfg.get("split", "")),
        statistics=dict(cfg.get("statistics", {})),
        params=params,
        kv_cache_format=optional_str(run.get("kv_cache_format")),
    )


def optional_str(value: Any) -> str | None:
    """Return a non-empty string value or ``None``."""
    if value is None:
        return None
    text = str(value)
    return text or None


def read_study_table(
    manifest: Path,
    spec: TableSpec,
    reader: StudyReader | None = None,
    missing_done: MissingDoneMode = "fail",
) -> StudyTable:
    """Read every completed repetition of a study into the analysis table.

    This is the entry point notebooks use; it wires the manifest reader, the
    per-prompt metric loader, and the study reader together, and applies the
    same allocation-consistency check as the Snakemake rules before pooling.

    Args:
        manifest: Snakemake sweep manifest of the study.
        spec: Row granularity and extra metrics to include.
        reader: Study reader to use; defaults to the standard strategy composition.
        missing_done: Handling of manifest runs without a done marker (still
            running or failed): ``"fail"`` aborts, ``"warn"`` skips them with
            one warning, ``"ignore"`` skips them silently.

    Returns:
        Study table built from the ``mean_metrics_prompt*.json`` artifacts.
    """
    runs = read_run_records(manifest, KeyValueDoneMarkerReader(), missing_done_policy(missing_done))
    return study_table_for_runs(runs, spec, reader or StudyReader())


def study_table_for_runs(runs: list[RunRecord], spec: TableSpec, reader: StudyReader) -> StudyTable:
    """Build the study table for completed runs after checking their allocations.

    Args:
        runs: Completed repetitions of the study.
        spec: Row granularity and extra metrics to include.
        reader: Study reader to use.

    Returns:
        Study table built from the ``mean_metrics_prompt*.json`` artifacts.
    """
    check_allocations_per_logical_config(runs)
    observations = JsonObservationLoader(MeanMetricsLocator()).load(runs)
    return reader.read(observations, spec)


def check_allocations_per_logical_config(runs: list[RunRecord]) -> None:
    """Fail when any logical configuration mixes repetitions measured under different allocations.

    Args:
        runs: Completed repetitions, possibly spanning many logical configurations.
    """
    by_logical_config: dict[str, list[RunRecord]] = {}
    for run in runs:
        by_logical_config.setdefault(run.logical_config_id, []).append(run)
    checker = default_allocation_consistency_checker()
    for logical_config_id, records in by_logical_config.items():
        checker.check(records, logical_config_id)
        warn_on_mixed_telemetry_schemas(records, logical_config_id)


def warn_on_mixed_telemetry_schemas(records: list[RunRecord], logical_config_id: str) -> None:
    """Warn when repetitions of one logical config were collected with different DCGM schemas.

    The collectors CSV is not a Snakemake input, so a study running when the DCGM
    profiling fields were added (``gpu_metrics.csv`` schema 3, work item #13) keeps
    its finished schema-2 repetitions and collects the rest with profiling active.
    Pooling them is allowed (the effect of profiling on energy is not quantified, not
    known to be non-zero), but it must be visible. The schema is read from each
    repetition's own CSV header, which also covers runs from before it was recorded.

    Args:
        records: Completed repetitions of one logical configuration.
        logical_config_id: Logical configuration being aggregated.
    """
    schemas: dict[int, list[str]] = {}
    for record in records:
        path = record.artifacts_dir / "gpu_metrics.csv"
        if not path.is_file():
            continue
        schemas.setdefault(read_gpu_metrics_csv_schema(path).version, []).append(record.run_id)
    if len(schemas) <= 1:
        return
    warnings.warn(
        f"repetitions of {logical_config_id} mix gpu_metrics.csv schemas (DCGM profiling "
        "on/off) and are pooled anyway: "
        + "; ".join(f"schema {version}: {', '.join(run_ids)}" for version, run_ids in sorted(schemas.items())),
        stacklevel=2,
    )


def run_languages(run: dict[str, Any], runtime_env: dict[str, Any]) -> str:
    """Return comma-separated languages from current run metadata."""
    assert "language" not in run, "run.language is not supported; use run.languages"
    assert "SWEEP_LANGUAGE" not in runtime_env, "SWEEP_LANGUAGE is not supported; use SWEEP_LANGUAGES"
    value = run.get("languages") or runtime_env.get("SWEEP_LANGUAGES")
    if isinstance(value, str):
        languages = tuple(item.strip() for item in value.split(",") if item.strip())
    elif value:
        languages = tuple(str(item) for item in value)
    else:
        languages = ()
    return ",".join(languages)


def configured_artifact_dir(
    row: dict[str, str],
    cfg: dict[str, Any],
) -> Path:
    """Return the configured artifact directory for one completed run.

    Args:
        row: Manifest row for the run.
        cfg: Materialized run config.

    Returns:
        Artifact directory path.
    """
    if row.get("artifacts_dir"):
        return Path(row["artifacts_dir"])
    if cfg.get("artifacts_dir"):
        return Path(cfg["artifacts_dir"])
    raise AssertionError("run config or manifest row must include artifacts_dir")


def write_study_table(table: StudyTable, output_tsv: Path) -> None:
    """Write the flat study table.

    Args:
        table: Prompt-averaged study table.
        output_tsv: TSV output path.
    """
    assert not table.by_prompt, "the study artifact is the prompt-averaged table"
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    table.frame.to_csv(output_tsv, sep="\t", index=False)


def write_outputs(table: pd.DataFrame, output_tsv: Path, output_json: Path) -> None:
    """Write nested aggregate outputs for one run directory.

    Args:
        table: Aggregate table.
        output_tsv: TSV output path.
        output_json: JSON records output path.
    """
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    records = table.to_dict(orient="records")
    flat_records = [NestedMetricSerialization().flatten(record) for record in records]
    pd.DataFrame(flat_records).to_csv(output_tsv, sep="\t", index=False)
    output_json.write_text(json.dumps(records, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")



@dataclass(frozen=True)
class RecordedAllocation:
    """Measurement-relevant allocation one repetition recorded when it ran."""

    gpus: int
    nodes: int
    cpus_per_task: int
    step_cpus: tuple[tuple[str, int], ...]
    core_pinning: str
    core_ordering: str
    # Whole-node allocation; repetitions on shared and exclusive nodes differ in
    # neighbour load and must not be pooled. Absent from older snapshots: shared.
    exclusive: bool = False

    def describe(self) -> str:
        """Return a compact human-readable rendering for failure messages."""
        budgets = ", ".join(f"{name}={value}" for name, value in self.step_cpus)
        return (
            f"gpus={self.gpus} nodes={self.nodes} "
            f"cpus_per_task={self.cpus_per_task} step_cpus({budgets}) "
            f"core_pinning={self.core_pinning} core_ordering={self.core_ordering} "
            f"exclusive={self.exclusive}"
        )


class AllocationConsistencyChecker(ABC):
    """Interface for verifying repetitions of one logical config were measured alike."""

    @abstractmethod
    def check(self, records: list[RunRecord], logical_config_id: str) -> None:
        """Fail when repetitions were measured under different allocations.

        Args:
            records: Completed repetitions of one logical configuration.
            logical_config_id: Logical configuration being aggregated.
        """


@dataclass(frozen=True)
class RecordedSlurmAllocationChecker(AllocationConsistencyChecker):
    """Compare the allocation each repetition recorded in its own artifacts.

    The infrastructure sidecar is outside the Snakemake DAG, so editing
    ``gpus`` or ``step_cpus`` and re-materializing silently reuses repetitions
    measured under the previous allocation. The per-run ``run_config.json``
    snapshot is written at execution time and is therefore the only evidence of
    what a finished repetition actually ran under.

    ``slurm.core_pinning`` and ``slurm.core_ordering`` are part of that evidence:
    the same ``step_cpus`` budget means something different when every stage
    shared the allocation's lowest cores (nested ``srun`` steps) than when each
    stage is pinned to its own slice, and which cores vLLM lands on depends on
    the ordering strategy. Snapshots written before the fields existed are read
    as the legacy values, so finished studies still aggregate; mixing them with
    pinned repetitions fails.
    """

    def check(self, records: list[RunRecord], logical_config_id: str) -> None:
        """Assert every repetition recorded the same measurement-relevant fields."""
        assert records, f"logical config has no completed repetitions: {logical_config_id}"
        allocations = {record.run_id: self._recorded_allocation(record) for record in records}
        distinct = set(allocations.values())
        assert len(distinct) == 1, (
            f"repetitions of {logical_config_id} were measured under different Slurm "
            "allocations, so they cannot be aggregated: "
            + "; ".join(f"{run_id}: {value.describe()}" for run_id, value in allocations.items())
            + ". Re-run the affected repetitions with `snakemake --forcerun`."
        )

    def _recorded_allocation(self, record: RunRecord) -> RecordedAllocation:
        """Read one repetition's measurement-relevant allocation fields."""
        slurm = self._recorded_slurm(record)
        missing = [name for name in MEASUREMENT_RELEVANT_SLURM_FIELDS if name not in slurm]
        assert not missing, (
            f"run config snapshot of {record.run_id} is missing {missing}; "
            "re-run the repetition to record its allocation"
        )
        return RecordedAllocation(
            gpus=int(slurm["gpus"]),
            nodes=int(slurm["nodes"]),
            cpus_per_task=int(slurm["cpus_per_task"]),
            step_cpus=self._step_cpus(slurm["step_cpus"], record),
            core_pinning=str(slurm.get("core_pinning", LEGACY_CORE_PINNING_MODE)),
            core_ordering=str(slurm.get("core_ordering", LEGACY_CORE_ORDERING)),
            exclusive=self._exclusive(slurm.get("exclusive", False), record),
        )

    def _exclusive(self, value: Any, record: RunRecord) -> bool:
        """Return the recorded whole-node switch; a non-bool (e.g. the string "false") fails."""
        assert isinstance(value, bool), (
            f"run config snapshot of {record.run_id} records slurm.exclusive={value!r}, not a bool"
        )
        return value

    def _recorded_slurm(self, record: RunRecord) -> dict[str, Any]:
        """Return the Slurm block one repetition snapshotted at execution time."""
        snapshot = read_run_config_snapshot(record)
        slurm = snapshot.get("slurm")
        assert isinstance(slurm, dict), (
            f"run config snapshot must record the slurm allocation: {record.artifacts_dir}"
        )
        return slurm

    def _step_cpus(self, step_cpus: Any, record: RunRecord) -> tuple[tuple[str, int], ...]:
        """Return per-stage CPU budgets in a comparison-stable order."""
        assert isinstance(step_cpus, dict), (
            f"run config snapshot of {record.run_id} must record step_cpus as a mapping"
        )
        return tuple(sorted((str(name), int(value)) for name, value in step_cpus.items()))


@dataclass(frozen=True)
class RecordedClientProtocolChecker(AllocationConsistencyChecker):
    """Refuse to pool repetitions measured with different evaluation-client protocols.

    ``runtime.client_protocol`` in the ``run_config.json`` snapshot records when
    the evaluator built its request payloads relative to the energy window
    (``energy_ie_llm.evaluation.request_dispatch``). Rendering inside the window
    leaves the GPU loaded but idle on client-bound cells, so the two protocols
    measure different energy and latency. Snapshots written before the field
    existed are read as the legacy per-request protocol.
    """

    def check(self, records: list[RunRecord], logical_config_id: str) -> None:
        """Assert every repetition recorded the same client protocol."""
        assert records, f"logical config has no completed repetitions: {logical_config_id}"
        protocols = {record.run_id: self._recorded_protocol(record) for record in records}
        assert len(set(protocols.values())) == 1, (
            f"repetitions of {logical_config_id} were measured with different evaluation "
            "client protocols, so they cannot be aggregated: "
            + "; ".join(f"{run_id}: client_protocol={value}" for run_id, value in protocols.items())
            + ". Re-run the affected repetitions with `snakemake --forcerun`."
        )

    def _recorded_protocol(self, record: RunRecord) -> str:
        """Read one repetition's client protocol, defaulting to the legacy value."""
        runtime = read_run_config_snapshot(record).get("runtime", {})
        assert isinstance(runtime, dict), (
            f"run config snapshot runtime block must be a mapping: {record.run_id}"
        )
        return str(runtime.get("client_protocol", LEGACY_CLIENT_PROTOCOL))


@dataclass(frozen=True)
class AllOfConsistencyCheckers(AllocationConsistencyChecker):
    """Run several consistency checkers; the first failing one aborts."""

    checkers: tuple[AllocationConsistencyChecker, ...]

    def __post_init__(self) -> None:
        """Reject an empty composite, which would pass vacuously."""
        assert self.checkers, "at least one consistency checker is required"

    def check(self, records: list[RunRecord], logical_config_id: str) -> None:
        """Apply every checker in order."""
        for checker in self.checkers:
            checker.check(records, logical_config_id)


def read_run_config_snapshot(record: RunRecord) -> dict[str, Any]:
    """Return the ``run_config.json`` snapshot one repetition wrote at execution time.

    Args:
        record: Completed repetition.

    Returns:
        Parsed snapshot mapping.
    """
    snapshot_path = record.artifacts_dir / "run_config.json"
    assert snapshot_path.is_file(), (
        f"run config snapshot is missing for {record.run_id}: {snapshot_path}"
    )
    with snapshot_path.open(encoding="utf-8") as handle:
        snapshot = json.load(handle)
    assert isinstance(snapshot, dict), f"run config snapshot must be a mapping: {snapshot_path}"
    return snapshot


def default_allocation_consistency_checker() -> AllocationConsistencyChecker:
    """Build the consistency checker used before repetitions are pooled.

    Like the rest of this CLI's strategies, it is constructed directly rather
    than through Hydra: the check defends a project-wide measurement invariant,
    so a per-study override would be a way to silence it rather than to
    configure it.

    Returns:
        Checker comparing the Slurm allocation and the evaluation-client
        protocol each repetition recorded when it ran.
    """
    return AllOfConsistencyCheckers(
        checkers=(RecordedSlurmAllocationChecker(), RecordedClientProtocolChecker())
    )


def write_logical_outputs(
    table: pd.DataFrame,
    runs: list[RunRecord],
    output_json: Path,
    output_html: Path | None,
    logical_config_id: str,
) -> None:
    """Write machine and human summaries for one logical configuration.

    Args:
        table: Single-logical-config aggregate table.
        runs: Physical repetition records for this logical configuration.
        output_json: Metrics JSON path.
        output_html: Optional compact HTML report path for manual debugging.
        logical_config_id: Logical configuration identifier being summarized.
    """
    assert len(table) == 1, f"logical config aggregation must produce one row: {logical_config_id}"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    report_dir = output_json.parent
    row = table.iloc[0].to_dict()
    configuration = dict(row["configuration"])
    counts = dict(row["counts"])
    configuration["logical_config_id"] = logical_config_id
    counts["completed_repetition_count"] = len({run.repetition_index for run in runs})
    repetitions = [
        {
            "run_id": run.run_id,
            "repetition_index": run.repetition_index,
            "run_dir": str(run.done_path.parent),
            "artifacts_dir": str(run.artifacts_dir),
            "relative_run_dir": relative_path(run.done_path.parent, report_dir),
            "relative_artifacts_dir": relative_path(run.artifacts_dir, report_dir),
        }
        for run in sorted(runs, key=lambda item: item.repetition_index)
    ]
    payload = {
        "configuration": configuration,
        "counts": counts,
        "statistical_settings": row["statistical_settings"],
        "metrics": row["metrics"],
        "repetitions": repetitions,
    }
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    if output_html is not None:
        output_html.parent.mkdir(parents=True, exist_ok=True)
        output_html.write_text(render_logical_report(payload), encoding="utf-8")


def relative_path(path: Path, start: Path) -> str:
    """Return a stable relative path for logical summary links.

    Args:
        path: Target path.
        start: Directory used as the relative-path anchor.

    Returns:
        Relative path string from ``start`` to ``path``.
    """
    return os.path.relpath(path.resolve(strict=False), start.resolve(strict=False))


def render_logical_report(payload: dict[str, Any]) -> str:
    """Render one logical configuration as a compact standalone HTML report."""
    metrics = payload["metrics"]
    assert isinstance(metrics, dict), "logical report metrics must be a mapping"
    metric_rows = sorted(NestedMetricSerialization().flatten({"metrics": metrics}).items())
    repetition_rows = payload["repetitions"]
    assert isinstance(repetition_rows, list), "logical report repetitions must be a list"
    configuration = payload.get("configuration", {})
    assert isinstance(configuration, dict), "logical report configuration must be a mapping"
    title = html.escape(str(configuration.get("logical_config_id", "logical metrics")))
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '  <meta charset="utf-8">',
            f"  <title>{title}</title>",
            "  <style>",
            "    body { font-family: system-ui, sans-serif; margin: 2rem; line-height: 1.45; }",
            "    table { border-collapse: collapse; margin: 1rem 0; width: 100%; }",
            "    th, td { border: 1px solid #ddd; padding: 0.35rem 0.5rem; text-align: left; }",
            "    th { background: #f5f5f5; }",
            "    code { background: #f5f5f5; padding: 0.1rem 0.25rem; }",
            "  </style>",
            "</head>",
            "<body>",
            f"  <h1>{title}</h1>",
            render_summary_list(metrics, payload),
            "  <h2>Metrics</h2>",
            render_key_value_table(metric_rows),
            "  <h2>Repetitions</h2>",
            render_repetition_table(repetition_rows),
            "</body>",
            "</html>",
            "",
        ]
    )


def render_summary_list(metrics: dict[str, Any], payload: dict[str, Any]) -> str:
    """Render high-level logical configuration metadata."""
    configuration = payload.get("configuration", {})
    counts = payload.get("counts", {})
    assert isinstance(configuration, dict), "logical report configuration must be a mapping"
    assert isinstance(counts, dict), "logical report counts must be a mapping"
    keys = ("task", "model", "languages", "split", "format_mode", "param_changed", "param_value")
    items = [
        f"<li><strong>{html.escape(key)}</strong>: {html.escape(str(configuration.get(key, '')))}</li>"
        for key in keys
    ]
    items.extend(
        f"<li><strong>{html.escape(key)}</strong>: {html.escape(str(counts.get(key, '')))}</li>"
        for key in ("n_prompts", "n_repetitions", "n_observations")
    )
    items.append(
        "<li><strong>completed_repetition_count</strong>: "
        f"{html.escape(str(counts.get('completed_repetition_count', '')))}</li>"
    )
    return "  <ul>\n    " + "\n    ".join(items) + "\n  </ul>"


def render_key_value_table(rows: list[tuple[str, Any]]) -> str:
    """Render metric name/value rows."""
    body = "\n".join(
        f"    <tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>"
        for key, value in rows
    )
    return "  <table>\n    <tr><th>Metric</th><th>Value</th></tr>\n" + body + "\n  </table>"


def render_repetition_table(rows: list[dict[str, Any]]) -> str:
    """Render repetition debug paths."""
    body = "\n".join(
        render_repetition_row(row)
        for row in rows
    )
    return (
        "  <table>\n"
        "    <tr><th>Repetition</th><th>Run ID</th><th>Run dir</th><th>Artifacts dir</th></tr>\n"
        + body
        + "\n  </table>"
    )


def render_repetition_row(row: dict[str, Any]) -> str:
    """Render one repetition debug path row."""
    run_href = html.escape(str(row["relative_run_dir"]), quote=True)
    artifacts_href = html.escape(str(row["relative_artifacts_dir"]), quote=True)
    return (
        "    <tr>"
        f"<td>{html.escape(str(row['repetition_index']))}</td>"
        f"<td><code>{html.escape(str(row['run_id']))}</code></td>"
        f'<td><a href="{run_href}/"><code>{html.escape(str(row["relative_run_dir"]))}</code></a></td>'
        f'<td><a href="{artifacts_href}/"><code>{html.escape(str(row["relative_artifacts_dir"]))}</code></a></td>'
        "</tr>"
    )


def parse_args() -> argparse.Namespace:
    """Parse aggregation CLI arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Aggregate completed Snakemake sweep metrics.")
    parser.add_argument("--manifest", required=True, help="Snakemake sweep TSV manifest.")
    parser.add_argument("--logical-config-id", default=None, help="Aggregate one logical configuration.")
    parser.add_argument("--output-tsv", default=None, help="Study table TSV path (study aggregation).")
    parser.add_argument("--output-json", default=None, help="Logical configuration metrics JSON path.")
    parser.add_argument("--output-html", default=None, help="Single logical configuration HTML report path.")
    parser.add_argument(
        "--metric",
        action="append",
        default=[],
        help="Extra mean-metrics field to carry into the study table; repeatable.",
    )
    return parser.parse_args()


def main() -> None:
    """Run final sweep aggregation from the command line."""
    args = parse_args()

    runs = read_run_records_for_logical_config(
        Path(args.manifest),
        KeyValueDoneMarkerReader(),
        args.logical_config_id,
    )
    if args.logical_config_id is not None:
        aggregate_one_logical_config(args, runs)
        return
    aggregate_study(args, runs)


def aggregate_one_logical_config(args: argparse.Namespace, runs: list[RunRecord]) -> None:
    """Summarize one logical configuration's repetitions.

    Args:
        args: Parsed command-line arguments.
        runs: Completed repetitions of the selected logical configuration.
    """
    # The infrastructure sidecar is outside the DAG, so a re-materialized
    # allocation can silently mix repetitions; the recorded snapshots are the
    # only evidence, and this is the last point before they are pooled.
    assert args.output_json, "--output-json is required for logical configuration aggregation"
    assert args.output_tsv is None and not args.metric, (
        "--output-tsv and --metric apply to study aggregation only"
    )
    default_allocation_consistency_checker().check(runs, args.logical_config_id)
    warn_on_mixed_telemetry_schemas(runs, args.logical_config_id)
    table = PromptAveragedAggregation().aggregate(
        JsonObservationLoader(MeanMetricsLocator()).load(runs)
    )
    output_html = Path(args.output_html) if args.output_html else None
    write_logical_outputs(table, runs, Path(args.output_json), output_html, args.logical_config_id)


def aggregate_study(args: argparse.Namespace, runs: list[RunRecord]) -> None:
    """Write the prompt-averaged study table over every completed repetition.

    Under Snakemake every logical configuration has already passed the
    allocation check through its ``metrics.json``; the check is repeated here
    so a manual invocation cannot pool repetitions measured differently.

    Args:
        args: Parsed command-line arguments.
        runs: Completed repetitions of the whole study.
    """
    assert args.output_tsv, "--output-tsv is required for study aggregation"
    assert args.output_json is None and args.output_html is None, (
        "--output-json and --output-html apply to logical configuration aggregation only"
    )
    spec = TableSpec(by_prompt=False, metrics=tuple(args.metric))
    write_study_table(study_table_for_runs(runs, spec, StudyReader()), Path(args.output_tsv))


if __name__ == "__main__":
    main()
