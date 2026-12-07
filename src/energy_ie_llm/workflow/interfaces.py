"""Interfaces for workflow materialization and execution strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig

if TYPE_CHECKING:
    from energy_ie_llm.workflow.runtime_context import RunContext, SweepRunEnvironment


class SweepMaterializer(ABC):
    """Interface for expanding an OmegaConf sweep into concrete run records.

    Implementations are stateless strategies selected by the caller. They turn
    user-facing sweep config into explicit run records for Snakemake.
    """

    @abstractmethod
    def build_runs(
        self,
        cfg: DictConfig,
        repo_root: Path,
        manifest_root: Path,
        run_output_root: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Return materialized run records that can be written to disk.

        Args:
            cfg: Resolved or partially resolved OmegaConf sweep definition.
            repo_root: Absolute repository root used for repository-local paths.
            manifest_root: Directory where materialized config files and the manifest live.
            run_output_root: Parent directory for per-study runtime outputs.

        Returns:
            A list of run records. Each record contains manifest fields plus a
            nested ``config`` mapping that will be serialized to YAML.
        """


class SweepManifestWriter(ABC):
    """Interface for persisting materialized run configs and a manifest.

    Implementations decide the manifest format and how full per-run configs are
    written to disk.
    """

    @abstractmethod
    def write(self, runs: list[dict[str, Any]], manifest: Path) -> None:
        """Write run config YAML files and the TSV manifest.

        Args:
            runs: Materialized run records returned by a ``SweepMaterializer``.
            manifest: Target TSV manifest path consumed by the Snakefile.
        """


class MaterializationMetadataWriter(ABC):
    """Interface for recording study materialization provenance."""

    @abstractmethod
    def write(self, manifest_root: Path, repo_root: Path, study_config_path: Path, study: str) -> None:
        """Write materialization metadata inside the manifest directory.

        Args:
            manifest_root: Directory containing the materialized study manifest.
            repo_root: Repository root used to resolve Git provenance.
            study_config_path: Study YAML file used for materialization.
            study: Derived study name written into materialized configs.
        """


class ManifestDirectoryCleaner(ABC):
    """Interface for preparing a manifest directory for fresh materialization."""

    @abstractmethod
    def clean(self, manifest_root: Path) -> None:
        """Remove stale manifest files before writing a new materialized study.

        Args:
            manifest_root: Directory containing the TSV manifest and generated
                per-run config folders.
        """


class ModelResourceResolver(ABC):
    """Interface for resolving model-specific scheduler and serving defaults."""

    @abstractmethod
    def resolve(self, model: str, scheme: str = "none") -> dict[str, Any]:
        """Return the explicit resource profile for one model variant.

        Args:
            model: Concrete model axis value from a materialized sweep.
            scheme: Compression scheme selected for the run. ``"none"``
                identifies the uncompressed base model.

        Returns:
            Mapping containing ``slurm`` and ``vllm_defaults`` entries.
        """


class TaskRuntimeFactorResolver(ABC):
    """Interface for resolving task-specific scheduler runtime factors."""

    @abstractmethod
    def factor_for(self, task_name: str) -> float:
        """Return the positive walltime factor for one materialized task.

        Args:
            task_name: Materialized task key from the sweep config.

        Returns:
            Positive multiplicative factor applied to the model/scheme runtime.
        """


class TaskRuntimePolicy(ABC):
    """Interface for deriving the final per-task Slurm walltime in minutes."""

    @abstractmethod
    def runtime_minutes(self, base_runtime: int, task_name: str) -> int:
        """Return the integer walltime for one materialized task.

        Args:
            base_runtime: Model/scheme base runtime from the resource catalog, minutes.
            task_name: Materialized task key from the sweep config.

        Returns:
            Positive integer walltime in minutes written to ``slurm.runtime``.
        """


class RunConfigExecutor(ABC):
    """Interface for executing one materialized run config.

    Implementations execute exactly one materialized YAML config and expose a
    process-style return code to Snakemake.
    """

    @abstractmethod
    def execute(self, config_path: Path) -> int:
        """Run the configured experiment and return its process exit code.

        Args:
            config_path: Path to one per-run YAML produced by materialization.

        Returns:
            Process-style return code. ``0`` indicates success.
        """


class RunDirectoryCleaner(ABC):
    """Interface for removing stale files before executing a run config."""

    @abstractmethod
    def clean(self, context: RunContext) -> None:
        """Clean stale run-local outputs before a fresh run starts.

        Args:
            context: Runtime context for the materialized run about to execute.
        """


class RuntimeEnvBuilder(ABC):
    """Interface for building typed runtime environment values from config.

    Implementations translate structured materialized YAML into the environment
    contract expected by the selected runtime strategy.
    """

    @abstractmethod
    def build(self, cfg: dict[str, Any]) -> SweepRunEnvironment:
        """Return runtime environment values for one run config.

        Args:
            cfg: Materialized run config loaded from YAML.

        Returns:
            Typed sweep environment for process supervision and legacy
            environment rendering.
        """


class TaskRuntime(ABC):
    """Interface for task-specific runtime paths and artifact naming.

    Implementations describe the task-specific pieces that differ between NER,
    MasakhaNER, EE, RE, and future task runners.
    """

    @property
    @abstractmethod
    def task_name(self) -> str:
        """Return the materialized sweep task name handled by this runtime.

        Returns:
            Task key as it appears in a materialized config, for example
            ``"ner"`` or ``"re"``.
        """

    @abstractmethod
    def experiment_subdir(self) -> Path:
        """Return the experiment results directory relative to ``repo_root``.

        Returns:
            Runtime-relative directory where task-level result artifacts live.
        """

    @abstractmethod
    def slurm_out_dir(self) -> Path:
        """Return the Slurm output directory relative to ``repo_root``.

        Returns:
            Runtime-relative directory for Slurm and supervised process logs.
        """

    @abstractmethod
    def server_config_name(self, param_changed: str, slurm_job_id: str, model: str) -> str:
        """Return the stable server config filename.

        Args:
            param_changed: Sweep parameter changed for this run, or
                ``"BASELINE"``.
            slurm_job_id: Current Slurm job id, retained for metadata compatibility.
            model: Model identifier used in the run.

        Returns:
            Filename, not a full path, for the compatibility server config copy.
        """
