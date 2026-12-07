"""Local artifact logging for evaluation runs."""

from __future__ import annotations

import json
import os
import re
import shutil
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

JsonValue = str | int | float | bool | None
REMOVED_SHARED_PROMPT_MANIFEST_NAME = "run_manifest_prompts.json"


class ArtifactRunLogger(ABC):
    """Interface for recording evaluation run metadata and artifacts."""

    @abstractmethod
    def set_tag(self, key: str, value: Any) -> None:
        """Record one string-like run tag."""

    @abstractmethod
    def set_tags(self, tags: dict[str, Any]) -> None:
        """Record multiple string-like run tags."""

    @abstractmethod
    def log_param(self, key: str, value: Any) -> None:
        """Record one run parameter."""

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        """Record multiple run parameters."""

    @abstractmethod
    def log_metric(self, key: str, value: float) -> None:
        """Record one numeric run metric."""

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Record multiple numeric run metrics."""

    @abstractmethod
    def log_artifact(self, path: str | os.PathLike[str]) -> None:
        """Record one artifact path, copying external files into the run directory."""

    @abstractmethod
    def start_run(self, run_name: str) -> AbstractContextManager[ArtifactRunLogger]:
        """Start a named run context."""


@dataclass
class LocalArtifactRunLogger(ArtifactRunLogger):
    """Write evaluation run metadata to a local manifest JSON file."""

    artifact_dir: Path
    experiment_name: str
    run_name: str | None = None
    manifest_name: str = "run_manifest.json"
    tags: dict[str, str] = field(default_factory=dict)
    params: dict[str, JsonValue] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate and prepare the run artifact directory."""
        assert self.experiment_name, "experiment_name must be non-empty"
        self.artifact_dir = Path(self.artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> LocalArtifactRunLogger:
        """Enter the run context and write the initial manifest."""
        assert self.run_name, "run_name must be set before entering the run"
        self._write_manifest()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        """Persist the final run manifest when leaving the context."""
        self._write_manifest()

    def set_tag(self, key: str, value: Any) -> None:
        """Record one string-like run tag."""
        assert key, "tag key must be non-empty"
        self.tags[key] = str(value)
        self._write_manifest()

    def set_tags(self, tags: dict[str, Any]) -> None:
        """Record multiple string-like run tags."""
        assert isinstance(tags, dict), "tags must be a dictionary"
        for key, value in tags.items():
            assert key, "tag key must be non-empty"
            self.tags[key] = str(value)
        self._write_manifest()

    def log_param(self, key: str, value: Any) -> None:
        """Record one run parameter."""
        assert key, "param key must be non-empty"
        self.params[key] = self._json_value(value)
        self._write_manifest()

    def log_params(self, params: dict[str, Any]) -> None:
        """Record multiple run parameters."""
        assert isinstance(params, dict), "params must be a dictionary"
        for key, value in params.items():
            assert key, "param key must be non-empty"
            self.params[key] = self._json_value(value)
        self._write_manifest()

    def log_metric(self, key: str, value: float) -> None:
        """Record one numeric run metric."""
        assert key, "metric key must be non-empty"
        self.metrics[key] = float(value)
        self._write_manifest()

    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Record multiple numeric run metrics."""
        assert isinstance(metrics, dict), "metrics must be a dictionary"
        for key, value in metrics.items():
            assert key, "metric key must be non-empty"
            self.metrics[key] = float(value)
        self._write_manifest()

    def log_artifact(self, path: str | os.PathLike[str]) -> None:
        """Record an artifact path, copying external files into the run directory."""
        source = Path(path)
        assert source.exists(), f"artifact does not exist: {source}"
        recorded_path = self._recorded_artifact_path(source)
        if recorded_path not in self.artifacts:
            self.artifacts.append(recorded_path)
        self._write_manifest()

    def start_run(self, run_name: str) -> AbstractContextManager[ArtifactRunLogger]:
        """Start a named run context."""
        assert run_name, "run_name must be non-empty"
        self.run_name = run_name
        return self

    def _recorded_artifact_path(self, source: Path) -> str:
        """Return the manifest path for an artifact, copying it when needed."""
        source_abs = source.resolve()
        artifact_root = self.artifact_dir.resolve()
        try:
            return source_abs.relative_to(artifact_root).as_posix()
        except ValueError:
            external_dir = self.artifact_dir / "external_artifacts"
            external_dir.mkdir(parents=True, exist_ok=True)
            target = external_dir / source.name
            if source_abs != target.resolve():
                shutil.copy2(source_abs, target)
            return target.resolve().relative_to(artifact_root).as_posix()

    def _write_manifest(self) -> None:
        """Write the current run manifest and update the run index."""
        payload = self._payload()
        manifest_path = self.artifact_dir / self._run_manifest_name()
        assert manifest_path.name != self.manifest_name, "run manifest must not overwrite index"
        assert (
            manifest_path.name != REMOVED_SHARED_PROMPT_MANIFEST_NAME
        ), "run manifest must be per-run"
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        self._write_manifest_index(manifest_path)

    def _payload(self) -> dict[str, Any]:
        """Return the current single-run manifest payload."""
        return {
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "tags": dict(sorted(self.tags.items())),
            "params": dict(sorted(self.params.items())),
            "metrics": dict(sorted(self.metrics.items())),
            "artifacts": sorted(self.artifacts),
        }

    def _run_manifest_name(self) -> str:
        """Return a stable manifest filename for the active run."""
        assert self.run_name, "run_name must be set before writing a manifest"
        prompt_match = re.search(r"(?:^|_)prompt(?P<style>[0-9][0-9A-Za-z.-]*)(?:_|$)", self.run_name)
        if prompt_match:
            return f"run_manifest_prompt{prompt_match.group('style')}.json"
        return f"run_manifest_{self._stable_run_label(self.run_name)}.json"

    def _write_manifest_index(self, run_manifest_path: Path) -> None:
        """Persist an aggregate index of prompt/run manifest files."""
        assert self.run_name, "run_name must be set before writing a manifest index"
        index_path = self.artifact_dir / self.manifest_name
        previous = self._read_manifest_index(index_path)
        runs = previous.get("runs", {})
        assert isinstance(runs, dict), "manifest index runs must be a dictionary"
        runs[self.run_name] = run_manifest_path.name
        payload = {
            "experiment_name": self.experiment_name,
            "latest_run_name": self.run_name,
            "runs": dict(sorted(runs.items())),
        }
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    @staticmethod
    def _read_manifest_index(path: Path) -> dict[str, Any]:
        """Read an existing aggregate manifest index when present."""
        if not path.exists():
            return {"runs": {}}
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(loaded, dict), f"manifest index must be a JSON object: {path}"
        if "runs" not in loaded:
            return {"runs": {}}
        runs = loaded["runs"]
        assert isinstance(runs, dict), "manifest index runs must be a dictionary"
        removed = {
            str(run_name): manifest_name
            for run_name, manifest_name in runs.items()
            if manifest_name == REMOVED_SHARED_PROMPT_MANIFEST_NAME
        }
        assert not removed, (
            "removed shared prompt manifest index entries are not supported; "
            "regenerate artifacts with per-run manifests"
        )
        return loaded

    @staticmethod
    def _safe_label(value: str) -> str:
        """Return a filesystem-safe run-name label."""
        label = re.sub(r"[^a-zA-Z0-9._-]", "_", value)
        assert label, "safe manifest label must be non-empty"
        return label

    @classmethod
    def _stable_run_label(cls, run_name: str) -> str:
        """Return a run label without a terminal scheduler identifier."""
        label = cls._safe_label(run_name)
        for job_id in cls._scheduler_job_ids():
            job_label = cls._safe_label(job_id)
            if label.endswith(f"_{job_label}"):
                stable_label = label[: -(len(job_label) + 1)]
                assert stable_label, "stable manifest label must be non-empty"
                return stable_label
        return label

    @staticmethod
    def _scheduler_job_ids() -> tuple[str, ...]:
        """Return scheduler job identifiers available in the current process."""
        values = (os.environ.get("SLURM_JOB_ID"), os.environ.get("JOB_ID"))
        return tuple(value for value in values if value)

    @staticmethod
    def _json_value(value: Any) -> JsonValue:
        """Normalize parameter values to simple JSON scalars."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)


class LocalArtifactTracker:
    """Small stateful facade matching the evaluation scripts' logging calls."""

    def __init__(self) -> None:
        """Initialize an empty local tracker facade."""
        self._artifact_dir: Path | None = None
        self._experiment_name: str | None = None
        self._active_run: ArtifactRunLogger | None = None

    def set_artifact_dir(self, artifact_dir: str | os.PathLike[str]) -> None:
        """Set the local artifact directory used by subsequent runs."""
        path = Path(artifact_dir)
        path.mkdir(parents=True, exist_ok=True)
        self._artifact_dir = path

    def set_experiment(self, experiment_name: str) -> None:
        """Set the logical experiment label stored in the manifest."""
        assert experiment_name, "experiment_name must be non-empty"
        self._experiment_name = experiment_name

    def start_run(self, run_name: str) -> AbstractContextManager[ArtifactRunLogger]:
        """Create and activate a local run context."""
        assert self._artifact_dir is not None, "artifact_dir must be set before start_run"
        assert self._experiment_name is not None, "experiment_name must be set before start_run"
        logger = LocalArtifactRunLogger(
            artifact_dir=self._artifact_dir,
            experiment_name=self._experiment_name,
        )
        self._active_run = logger
        return logger.start_run(run_name)

    def set_tag(self, key: str, value: Any) -> None:
        """Record one tag on the active run."""
        self._run().set_tag(key, value)

    def set_tags(self, tags: dict[str, Any]) -> None:
        """Record multiple tags on the active run."""
        self._run().set_tags(tags)

    def log_param(self, key: str, value: Any) -> None:
        """Record one parameter on the active run."""
        self._run().log_param(key, value)

    def log_params(self, params: dict[str, Any]) -> None:
        """Record multiple parameters on the active run."""
        self._run().log_params(params)

    def log_metric(self, key: str, value: float) -> None:
        """Record one metric on the active run."""
        self._run().log_metric(key, value)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Record multiple metrics on the active run."""
        self._run().log_metrics(metrics)

    def log_artifact(self, path: str | os.PathLike[str]) -> None:
        """Record one artifact on the active run."""
        self._run().log_artifact(path)

    def _run(self) -> ArtifactRunLogger:
        """Return the active run or fail early."""
        assert self._active_run is not None, "no active artifact run"
        return self._active_run


local_artifacts = LocalArtifactTracker()
