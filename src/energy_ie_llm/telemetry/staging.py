"""Node-local staging of telemetry scraper output (issue #7).

The scrapers used to write their CSV and log straight into the run directory on
the shared filesystem. Cluster-wide write stalls there blocked the scrapers at
the same wall-clock instants on every node: the CSV never got created within
the 15 s readiness wait, or the trace got 5-60 s holes that failed the
corrected-energy edge check. Staging moves every scraper write to node-local
storage. The scrapers and the evaluators (same node, same job) use the live
files; ``TelemetryStaging.publish`` copies them to their stable shared paths
once the scrapers have stopped.

The Prometheus TSDB follows the same pattern as a ``StagedDirectory``: the
supervisor points Prometheus at a node-local directory and publishes the whole
tree to ``<run>/monitoring/prometheus`` after Prometheus has stopped.
"""

from __future__ import annotations

import getpass
import hashlib
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

DEFAULT_METRICS_READY_TIMEOUT_S = 120.0
TELEMETRY_IO_KEYS = frozenset({"live_root", "ready_timeout_s"})
# Suffix of the Prometheus TSDB live directory next to the scraper live directory.
PROMETHEUS_LIVE_SUFFIX = ".prometheus"
# Prometheus process state that means nothing once Prometheus has stopped.
PROMETHEUS_UNPUBLISHED_ENTRIES: tuple[str, ...] = ("lock", "queries.active")


def default_telemetry_live_root() -> Path:
    """Return the per-user node-local staging root.

    Per user because ``/tmp`` is shared: a root created by one user (mode 755)
    would make every other user's ``mkdir`` beneath it fail on a shared node.

    Returns:
        ``/tmp/<user>/energy_ie_llm_telemetry``, matching the port lease root.
    """
    return Path("/tmp") / getpass.getuser() / "energy_ie_llm_telemetry"


@dataclass(frozen=True)
class TelemetryIoSettings:
    """Where scrapers write during a run and how long to wait for their first sample.

    Both settings are infrastructure, not measurement: they live in the run's
    ``*.infra.yaml`` sidecar (``runtime.telemetry_io``), so changing them never
    invalidates finished repetitions.

    Attributes:
        live_root: Node-local directory receiving per-job live telemetry files.
        ready_timeout_s: Maximum time from scraper launch to its first CSV row.
    """

    live_root: Path = field(default_factory=default_telemetry_live_root)
    ready_timeout_s: float = DEFAULT_METRICS_READY_TIMEOUT_S

    def __post_init__(self) -> None:
        """Validate settings eagerly so a bad sidecar fails before any GPU work."""
        assert self.live_root.is_absolute(), (
            f"runtime.telemetry_io.live_root must be absolute: {self.live_root}"
        )
        assert self.ready_timeout_s > 0.0, "runtime.telemetry_io.ready_timeout_s must be positive"

    @classmethod
    def from_runtime(cls, runtime: Mapping[str, Any]) -> TelemetryIoSettings:
        """Build settings from ``runtime.telemetry_io``, defaulting when absent.

        Sidecars materialized before this block existed carry no
        ``telemetry_io``; they get the defaults.

        Args:
            runtime: Materialized ``runtime`` mapping.

        Returns:
            Validated settings.
        """
        values = runtime.get("telemetry_io") or {}
        assert isinstance(values, Mapping), "runtime.telemetry_io must be a mapping"
        unknown = sorted(set(values) - TELEMETRY_IO_KEYS)
        assert not unknown, f"runtime.telemetry_io has unknown keys: {unknown}"
        live_root = values.get("live_root")
        return cls(
            live_root=Path(str(live_root)) if live_root else default_telemetry_live_root(),
            ready_timeout_s=float(values.get("ready_timeout_s", DEFAULT_METRICS_READY_TIMEOUT_S)),
        )


class PublishMode(Enum):
    """How a live file reaches its shared destination."""

    # CSVs: one scraper run owns the file; replace it atomically.
    REPLACE = "replace"
    # Logs: keep earlier retry attempts of the same run, as the old "ab" handle did.
    APPEND = "append"


@dataclass(frozen=True)
class StagedFile:
    """One node-local live file and the shared path it is published to.

    Attributes:
        live: Node-local path written during the run.
        published: Stable shared path read after the run.
        mode: Replace or append on publish.
    """

    live: Path
    published: Path
    mode: PublishMode

    def publish(self) -> bool:
        """Copy the live file to its shared destination.

        Returns:
            ``True`` when a live file existed and was published.

        Raises:
            OSError: The shared filesystem rejected the copy.
        """
        if not self.live.is_file():
            return False
        self.published.parent.mkdir(parents=True, exist_ok=True)
        if self.mode is PublishMode.APPEND:
            with self.live.open("rb") as source, self.published.open("ab") as target:
                shutil.copyfileobj(source, target)
            return True
        # Copy beside the target, then rename: readers never see a partial CSV.
        partial = self.published.with_name(f"{self.published.name}.partial")
        try:
            shutil.copyfile(self.live, partial)
            os.replace(partial, self.published)
        finally:
            # No-op after a successful replace; drops a half-copied file otherwise.
            partial.unlink(missing_ok=True)
        return True


def run_live_dir(live_root: Path, slurm_job_id: str, run_dir: Path) -> Path:
    """Return the node-local directory of one run's live scraper files.

    Keyed by job id (like the NCCL and FlashInfer ``/tmp`` dirs) plus a digest of
    the run directory, so runs sharing a node or a job never collide.

    Args:
        live_root: Node-local root from ``TelemetryIoSettings``.
        slurm_job_id: Slurm job id, or ``"local"``.
        run_dir: Shared run directory.

    Returns:
        ``<live_root>/<job id>/<16-hex digest of run_dir>``.
    """
    assert slurm_job_id, "slurm_job_id must not be empty"
    run_digest = hashlib.sha256(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:16]
    return live_root / slurm_job_id / run_digest


@dataclass(frozen=True)
class StagedDirectory:
    """One node-local live directory tree and the shared path it is published to.

    Attributes:
        live: Node-local directory written during the run.
        published: Stable shared directory read after the run.
        ignore: Entry names left behind, e.g. Prometheus' process lock.
    """

    live: Path
    published: Path
    ignore: tuple[str, ...] = ()

    def reset(self) -> None:
        """Start from an empty live directory, dropping leftovers of a retry."""
        if self.live.exists():
            shutil.rmtree(self.live)
        self.live.mkdir(parents=True)

    def publish(self) -> bool:
        """Replace the shared directory with a copy of the live tree, then drop the live tree.

        Returns:
            ``True`` when a live directory existed and was published.

        Raises:
            OSError: The shared filesystem rejected the copy; the live tree is
                kept so it can still be recovered on the node.
        """
        if not self.live.is_dir():
            return False
        # Copy beside the target, then rename: readers never see a partial tree.
        partial = self.published.with_name(f"{self.published.name}.partial")
        try:
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(self.live, partial, ignore=shutil.ignore_patterns(*self.ignore))
            if self.published.exists():
                shutil.rmtree(self.published)
            partial.rename(self.published)
        finally:
            # No-op after a successful rename; drops a half-copied tree otherwise.
            shutil.rmtree(partial, ignore_errors=True)
        shutil.rmtree(self.live, ignore_errors=True)
        return True

    def publish_best_effort(self) -> None:
        """Publish from a failing run without masking its error by a copy error."""
        try:
            self.publish()
        except OSError as error:
            print(
                f"[WARN] Could not publish {self.live} to {self.published}: {error}",
                flush=True,
            )


def prometheus_tsdb_staging(
    live_root: Path, slurm_job_id: str, run_dir: Path
) -> StagedDirectory:
    """Lay out the node-local Prometheus TSDB of one run.

    The live tree is a *sibling* of the scraper live directory, never inside
    it: the inference task resets that directory after Prometheus has started.

    Args:
        live_root: Node-local root from ``TelemetryIoSettings``.
        slurm_job_id: Slurm job id, or ``"local"``.
        run_dir: Shared run directory.

    Returns:
        Staging of ``<run_dir>/monitoring/prometheus``; nothing is created yet.
    """
    scraper_dir = run_live_dir(live_root, slurm_job_id, run_dir)
    return StagedDirectory(
        live=scraper_dir.with_name(f"{scraper_dir.name}{PROMETHEUS_LIVE_SUFFIX}"),
        published=run_dir / "monitoring" / "prometheus",
        ignore=PROMETHEUS_UNPUBLISHED_ENTRIES,
    )


@dataclass(frozen=True)
class TelemetryStaging:
    """Live node-local telemetry files of one run and their shared destinations.

    Attributes:
        live_dir: Per-run node-local directory holding every live file.
        gpu_metrics: DCGM scraper CSV.
        vllm_metrics: vLLM scraper CSV.
        dcgm_log: DCGM scraper stdout/stderr.
        vllm_log: vLLM scraper stdout/stderr.
    """

    live_dir: Path
    gpu_metrics: StagedFile
    vllm_metrics: StagedFile
    dcgm_log: StagedFile
    vllm_log: StagedFile

    @classmethod
    def for_run(
        cls,
        *,
        live_root: Path,
        slurm_job_id: str,
        run_dir: Path,
        gpu_metrics_csv: Path,
        vllm_metrics_csv: Path,
    ) -> TelemetryStaging:
        """Lay out the live files of one run under ``live_root``.

        The directory is keyed by job id (like the NCCL and FlashInfer ``/tmp``
        dirs) plus a digest of the run directory, so runs sharing a node or a
        job never collide.

        Args:
            live_root: Node-local root from ``TelemetryIoSettings``.
            slurm_job_id: Slurm job id, or ``"local"``.
            run_dir: Shared run directory; scraper logs publish to ``run_dir/logs``.
            gpu_metrics_csv: Shared destination of the DCGM CSV.
            vllm_metrics_csv: Shared destination of the vLLM CSV.

        Returns:
            Staging layout; nothing is created on disk yet.
        """
        live_dir = run_live_dir(live_root, slurm_job_id, run_dir)
        logs_dir = run_dir / "logs"
        return cls(
            live_dir=live_dir,
            gpu_metrics=StagedFile(
                live_dir / gpu_metrics_csv.name, gpu_metrics_csv, PublishMode.REPLACE
            ),
            vllm_metrics=StagedFile(
                live_dir / vllm_metrics_csv.name, vllm_metrics_csv, PublishMode.REPLACE
            ),
            dcgm_log=StagedFile(
                live_dir / "metrics_scraper.log",
                logs_dir / "metrics_scraper.log",
                PublishMode.APPEND,
            ),
            vllm_log=StagedFile(
                live_dir / "vllm_metrics_scraper.log",
                logs_dir / "vllm_metrics_scraper.log",
                PublishMode.APPEND,
            ),
        )

    def files(self) -> tuple[StagedFile, ...]:
        """Return every staged file in publish order."""
        return (self.gpu_metrics, self.vllm_metrics, self.dcgm_log, self.vllm_log)

    def reset(self) -> None:
        """Start from an empty live directory, dropping leftovers of a retry."""
        if self.live_dir.exists():
            shutil.rmtree(self.live_dir)
        self.live_dir.mkdir(parents=True)

    def publish(self) -> None:
        """Publish every live file, then remove the live directory.

        Raises:
            OSError: A copy to shared storage failed; the live directory is
                kept so the files can still be recovered on the node.
        """
        for staged in self.files():
            staged.publish()
        shutil.rmtree(self.live_dir, ignore_errors=True)

    def publish_best_effort(self) -> None:
        """Publish what can be published from a failing run, never raising.

        Used on failure paths, where the original error must not be masked by
        a shared-filesystem error during the copy.
        """
        failed = False
        # Each file independently: one failed copy must not skip the others.
        for staged in self.files():
            try:
                staged.publish()
            except OSError as error:
                failed = True
                print(
                    f"[WARN] Could not publish telemetry {staged.live} to "
                    f"{staged.published}: {error}",
                    flush=True,
                )
        if not failed:
            shutil.rmtree(self.live_dir, ignore_errors=True)
