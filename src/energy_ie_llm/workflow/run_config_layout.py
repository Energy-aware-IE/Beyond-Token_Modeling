"""On-disk layout contract for materialized per-run configs.

A materialized run is persisted as two documents rather than one:

``<repetition_label>.yaml``
    Everything that defines *what* the run measures. This file is the Snakemake
    input of ``rule run_sweep``, so any content change fails the input checksum
    Snakemake recorded for the run and invalidates its ``done.marker``.

``<repetition_label>.infra.yaml``
    Scheduler and infrastructure settings that do not define the measurement.
    It is read at execution time but is not an input of any rule, so
    re-materializing after an infrastructure-only edit leaves finished
    repetitions intact.

``INFRA_CONFIG_PATHS`` declares exactly what moves:

``slurm``
    The whole allocation block, not the subset that is safe to change:
    ``step_cpus`` defaults derive from ``slurm.cpus_per_task`` (see
    ``slurm_runner.step_cpus_from_slurm``), so the fields must stay together in
    one validated document. The runner adds ``slurm.core_pinning`` to the
    execution-time ``run_config.json`` snapshot (never to the sidecar): it names
    how the ``step_cpus`` budget was realised, and the aggregation guard reads a
    missing field as the pre-pinning ``shared_srun_steps`` mode.
``runtime.snakemake``
    Controller scheduling only — ``jobs``, ``resources``, ``local_cores``,
    ``restart_times``. Read by ``run-study`` to build the Snakemake command
    line, never by the run itself.
``runtime.ports``
    Port ranges and the lease root. ``lease_root`` resolves ``$USER`` into the
    document, so keeping it in the identity config made every finished
    repetition invalid as soon as another user or another ``DATA_ROOT``
    materialized the same study.
``runtime.telemetry_io``
    Node-local staging root for scraper output and the scraper readiness
    timeout (``telemetry.staging.TelemetryIoSettings``). Where a CSV is written
    while the run is in progress, and how long startup may take, do not change
    what is measured. Absent from sidecars materialized before it existed; the
    reader then applies defaults.
``runtime.vllm_metrics.names``
    The vLLM scraper allowlist, a leaf of ``runtime.vllm_metrics`` whose
    ``interval_ms`` and ``http_timeout_s`` stay in the identity document. The
    scraper fetches the whole ``/metrics`` page whatever it keeps, so the list
    only decides which rows reach ``vllm_metrics.csv``. Absent from sidecars
    materialized before it moved; the runner then falls back to the three
    legacy gauges (``DEFAULT_VLLM_METRIC_NAMES``). An identity document that
    still carries it inline is rejected like every other declared path: use
    ``preserve-run-config-mtimes`` with ``InfraRelocationPolicy`` around the
    re-materialization.

Two consequences a caller must know:

* ``gpus`` and ``step_cpus`` change what is measured — idle GPU draw is inside
  the energy window, and ``step_cpus`` pins the vLLM server and the DCGM
  exporter to disjoint cores. Editing either and re-materializing reuses
  measurements taken under the old allocation; force those repetitions with
  ``snakemake --forcerun``. Each run records the allocation it actually ran
  under in its artifacts, and ``aggregate_logical_config`` refuses to pool
  repetitions whose recorded ``MEASUREMENT_RELEVANT_SLURM_FIELDS`` differ.
* Only the sidecar *file* is outside the DAG. The scheduler's copy of the
  allocation also lives in ``sweep.tsv``, which is an input of the aggregate
  rules, so an infrastructure-only edit still reruns aggregation. That is local
  and cheap.

The layout is deliberately not Hydra-pluggable: materialization and the runner
must agree on it byte for byte, and a per-study override would desynchronize the
writer from the reader.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from energy_ie_llm.workflow.model_resources import REQUIRED_SLURM_FIELDS

# Config key holding the Slurm allocation. Always present in a materialized run.
SLURM_CONFIG_KEY = "slurm"

# Config paths moved into the sidecar document, outermost key first.
INFRA_CONFIG_PATHS: tuple[tuple[str, ...], ...] = (
    (SLURM_CONFIG_KEY,),
    ("runtime", "snakemake"),
    ("runtime", "ports"),
    ("runtime", "telemetry_io"),
    ("runtime", "vllm_metrics", "names"),
)

# Allocation fields that change what a repetition measures, and therefore
# whether two repetitions of one logical config may be pooled. ``gpus`` and
# ``nodes`` because energy sums over the allocated devices and the measured
# window includes their idle draw; ``cpus_per_task`` and ``step_cpus`` because
# they pin the vLLM server and the DCGM exporter to disjoint cores, which sets
# both the length of the window and the isolation of the telemetry process.
# Deliberately excluded: walltime and account (cannot affect a finished
# measurement), mem_mb (the window starts after model loading and cache
# allocation), and excluded_nodes (the node a run actually landed on is
# recorded in its own artifacts).
MEASUREMENT_RELEVANT_SLURM_FIELDS = ("gpus", "nodes", "cpus_per_task", "step_cpus")

# Suffix of the sidecar file, derived from the identity config's stem.
INFRA_CONFIG_SUFFIX = ".infra.yaml"


def has_path(document: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    """Return whether a nested key exists, regardless of its value.

    ``read_path`` cannot answer this: a key explicitly set to ``null`` reads
    back as ``None`` and would otherwise be mistaken for an absent key, leaving
    a stale ``runtime: {ports: null}`` in the identity document.

    Args:
        document: Mapping to inspect.
        path: Key path, outermost key first.

    Returns:
        ``True`` when every segment of ``path`` is present.
    """
    assert path, "config path must have at least one segment"
    current: Any = document
    for key in path:
        if not isinstance(current, Mapping):
            return False
        if key not in current:
            return False
        current = current[key]
    return True


def read_path(document: Mapping[str, Any], path: tuple[str, ...]) -> Any | None:
    """Return a nested value, or ``None`` when any segment is absent.

    Args:
        document: Mapping to read.
        path: Key path, outermost key first.

    Returns:
        The nested value, or ``None`` when the path is not present.
    """
    current: Any = document
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def write_path(document: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Set a nested value, creating intermediate mappings as needed.

    Args:
        document: Mapping to mutate in place. Nested mappings are copied rather
            than mutated.
        path: Key path, outermost key first.
        value: Value to store at ``path``.
    """
    assert path, "config path must have at least one segment"
    target = document
    for key in path[:-1]:
        branch = target.get(key, {})
        assert isinstance(branch, Mapping), f"cannot nest under a non-mapping: {key}"
        # Copy each mapping on the way down so writing never mutates a branch
        # shared with the caller's document.
        copied = dict(branch)
        target[key] = copied
        target = copied
    target[path[-1]] = value


def without_path(document: Mapping[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """Return a copy of ``document`` with one nested key removed.

    Args:
        document: Mapping to copy.
        path: Key path to drop, outermost key first.

    Returns:
        A copy without ``path``. Mappings along the path are copied rather than
        mutated, so the caller's config is left untouched.
    """
    assert path, "config path must have at least one segment"
    if not has_path(document, path):
        return dict(document)
    head, rest = path[0], path[1:]
    copied = dict(document)
    if not rest:
        del copied[head]
        return copied
    branch = copied[head]
    assert isinstance(branch, Mapping), f"cannot descend into a non-mapping: {head}"
    copied[head] = without_path(branch, rest)
    return copied


@dataclass(frozen=True)
class RunConfigDocuments:
    """One materialized run config split into its two persisted documents."""

    identity: dict[str, Any]
    infrastructure: dict[str, Any]

    def __post_init__(self) -> None:
        """Assert the split left no infrastructure key in the identity document."""
        for path in INFRA_CONFIG_PATHS:
            assert not has_path(self.identity, path), (
                f"identity run config must not carry {'.'.join(path)}"
            )
        assert read_path(self.infrastructure, (SLURM_CONFIG_KEY,)), (
            "infrastructure document must carry a nonempty slurm allocation"
        )


class RunConfigLayout(ABC):
    """Interface for splitting and re-joining the two run config documents.

    Implementations are stateless strategies shared by materialization (which
    writes both documents) and the runner (which reads them back).
    """

    @abstractmethod
    def infra_path(self, config_path: Path) -> Path:
        """Return the infrastructure sidecar path belonging to one run config.

        Args:
            config_path: Path of the per-run identity config YAML.

        Returns:
            Path of the sibling infrastructure document.
        """

    @abstractmethod
    def split(self, cfg: Mapping[str, Any]) -> RunConfigDocuments:
        """Split one complete run config into its persisted documents.

        Args:
            cfg: Complete materialized run config.

        Returns:
            The identity document and the infrastructure document.
        """

    @abstractmethod
    def merge(
        self,
        identity: Mapping[str, Any],
        infrastructure: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Rejoin both documents into the complete run config.

        Args:
            identity: Identity document loaded from the per-run config YAML.
            infrastructure: Document loaded from the sidecar.

        Returns:
            Complete run config, carrying every key materialization built.
        """


@dataclass(frozen=True)
class SidecarRunConfigLayout(RunConfigLayout):
    """Persist infrastructure settings in a sibling ``*.infra.yaml`` document."""

    def infra_path(self, config_path: Path) -> Path:
        """Return the sibling sidecar path for ``config_path``."""
        path = Path(config_path)
        assert path.suffix == ".yaml", f"run config must be a .yaml file: {path}"
        assert not path.name.endswith(INFRA_CONFIG_SUFFIX), (
            f"run config path must not already be an infrastructure sidecar: {path}"
        )
        return path.with_name(f"{path.stem}{INFRA_CONFIG_SUFFIX}")

    def split(self, cfg: Mapping[str, Any]) -> RunConfigDocuments:
        """Move every declared infrastructure path into its own document."""
        slurm = cfg.get(SLURM_CONFIG_KEY)
        assert isinstance(slurm, Mapping), "materialized run config must define slurm"
        # Assert here what merge() demands on the compute node: an empty block
        # would materialize cleanly and only fail hours later inside the job.
        assert slurm, "materialized run config must define a nonempty slurm block"
        identity: Mapping[str, Any] = cfg
        infrastructure: dict[str, Any] = {}
        for path in INFRA_CONFIG_PATHS:
            # Optional paths simply stay absent from both documents.
            if not has_path(cfg, path):
                continue
            # Copy the leaf as well as the spine: a document that aliased the
            # caller's config would let a later edit reach both sides.
            write_path(infrastructure, path, copy.deepcopy(read_path(cfg, path)))
            identity = without_path(identity, path)
        return RunConfigDocuments(identity=dict(identity), infrastructure=infrastructure)

    def _assert_declared_keys_only(self, infrastructure: Mapping[str, Any]) -> None:
        """Reject a sidecar carrying anything outside the declared paths.

        Args:
            infrastructure: Sidecar document to validate.
        """
        undeclared = sorted(
            ".".join(path)
            for path in _declared_paths_of(infrastructure)
            if path not in INFRA_CONFIG_PATHS
        )
        # Silently dropping a hand-added key would hide it from the run.
        assert not undeclared, (
            f"infrastructure sidecar carries undeclared keys: {undeclared}. "
            "Only " + ", ".join(".".join(path) for path in INFRA_CONFIG_PATHS) + " belong there."
        )

    def merge(
        self,
        identity: Mapping[str, Any],
        infrastructure: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Reattach every infrastructure path onto the identity document."""
        self._assert_declared_keys_only(infrastructure)
        merged = dict(identity)
        for path in INFRA_CONFIG_PATHS:
            # A stale pre-split manifest still carries these inline; fail here
            # rather than silently preferring one document over the other.
            assert not has_path(identity, path), (
                f"run config still contains an inline {'.'.join(path)}; re-materialize the study"
            )
            if not has_path(infrastructure, path):
                continue
            write_path(merged, path, copy.deepcopy(read_path(infrastructure, path)))
        assert read_path(merged, (SLURM_CONFIG_KEY,)), "infrastructure sidecar must define slurm"
        return merged


def _declared_paths_of(document: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    """Return the leaf paths a sidecar document actually carries.

    Args:
        document: Sidecar mapping to walk.
        prefix: Path of ``document`` inside the sidecar.

    Returns:
        Leaf paths, truncated at any declared infrastructure path.
    """
    paths: set[tuple[str, ...]] = set()
    for key, value in document.items():
        current = (*prefix, key)
        if current in INFRA_CONFIG_PATHS or not isinstance(value, Mapping):
            paths.add(current)
            continue
        paths |= _declared_paths_of(value, current)
    return paths


def default_run_config_layout() -> RunConfigLayout:
    """Build the run config layout used by materialization and the runner.

    Returns:
        The sidecar layout that keeps scheduler and infrastructure settings out
        of the Snakemake-tracked identity document.
    """
    return SidecarRunConfigLayout()


def load_run_config(
    config_path: str | Path,
    layout: RunConfigLayout | None = None,
) -> dict[str, Any]:
    """Load one materialized run config from both of its documents.

    Every reader of a materialized run config goes through here, so the on-disk
    contract has exactly one implementation: the supervisor, the inference
    subprocess it launches, and ``run-study`` all see the same mapping.

    Args:
        config_path: Path to a per-run identity YAML config.
        layout: Optional layout strategy locating the infrastructure sidecar.

    Returns:
        Complete run config with the infrastructure document merged back in.
    """
    run_config_layout = layout or default_run_config_layout()
    identity = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    assert isinstance(identity, dict), f"run config must resolve to a mapping: {config_path}"
    infrastructure = load_infra_config(config_path, run_config_layout)
    return run_config_layout.merge(identity, infrastructure)


def load_infra_config(config_path: str | Path, layout: RunConfigLayout) -> dict[str, Any]:
    """Load and validate the infrastructure sidecar of one run config.

    Args:
        config_path: Path to a per-run identity YAML config.
        layout: Layout strategy locating the sidecar next to ``config_path``.

    Returns:
        Resolved infrastructure mapping carrying ``slurm`` and the moved
        ``runtime`` groups.
    """
    infra_path = layout.infra_path(Path(config_path))
    # A manifest materialized before the split has no sidecar; say so plainly
    # instead of failing later inside step CPU or port resolution.
    assert infra_path.exists(), (
        f"Infrastructure config sidecar is missing: {infra_path}. Re-materialize the study."
    )
    infrastructure = OmegaConf.to_container(OmegaConf.load(infra_path), resolve=True)
    assert isinstance(infrastructure, dict), (
        f"infrastructure config must resolve to a mapping: {infra_path}"
    )
    slurm = infrastructure.get(SLURM_CONFIG_KEY)
    assert isinstance(slurm, dict), f"infrastructure sidecar must define slurm: {infra_path}"
    # The sidecar is replaced on every materialization, so validate it here
    # rather than letting a truncated document fall back to default budgets.
    missing = [name for name in REQUIRED_SLURM_FIELDS if name not in slurm]
    assert not missing, f"slurm sidecar is missing {missing}: {infra_path}"
    return infrastructure
