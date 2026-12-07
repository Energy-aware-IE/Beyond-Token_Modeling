"""Disjoint, GPU-aware CPU core assignment for the supervised job stages.

Every stage of a run (vLLM, dcgm-exporter, Prometheus, optional Grafana, and the
Python inference client) is launched directly from the batch step and pinned with
``taskset -c`` to its own slice of the job's cores. Nested ``srun --overlap`` steps
cannot be used for this: on the cluster every overlapping step receives the *lowest*
``N`` cores of the allocation as its cpuset, so all stages end up sharing the same
few cores while the rest of the allocation idles (``docs/slurm_step_core_sharing.md``).

The order in which cores are handed out is a pluggable strategy. The default ranks
the allocation's cores by their distance to the GPUs the run measures, so vLLM takes
the GPU-nearest cores and the telemetry and client stages take the rest.
Slurm does not guarantee that a job's cores sit on its GPUs' NUMA nodes, so this is
best-effort ordering, not a locality guarantee; the realised assignment is recorded
per run for post-hoc analysis.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hydra.utils import instantiate
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from energy_ie_llm.workflow.runtime_context import RuntimeStepCpus

# Recorded in ``server_config.json`` and the ``run_config.json`` snapshot so the
# aggregation drift guard can refuse to pool repetitions measured under different
# stage placements.
CORE_PINNING_MODE = "disjoint_taskset"
# Value implied for repetitions recorded before pinning existed: every stage was a
# nested ``srun --overlap`` step sharing the lowest cores of the allocation.
LEGACY_CORE_PINNING_MODE = "shared_srun_steps"
# Ordering recorded for repetitions that predate pinning: the step allocator placed
# every stage on the lowest cores, so no strategy was involved.
LEGACY_CORE_ORDERING = "none"

# Locality tiers, nearest first. ``UNRANKED`` is used by orderings that ignore topology.
TIER_GPU_NUMA = "gpu_numa"
TIER_GPU_SOCKET = "gpu_socket"
TIER_REMOTE = "remote"
TIER_UNRANKED = "unranked"

_NVIDIA_SMI_BUS_ID = re.compile(
    r"^([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-9a-fA-F])$"
)


def sysfs_pci_id(nvidia_smi_bus_id: str) -> str:
    """Convert an ``nvidia-smi`` PCI bus id to its sysfs device directory name.

    ``nvidia-smi --query-gpu=pci.bus_id`` prints the domain as eight upper-case hex
    digits (``00000000:C6:00.0``; older drivers printed four) while sysfs formats it
    ``%04x`` in lower case (``0000:c6:00.0``).

    Args:
        nvidia_smi_bus_id: Bus id as printed by ``nvidia-smi``.

    Returns:
        Directory name under ``/sys/bus/pci/devices``.
    """
    match = _NVIDIA_SMI_BUS_ID.match(nvidia_smi_bus_id.strip())
    assert match, f"unexpected nvidia-smi PCI bus id: {nvidia_smi_bus_id!r}"
    domain, bus, device, function = match.groups()
    return f"{int(domain, 16):04x}:{bus.lower()}:{device.lower()}.{function.lower()}"


def parse_cpulist(text: str) -> frozenset[int]:
    """Parse a kernel CPU list such as ``0-5,8,32-38``.

    Args:
        text: Contents of a sysfs ``cpulist`` file.

    Returns:
        Set of CPU ids the list denotes. Empty for an empty list.
    """
    cpus: set[int] = set()
    for chunk in text.strip().split(","):
        if not chunk:
            continue
        first, _, last = chunk.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return frozenset(cpus)


def format_cpulist(cores: Sequence[int]) -> str:
    """Render cores as the comma-separated list ``taskset -c`` accepts.

    Args:
        cores: Core ids, in the order they should appear.

    Returns:
        Comma-joined core ids.
    """
    assert cores, "refusing to render an empty core list"
    return ",".join(str(core) for core in cores)


@dataclass(frozen=True)
class NodeTopology:
    """CPU and GPU placement of the node the batch step runs on.

    Attributes:
        numa_cpus: CPU ids of every NUMA node, keyed by node id.
        numa_socket: Physical package (socket) id of every NUMA node.
        gpu_numa: NUMA node of every GPU of interest that reports one, keyed by
            sysfs PCI id. A GPU without NUMA affinity (``numa_node=-1``) is absent;
            only topology-aware orderings need it and they assert on the gap.
    """

    numa_cpus: Mapping[int, frozenset[int]]
    numa_socket: Mapping[int, int]
    gpu_numa: Mapping[str, int]

    def __post_init__(self) -> None:
        """Validate that every NUMA node has a socket and every GPU a known node."""
        assert self.numa_cpus, "topology holds no NUMA nodes"
        missing_socket = set(self.numa_cpus) - set(self.numa_socket)
        assert not missing_socket, f"NUMA nodes without a socket id: {sorted(missing_socket)}"
        unknown_gpu_nodes = {
            pci: node for pci, node in self.gpu_numa.items() if node not in self.numa_cpus
        }
        assert not unknown_gpu_nodes, (
            f"GPUs on NUMA nodes absent from the topology: {unknown_gpu_nodes}"
        )

    def numa_of_cpu(self, cpu: int) -> int:
        """Return the NUMA node a CPU belongs to.

        Args:
            cpu: CPU id from the job's affinity mask.

        Returns:
            NUMA node id.
        """
        nodes = [node for node, cpus in self.numa_cpus.items() if cpu in cpus]
        assert len(nodes) == 1, f"cpu {cpu} belongs to {len(nodes)} NUMA nodes: {nodes}"
        return nodes[0]

    def socket_of_cpu(self, cpu: int) -> int:
        """Return the socket a CPU belongs to.

        Args:
            cpu: CPU id from the job's affinity mask.

        Returns:
            Physical package id.
        """
        return self.numa_socket[self.numa_of_cpu(cpu)]


class TopologyReader(ABC):
    """Interface for reading the node topology the core ordering ranks against."""

    @abstractmethod
    def read(self, gpu_pci_ids: Sequence[str]) -> NodeTopology:
        """Return the node topology, resolving the NUMA node of the given GPUs.

        Args:
            gpu_pci_ids: sysfs PCI ids (see ``sysfs_pci_id``) of the run's GPUs.
        """


@dataclass(frozen=True)
class SysfsTopologyReader(TopologyReader):
    """Read NUMA, socket, and GPU placement from ``/sys``.

    Attributes:
        sysfs_root: Root of the sysfs tree; overridable so tests can supply a
            synthetic tree.
    """

    sysfs_root: Path = Path("/sys")

    def read(self, gpu_pci_ids: Sequence[str]) -> NodeTopology:
        """Return the topology of this node.

        Args:
            gpu_pci_ids: sysfs PCI ids of the run's GPUs.

        Returns:
            Topology with every online NUMA node and the given GPUs resolved.
        """
        numa_cpus = self._numa_cpus()
        numa_socket = {node: self._socket_of_node(cpus) for node, cpus in numa_cpus.items()}
        resolved = {pci_id: self._gpu_numa_node(pci_id) for pci_id in gpu_pci_ids}
        gpu_numa = {pci_id: node for pci_id, node in resolved.items() if node is not None}
        return NodeTopology(numa_cpus=numa_cpus, numa_socket=numa_socket, gpu_numa=gpu_numa)

    def _numa_cpus(self) -> dict[int, frozenset[int]]:
        """Return the CPU set of every NUMA node that has CPUs."""
        node_root = self.sysfs_root / "devices" / "system" / "node"
        node_dirs = sorted(node_root.glob("node[0-9]*"))
        assert node_dirs, f"no NUMA nodes under {node_root}"
        numa_cpus: dict[int, frozenset[int]] = {}
        for node_dir in node_dirs:
            cpus = parse_cpulist((node_dir / "cpulist").read_text(encoding="utf-8"))
            # Memory-only nodes (e.g. CXL) own no CPUs and cannot host a stage.
            if cpus:
                numa_cpus[int(node_dir.name[len("node") :])] = cpus
        assert numa_cpus, f"every NUMA node under {node_root} is CPU-less"
        return numa_cpus

    def _socket_of_node(self, cpus: frozenset[int]) -> int:
        """Return the socket of a NUMA node, asserting all its CPUs agree."""
        cpu_root = self.sysfs_root / "devices" / "system" / "cpu"
        sockets = {
            int(
                (cpu_root / f"cpu{cpu}" / "topology" / "physical_package_id")
                .read_text(encoding="utf-8")
                .strip()
            )
            for cpu in cpus
        }
        assert len(sockets) == 1, f"NUMA node spans sockets {sorted(sockets)}: cpus {sorted(cpus)}"
        return sockets.pop()

    def _gpu_numa_node(self, pci_id: str) -> int | None:
        """Return the NUMA node a PCI device is attached to, or ``None`` if unknown.

        The kernel reports ``-1`` when firmware exposes no proximity domain for the
        device (virtual machines, some single-socket boards).
        """
        numa_file = self.sysfs_root / "bus" / "pci" / "devices" / pci_id / "numa_node"
        assert numa_file.is_file(), f"GPU {pci_id} is not present in sysfs: {numa_file}"
        node = int(numa_file.read_text(encoding="utf-8").strip())
        return node if node >= 0 else None


@dataclass(frozen=True)
class OrderedCores:
    """The job's cores in hand-out order, with the locality tier of each.

    Attributes:
        cores: Every allowed core, nearest to the GPUs first.
        tier_of: Locality tier of every core in ``cores``.
    """

    cores: tuple[int, ...]
    tier_of: Mapping[int, str]

    def __post_init__(self) -> None:
        """Validate that cores are unique and every core has a tier."""
        assert len(set(self.cores)) == len(self.cores), f"duplicate cores in ordering: {self.cores}"
        assert set(self.cores) == set(self.tier_of), "every ordered core needs exactly one tier"


class CoreOrderingStrategy(ABC):
    """Interface for ranking the job's cores before they are sliced per stage."""

    @abstractmethod
    def order(
        self, allowed: frozenset[int], topology: NodeTopology, gpu_pci_ids: Sequence[str]
    ) -> OrderedCores:
        """Return the allowed cores in hand-out order.

        Args:
            allowed: Cores in the batch step's affinity mask (the job cpuset).
            topology: Node topology the ordering ranks against.
            gpu_pci_ids: sysfs PCI ids of the GPUs this run measures.
        """


class AffinityCoreOrdering(CoreOrderingStrategy):
    """Ignore topology: hand cores out in ascending id order.

    This is the placement the multi-GPU ``taskset`` path used before locality
    ordering existed; keep it selectable for comparison runs.
    """

    def order(
        self, allowed: frozenset[int], topology: NodeTopology, gpu_pci_ids: Sequence[str]
    ) -> OrderedCores:
        """Return the allowed cores sorted ascending, all in the unranked tier."""
        cores = tuple(sorted(allowed))
        return OrderedCores(cores=cores, tier_of={core: TIER_UNRANKED for core in cores})


class GpuLocalityCoreOrdering(CoreOrderingStrategy):
    """Rank cores by distance to the run's GPUs: same NUMA node, same socket, remote.

    Within a tier cores keep ascending id order, so the result is deterministic for a
    given allocation. With no GPU-local core in the allocation (the common case on
    the cluster) the first tier is simply empty and vLLM starts on the same-socket tier.
    """

    def order(
        self, allowed: frozenset[int], topology: NodeTopology, gpu_pci_ids: Sequence[str]
    ) -> OrderedCores:
        """Return the allowed cores nearest-to-GPU first."""
        assert gpu_pci_ids, "GPU locality ordering needs at least one GPU"
        unresolved = [pci_id for pci_id in gpu_pci_ids if pci_id not in topology.gpu_numa]
        assert not unresolved, (
            f"GPUs {unresolved} report no NUMA affinity; GPU locality ordering cannot rank "
            "cores here — select AffinityCoreOrdering via runtime.core_ordering"
        )
        gpu_nodes = {topology.gpu_numa[pci_id] for pci_id in gpu_pci_ids}
        gpu_sockets = {topology.numa_socket[node] for node in gpu_nodes}
        tier_of = {core: self._tier(core, topology, gpu_nodes, gpu_sockets) for core in allowed}
        rank = {TIER_GPU_NUMA: 0, TIER_GPU_SOCKET: 1, TIER_REMOTE: 2}
        cores = tuple(sorted(allowed, key=lambda core: (rank[tier_of[core]], core)))
        return OrderedCores(cores=cores, tier_of=tier_of)

    @staticmethod
    def _tier(core: int, topology: NodeTopology, gpu_nodes: set[int], gpu_sockets: set[int]) -> str:
        """Return the locality tier of one core relative to the GPU set."""
        node = topology.numa_of_cpu(core)
        if node in gpu_nodes:
            return TIER_GPU_NUMA
        if topology.numa_socket[node] in gpu_sockets:
            return TIER_GPU_SOCKET
        return TIER_REMOTE


@dataclass(frozen=True)
class StageCoreAssignment:
    """Disjoint core slices of every supervised stage.

    Attributes:
        vllm: Cores pinning the vLLM server.
        dcgm: Cores pinning the DCGM exporter.
        prometheus: Cores pinning Prometheus.
        grafana: Cores pinning Grafana; empty when the stage is disabled.
        inference: Cores pinning the Python inference client.
    """

    vllm: tuple[int, ...]
    dcgm: tuple[int, ...]
    prometheus: tuple[int, ...]
    grafana: tuple[int, ...]
    inference: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate that mandatory stages are non-empty and all slices are disjoint."""
        for stage in ("vllm", "dcgm", "prometheus", "inference"):
            assert getattr(self, stage), f"stage {stage} received no cores"
        slices = [getattr(self, stage) for stage in STAGE_NAMES]
        total = sum(len(cores) for cores in slices)
        assert len(set().union(*slices)) == total, f"stage core slices overlap: {self.as_dict()}"

    def cpu_list(self, stage: str) -> str:
        """Return the ``taskset -c`` list of one stage.

        Args:
            stage: One of ``STAGE_NAMES``.

        Returns:
            Comma-separated core ids.
        """
        assert stage in STAGE_NAMES, f"unknown stage: {stage}"
        return format_cpulist(getattr(self, stage))

    def as_dict(self) -> dict[str, list[int]]:
        """Return the per-stage core lists as plain JSON-serializable data."""
        return {stage: list(getattr(self, stage)) for stage in STAGE_NAMES}


# Stage names are the assignment's own fields, so the two cannot drift apart.
STAGE_NAMES = tuple(field.name for field in fields(StageCoreAssignment))


def inference_budget(step_cpus: RuntimeStepCpus, grafana_enabled: bool) -> int:
    """Return the inference client's core budget.

    The Grafana stage holds a fixed slice of the allocation. When it is not started,
    that slice would otherwise idle inside the same ``slurm.cpus_per_task`` request,
    so it is folded into the inference client.

    Args:
        step_cpus: Per-stage CPU budgets from the materialized Slurm profile.
        grafana_enabled: Whether the Grafana stage is started.

    Returns:
        Positive core count for the inference client.
    """
    if grafana_enabled:
        return step_cpus.inference
    return step_cpus.inference + step_cpus.grafana


def assign_stage_cores(
    step_cpus: RuntimeStepCpus, grafana_enabled: bool, ordered: OrderedCores
) -> StageCoreAssignment:
    """Slice the ordered cores into one disjoint list per stage.

    Only vLLM has a latency-sensitive host path to the GPUs (scheduler, sampler,
    tokenizer, kernel launches), so it alone takes cores from the front of the
    ordering (GPU-nearest). The inference client, Prometheus, dcgm-exporter, and
    Grafana take theirs from the back: they speak HTTP, and dcgm-exporter's NVML
    polling is a few register reads per 100 ms sample, indifferent to NUMA distance.
    A disabled Grafana stage donates its budget to the inference client rather than
    idling inside the same allocation.

    Args:
        step_cpus: Per-stage CPU budgets from the materialized Slurm profile.
        grafana_enabled: Whether the Grafana stage is started.
        ordered: The job's cores in hand-out order.

    Returns:
        Disjoint slices honouring every stage's budget.
    """
    grafana_budget = step_cpus.grafana if grafana_enabled else 0
    inference_cores = inference_budget(step_cpus, grafana_enabled)
    needed = (
        step_cpus.vllm + step_cpus.dcgm + step_cpus.prometheus + grafana_budget + inference_cores
    )
    assert needed <= len(ordered.cores), (
        f"stages need {needed} cores but the allocation holds {len(ordered.cores)}: {ordered.cores}"
    )
    front = list(ordered.cores)
    # vLLM alone takes the nearest cores.
    vllm, front = front[: step_cpus.vllm], front[step_cpus.vllm :]
    # Everything else is cut from the far end; each slice keeps ascending order.
    back = front[::-1]
    inference, back = back[:inference_cores], back[inference_cores:]
    prometheus, back = back[: step_cpus.prometheus], back[step_cpus.prometheus :]
    dcgm, back = back[: step_cpus.dcgm], back[step_cpus.dcgm :]
    grafana = back[:grafana_budget]
    return StageCoreAssignment(
        vllm=tuple(vllm),
        dcgm=tuple(sorted(dcgm)),
        prometheus=tuple(sorted(prometheus)),
        grafana=tuple(sorted(grafana)),
        inference=tuple(sorted(inference)),
    )


def pinning_report(
    assignment: StageCoreAssignment,
    ordered: OrderedCores,
    topology: NodeTopology,
    gpu_pci_ids: Sequence[str],
) -> dict[str, Any]:
    """Describe the realised placement for the run's ``cpu_pinning.json``.

    Args:
        assignment: Per-stage core slices.
        ordered: The ordering the slices were cut from.
        topology: Node topology used for ranking.
        gpu_pci_ids: sysfs PCI ids of the run's GPUs.

    Returns:
        JSON-serializable report with per-stage cores and tiers, the GPUs' NUMA
        nodes, and the fraction of vLLM cores on a GPU's NUMA node.
    """
    tiers = sorted(set(ordered.tier_of.values()))

    def stage_entry(cores: tuple[int, ...]) -> dict[str, Any]:
        return {
            "cores": list(cores),
            "tiers": {tier: sum(ordered.tier_of[core] == tier for core in cores) for tier in tiers},
        }

    vllm_local = sum(ordered.tier_of[core] == TIER_GPU_NUMA for core in assignment.vllm)
    return {
        "mode": CORE_PINNING_MODE,
        "allowed_cores": list(ordered.cores),
        "stages": {stage: stage_entry(getattr(assignment, stage)) for stage in STAGE_NAMES},
        "gpu_numa_nodes": {pci_id: topology.gpu_numa[pci_id] for pci_id in gpu_pci_ids},
        "numa_socket": {str(node): socket for node, socket in sorted(topology.numa_socket.items())},
        "vllm_gpu_local_fraction": vllm_local / len(assignment.vllm),
    }


def core_ordering_name(strategy: CoreOrderingStrategy) -> str:
    """Return the identity under which a strategy is recorded in run artifacts.

    Args:
        strategy: The ordering strategy a run used.

    Returns:
        Fully qualified class name, the same string ``runtime.core_ordering``'s
        ``_target_`` would hold.
    """
    return f"{type(strategy).__module__}.{type(strategy).__qualname__}"


def instantiate_core_ordering(runtime: Mapping[str, Any]) -> CoreOrderingStrategy:
    """Hydra-instantiate the configured core ordering strategy.

    Args:
        runtime: Centralized runtime config section of a materialized run config.

    Returns:
        The configured strategy, defaulting to ``GpuLocalityCoreOrdering`` for run
        configs materialized before ``runtime.core_ordering`` existed.
    """
    raw_config = runtime.get("core_ordering")
    if raw_config is None:
        return GpuLocalityCoreOrdering()
    assert isinstance(raw_config, Mapping), "runtime.core_ordering must be a mapping"
    strategy = instantiate(OmegaConf.create(dict(raw_config)), _convert_="object")
    assert isinstance(strategy, CoreOrderingStrategy), (
        "runtime.core_ordering must instantiate CoreOrderingStrategy"
    )
    return strategy
