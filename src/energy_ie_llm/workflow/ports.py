"""Race-free node-local port leasing for supervised runtime services."""

from __future__ import annotations

import fcntl
import json
import os
import socket
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PortRange:
    """Inclusive runtime port range for one service."""

    start: int
    end: int

    def __post_init__(self) -> None:
        """Validate range boundaries."""
        assert 1024 <= self.start <= self.end <= 65535, "invalid port range"

    def values(self) -> range:
        """Return all candidate ports in this range."""
        return range(self.start, self.end + 1)


@dataclass(frozen=True)
class RuntimePortLease:
    """Node-local lease for one supervised Slurm job."""

    node_name: str
    job_id: str
    owner_pid: int
    owner_pid_start_time: int
    lease_path: Path
    vllm: int
    dcgm: int
    prometheus: int
    grafana: int


class PortProbe(ABC):
    """Base interface for asking the kernel whether a port can still be bound.

    Lease files only know about runners that wrote one. A runner that died
    leaves its ``srun`` steps holding their ports until Slurm ends the job,
    and unrelated processes never write a lease at all, so the allocator also
    has to ask the kernel before handing a port out.
    """

    @abstractmethod
    def is_free(self, port: int) -> bool:
        """Return whether a fresh listener could bind ``port`` right now."""


class SocketBindPortProbe(PortProbe):
    """Probe a port by binding a throwaway IPv4 TCP socket on all interfaces.

    Neither ``SO_REUSEADDR`` nor ``SO_REUSEPORT`` is set, so the bind conflicts
    with *any* socket on the port: a listener, and also a socket that is bound
    but not yet listening - which is what an orphaned vLLM looks like for the
    whole of its engine initialisation (it binds before loading the model and
    sets both options, so a reuse-friendly probe would slide in next to it).
    The price is that a port in ``TIME_WAIT`` counts as busy for ~60 s after a
    server closed; the 16-port ranges budget for that. A dual-stack ``[::]``
    listener (dcgm-exporter, Prometheus) conflicts with the IPv4 wildcard too,
    so one address family covers every service.
    """

    def is_free(self, port: int) -> bool:
        """Return whether binding ``0.0.0.0:port`` succeeds."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("0.0.0.0", port))
            except OSError:
                return False
        return True


class AlwaysFreePortProbe(PortProbe):
    """Probe that trusts lease files alone; for tests and lease-only setups."""

    def is_free(self, port: int) -> bool:
        """Report every port as bindable."""
        return True


class PortAllocator(ABC):
    """Base interface for race-free runtime port allocation."""

    @abstractmethod
    def acquire(self, node_name: str, job_id: str) -> RuntimePortLease:
        """Acquire a service-port lease for one job."""

    @abstractmethod
    def release(self, lease: RuntimePortLease) -> None:
        """Release a previously acquired lease."""


def current_pid_start_time() -> int:
    """Return Linux process start time ticks for the current process."""
    fields = Path(f"/proc/{os.getpid()}/stat").read_text(encoding="utf-8").split()
    return int(fields[21])


def pid_is_same_process(pid: int, start_time: int) -> bool:
    """Return whether ``pid`` still points to the recorded process."""
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    fields = stat_path.read_text(encoding="utf-8").split()
    return int(fields[21]) == start_time


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Atomically persist a JSON file in ``path.parent``."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


class NodeLocalFileLockPortAllocator(PortAllocator):
    """Allocate service ports by serializing lease updates with ``flock``."""

    def __init__(
        self,
        lease_root: Path,
        vllm_range: PortRange,
        dcgm_range: PortRange,
        prometheus_range: PortRange,
        grafana_range: PortRange,
        probe: PortProbe | None = None,
    ) -> None:
        """Create a node-local file-lock allocator.

        Args:
            lease_root: Directory holding one lease subdirectory per node.
            vllm_range: Candidate ports for the vLLM server.
            dcgm_range: Candidate ports for dcgm-exporter.
            prometheus_range: Candidate ports for Prometheus.
            grafana_range: Candidate ports for Grafana.
            probe: Kernel-side bindability check applied on top of the lease
                files; defaults to a real bind probe.
        """
        self._lease_root = lease_root
        self._probe = probe if probe is not None else SocketBindPortProbe()
        self._ranges = {
            "vllm": vllm_range,
            "dcgm": dcgm_range,
            "prometheus": prometheus_range,
            "grafana": grafana_range,
        }

    def acquire(self, node_name: str, job_id: str) -> RuntimePortLease:
        """Acquire one lease while holding the node-local lock."""
        assert node_name, "node_name must be non-empty"
        assert job_id, "job_id must be non-empty"
        node_dir = self._lease_root / node_name
        node_dir.mkdir(parents=True, exist_ok=True)
        lock_path = node_dir / "ports.lock"

        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            self._delete_stale_leases(node_dir)
            existing = self._read_live_leases(node_dir)
            current_lease = self._current_process_lease(existing, job_id)
            if current_lease is not None:
                return current_lease
            ports = self._choose_ports(existing)
            lease = self._build_lease(node_name, job_id, node_dir, ports)
            self._write_lease(lease)
            return lease

    def release(self, lease: RuntimePortLease) -> None:
        """Remove the lease under the same node-local lock."""
        node_dir = lease.lease_path.parent
        node_dir.mkdir(parents=True, exist_ok=True)
        lock_path = node_dir / "ports.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if lease.lease_path.exists():
                lease.lease_path.unlink()

    def _delete_stale_leases(self, node_dir: Path) -> None:
        """Delete leases whose recorded owner process no longer exists."""
        for path in node_dir.glob("*.json"):
            lease = self._read_lease(path)
            if lease is None:
                path.unlink(missing_ok=True)
                continue
            if not pid_is_same_process(lease.owner_pid, lease.owner_pid_start_time):
                path.unlink(missing_ok=True)

    def _read_live_leases(self, node_dir: Path) -> tuple[RuntimePortLease, ...]:
        """Return all live leases under ``node_dir``."""
        leases = []
        for path in node_dir.glob("*.json"):
            lease = self._read_lease(path)
            if lease is not None:
                leases.append(lease)
        return tuple(leases)

    def _read_lease(self, path: Path) -> RuntimePortLease | None:
        """Read one lease file, returning ``None`` when it is malformed."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert isinstance(payload, dict), "lease payload must be a mapping"
            return RuntimePortLease(
                node_name=str(payload["node_name"]),
                job_id=str(payload["job_id"]),
                owner_pid=int(payload["owner_pid"]),
                owner_pid_start_time=int(payload["owner_pid_start_time"]),
                lease_path=path,
                vllm=int(payload["ports"]["vllm"]),
                dcgm=int(payload["ports"]["dcgm"]),
                prometheus=int(payload["ports"]["prometheus"]),
                grafana=int(payload["ports"]["grafana"]),
            )
        except (AssertionError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _current_process_lease(
        self,
        existing: tuple[RuntimePortLease, ...],
        job_id: str,
    ) -> RuntimePortLease | None:
        """Return this process's existing lease for ``job_id`` when present."""
        owner_pid = os.getpid()
        owner_start_time = current_pid_start_time()
        for lease in existing:
            if (
                lease.job_id == job_id
                and lease.owner_pid == owner_pid
                and lease.owner_pid_start_time == owner_start_time
            ):
                return lease
        return None

    def _choose_ports(self, existing: tuple[RuntimePortLease, ...]) -> dict[str, int]:
        """Choose the first free configured port for every service."""
        used = {
            "vllm": {lease.vllm for lease in existing},
            "dcgm": {lease.dcgm for lease in existing},
            "prometheus": {lease.prometheus for lease in existing},
            "grafana": {lease.grafana for lease in existing},
        }
        return {name: self._choose_port(name, used[name]) for name in self._ranges}

    def _choose_port(self, service_name: str, used_ports: set[int]) -> int:
        """Choose one port for ``service_name`` that is neither leased nor bound.

        The lease set serialises this user's live runners; the probe catches
        everything the lease files cannot see (orphaned steps of a dead runner,
        other processes on the node).
        """
        # Counted separately so the failure message says whether the range is
        # exhausted by our own leases or by sockets nobody leased.
        bound_ports: list[int] = []
        for port in self._ranges[service_name].values():
            if port in used_ports:
                continue
            if not self._probe.is_free(port):
                bound_ports.append(port)
                continue
            return port
        raise RuntimeError(
            f"no free ports left for {service_name}: "
            f"{len(used_ports)} leased, {len(bound_ports)} bound or in TIME_WAIT without a lease "
            f"({bound_ports})"
        )

    def _build_lease(
        self,
        node_name: str,
        job_id: str,
        node_dir: Path,
        ports: dict[str, int],
    ) -> RuntimePortLease:
        """Build a typed lease object for the current process."""
        return RuntimePortLease(
            node_name=node_name,
            job_id=job_id,
            owner_pid=os.getpid(),
            owner_pid_start_time=current_pid_start_time(),
            lease_path=node_dir / f"{job_id}_{os.getpid()}.json",
            vllm=ports["vllm"],
            dcgm=ports["dcgm"],
            prometheus=ports["prometheus"],
            grafana=ports["grafana"],
        )

    def _write_lease(self, lease: RuntimePortLease) -> None:
        """Persist one lease as JSON."""
        payload: dict[str, Any] = {
            "node_name": lease.node_name,
            "job_id": lease.job_id,
            "owner_pid": lease.owner_pid,
            "owner_pid_start_time": lease.owner_pid_start_time,
            "created_at": datetime.now(UTC).isoformat(),
            "ports": {
                "vllm": lease.vllm,
                "dcgm": lease.dcgm,
                "prometheus": lease.prometheus,
                "grafana": lease.grafana,
            },
        }
        _write_json_atomic(lease.lease_path, payload)
