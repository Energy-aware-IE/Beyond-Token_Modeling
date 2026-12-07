"""Per-run energy decomposition read from the request-group telemetry artifacts.

Every request group's ``corrected_energy`` block holds the active-window energy (the earlier benchmark
§3.2 active window, operationalised as first-to-last sample with utilisation above zero,
see ``docs/corrected_energy_edge_sampling.md``) and the edge audit of
``ActiveWindowSampling``: how long the sampler was blind before the first and after the
last active sample. A run is summarised as ``E = P × T`` with ``T`` the active time, so
that a cell comparison can tell a shorter window (edge undercount) from a slower run
(host slowdown). See ``docs/corrected_energy_edge_sampling.md`` for the edge geometry.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from energy_ie_llm.evaluation.xtreme.utils import compute_energy_corrected
from energy_ie_llm.telemetry.request_group import CorrectedEnergyTelemetryPayload
from energy_ie_llm.telemetry.validation import TelemetryValidationConfig

TELEMETRY_GLOB = "telemetry/telemetry_prompt*.json"
GPU_METRICS_CSV = "gpu_metrics.csv"
ATTEMPT_LOG_GLOB = "logs/inference_*.out"
SELECTED_GPUS = "logs/selected_gpus.json"
SERVER_CONFIG = "server_config.json"
# Edge-audit fields of ``corrected_energy``; runs from before the audit lack them.
AUDIT_FIELDS = ("active_span_s", "missed_start_s", "missed_end_s", "edge_uncertainty")


@dataclass(frozen=True)
class GroupTelemetry:
    """Energy, timing and edge audit of one served request group.

    Attributes:
        prompt_style: Prompt style of the group.
        language: Language of the group; empty for single-language tasks.
        start: Wall-clock start of the group (naive local clock of the artifacts).
        energy_j: Active-window energy summed over the run's GPUs.
        active_s: Span between the first and last active DCGM sample.
        missed_start_s: Blind time before the first active sample.
        missed_end_s: Blind time after the last active sample.
        edge_uncertainty: ``missed / (active + missed)`` as validated at run time.
        window_s: Wall-clock length of the whole group window.
        n_rows: DCGM timestamps inside the group window (one per scrape, all GPUs together).
        gpu_util: Mean DCGM utilisation over every sample of the active span (internal
            idle samples included, which is what host starvation lowers), across GPUs.
        generation_tokens: Tokens generated in the group.
        audit_recomputed: Whether the edge audit was recomputed from ``gpu_metrics.csv``
            because the run predates it.
    """

    prompt_style: str
    language: str
    start: datetime
    energy_j: float
    active_s: float
    missed_start_s: float
    missed_end_s: float
    edge_uncertainty: float
    window_s: float
    n_rows: int
    gpu_util: float
    generation_tokens: float
    audit_recomputed: bool = False

    def __post_init__(self) -> None:
        """Reject groups whose decomposition would divide by zero or mix signs."""
        assert self.energy_j > 0.0, f"group {self.label} has non-positive energy {self.energy_j}"
        assert self.active_s > 0.0, f"group {self.label} has an empty active span"
        assert self.missed_start_s >= 0.0 and self.missed_end_s >= 0.0, f"group {self.label} has negative edge gaps"
        assert self.window_s > 0.0, f"group {self.label} has an empty window"
        assert self.generation_tokens >= 0.0, f"group {self.label} has negative token count"

    @property
    def label(self) -> str:
        """Human-readable group identifier for error messages."""
        return f"{self.prompt_style}/{self.language or '-'}"

    @property
    def missed_s(self) -> float:
        """Blind time at both edges of the active window."""
        return self.missed_start_s + self.missed_end_s

    def edge_gap_s(self, edge: Edge) -> float:
        """Return the blind time at one edge of the active window."""
        return self.missed_start_s if edge is Edge.START else self.missed_end_s

    @property
    def power_w(self) -> float:
        """Mean power over the active window."""
        return self.energy_j / self.active_s


class EdgeAuditSource(ABC):
    """Strategy returning a group's ``corrected_energy`` mapping with the edge-audit fields."""

    @abstractmethod
    def corrected(self, entry: Mapping[str, Any], artifacts_dir: Path, label: str) -> tuple[Mapping[str, Any], bool]:
        """Return the group's corrected-energy mapping and whether its audit was recomputed.

        Args:
            entry: One element of a ``telemetry_prompt<style>.json`` list.
            artifacts_dir: The run's artifact directory (holds ``gpu_metrics.csv``).
            label: Group label for error messages.
        """


@dataclass(frozen=True)
class StoredEdgeAudit(EdgeAuditSource):
    """Use the audit the run wrote; a run from before the edge audit fails."""

    def corrected(self, entry: Mapping[str, Any], artifacts_dir: Path, label: str) -> tuple[Mapping[str, Any], bool]:
        """Return the stored mapping, asserting the audit fields are present."""
        raw = entry["corrected_energy"]
        missing = [name for name in AUDIT_FIELDS if name not in raw]
        assert not missing, f"group {label} lacks corrected_energy {missing}; the run predates the edge audit"
        return raw, False


@dataclass(frozen=True)
class BackfilledEdgeAudit(EdgeAuditSource):
    """Use the stored audit, or recompute it from the run's ``gpu_metrics.csv`` when the run predates it.

    The recomputation calls the same ``compute_energy_corrected`` the evaluators call, over
    the group's recorded window, with the edge-uncertainty gate lifted: a legacy run was
    never gated on its edges, and the anomaly classes exist to measure exactly those. The
    recomputed energy must equal the stored one, so the backfill cannot change a run's
    energy, only add the audit (``docs/corrected_energy_edge_sampling.md`` calibrated the
    edge check the same way on E4).

    Attributes:
        rel_tol: Tolerated relative difference between recomputed and stored energy.
    """

    rel_tol: float = 1e-6

    def corrected(self, entry: Mapping[str, Any], artifacts_dir: Path, label: str) -> tuple[Mapping[str, Any], bool]:
        """Return the stored mapping if complete, else the recomputed one."""
        raw = entry["corrected_energy"]
        if all(name in raw for name in AUDIT_FIELDS):
            return raw, False
        assert raw.get("ok"), f"group {label} has no corrected energy: {raw.get('reason')}"
        recomputed = compute_energy_corrected(
            str(artifacts_dir / GPU_METRICS_CSV),
            start_timestamp=str(entry["t_start"]),
            end_timestamp=str(entry["t_end"]),
            config=TelemetryValidationConfig(max_edge_uncertainty_fraction=1.0),
        )
        assert recomputed.get("ok"), f"group {label}: edge audit cannot be recomputed: {recomputed.get('reason')}"
        # The recomputation must reproduce the stored window: same energy and same active span.
        for name in ("energy_corrected", "latency_corrected"):
            stored, fresh = float(raw[name]), float(recomputed[name])
            assert math.isclose(stored, fresh, rel_tol=self.rel_tol, abs_tol=1e-9), (
                f"group {label}: recomputed {name} {fresh} differs from the stored {stored}"
            )
        return recomputed, True


class Edge(StrEnum):
    """One end of a request group's active window."""

    START = "start"
    END = "end"


class EdgeFillStrategy(ABC):
    """Strategy estimating the energy drawn while the sampler was blind at one edge."""

    @abstractmethod
    def edge_energy_j(self, group: GroupTelemetry, edge: Edge) -> float:
        """Return the estimated energy drawn in ``group``'s blind time at ``edge``."""


class ConstantPowerEdgeFill(EdgeFillStrategy):
    """Fill the blind edge time at the group's mean active power (work item #14 "edge fill").

    The bias is two-sided: it under-corrects edges that fall in high-power phases (the
    work item found two such runs), and over-corrects when the GPU idled for part of the
    gap (``docs/corrected_energy_edge_sampling.md``; bursty load). It is an
    estimate for detection, not a corrected energy for analysis.
    """

    def edge_energy_j(self, group: GroupTelemetry, edge: Edge) -> float:
        """Return ``gap × E / active``."""
        return group.edge_gap_s(edge) * group.power_w


@dataclass(frozen=True)
class RunPlacement:
    """Where and after how many attempts a run was served.

    Attributes:
        node: Compute node the run was served on.
        slurm_job_id: Job of the successful attempt.
        attempts: Inference attempts: one ``logs/inference_<job>.out`` per
            attempt that reached the inference step. Attempts that died earlier (vLLM
            startup, node faults) are not counted, logs of an earlier completed run of the
            same directory are, and a requeue under the same job id is counted once.
    """

    node: str
    slurm_job_id: str
    attempts: int

    def __post_init__(self) -> None:
        """Reject placements without a node or an attempt."""
        assert self.node, "placement names no node"
        assert self.attempts >= 1, "a finished run needs at least one attempt"


@dataclass(frozen=True)
class RunTelemetry:
    """Run-level decomposition ``E = P × T`` and its edge and host evidence.

    Attributes:
        node: Compute node the run was served on.
        slurm_job_id: Job of the successful attempt.
        attempts: Inference attempts: one ``logs/inference_<job>.out`` per
            attempt that reached the inference step. Attempts that died earlier (vLLM
            startup, node faults) are not counted, logs of an earlier completed run of the
            same directory are, and a requeue under the same job id is counted once.
        start: Start of the first request group.
        n_groups: Request groups of the run.
        energy_j: Active-window energy summed over the groups.
        active_s: Active time summed over the groups.
        power_w: ``energy_j / active_s``.
        generation_tokens: Tokens generated over the groups.
        gpu_util: Active-time-weighted mean GPU utilisation, in percent.
        rows_per_s: DCGM scrapes per second over the group windows (nominal 10).
        missed_s: Blind edge time summed over all edges of all groups.
        missed_fraction: ``missed_s / (active_s + missed_s)``.
        edge_uncertainty_max: Worst group ``edge_uncertainty``.
        stalled_edges: Edges whose blind gap exceeds the stall threshold.
        stalled_missed_s: Blind time summed over the stalled edges only.
        filled_energy_j: ``energy_j`` plus the fill estimate for every edge.
        missed_energy_fraction: Fill estimate of every edge over ``filled_energy_j``;
            includes the healthy ~0.1 s edges, so short-window runs score above zero.
        stalled_energy_fraction: Fill estimate of the stalled edges over
            ``filled_energy_j``; the edge-undercount evidence.
        edge_audit_recomputed: Whether any group's edge audit was recomputed from
            ``gpu_metrics.csv`` (a run from before the audit).
    """

    node: str
    slurm_job_id: str
    attempts: int
    start: datetime
    n_groups: int
    energy_j: float
    active_s: float
    power_w: float
    generation_tokens: float
    gpu_util: float
    rows_per_s: float
    missed_s: float
    missed_fraction: float
    edge_uncertainty_max: float
    stalled_edges: int
    stalled_missed_s: float
    filled_energy_j: float
    missed_energy_fraction: float
    stalled_energy_fraction: float
    edge_audit_recomputed: bool = False


@dataclass(frozen=True)
class RunTelemetryReader:
    """Read one run directory into its :class:`RunTelemetry`.

    Attributes:
        fill: Strategy estimating the energy lost at the window edges.
        stall_edge_s: Edge gap above which the sampler counts as stalled at that edge.
        audit: Where each group's edge audit comes from.
    """

    fill: EdgeFillStrategy
    stall_edge_s: float
    audit: EdgeAuditSource = field(default_factory=BackfilledEdgeAudit)

    def read(self, run_dir: Path, artifacts_dir: Path, prompt_styles: Sequence[str]) -> RunTelemetry:
        """Read the telemetry, placement and attempt evidence of one run.

        Args:
            run_dir: Repetition directory holding ``logs/``.
            artifacts_dir: The run's recorded artifact directory.
            prompt_styles: Prompt styles the run was configured with; each must have
                written telemetry, or the run's energy would silently be partial.

        Returns:
            The run's decomposition.
        """
        groups = read_groups(artifacts_dir, self.audit)
        _assert_complete(groups, prompt_styles)
        return summarise(groups, self.fill, self.stall_edge_s, read_placement(run_dir, artifacts_dir))


def _assert_complete(groups: Sequence[GroupTelemetry], prompt_styles: Sequence[str]) -> None:
    """Fail when a configured prompt style wrote no telemetry.

    A telemetry file may carry a variant suffix (``telemetry_prompt<style>_<variant>``), so
    a style matches itself or itself followed by ``_``.
    """
    found = {group.prompt_style for group in groups}
    missing = [
        style for style in prompt_styles if not any(name == style or name.startswith(f"{style}_") for name in found)
    ]
    assert not missing, f"no telemetry for configured prompt styles {missing} (found {sorted(found)})"


def read_placement(run_dir: Path, artifacts_dir: Path | None = None) -> RunPlacement:
    """Read the node, job and attempt count of one run from its logs.

    Runs from before ``logs/selected_gpus.json`` existed fall back to the node and job the
    runner recorded in ``artifacts/server_config.json`` at start-up.

    Args:
        run_dir: Repetition directory holding ``logs/``.
        artifacts_dir: The run's artifact directory, for the fallback.
    """
    attempts = len(list(run_dir.glob(ATTEMPT_LOG_GLOB)))
    selected = run_dir / SELECTED_GPUS
    if selected.exists():
        placement = json.loads(selected.read_text())
        return RunPlacement(str(placement.get("node", "")), str(placement.get("job_id", "")), attempts)
    assert artifacts_dir is not None, f"{selected} is missing and no artifact directory was given"
    config = json.loads((artifacts_dir / SERVER_CONFIG).read_text())
    assert config.get("node") and config.get("job_id"), f"{artifacts_dir / SERVER_CONFIG} records no node or job"
    return RunPlacement(str(config["node"]), str(config["job_id"]), attempts)


def summarise(
    groups: Sequence[GroupTelemetry], fill: EdgeFillStrategy, stall_edge_s: float, placement: RunPlacement
) -> RunTelemetry:
    """Pool a run's request groups into its run-level decomposition.

    Args:
        groups: Every request group of the run.
        fill: Strategy estimating the energy lost at the window edges.
        stall_edge_s: Edge gap above which the sampler counts as stalled at that edge.
        placement: Node, job and attempts of the run.

    Returns:
        The run's decomposition.
    """
    assert groups, "a run needs at least one request group"
    assert stall_edge_s > 0.0, "stall_edge_s must be positive"
    edges = [(group, edge) for group in groups for edge in Edge]
    stalled = [(group, edge) for group, edge in edges if group.edge_gap_s(edge) > stall_edge_s]
    energy = sum(group.energy_j for group in groups)
    active = sum(group.active_s for group in groups)
    missed = sum(group.missed_s for group in groups)
    filled = energy + _fill_energy(fill, edges)
    return RunTelemetry(
        node=placement.node,
        slurm_job_id=placement.slurm_job_id,
        attempts=placement.attempts,
        start=min(group.start for group in groups),
        n_groups=len(groups),
        energy_j=energy,
        active_s=active,
        power_w=energy / active,
        generation_tokens=sum(group.generation_tokens for group in groups),
        gpu_util=sum(group.gpu_util * group.active_s for group in groups) / active,
        rows_per_s=sum(group.n_rows for group in groups) / sum(group.window_s for group in groups),
        missed_s=missed,
        missed_fraction=missed / (active + missed),
        edge_uncertainty_max=max(group.edge_uncertainty for group in groups),
        stalled_edges=len(stalled),
        stalled_missed_s=sum(group.edge_gap_s(edge) for group, edge in stalled),
        filled_energy_j=filled,
        missed_energy_fraction=(filled - energy) / filled,
        stalled_energy_fraction=_fill_energy(fill, stalled) / filled,
        edge_audit_recomputed=any(group.audit_recomputed for group in groups),
    )


def _fill_energy(fill: EdgeFillStrategy, edges: Sequence[tuple[GroupTelemetry, Edge]]) -> float:
    """Return the fill estimate summed over ``edges``."""
    energy = sum(fill.edge_energy_j(group, edge) for group, edge in edges)
    assert energy >= 0.0, "edge fill returned negative energy"
    return energy


def read_groups(artifacts_dir: Path, audit: EdgeAuditSource) -> tuple[GroupTelemetry, ...]:
    """Read every request group of one run from its per-prompt telemetry artifacts.

    Args:
        artifacts_dir: ``<run>/artifacts``.
        audit: Where each group's edge audit comes from.

    Returns:
        The run's request groups, ordered by start time.
    """
    files = sorted(artifacts_dir.glob(TELEMETRY_GLOB))
    assert files, f"no telemetry artifacts under {artifacts_dir / 'telemetry'}"
    groups = [
        group_telemetry(entry, _prompt_style(path), *audit.corrected(entry, artifacts_dir, _label(entry, path)))
        for path in files
        for entry in json.loads(path.read_text())
    ]
    return tuple(sorted(groups, key=lambda group: group.start))


def _label(entry: Mapping[str, Any], path: Path) -> str:
    """Return ``<prompt style>/<language>`` of one telemetry entry."""
    return f"{_prompt_style(path)}/{entry.get('language') or '-'}"


def group_telemetry(
    entry: Mapping[str, Any], prompt_style: str, raw: Mapping[str, Any] | None = None, recomputed: bool = False
) -> GroupTelemetry:
    """Build one group's telemetry from its JSON entry.

    Args:
        entry: One element of a ``telemetry_prompt<style>.json`` list.
        prompt_style: Prompt style encoded in the file name.
        raw: The group's corrected-energy mapping with the edge audit; the stored one
            when omitted.
        recomputed: Whether ``raw`` was recomputed from ``gpu_metrics.csv``.

    Returns:
        The validated group telemetry.
    """
    label = f"{prompt_style}/{entry.get('language') or '-'}"
    raw = entry["corrected_energy"] if raw is None else raw
    # Runs that finished passed telemetry validation, so a failed window here is a broken artifact.
    assert raw.get("ok"), f"group {label} has no corrected energy: {raw.get('reason')}"
    missing = [name for name in AUDIT_FIELDS if name not in raw]
    assert not missing, f"group {label} lacks corrected_energy {missing}; the run predates the edge audit"
    corrected = CorrectedEnergyTelemetryPayload.from_mapping(raw)
    assert corrected.per_gpu_metrics, f"group {label} lacks per-GPU metrics"
    # Both are last-minus-first active timestamp; a mismatch means the schema drifted.
    latency = _required(corrected.latency_corrected, "latency_corrected", label)
    span = _required(corrected.active_span_s, "active_span_s", label)
    assert math.isclose(latency, span, rel_tol=1e-6, abs_tol=1e-6), f"group {label}: latency {latency} != span {span}"
    return GroupTelemetry(
        prompt_style=prompt_style,
        # Older single-language (ee, re) artifacts write no language field.
        language=str(entry.get("language", "")),
        start=datetime.fromisoformat(str(entry["t_start"])),
        energy_j=_required(corrected.energy_corrected, "energy_corrected", label),
        active_s=span,
        missed_start_s=_required(corrected.missed_start_s, "missed_start_s", label),
        missed_end_s=_required(corrected.missed_end_s, "missed_end_s", label),
        edge_uncertainty=_required(corrected.edge_uncertainty, "edge_uncertainty", label),
        window_s=float(entry["latency_s"]),
        n_rows=int(_required(corrected.n_rows, "n_rows", label)),
        gpu_util=_span_util(corrected.per_gpu_metrics, label),
        generation_tokens=float(entry["generation_tokens"]),
        audit_recomputed=recomputed,
    )


def _required(value: float | None, name: str, label: str) -> float:
    """Return a corrected-energy field, which an ``ok`` payload always carries."""
    assert value is not None, f"group {label} lacks corrected_energy.{name}"
    return float(value)


def _span_util(per_gpu: Sequence[Mapping[str, Any]], label: str) -> float:
    """Return the mean utilisation over all samples of the active span, across GPUs.

    Each GPU's ``avg_gpu_util`` averages all of its ``n_rows`` samples in the span, so
    ``n_rows`` is the matching weight.
    """
    weights = [int(gpu["n_rows"]) for gpu in per_gpu]
    assert sum(weights) > 0, f"group {label} has no GPU sample"
    util = sum(float(gpu["avg_gpu_util"]) * weight for gpu, weight in zip(per_gpu, weights, strict=True)) / sum(weights)
    assert math.isfinite(util), f"group {label} has a non-finite utilisation"
    return util


def _prompt_style(path: Path) -> str:
    """Return the prompt style encoded in a telemetry filename."""
    prefix = "telemetry_prompt"
    assert path.stem.startswith(prefix), f"unexpected telemetry filename {path.name}"
    return path.stem[len(prefix) :]
