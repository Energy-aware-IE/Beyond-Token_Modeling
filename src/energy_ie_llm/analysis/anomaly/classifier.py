"""Rules putting a run into the energy-anomaly classes of work item #14.

The classes come from the project's B0 outlier analysis, not from
the earlier IE energy benchmark:

- **A, edge undercount** (measurement artefact). The DCGM sampler stalled at a request
  group's edge, so the active window starts late or ends early and
  ``energy_corrected = E(last) - E(first)`` misses energy. Tokens and power are unchanged;
  only ``T`` shrinks. Detected from the run's own edge audit, without its peers.
- **B, host slowdown** (real, environment-caused). The host starved the GPU: the same
  tokens took longer at lower power and utilisation. The energy is real but not caused by
  the configuration. Detected against the other repetitions of the cell.
- **Tail**: an energy outlier beyond ``outlier_z`` with neither signature (the work
  item's class C, e.g. GPU-to-GPU power variation). Kept; the node block handles it.

Labels are mechanism-based, so they also cover runs that never crossed ``outlier_z``:
the work item found 9.8 % of non-outlier repetitions losing more than 2 % at the edges.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

from energy_ie_llm.analysis.anomaly.cells import CellComparison
from energy_ie_llm.analysis.anomaly.telemetry import RunTelemetry


class AnomalyClass(StrEnum):
    """Energy-anomaly class of one run, in decision precedence order."""

    EDGE_UNDERCOUNT = "edge_undercount"
    HOST_SLOWDOWN = "host_slowdown"
    TAIL = "tail"
    NORMAL = "normal"


@dataclass(frozen=True)
class AnomalyThresholds:
    """Fixed decision thresholds of the mechanism classifier.

    Defaults are project choices taken from work item #14: its 22 class-A runs lost
    3.6-16.9 % of the window at the edges (normal repetitions 0.3 %), and its 5 class-B
    runs were +9 to +48 % slower at -6 to -32 % power and -7 to -25 points utilisation
    with unchanged tokens.

    Attributes:
        stall_edge_s: Edge gap above which the sampler counts as stalled at that edge.
            0.35 s is the stall definition of the E4 calibration
            (``docs/corrected_energy_edge_sampling.md``); a healthy edge is about 0.1 s.
        stall_energy: Estimated energy missed at stalled edges, as a fraction of the
            filled energy, at or above which a run is an edge undercount. 0.02 is the
            work item's audit level ("lost more than 2 %"). Only stalled edges count,
            because healthy 0.1 s edges alone reach ~2 % on runs of many short groups.
        slowdown_time: Active-time increase over the cell's other repetitions at or above
            which a run can be a host slowdown.
        slowdown_power: Power decrease (positive fraction) the slowdown must come with.
        slowdown_util_pts: Utilisation drop, in percentage points, the slowdown must come with.
        token_tolerance: Largest relative token difference at which the run still did the
            same work as its peers.
        outlier_z: ``|energy_z|`` at or above which an unexplained run is a tail outlier.
        min_peers: Fewest other repetitions the peer comparison needs.
    """

    stall_edge_s: float = 0.35
    stall_energy: float = 0.02
    slowdown_time: float = 0.05
    slowdown_power: float = 0.03
    slowdown_util_pts: float = 3.0
    token_tolerance: float = 0.01
    outlier_z: float = 3.0
    min_peers: int = 2

    def __post_init__(self) -> None:
        """Reject thresholds that cannot separate the classes."""
        assert self.stall_edge_s > 0.0, "stall_edge_s must be positive"
        assert 0.0 < self.stall_energy < 1.0, "stall_energy must be in (0, 1)"
        assert self.slowdown_time > 0.0, "slowdown_time must be positive"
        assert 0.0 <= self.slowdown_power < 1.0, "slowdown_power must be in [0, 1)"
        assert 0.0 <= self.slowdown_util_pts <= 100.0, "slowdown_util_pts must be in [0, 100]"
        assert 0.0 <= self.token_tolerance < 1.0, "token_tolerance must be in [0, 1)"
        assert self.outlier_z > 0.0, "outlier_z must be positive"
        assert self.min_peers >= 1, "min_peers must be positive"


@dataclass(frozen=True)
class AnomalyLabel:
    """Decision taken for one run.

    The signature flags are evaluated independently, so a run that is both slowed down
    and undercounted shows both even though ``anomaly_class`` names only the first.

    Attributes:
        anomaly_class: The class, by precedence edge undercount > host slowdown > tail.
        edge_undercount: The edge-undercount signature holds.
        host_slowdown: The host-slowdown signature holds.
        energy_outlier: ``|energy_z|`` is at or above ``outlier_z``.
    """

    anomaly_class: AnomalyClass
    edge_undercount: bool
    host_slowdown: bool
    energy_outlier: bool


class AnomalyClassifier(ABC):
    """Strategy assigning an anomaly class to one run.

    ``classify-anomalies`` builds implementations with ``settings=<AnomalyThresholds>``,
    so a custom classifier must accept that keyword argument.
    """

    @property
    @abstractmethod
    def thresholds(self) -> AnomalyThresholds:
        """Return the thresholds this classifier decides by.

        The telemetry reader takes ``stall_edge_s`` and the cell comparison takes
        ``min_peers`` from here, so the rules and the features they read cannot drift apart.
        """

    @abstractmethod
    def classify(self, telemetry: RunTelemetry, comparison: CellComparison) -> AnomalyLabel:
        """Return the anomaly class of one run."""


@dataclass(frozen=True)
class MechanismClassifier(AnomalyClassifier):
    """Work item #14 signatures, applied to every run whether or not it is an outlier.

    Attributes:
        settings: The fixed decision thresholds.
    """

    settings: AnomalyThresholds = field(default_factory=AnomalyThresholds)

    @property
    def thresholds(self) -> AnomalyThresholds:
        """Return the fixed decision thresholds."""
        return self.settings

    def classify(self, telemetry: RunTelemetry, comparison: CellComparison) -> AnomalyLabel:
        """Evaluate each signature, then pick the class by precedence."""
        edge = telemetry.stalled_energy_fraction >= self.settings.stall_energy
        slowdown = self._host_slowdown(comparison)
        # NaN z (no residual degrees of freedom) is never an outlier.
        outlier = not math.isnan(comparison.energy_z) and abs(comparison.energy_z) >= self.settings.outlier_z
        return AnomalyLabel(_precedence(edge, slowdown, outlier), edge, slowdown, outlier)

    def _host_slowdown(self, comparison: CellComparison) -> bool:
        """Return whether the run did the same work slower, at lower power and utilisation.

        NaN deltas (too few peers) fail every comparison, so such a run is never a slowdown.
        """
        limits = self.settings
        return (
            comparison.d_active_s >= limits.slowdown_time
            and comparison.d_power <= -limits.slowdown_power
            and comparison.d_gpu_util_pts <= -limits.slowdown_util_pts
            and abs(comparison.d_tokens) <= limits.token_tolerance
        )


def _precedence(edge: bool, slowdown: bool, outlier: bool) -> AnomalyClass:
    """Return the first class whose signature holds.

    Edge undercount comes first because it corrupts ``T``, the quantity the slowdown rule
    compares, so a slowdown on an undercounted run cannot be trusted.
    """
    if edge:
        return AnomalyClass.EDGE_UNDERCOUNT
    if slowdown:
        return AnomalyClass.HOST_SLOWDOWN
    if outlier:
        return AnomalyClass.TAIL
    return AnomalyClass.NORMAL
