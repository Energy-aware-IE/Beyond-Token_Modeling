"""Energy-anomaly classification of completed runs (work item #14).

Labels every run of a study ``edge_undercount`` (class A: DCGM sampler stalls at request
group edges lose energy), ``host_slowdown`` (class B: the host starved the GPU, so the
same work took longer at lower power), ``tail`` (an unexplained energy outlier) or
``normal``. See the README section "Energy-anomaly classification".
"""

from energy_ie_llm.analysis.anomaly.cells import CellComparison, CellMember, compare_cells, energy_z
from energy_ie_llm.analysis.anomaly.classifier import (
    AnomalyClass,
    AnomalyClassifier,
    AnomalyLabel,
    AnomalyThresholds,
    MechanismClassifier,
)
from energy_ie_llm.analysis.anomaly.output import (
    AnomalyRow,
    RunDesign,
    anomaly_frame,
    write_anomaly_table,
)
from energy_ie_llm.analysis.anomaly.telemetry import (
    BackfilledEdgeAudit,
    ConstantPowerEdgeFill,
    Edge,
    EdgeAuditSource,
    EdgeFillStrategy,
    GroupTelemetry,
    RunPlacement,
    RunTelemetry,
    RunTelemetryReader,
    StoredEdgeAudit,
    read_groups,
    read_placement,
    summarise,
)

__all__ = [
    "AnomalyClass",
    "AnomalyClassifier",
    "AnomalyLabel",
    "AnomalyRow",
    "AnomalyThresholds",
    "CellComparison",
    "CellMember",
    "BackfilledEdgeAudit",
    "ConstantPowerEdgeFill",
    "EdgeAuditSource",
    "Edge",
    "EdgeFillStrategy",
    "GroupTelemetry",
    "MechanismClassifier",
    "RunDesign",
    "RunPlacement",
    "RunTelemetry",
    "RunTelemetryReader",
    "StoredEdgeAudit",
    "anomaly_frame",
    "compare_cells",
    "energy_z",
    "read_groups",
    "read_placement",
    "summarise",
    "write_anomaly_table",
]
