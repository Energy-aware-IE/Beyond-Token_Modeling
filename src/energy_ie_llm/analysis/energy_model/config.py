"""Typed loading of ``config/analysis/energy_model.yaml``: study selection with reasons, and strategies.

The YAML is the single source of the data selection (see docs/handoff/decisions.md). Each study
entry declares its client protocol, so the collected windows can be checked against it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from omegaconf import OmegaConf

from energy_ie_llm.analysis.energy_model.collect import StudySelection

DEFAULT_CONFIG = Path("config/analysis/energy_model.yaml")
PROTOCOLS = ("pre", "post")


@dataclass(frozen=True)
class StudyEntry:
    """One selected study: which tasks, which client protocol, why and since when."""

    study: str
    tasks: tuple[str, ...]
    client_protocol: str
    reason: str
    decided: date

    def __post_init__(self) -> None:
        """Fail early on an incomplete or inconsistent entry."""
        assert self.study, "study entry without a name"
        assert self.client_protocol in PROTOCOLS, f"{self.study}: client_protocol must be one of {PROTOCOLS}"
        assert self.reason.strip(), f"{self.study}: every selected study needs a reason"

    @property
    def selection(self) -> StudySelection:
        """Return the collector's selection of this entry."""
        return StudySelection(self.study, self.tasks)


@dataclass(frozen=True)
class Rq1Config:
    """RQ1 tables (``energy-model-rq1``): rungs compared with the final rung and the fit weightings."""

    compare_rungs: tuple[str, ...]
    # Hydra nodes of ``evaluation.RowWeighting``; the first must be the main fit.
    weightings: tuple[Mapping[str, object], ...]

    def __post_init__(self) -> None:
        """Fail early on an empty weighting list or a repeated rung."""
        assert self.weightings, "rq1 needs at least one weighting"
        assert len(set(self.compare_rungs)) == len(self.compare_rungs), "rq1.compare_rungs repeats a rung"


def _rq1(raw: Mapping[str, object] | None) -> Rq1Config | None:
    """Build the RQ1 node, or None when it is not configured."""
    if raw is None:
        return None
    return Rq1Config(tuple(str(name) for name in raw["compare_rungs"]), tuple(dict(node) for node in raw["weightings"]))


@dataclass(frozen=True)
class EnergyModelConfig:
    """Parsed configuration of the ``energy-model`` CLI."""

    studies: tuple[StudyEntry, ...]
    filter: Mapping[str, object]
    estimator: Mapping[str, object]
    serving_metrics: Mapping[str, object]
    expected_serving_cells: Mapping[str, int]
    # Scored next to the main estimator (decisions register 2026-11-14: NNLS main, unconstrained reported).
    reference_estimator: Mapping[str, object]
    ladder: Mapping[str, object]
    request_tokens: Mapping[str, object]
    thresholds: Mapping[str, object]
    # Loaded-idle power reader and the rungs whose coefficients are split into static and dynamic parts.
    idle_power: Mapping[str, object]
    static_split_rungs: tuple[str, ...]
    # RQ2 comparison factors (``serving``, ``formats``), Hydra nodes of ``mechanism.ComparisonFactor``.
    mechanism: Mapping[str, Mapping[str, object]]
    # A5 predictive version (``predictive.PredictiveSettings``): rung, evaluations, pilot, scenarios.
    predictive: Mapping[str, object]
    # B2 MFU studies (``mfu_windows``): ``reader`` (MfuLogReader node) and ``ladder_windows``
    # (``switched_on``: flag-off twins only for the overhead check; ``all``). None: no MFU sums.
    mfu_details: Mapping[str, object] | None = None
    # RQ3 (``performance``): ``metrics``, Hydra nodes of ``performance.PerformanceMetric``. None: not configured.
    performance: Mapping[str, object] | None = None
    # RQ3 best sets (``performance_sets``): ``rule`` (a BestSubsetRule) and ``energies`` (RunEnergy nodes). None: not configured.
    performance_sets: Mapping[str, object] | None = None
    # Name of the final rung of the equation (decisions register 2026-11-17: L4c-a); checked against the ladder.
    final_rung: str | None = None
    # RQ1 tables (``rq1``). None: not configured.
    rq1: Rq1Config | None = None

    def __post_init__(self) -> None:
        """Reject duplicated (study, task) pairs, which would count windows twice."""
        pairs = [(entry.study, task) for entry in self.studies for task in entry.tasks or ("*",)]
        assert len(pairs) == len(set(pairs)), "a study/task pair is selected twice"
        assert "default" in self.expected_serving_cells, "expected_serving_cells needs a default"
        assert all(count >= 1 for count in self.expected_serving_cells.values()), "expected cells must be positive"

    def declared_protocol(self, study: str) -> str:
        """Return the client protocol declared for a study."""
        protocols = {entry.client_protocol for entry in self.studies if entry.study == study}
        assert len(protocols) == 1, f"{study}: declared protocol {sorted(protocols)}"
        return protocols.pop()


def _entry(raw: Mapping[str, object]) -> StudyEntry:
    """Build one study entry from its YAML mapping."""
    decided = raw["decided"]
    return StudyEntry(
        study=str(raw["study"]),
        tasks=tuple(str(task) for task in raw.get("tasks") or ()),
        client_protocol=str(raw["client_protocol"]),
        reason=str(raw["reason"]),
        decided=decided if isinstance(decided, date) else date.fromisoformat(str(decided)),
    )


def load_config(path: Path, overrides: Sequence[Path] = ()) -> EnergyModelConfig:
    """Load and validate the energy-model configuration, with override files merged in order.

    An override replaces mappings key by key and lists whole (e.g. ``studies``), so a study set
    measured elsewhere (B2_mfu_*) is analysed without changing the main selection.
    """
    for file in (path, *overrides):
        assert file.exists(), f"energy-model config not found: {file}"
    merged = OmegaConf.merge(*(OmegaConf.load(file) for file in (path, *overrides)))
    raw = OmegaConf.to_container(merged, resolve=True)
    assert isinstance(raw, dict), f"{path}: expected a mapping"
    return EnergyModelConfig(
        studies=tuple(_entry(entry) for entry in raw["studies"]),
        filter=raw["filter"],
        estimator=raw["estimator"],
        serving_metrics=raw["serving_metrics"],
        expected_serving_cells={str(model): int(count) for model, count in raw["expected_serving_cells"].items()},
        reference_estimator=raw["reference_estimator"],
        ladder=raw["ladder"],
        request_tokens=raw["request_tokens"],
        thresholds=raw["thresholds"],
        idle_power=raw["idle_power"],
        static_split_rungs=tuple(str(name) for name in raw["static_split_rungs"]),
        mechanism=raw["mechanism"],
        predictive=raw["predictive"],
        mfu_details=raw.get("mfu_details"),
        performance=raw.get("performance"),
        performance_sets=raw.get("performance_sets"),
        final_rung=raw.get("final_rung"),
        rq1=_rq1(raw.get("rq1")),
    )
