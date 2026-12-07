"""The one energy-sample outlier rule every energy analysis applies.

Every analysis that estimates energy, power or time from repeated runs drops the runs an
``ExclusionPolicy`` marks before it computes anything; F1 (and every other quality metric)
keeps every run. The workflow configures the policy once, as the top-level
``energy_exclusion`` (``notebooks/workflow/config.yaml``), and rejects a per-analysis
override, so all chapters describe the same energy sample (results/setup.md §S.3).
Code depends on the ``ExclusionPolicy`` interface only: ``excluded`` marks the runs, ``describe``
names the rule in captions. Scripts build it with ``build_exclusion`` (from a rule's payload) or
``energy_exclusion_from_workflow_config`` (outside the workflow).

The rule drops anomaly class A, ``edge_undercount``, only. An edge undercount is a sampler
stall at a request-group edge of the telemetry window: part of the run's energy was never
counted. It is a measured loss of energy, detected from the telemetry timing alone (the
edge audit of ``energy_ie_llm.analysis.anomaly``), not from the run's energy.

Class B, ``host_slowdown``, stays in. It is read off the run's own time and power against
its repetitions, so dropping it would filter on the outcome; and it is real host cost
(client-side work, shared-filesystem stalls) concentrated in client-bound tasks, which a
deployment pays as well. Tails and normal runs stay in for the same reason.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from hydra.utils import instantiate

from energy_ie_llm.analysis.anomaly.classifier import AnomalyClass

# Column holding the anomaly class of a run (``classify-anomalies`` output).
ANOMALY_CLASS_COLUMN = "anomaly_class"
# Top-level key of the analysis workflow config that holds the shared rule.
ENERGY_EXCLUSION_KEY = "energy_exclusion"
# The per-analysis key the shared energy_exclusion replaced; any occurrence is a config error.
RETIRED_EXCLUSION_KEY = "exclusion"
# The analysis workflow config of this checkout (src/energy_ie_llm/analysis -> repo root).
WORKFLOW_CONFIG = Path(__file__).resolve().parents[3] / "notebooks" / "workflow" / "config.yaml"

# Bump on any behaviour change of this module: the analysis workflow passes it as a rule
# param, since Snakemake tracks only the rule scripts, not src/.
EXCLUSION_SCHEMA_VERSION = 2


class ExclusionPolicy(ABC):
    """Which runs leave the energy sample before an energy statistic is computed."""

    @abstractmethod
    def excluded(self, frame: pd.DataFrame) -> pd.Series:
        """Return a boolean mask, True for each run to drop."""

    @abstractmethod
    def describe(self) -> str:
        """Return a short human description of the rule for captions, e.g. "edge-undercount runs excluded"."""


@dataclass(frozen=True)
class AnomalyClassExclusion(ExclusionPolicy):
    """Drop runs whose energy-anomaly class is one of ``classes``.

    Attributes:
        classes: ``anomaly_class`` values to drop; empty keeps every run. Each must be an
            :class:`~energy_ie_llm.analysis.anomaly.classifier.AnomalyClass`, so a typo fails
            instead of silently dropping nothing.
    """

    classes: tuple[AnomalyClass, ...] = ()

    def __post_init__(self) -> None:
        """Normalise the classes to known anomaly classes (Hydra hands over strings) and reject duplicates."""
        # A bare string would be split into characters and fail with a misleading enum error.
        assert not isinstance(self.classes, str), (
            f"classes must be a sequence of anomaly classes, not the string {self.classes!r}"
        )
        object.__setattr__(self, "classes", tuple(AnomalyClass(name) for name in self.classes))
        assert len(set(self.classes)) == len(self.classes), (
            f"repeated anomaly classes {self.classes}"
        )

    def excluded(self, frame: pd.DataFrame) -> pd.Series:
        """Return True for runs of an excluded class."""
        assert ANOMALY_CLASS_COLUMN in frame, f"missing column {ANOMALY_CLASS_COLUMN!r}"
        assert frame[ANOMALY_CLASS_COLUMN].notna().all(), "runs without an anomaly class"
        # An unknown label (a renamed class, a stale table) would silently never match.
        unknown = sorted(set(frame[ANOMALY_CLASS_COLUMN].astype(str)) - {str(name) for name in AnomalyClass})
        assert not unknown, f"unknown {ANOMALY_CLASS_COLUMN} values {unknown}; known: {[str(n) for n in AnomalyClass]}"
        return frame[ANOMALY_CLASS_COLUMN].isin([str(name) for name in self.classes])

    def describe(self) -> str:
        """Return e.g. "edge-undercount runs excluded", or "no run excluded" for empty classes."""
        if not self.classes:
            return "no run excluded"
        labels = [str(name).replace("_", "-") for name in self.classes]
        return f"{' and '.join(labels) if len(labels) <= 2 else ', '.join(labels)} runs excluded"


def build_exclusion(spec: Mapping[str, object]) -> ExclusionPolicy:
    """Instantiate one Hydra exclusion config (the payload key ``exclusion`` of an energy rule) and check its type."""
    policy = instantiate(dict(spec), _convert_="all")
    assert isinstance(policy, ExclusionPolicy), f"{dict(spec)} is not an ExclusionPolicy"
    return policy


def energy_exclusion_from_config(config: Mapping[str, object]) -> ExclusionPolicy:
    """Return the shared rule of a loaded analysis workflow config (its top-level ``energy_exclusion``).

    For scripts outside the workflow that must describe the same energy sample as it does.
    """
    assert ENERGY_EXCLUSION_KEY in config, f"workflow config has no top-level {ENERGY_EXCLUSION_KEY!r}"
    spec = config[ENERGY_EXCLUSION_KEY]
    assert isinstance(spec, Mapping), f"{ENERGY_EXCLUSION_KEY} is not a mapping"
    return build_exclusion(spec)


def energy_exclusion_from_workflow_config(path: Path = WORKFLOW_CONFIG) -> ExclusionPolicy:
    """Return the shared rule of the analysis workflow config file (default: this checkout's)."""
    assert path.is_file(), f"no analysis workflow config at {path}"
    return energy_exclusion_from_config(yaml.safe_load(path.read_text(encoding="utf-8")))


def exclusion_override_paths(node: object, path: str = "") -> Iterator[str]:
    """Yield the dotted path of every mapping below ``node`` that holds the retired ``exclusion`` key."""
    if isinstance(node, Mapping):
        if RETIRED_EXCLUSION_KEY in node:
            yield f"{path}.{RETIRED_EXCLUSION_KEY}".lstrip(".")
        for name, child in node.items():
            yield from exclusion_override_paths(child, f"{path}.{name}")
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from exclusion_override_paths(child, f"{path}[{index}]")


def assert_no_exclusion_overrides(config: Mapping[str, object]) -> None:
    """Raise ValueError naming every per-analysis ``exclusion`` key of a workflow config.

    The energy sample is the top-level ``energy_exclusion`` only; a per-analysis key would
    silently describe another sample, so it is a config error.
    """
    overrides = list(exclusion_override_paths(config))
    if overrides:
        raise ValueError(f"per-analysis exclusions are not allowed ({overrides}): use the shared {ENERGY_EXCLUSION_KEY}")
