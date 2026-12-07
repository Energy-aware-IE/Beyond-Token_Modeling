"""Typed containers and column constants of the test-set bootstrap."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Index of the per-unit count axis: true positives, predictions, gold.
TP, PRED, GOLD = 0, 1, 2
BOOTSTRAP_COLUMN = "bootstrap_i"


@dataclass(frozen=True)
class PromptFile:
    """One response file of a prompt style inside a stratum of one repetition."""

    prompt_style: str
    suffix: str
    path: Path


@dataclass(frozen=True)
class StoredStratum:
    """Pipeline-stored per-stratum values of one prompt file."""

    f1: float
    energy_corrected: float


@dataclass(frozen=True)
class UnitCounts:
    """Per-unit counts of one response file, with a fingerprint of the unit identities."""

    fingerprint: str
    counts: np.ndarray  # shape (n_units, 3): TP, PRED, GOLD


@dataclass(frozen=True)
class StratumData:
    """Per-unit counts and measured energy of one stratum over prompts x repetitions."""

    name: str
    fingerprint: str
    counts: np.ndarray  # shape (n_prompts, n_reps, n_units, 3), int32
    energy: np.ndarray  # shape (n_prompts, n_reps), energy_corrected in joules

    @property
    def n_units(self) -> int:
        """Number of test units of the stratum."""
        return int(self.counts.shape[2])


@dataclass(frozen=True)
class ConfigData:
    """Everything the bootstrap needs for one logical configuration."""

    task: str
    logical_config_id: str
    run_ids: tuple[str, ...]
    prompt_styles: tuple[str, ...]
    strata: tuple[StratumData, ...]
    stored: dict[str, np.ndarray]  # metric -> (n_prompts, n_reps) pipeline run-level values

    @property
    def unit_signature(self) -> tuple[tuple[str, str], ...]:
        """(stratum, unit fingerprint) pairs identifying the test units."""
        return tuple((s.name, s.fingerprint) for s in self.strata)


@dataclass(frozen=True)
class BootstrapSettings:
    """Global bootstrap settings shared by all configurations.

    Attributes:
        n_boot: Draws per configuration.
        seed: Seed of the shared unit draws and the per-configuration repetition streams.
        alpha: Two-sided miss probability of the sidecar percentile intervals.
        repetitions: ``resample`` (repetitions drawn with replacement per configuration, the
            default) or ``fixed`` (every repetition kept once: units-only draws, the paired
            document bootstrap of the Q0 contrasts).
    """

    n_boot: int
    seed: int
    alpha: float
    repetitions: str = "resample"

    def __post_init__(self) -> None:
        """Reject degenerate settings."""
        assert self.n_boot > 1, "need at least two bootstrap draws"
        assert 0.0 < self.alpha < 1.0, "alpha must lie in (0, 1)"
        assert self.repetitions in REPETITION_MODES, f"repetitions must be one of {REPETITION_MODES}"


REPETITION_MODES = ("resample", "fixed")


@dataclass(frozen=True)
class MetricSummary:
    """Sidecar summary of one metric of one configuration."""

    metric: str
    estimate: float
    se_total: float
    ci_low: float
    ci_high: float
    se_doc: float
    sd_rep: float
    rep_var_share: float


@dataclass(frozen=True)
class StratumSummary:
    """Sidecar summary of one metric inside one stratum."""

    stratum: str
    n_units: int
    summary: MetricSummary


@dataclass(frozen=True)
class ConfigResult:
    """Bootstrap draws and sidecar summaries of one configuration."""

    logical_config_id: str
    draws: dict[str, np.ndarray]  # metric -> (n_boot,)
    summaries: tuple[MetricSummary, ...]
    stratum_f1: tuple[StratumSummary, ...]
