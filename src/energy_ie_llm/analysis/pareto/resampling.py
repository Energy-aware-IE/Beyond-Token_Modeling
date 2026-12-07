"""Energy resampling strategies: bootstrap draws of a unit's mean energy over its repetitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from energy_ie_llm.analysis.bootstrap.resampling import multinomial_counts, stable_key
from energy_ie_llm.analysis.pareto.schema import UnitKey


class EnergyResampling(ABC):
    """Interface: ``n_boot`` draws of one unit's energy statistic from its per-run energies."""

    @abstractmethod
    def estimate(self, energy: np.ndarray) -> float:
        """Return the point estimate the draws resample (the statistic on the observed runs)."""

    @abstractmethod
    def draws(self, energy: np.ndarray, n_boot: int, key: UnitKey) -> np.ndarray:
        """Return ``n_boot`` bootstrap draws of the statistic, deterministic per unit."""


@dataclass(frozen=True)
class RepetitionMeanBootstrap(EnergyResampling):
    """Resample the runs with replacement and take the arithmetic mean energy.

    Each unit gets its own stream seeded by (seed, unit key), so draws are reproducible and
    independent across units: runs of different configurations are independent jobs.

    Attributes:
        seed: Base seed of every unit's stream.
    """

    seed: int

    def estimate(self, energy: np.ndarray) -> float:
        """Mean energy of the observed runs."""
        return float(np.mean(energy))

    def draws(self, energy: np.ndarray, n_boot: int, key: UnitKey) -> np.ndarray:
        """Mean of ``n`` runs drawn with replacement, ``n_boot`` times."""
        assert energy.ndim == 1 and len(energy) >= 2, f"{key}: need >= 2 runs to resample"
        rng = np.random.default_rng([self.seed, stable_key(f"energy:{key.task}/{key.label}")])
        counts = multinomial_counts(rng, n_boot, len(energy), np.float64)
        means = counts @ energy / len(energy)
        assert np.isfinite(means).all() and (means > 0).all(), f"{key}: invalid energy draws"
        return means
