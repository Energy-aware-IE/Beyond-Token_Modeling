"""Front definitions: which unit dominates which in one bootstrap iteration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class FrontDefinition(ABC):
    """Interface: pairwise dominance of every iteration; the front is what nothing dominates."""

    @abstractmethod
    def dominance(self, energy: np.ndarray, f1: np.ndarray) -> np.ndarray:
        """Return a boolean ``(n_boot, j, i)`` tensor, True when unit j dominates unit i in iteration b.

        Args:
            energy: ``(n_boot, n_units)`` energy draws.
            f1: ``(n_boot, n_units)`` F1 draws.
        """

    def non_dominated(self, energy: np.ndarray, f1: np.ndarray) -> np.ndarray:
        """Return the ``(n_boot, n_units)`` mask of units no other unit dominates."""
        return ~self.dominance(energy, f1).any(axis=1)


@dataclass(frozen=True)
class StrictParetoFront(FrontDefinition):
    """Classical Pareto front: lower energy and higher F1 are better.

    Unit ``j`` dominates ``i`` in an iteration when ``E_j <= E_i`` and ``F1_j >= F1_i`` with at
    least one strict inequality. Exact ties on both axes dominate neither unit, and no unit
    dominates itself.
    """

    def dominance(self, energy: np.ndarray, f1: np.ndarray) -> np.ndarray:
        """Vectorised over iterations: ``[b, j, i]`` comparisons of every unit pair."""
        assert energy.shape == f1.shape and energy.ndim == 2, "energy and F1 draws must be (n_boot, n_units)"
        e_j, e_i = energy[:, :, None], energy[:, None, :]
        f_j, f_i = f1[:, :, None], f1[:, None, :]
        return (e_j <= e_i) & (f_j >= f_i) & ((e_j < e_i) | (f_j > f_i))
