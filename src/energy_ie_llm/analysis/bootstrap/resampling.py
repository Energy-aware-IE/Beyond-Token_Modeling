"""Resampling strategies: shared stratified unit draws and per-configuration repetition draws."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np

# Draws generated (and multiplied) per chunk; bounds int64/float32 temporaries.
DRAW_CHUNK = 1000


def stable_key(label: str) -> int:
    """64-bit integer derived from a label (SHA-256), used as RNG seed entropy."""
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:16], 16)


def multinomial_counts(rng: np.random.Generator, n_boot: int, n_items: int, dtype: type) -> np.ndarray:
    """Return ``(n_boot, n_items)`` counts of drawing ``n_items`` with replacement, chunked over draws."""
    pvals = np.full(n_items, 1.0 / n_items)
    limit = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else np.inf
    out = np.empty((n_boot, n_items), dtype=dtype)
    for start in range(0, n_boot, DRAW_CHUNK):
        block = rng.multinomial(n_items, pvals, size=min(DRAW_CHUNK, n_boot - start))
        assert block.max() <= limit, f"draw count overflows {np.dtype(dtype).name}"
        out[start : start + len(block)] = block
    return out


class UnitResampling(ABC):
    """Interface producing per-draw unit weights of one stratum."""

    @abstractmethod
    def weights(self, n_boot: int, stratum: str, n_units: int) -> np.ndarray:
        """Return a ``(n_boot, n_units)`` weight matrix; rows sum to ``n_units``."""


class SharedStratifiedUnitBootstrap(UnitResampling):
    """Resample units with replacement within a stratum; deterministic per (seed, stratum).

    Every configuration of a task gets the same draws. Stored as uint8 (a unit
    is drawn ~Poisson(1) times; ~1 GB for NER at 10k draws) to fit the
    login-node memory cap.
    """

    def __init__(self, seed: int) -> None:
        """Store the base seed."""
        self._seed = seed

    def weights(self, n_boot: int, stratum: str, n_units: int) -> np.ndarray:
        """Return multinomial unit counts as uint8."""
        rng = np.random.default_rng([self._seed, stable_key(f"unit:{stratum}")])
        return multinomial_counts(rng, n_boot, n_units, np.uint8)


class RepetitionResampling(ABC):
    """Interface producing per-draw repetition weights of one configuration."""

    @abstractmethod
    def weights(self, n_boot: int, n_reps: int, logical_config_id: str) -> np.ndarray:
        """Return a ``(n_boot, n_reps)`` weight matrix; rows sum to ``n_reps``."""


class ConfigRepetitionBootstrap(RepetitionResampling):
    """Resample repetitions with replacement from a stream specific to the configuration."""

    def __init__(self, seed: int) -> None:
        """Store the base seed."""
        self._seed = seed

    def weights(self, n_boot: int, n_reps: int, logical_config_id: str) -> np.ndarray:
        """Return multinomial repetition counts, independent across configurations."""
        rng = np.random.default_rng([self._seed, stable_key(f"rep:{logical_config_id}")])
        return multinomial_counts(rng, n_boot, n_reps, np.float64)


class FixedRepetitions(RepetitionResampling):
    """Keep every repetition once (units-only bootstrap, used for the ``se_doc`` diagnostic)."""

    def weights(self, n_boot: int, n_reps: int, logical_config_id: str) -> np.ndarray:
        """Return all-ones weights."""
        return np.ones((n_boot, n_reps))
