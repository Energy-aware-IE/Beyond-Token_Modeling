"""Held-out splitting strategies: every fold holds out whole groups (cells, tasks, serving cells).

A fold assignment is a fixed mapping group label -> fold index, so every model of a ladder is scored
on the same held-out windows.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


def joined_keys(windows: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    """Return the group columns joined into one ``a|b`` string label per window (vectorised)."""
    assert columns, "a split needs group columns"
    keys = windows[columns[0]].astype(str)
    for column in columns[1:]:
        keys = keys + "|" + windows[column].astype(str)
    return keys


class Splitter(ABC):
    """Interface: assign every group of a window table to one fold."""

    @property
    @abstractmethod
    def label(self) -> str:
        """Return a short name of the split for tables."""

    @abstractmethod
    def group_keys(self, windows: pd.DataFrame) -> pd.Series:
        """Return the group label of every window."""

    @abstractmethod
    def assign(self, groups: np.ndarray) -> Mapping[str, int]:
        """Return the fold of every distinct group label."""

    def folds(self, windows: pd.DataFrame) -> pd.Series:
        """Return the fold index of every window."""
        keys = self.group_keys(windows)
        mapping = self.assign(np.sort(keys.unique()))
        assert len(set(mapping.values())) >= 2, f"{self.label}: fewer than two folds"
        return keys.map(mapping).astype(int)


@dataclass(frozen=True)
class GroupKFold(Splitter):
    """Shuffle the groups of ``columns`` with a fixed seed and deal them into ``k`` folds."""

    columns: tuple[str, ...]
    k: int = 10
    seed: int = 0

    @property
    def label(self) -> str:
        """Return e.g. ``kfold(cell)``."""
        return f"kfold({','.join(self.columns)})"

    def group_keys(self, windows: pd.DataFrame) -> pd.Series:
        """Join the group columns into one string label."""
        return joined_keys(windows, self.columns)

    def assign(self, groups: np.ndarray) -> Mapping[str, int]:
        """Deal shuffled groups round-robin into ``min(k, n_groups)`` folds."""
        order = np.random.default_rng(self.seed).permutation(len(groups))
        n_folds = min(self.k, len(groups))
        return {str(groups[index]): position % n_folds for position, index in enumerate(order)}


@dataclass(frozen=True)
class LeaveOneGroupOut(Splitter):
    """One fold per distinct value of ``columns`` (e.g. leave one task out)."""

    columns: tuple[str, ...]

    @property
    def label(self) -> str:
        """Return e.g. ``leave-one-out(task)``."""
        return f"leave-one-out({','.join(self.columns)})"

    def group_keys(self, windows: pd.DataFrame) -> pd.Series:
        """Join the group columns into one string label."""
        return joined_keys(windows, self.columns)

    def assign(self, groups: np.ndarray) -> Mapping[str, int]:
        """Give every group its own fold."""
        return {str(group): index for index, group in enumerate(groups)}
