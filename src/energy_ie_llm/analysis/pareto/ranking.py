"""Ranking of units by front frequency (e.g. each model's top-K configurations of a task)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def top_k(units: pd.DataFrame, by: Sequence[str], k: int, column: str) -> pd.DataFrame:
    """Each ``by`` group's ``k`` rows with the highest front frequency ``column``; ties go to lower mean energy.

    Units never on the front are kept (ranked by energy among themselves), so every group is
    represented. Groups keep their first-appearance order of ``units``; rows are best first.
    """
    assert k >= 1, "select at least one unit per group"
    ranked = units.sort_values([column, "energy_kj"], ascending=[False, True], kind="stable")
    return ranked.groupby(list(by), sort=False, observed=True).head(k)
