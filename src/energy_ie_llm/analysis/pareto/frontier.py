"""Bootstrap Pareto front: how often each unit is on the front across resampled worlds.

Every unit gets one energy draw per iteration (its runs resampled with replacement, then
averaged) next to its F1 draws (test documents resampled with the same indices for every
configuration). On these shared draws the front is computed for one or more *groupings*
(``fronts``: name -> unit-key fields, e.g. ``task: [task]`` for the cross-model front of a
task and ``model: [task, model]`` for each model's own front). A unit's front frequency in a
grouping is the share of iterations it is non-dominated within its group; all groupings see
the same simulated worlds.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.pareto.front import FrontDefinition
from energy_ie_llm.analysis.pareto.resampling import EnergyResampling
from energy_ie_llm.analysis.pareto.schema import Interval, UnitKey, UnitSample

# Energy columns are reported in kJ; samples are in J.
J_PER_KJ = 1e3
KEY_FIELDS = tuple(field.name for field in fields(UnitKey))
FREQUENCY_PREFIX = "front_frequency_"
POINT_FRONT_PREFIX = "on_point_front_"
GROUPING_NAME = re.compile(r"[a-z][a-z0-9_]*")


def concat_rows(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate tables, skipping empty ones (single-unit groups have no pairs); keeps the columns."""
    assert frames, "nothing to concatenate"
    rows = [frame for frame in frames if not frame.empty]
    return pd.concat(rows, ignore_index=True) if rows else frames[0].iloc[0:0]


def frequency_column(grouping: str) -> str:
    """units.tsv column of the front frequency in one grouping."""
    return f"{FREQUENCY_PREFIX}{grouping}"


@dataclass(frozen=True)
class GroupDraws:
    """Aligned iteration matrices of one front group.

    Attributes:
        units: Units in column order.
        energy: ``(n_boot, n_units)`` energy draws (J).
        f1: ``(n_boot, n_units)`` F1 draws.
    """

    units: tuple[UnitSample, ...]
    energy: np.ndarray
    f1: np.ndarray

    def __post_init__(self) -> None:
        """Columns must match the units, and all units share one task (F1 draws pair only within a task)."""
        assert self.energy.shape == self.f1.shape == (self.f1.shape[0], len(self.units)), "draw matrices misaligned"
        assert len({unit.key.task for unit in self.units}) == 1, "a front group mixes tasks"


@dataclass(frozen=True)
class FrontierTables:
    """Outputs of one bootstrap front.

    Attributes:
        units: One row per unit: key, estimates, per-axis intervals, and per grouping the front
            frequency and point-front membership.
        dominance: One row per grouping and ordered pair (j, i) of a group: share of iterations j dominates i.
    """

    units: pd.DataFrame
    dominance: pd.DataFrame


@dataclass(frozen=True)
class BootstrapFrontier:
    """Front frequencies of every unit, in every grouping, from aligned F1 draws and resampled energies.

    Attributes:
        energy_resampling: Energy draws of one unit from its runs.
        front: Which unit dominates which in one iteration.
        confidence: Two-sided coverage of the per-axis percentile intervals.
        fronts: Grouping name -> ``UnitKey`` fields of one front group; every grouping contains ``task``.
    """

    energy_resampling: EnergyResampling
    front: FrontDefinition
    confidence: float
    fronts: Mapping[str, Sequence[str]]

    def __post_init__(self) -> None:
        """Reject coverages outside (0, 1), bad grouping names, and groupings that span tasks."""
        assert 0.0 < self.confidence < 1.0, f"confidence {self.confidence} outside (0, 1)"
        assert self.fronts, "configure at least one front grouping"
        for name, by in self.fronts.items():
            assert GROUPING_NAME.fullmatch(name), f"grouping name {name!r} must match {GROUPING_NAME.pattern}"
            assert "task" in by, f"grouping {name!r}: front groups must not span tasks"
            assert set(by) <= set(KEY_FIELDS), f"grouping {name!r}: {list(by)} not in {KEY_FIELDS}"

    def run(self, units: Sequence[UnitSample]) -> FrontierTables:
        """Return the unit table (estimates + every grouping's frequencies) and the dominance table."""
        ordered = sorted(units, key=lambda unit: unit.key)
        keys = [unit.key for unit in ordered]
        assert len(set(keys)) == len(keys), "two units share one configuration key"
        energy = self._energy_draws(ordered)
        table = pd.DataFrame([self._estimate_row(unit, energy[unit.key]) for unit in ordered])
        dominance = []
        # Every grouping reads the same draws, so the frequencies of one unit are comparable.
        for name, by in self.fronts.items():
            frequency, point_front, shares = self._grouping(ordered, energy, tuple(by))
            table[frequency_column(name)] = [frequency[key] for key in keys]
            table[f"{POINT_FRONT_PREFIX}{name}"] = [point_front[key] for key in keys]
            dominance.append(shares.assign(front=name))
        return FrontierTables(units=table, dominance=concat_rows(dominance))

    def _energy_draws(self, units: Sequence[UnitSample]) -> dict[UnitKey, np.ndarray]:
        """One energy-draw vector per unit, as many draws as its task's F1 draws."""
        counts = {task: {len(u.f1_draws) for u in units if u.key.task == task} for task in {u.key.task for u in units}}
        assert all(len(c) == 1 for c in counts.values()), f"units of a task differ in draw count: {counts}"
        return {u.key: self.energy_resampling.draws(u.energy, len(u.f1_draws), u.key) for u in units}

    def _estimate_row(self, unit: UnitSample, energy: np.ndarray) -> dict[str, object]:
        """Key, run counts, estimates and per-axis percentile intervals of one unit."""
        f1 = self._percentiles(unit.f1_draws, unit.f1_estimate)
        mean_energy = self._percentiles(energy, self.energy_resampling.estimate(unit.energy))
        return {
            **{name: getattr(unit.key, name) for name in KEY_FIELDS},
            "study": unit.study,
            "n_runs": len(unit.energy),
            "n_excluded": unit.n_excluded,
            "f1": f1.estimate,
            "f1_lb": f1.low,
            "f1_ub": f1.high,
            "energy_kj": mean_energy.estimate / J_PER_KJ,
            "energy_kj_lb": mean_energy.low / J_PER_KJ,
            "energy_kj_ub": mean_energy.high / J_PER_KJ,
        }

    def _percentiles(self, values: np.ndarray, estimate: float) -> Interval:
        """Percentile interval of one unit's draws around its point estimate."""
        tail = (1.0 - self.confidence) / 2.0
        low, high = np.quantile(values, [tail, 1.0 - tail])
        return Interval(estimate=estimate, low=float(low), high=float(high))

    def _grouping(
        self, units: Sequence[UnitSample], energy: Mapping[UnitKey, np.ndarray], by: tuple[str, ...]
    ) -> tuple[dict[UnitKey, float], dict[UnitKey, bool], pd.DataFrame]:
        """Front frequency, point-front membership and dominance shares of every unit in one grouping."""
        frequency: dict[UnitKey, float] = {}
        point_front: dict[UnitKey, bool] = {}
        shares = []
        names = sorted({tuple(getattr(u.key, f) for f in by) for u in units})
        for name in names:
            members = tuple(u for u in units if tuple(getattr(u.key, f) for f in by) == name)
            group = GroupDraws(
                units=members,
                energy=np.column_stack([energy[u.key] for u in members]),
                f1=np.column_stack([u.f1_draws for u in members]),
            )
            # One dominance tensor per group feeds frequencies and shares.
            tensor = self.front.dominance(group.energy, group.f1)
            frequency |= dict(zip((u.key for u in members), (~tensor.any(axis=1)).mean(axis=0).tolist(), strict=True))
            point_front |= dict(zip((u.key for u in members), self._point_front(members).tolist(), strict=True))
            shares.append(self._dominance_rows(group, tensor))
        return frequency, point_front, concat_rows(shares)

    def _point_front(self, members: Sequence[UnitSample]) -> np.ndarray:
        """Membership of the front of the point estimates within one group."""
        estimates_e = np.array([self.energy_resampling.estimate(u.energy) for u in members])
        estimates_f1 = np.array([u.f1_estimate for u in members])
        return self.front.non_dominated(estimates_e[None, :], estimates_f1[None, :])[0]

    @staticmethod
    def _dominance_rows(group: GroupDraws, tensor: np.ndarray) -> pd.DataFrame:
        """Share of iterations in which j dominates i, for every ordered pair of distinct units."""
        shares = tensor.mean(axis=0)
        return pd.DataFrame(
            [
                {
                    "task": unit_i.key.task,
                    **{f"{name}_j": getattr(unit_j.key, name) for name in KEY_FIELDS if name != "task"},
                    **{f"{name}_i": getattr(unit_i.key, name) for name in KEY_FIELDS if name != "task"},
                    "dominates_share": float(shares[j, i]),
                }
                for i, unit_i in enumerate(group.units)
                for j, unit_j in enumerate(group.units)
                if i != j
            ],
            columns=["task", *(f"{n}_j" for n in KEY_FIELDS[1:]), *(f"{n}_i" for n in KEY_FIELDS[1:]), "dominates_share"],
        )
