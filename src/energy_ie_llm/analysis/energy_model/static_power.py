"""Idle (static) GPU power per window and the static / dynamic split of the fitted coefficients.

``P_idle`` is the run's loaded-idle GPU power (model loaded, KV cache allocated, no request in flight),
summed over the run's GPUs. It is computed by the project's ``analysis.idle_power`` rule (median power of
zero-utilisation samples in the gaps between request groups) and read here from its
``<root>/<study>/idle_power/<cell>__rep<k>/idle_power.json`` files. Per window the static energy is
``e_static_j = P_idle · time_s`` (a floor: under load leakage rises with clocks and temperature).

Split of a rung's coefficients (per LLM): the window's static energy is fitted with the same design and
the **same weights** as its total energy (``Estimator.fit(..., weight_by=energy)``), so for every term
``c_k = c_k^static + c_k^dynamic`` (exact for the unconstrained estimator, approximate for NNLS), and
``c_k^static / c_k`` is the term's static share. The same design is also fitted to window time; ``t0``
and ``c0 / (P̄_idle · t0)`` (``P̄_idle``: median over the LLM's runs) say how long the fixed part of a
window is and how far above idle power the GPU runs during it.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.estimators import Estimator, FittedModel
from energy_ie_llm.analysis.energy_model.features import Rung
from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    E_STATIC_J,
    ENERGY_J,
    MODEL,
    N_GPUS,
    P_IDLE_W,
    REPETITION,
    STUDY,
    TASK,
    TIME_S,
)
from energy_ie_llm.analysis.pareto.units import REPETITION_SUFFIX
from energy_ie_llm.env import read_data_root_from_env

RUN_KEY = (STUDY, CELL, REPETITION)


@dataclass(frozen=True)
class IdleRun:
    """Idle power of one run, its GPU count and the settings it was computed with."""

    study: str
    cell: str
    repetition: int
    p_idle_w: float
    n_gpus: int
    settings: str


class IdlePowerReader(ABC):
    """Interface: the loaded-idle GPU power of every run (study, cell, repetition)."""

    @abstractmethod
    def read(self, runs: pd.DataFrame) -> pd.DataFrame:
        """Return one row per run of ``runs`` with ``p_idle_w`` (and the idle file's GPU count)."""

    @abstractmethod
    def covers(self, studies: Sequence[str]) -> list[str]:
        """Return the studies of ``studies`` this reader cannot serve (checked before loading data)."""


@dataclass(frozen=True)
class IdlePowerJsonReader(IdlePowerReader):
    """Read ``idle_power.json`` of the project's ``idle_power`` rule from one analysis root per study.

    A relative root is resolved against ``$MAIN_DATA_ROOT`` (else ``$DATA_ROOT``), so the config holds no
    absolute data path. All files must share one ``settings`` block; a run without a file fails (the rule
    drops runs that fail its quality checks); each file must name its run and list the window's GPUs.
    """

    roots: Mapping[str, str]

    def __post_init__(self) -> None:
        """Store the roots as a plain mapping."""
        object.__setattr__(self, "roots", {str(study): str(root) for study, root in dict(self.roots).items()})

    def covers(self, studies: Sequence[str]) -> list[str]:
        """Return the studies without a configured root."""
        return sorted(set(studies) - set(self.roots))

    def read(self, runs: pd.DataFrame) -> pd.DataFrame:
        """Return one row per run with its idle power, after checking coverage and settings."""
        missing = self.covers(list(runs[STUDY].unique()))
        assert not missing, f"no idle-power root for studies {missing}"
        records = [self._record(row) for row in runs[list(RUN_KEY)].drop_duplicates().itertuples(index=False)]
        settings = {record.settings for record in records}
        assert len(settings) == 1, f"idle power computed with {len(settings)} different settings"
        return pd.DataFrame([asdict(record) for record in records]).drop(columns="settings")

    def _root(self, study: str) -> Path:
        """Return the analysis root of a study (relative roots under the main data root)."""
        root = Path(self.roots[study])
        return root if root.is_absolute() else read_data_root_from_env() / root

    def _record(self, run: tuple[str, str, int]) -> IdleRun:
        """Return the idle power of one run after checking its file names this run."""
        study, cell, repetition = run
        run_id = f"{cell}{REPETITION_SUFFIX}{int(repetition)}"
        path = self._root(study) / study / "idle_power" / run_id / "idle_power.json"
        assert path.exists(), f"no idle power for {study} {run_id}: {path}"
        content = json.loads(path.read_text())
        assert content["run_id"] == run_id, f"{path}: run_id {content['run_id']} != {run_id}"
        power = float(content["p_idle_w"])
        assert power > 0, f"{path}: non-positive idle power"
        return IdleRun(study, cell, int(repetition), power, len(content["gpus"]), json.dumps(content["settings"], sort_keys=True))


def check_idle_power(windows: pd.DataFrame) -> None:
    """Assert ``p_idle_w`` is positive, finite and constant per run (also for a reused window table)."""
    power = windows[P_IDLE_W]
    assert power.notna().all() and np.isfinite(power).all() and (power > 0).all(), f"invalid {P_IDLE_W}"
    per_run = windows.groupby(list(RUN_KEY))[P_IDLE_W].nunique()
    assert (per_run == 1).all(), f"{P_IDLE_W} differs within a run"


def derive_static_energy(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the windows with ``e_static_j = p_idle_w · time_s`` (recomputed on every load).

    Static energy must stay below the window's energy: otherwise the idle estimate or the window is wrong
    (as in ``analysis.idle_power.dynamic``).
    """
    check_idle_power(windows)
    static = windows[P_IDLE_W] * windows[TIME_S]
    assert (static < windows[ENERGY_J]).all(), "static energy reaches the window energy in some window"
    return windows.assign(**{E_STATIC_J: static})


def add_idle_power(windows: pd.DataFrame, reader: IdlePowerReader) -> pd.DataFrame:
    """Return the windows with their run's ``p_idle_w`` and the derived ``e_static_j``."""
    powers = reader.read(windows)
    merged = windows.merge(powers.rename(columns={"n_gpus": "idle_n_gpus"}), on=list(RUN_KEY), how="left",
                           validate="many_to_one")
    assert len(merged) == len(windows), "the merge changed the number of windows"
    assert merged[P_IDLE_W].notna().all(), "a window has no idle power"
    assert (merged["idle_n_gpus"] == merged[N_GPUS]).all(), "idle power covers a different number of GPUs"
    merged.index = windows.index
    return derive_static_energy(merged.drop(columns="idle_n_gpus"))


@dataclass(frozen=True)
class TermSplit:
    """One term of one LLM: total, static and dynamic energy coefficient, time coefficient, static share.

    ``static_share`` is ``static_coefficient / energy_coefficient``; NaN when the energy coefficient is
    not positive (NNLS at 0, a negative unconstrained value, or a term without training data, flagged
    ``unfitted``).
    """

    rung: str
    estimator: str
    model: str
    term: str
    energy_coefficient: float
    static_coefficient: float
    dynamic_coefficient: float
    time_coefficient: float
    p_idle_w: float
    static_share: float
    unfitted: bool


def _split(term: str, energy: FittedModel, static: FittedModel, time: FittedModel) -> dict[str, object]:
    """Return the coefficient fields of one term."""
    total, fixed = float(energy.coefficients[term]), float(static.coefficients[term])
    return {
        "term": term,
        "energy_coefficient": total,
        "static_coefficient": fixed,
        "dynamic_coefficient": total - fixed,
        "time_coefficient": float(time.coefficients[term]),
        "static_share": fixed / total if total > 0 else float("nan"),
        "unfitted": term in energy.unfitted,
    }


def _term_splits(part: pd.DataFrame, rung: Rung, estimator: Estimator, model: str) -> list[TermSplit]:
    """Return the per-term split of one LLM: energy, static energy (energy weights) and time fits."""
    design = rung.design(part)
    energy = estimator.fit(design, part[ENERGY_J])
    static = estimator.fit(design, part[E_STATIC_J], weight_by=part[ENERGY_J])
    time = estimator.fit(design, part[TIME_S])
    power = float(part.drop_duplicates(list(RUN_KEY))[P_IDLE_W].median())
    return [
        TermSplit(rung=rung.name, estimator=type(estimator).__name__, model=model, p_idle_w=power,
                  **_split(term, energy, static, time))
        for term in design.columns
    ]


def static_split(windows: pd.DataFrame, rungs: Sequence[Rung], estimators: Sequence[Estimator]) -> pd.DataFrame:
    """Return per rung x estimator x LLM x term the energy, static, dynamic and time coefficients."""
    rows = [
        split
        for rung in rungs
        for estimator in estimators
        for model, part in windows.groupby(MODEL, sort=True)
        for split in _term_splits(part, rung, estimator, str(model))
    ]
    return pd.DataFrame([asdict(row) for row in rows])


def static_share(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM x task the static energy share, mean power and the median idle power over runs."""
    grouped = windows.groupby([MODEL, TASK], sort=True)
    table = grouped.agg(energy_j=(ENERGY_J, "sum"), static_j=(E_STATIC_J, "sum"), time_s=(TIME_S, "sum"))
    runs = windows.drop_duplicates(list(RUN_KEY)).groupby([MODEL, TASK])[P_IDLE_W].median()
    table = table.join(runs.rename(P_IDLE_W))
    table["static_share"] = table["static_j"] / table["energy_j"]
    table["mean_power_w"] = table["energy_j"] / table["time_s"]
    assert ((table["static_share"] > 0) & (table["static_share"] < 1)).all(), "static share outside (0, 1)"
    return table.reset_index()


def static_split_rungs(rungs: Sequence[Rung], names: Sequence[str]) -> list[Rung]:
    """Return the rungs named in ``names`` (each once, all present)."""
    assert len(set(names)) == len(names), f"static_split_rungs lists a rung twice: {list(names)}"
    by_name = {rung.name: rung for rung in rungs}
    missing = [name for name in names if name not in by_name]
    assert not missing, f"static_split_rungs not in the ladder: {missing}"
    return [by_name[name] for name in names]
