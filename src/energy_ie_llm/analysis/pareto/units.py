"""Build the compared units from a study's per-run table and its test-set bootstrap.

A unit is one (task, model, quantization scheme, format, KV-cache format) cell of a study's
selected design slice (``where``, e.g. the BF16-KV JSON baseline). Its energy sample is the energy of every kept
repetition; its F1 distribution is the bootstrap draw column of the same configuration.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.exclusion import ExclusionPolicy
from energy_ie_llm.analysis.pareto.schema import UnitKey, UnitSample

TASK, MODEL, QUANTIZATION, FORMAT, KV = "task", "model", "quantization", "format", "kv_cache_format"
RUN_KEY = (TASK, MODEL, QUANTIZATION, FORMAT, KV)
RUN_ID_COLUMN = "run_id"
DRAW_COLUMN = "bootstrap_i"
F1_COLUMN = "F1"
# Suffix the manifest appends to a configuration's id to name one repetition.
REPETITION_SUFFIX = "__rep"


class SchemeNaming(ABC):
    """Interface: map a run-table quantization label to the scheme a unit is named by."""

    @abstractmethod
    def scheme(self, quantization: str) -> str:
        """Return the scheme label of one quantization value."""


@dataclass(frozen=True)
class FirstSegmentScheme(SchemeNaming):
    """Keep the label up to the first separator (drops recipe suffixes such as ``__rtn__datafree``).

    Attributes:
        separator: Separator between the scheme and its recipe/calibration suffix.
    """

    separator: str = "__"

    def scheme(self, quantization: str) -> str:
        """Return the first ``separator``-delimited segment."""
        head = quantization.split(self.separator, 1)[0]
        assert head, f"empty scheme in quantization {quantization!r}"
        return head


@dataclass(frozen=True)
class UnitSource:
    """One study and the design slice whose cells become units.

    Attributes:
        study: Study name (analysis-workflow ``studies`` key).
        where: Column -> required value; compared as strings so YAML ints match int columns.
    """

    study: str
    where: Mapping[str, object]


def select(frame: pd.DataFrame, where: Mapping[str, object]) -> pd.DataFrame:
    """Return the rows matching every ``where`` condition; fail on unknown columns or an empty slice."""
    missing = sorted(set(where) - set(frame.columns))
    assert not missing, f"slice columns {missing} not in {sorted(frame.columns)}"
    mask = np.ones(len(frame), dtype=bool)
    for column, value in where.items():
        mask &= (frame[column].astype(str) == str(value)).to_numpy()
    chosen = frame[mask]
    assert not chosen.empty, f"no rows match {dict(where)}"
    return chosen


@dataclass(frozen=True)
class UnitBuilder:
    """Turn one study's runs and bootstrap outputs into unit samples.

    Attributes:
        energy_column: Positive per-run energy column (J).
        exclusion: Which runs leave the energy sample (e.g. anomaly classes).
        naming: Scheme label of a quantization value.
        min_repetitions: Kept repetitions a unit needs for the repetition bootstrap.
    """

    energy_column: str
    exclusion: ExclusionPolicy
    naming: SchemeNaming
    min_repetitions: int = 3

    def build(
        self,
        source: UnitSource,
        runs: pd.DataFrame,
        summaries: Mapping[str, pd.DataFrame],
        draws: Mapping[str, pd.DataFrame],
    ) -> list[UnitSample]:
        """Return one unit per (task, model, quantization, format, KV) cell of the source's slice.

        Args:
            source: Study and design slice.
            runs: Per-run table (run table + ``run_id`` + anomaly class).
            summaries: Task -> bootstrap summary (``<task>_bootstrap_summary.tsv``).
            draws: Task -> bootstrap draws (``<task>_bootstrap_draws.parquet``).
        """
        chosen = select(runs, source.where)
        self._assert_unique_schemes(source, chosen)
        excluded = self.exclusion.excluded(chosen)
        units = []
        # One unit per configuration cell; the F1 inputs are looked up per task.
        for values, group in chosen.groupby(list(RUN_KEY), observed=True, sort=True):
            cell = dict(zip(RUN_KEY, map(str, values), strict=True))
            mask = excluded.loc[group.index].to_numpy(dtype=bool)
            key = UnitKey(**(cell | {QUANTIZATION: self.naming.scheme(cell[QUANTIZATION])}))
            units.append(
                UnitSample(
                    key=key,
                    study=source.study,
                    energy=self._energy(key, group[~mask]),
                    n_excluded=int(mask.sum()),
                    f1_estimate=self._f1_estimate(summaries[key.task], source.where, cell),
                    f1_draws=self._f1_draws(draws[key.task], source.where, cell),
                )
            )
        return units

    def _assert_unique_schemes(self, source: UnitSource, chosen: pd.DataFrame) -> None:
        """Fail before any F1 I/O when two quantization labels of one (task, model) share a scheme name."""
        cells = chosen[list(RUN_KEY)].drop_duplicates()
        named = cells.assign(**{QUANTIZATION: cells[QUANTIZATION].astype(str).map(self.naming.scheme)})
        clashes = named[named.duplicated(list(RUN_KEY), keep=False)]
        assert clashes.empty, f"{source.study}: labels collapse to one scheme, refine `where`:\n{clashes}"

    def _energy(self, key: UnitKey, kept: pd.DataFrame) -> np.ndarray:
        """Return the energy of the kept repetitions; fail on too few or non-positive values."""
        assert len(kept) >= self.min_repetitions, f"{key}: {len(kept)} kept repetitions < {self.min_repetitions}"
        energy = kept[self.energy_column].to_numpy(dtype=float)
        assert (energy > 0).all(), f"{key}: non-positive {self.energy_column}"
        return energy

    @staticmethod
    def _cell(frame: pd.DataFrame, where: Mapping[str, object], cell: Mapping[str, str]) -> pd.DataFrame:
        """Rows of one configuration in a bootstrap table (the task is implied by the table)."""
        return select(frame, {**where, **{k: v for k, v in cell.items() if k != TASK}})

    def _f1_estimate(self, summary: pd.DataFrame, where: Mapping[str, object], cell: Mapping[str, str]) -> float:
        """Observed (repetition-averaged) F1 of one configuration."""
        row = self._cell(summary[summary["metric"] == F1_COLUMN], where, cell)
        assert len(row) == 1, f"{dict(cell)}: {len(row)} F1 summary rows, refine `where`"
        return float(row["estimate"].iloc[0])

    def _f1_draws(self, draws: pd.DataFrame, where: Mapping[str, object], cell: Mapping[str, str]) -> np.ndarray:
        """F1 draws of one configuration, ordered by draw index 0..n-1."""
        rows = self._cell(draws, where, cell).sort_values(DRAW_COLUMN)
        index = rows[DRAW_COLUMN].to_numpy()
        assert np.array_equal(index, np.arange(len(index))), f"{dict(cell)}: draw index is not 0..n-1"
        return rows[F1_COLUMN].to_numpy(dtype=float)


def logical_config_ids(runs: pd.DataFrame) -> list[str]:
    """Distinct configuration ids of the given runs (run id without its repetition suffix)."""
    ids = runs[RUN_ID_COLUMN].str.rsplit(REPETITION_SUFFIX, n=1).str[0]
    return sorted(ids.unique())


def strata_fingerprint(cache_file: Path) -> str:
    """Return the test-set strata (names + unit fingerprints) recorded in one bootstrap cache file."""
    assert cache_file.is_file(), f"bootstrap cache {cache_file} missing; rerun the study's bootstrap"
    with np.load(cache_file, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
    return json.dumps(meta["strata"])


def assert_shared_test_set(cache_files: Sequence[Path]) -> None:
    """Fail unless every configuration resampled the same test-set units.

    The shared unit draws are seeded per (seed, stratum) only, so draws of two studies are
    paired document-by-document exactly when their strata and unit fingerprints agree.
    """
    prints = {strata_fingerprint(path) for path in cache_files}
    assert len(prints) == 1, f"{len(prints)} distinct test sets among {len(cache_files)} configurations"
