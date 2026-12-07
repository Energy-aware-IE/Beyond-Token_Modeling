"""Cells of paired F1 contrasts: run-table repetitions plus units-only bootstrap draws, checked to pair.

A cell is one serving configuration. Its ``CellSamples`` are the per-repetition values of the
prompt-averaged run table and the per-draw values of a units-only test-set bootstrap (tag with
``repetitions: fixed``: every repetition kept once, a draw moves only the documents), ordered by
``bootstrap_i``. Draw ``b`` of every cell then scores the same document resample, also across
studies bootstrapped under the same settings, so ``num[b] - ref[b]`` is the paired document
bootstrap of Koehn (2004) / Dror et al. (2018). The pairing is verified, not assumed:

* identical bootstrap settings in every study and task, with ``repetitions: fixed``;
* identical per-stratum unit fingerprints (unit identities and order) in every count cache of a
  task: same seed + same strata + same unit order => the same multinomial unit counts;
* the bootstrap plug-in estimate of every cell equals its run-table repetition mean, so the two
  sources are joined on the right cell.

Used by the Q0 quantization contrasts and the G3 KV-format contrasts (the shared rule for paired
F1 differences, docs/statistical_concept_summary.md).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.schema import REPETITION_COLUMN
from energy_ie_llm.analysis.bootstrap.loading import CACHE_VERSION
from energy_ie_llm.analysis.bootstrap.schema import BOOTSTRAP_COLUMN
from energy_ie_llm.analysis.paired_contrast.cell_difference import CellSamples

CellKey = tuple[str, ...]
# Relative tolerance between the run-table mean and the bootstrap plug-in estimate.
ESTIMATE_RTOL = 1e-9
# The bootstrap repetition mode whose draws keep every repetition once.
UNITS_ONLY_REPETITIONS = "fixed"


class CellLabeler(ABC):
    """Interface selecting one study's comparison rows (run table, draws or summary) and labelling them."""

    @abstractmethod
    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the rows that belong to the comparison, with every cell key column present."""


class AllRowsLabeler(CellLabeler):
    """Every row of the study, unchanged: the study's own design columns are the cell key."""

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return ``frame`` unchanged."""
        return frame


@dataclass(frozen=True)
class PinnedRowsLabeler(CellLabeler):
    """The rows of one design slice: every pinned column equals its value (compared as strings).

    Attributes:
        pinned: ``column -> value`` the comparison holds constant (e.g. the serving cell).
    """

    pinned: Mapping[str, object]

    def __post_init__(self) -> None:
        """Reject an empty pin: a study with nothing pinned is ``AllRowsLabeler``."""
        assert self.pinned, "nothing pinned"

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the rows matching every pinned value; fail on a missing column or an empty slice."""
        missing = sorted(set(self.pinned) - set(frame.columns))
        assert not missing, f"rows lack pinned columns {missing}"
        mask = np.logical_and.reduce([frame[col].astype(str) == str(value) for col, value in self.pinned.items()])
        selected = frame[mask]
        assert not selected.empty, f"no rows match {dict(self.pinned)}"
        return selected


@dataclass(frozen=True)
class StudyConstantPinsLabeler(CellLabeler):
    """The rows of one design slice, where a pinned column the table lacks is a study constant.

    A study table keeps only the parameters the study sweeps: a full serving grid carries ``max_num_seqs``, a
    one-cell view or pilot does not (it ran the cell only). Pins on present columns select rows as
    ``PinnedRowsLabeler``; pins on absent columns are taken as held by the study's design.

    Attributes:
        pinned: ``column -> value`` of the slice.
    """

    pinned: Mapping[str, object]

    def __post_init__(self) -> None:
        """Reject an empty pin: a study with nothing pinned is ``AllRowsLabeler``."""
        assert self.pinned, "nothing pinned"

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the rows matching every pin on a present column; fail on an empty slice."""
        present = {column: value for column, value in self.pinned.items() if column in frame.columns}
        return PinnedRowsLabeler(present).label(frame) if present else frame


@dataclass(frozen=True)
class StudyFiles:
    """Inputs of one study under one bootstrap tag.

    Attributes:
        run_table: Prompt-averaged run table (rule ``run_table``) or a row-preserving superset of it, e.g.
            the per-run energy table ``<study>/energy_norm/runs.parquet`` (Q0 reads E_norm from it).
        draws: ``task -> <task>_bootstrap_draws.parquet``.
        summaries: ``task -> <task>_bootstrap_summary.tsv``.
        settings: ``task -> <task>_bootstrap_settings.json``.
        cache_dir: Bootstrap count cache (``<study>/bootstrap/cache``), read for unit fingerprints.
    """

    run_table: Path
    draws: Mapping[str, Path]
    summaries: Mapping[str, Path]
    settings: Mapping[str, Path]
    cache_dir: Path

    def __post_init__(self) -> None:
        """Fail unless draws, summaries and settings cover the same tasks."""
        tasks = set(self.draws)
        assert tasks and tasks == set(self.summaries) == set(self.settings), "per-task bootstrap files differ"

    @classmethod
    def from_task_lists(
        cls,
        run_table: Path,
        tasks: Sequence[str],
        draws: Sequence[str | Path],
        summaries: Sequence[str | Path],
        settings: Sequence[str | Path],
        cache_dir: Path,
    ) -> StudyFiles:
        """Build from per-task path lists in ``tasks`` order (a Snakemake rule's named inputs)."""
        assert len(tasks) == len(draws) == len(summaries) == len(settings), f"one file of each kind per task {tasks}"

        def per_task(paths: Sequence[str | Path]) -> dict[str, Path]:
            """``task -> path``."""
            return {task: Path(path) for task, path in zip(tasks, paths, strict=True)}

        return cls(Path(run_table), per_task(draws), per_task(summaries), per_task(settings), Path(cache_dir))


@dataclass(frozen=True)
class StudyCells:
    """One study of a comparison and the labeler selecting its cells.

    Attributes:
        files: The study's inputs.
        labeler: Strategy selecting and labelling the comparison rows.
    """

    files: StudyFiles
    labeler: CellLabeler


@dataclass(frozen=True)
class CellTable:
    """Every cell of a comparison: per-repetition rows and the draw metric's per-draw values.

    Attributes:
        repetitions: One row per repetition; key columns as strings plus every run-table column.
        draws: Cell key -> draws of ``metric`` ordered by ``bootstrap_i``.
        key_columns: Columns identifying a cell.
        metric: The metric that has draws (e.g. ``F1``).
        n_boot: Draws per cell.
    """

    repetitions: pd.DataFrame
    draws: Mapping[CellKey, np.ndarray]
    key_columns: tuple[str, ...]
    metric: str
    n_boot: int

    def cell(self, rows: pd.DataFrame) -> CellKey:
        """Cell key of rows that must form exactly one cell."""
        keys = rows[list(self.key_columns)].drop_duplicates()
        assert len(keys) == 1, f"selection matches {len(keys)} cells: {keys.to_dict('records')}"
        return tuple(keys.iloc[0])

    def samples(self, rows: pd.DataFrame, metric: str, with_draws: bool) -> CellSamples:
        """One metric's repetition values of a single cell and, when asked, its draws."""
        key = self.cell(rows)
        assert not with_draws or metric == self.metric, f"no bootstrap draws loaded for {metric}"
        draws = self.draws[key] if with_draws else np.empty(0)
        return CellSamples(rows[metric].to_numpy(float), draws)


def string_cells(frame: pd.DataFrame, key_columns: Sequence[str]) -> pd.DataFrame:
    """Key columns as plain strings, so run-table, Parquet and TSV keys compare equal."""
    missing = sorted(set(key_columns) - set(frame.columns))
    assert not missing, f"rows lack cell columns {missing} (factor no longer varies?)"
    return frame.astype({column: str for column in key_columns})


def read_settings(files: StudyFiles) -> dict[str, Any]:
    """Bootstrap settings shared by every task of a study."""
    settings = [json.loads(path.read_text()) for path in files.settings.values()]
    assert all(s == settings[0] for s in settings), f"tasks bootstrapped with different settings: {settings}"
    return settings[0]


def unit_fingerprints(cache_dir: Path, task: str) -> set[tuple[tuple[str, str], ...]]:
    """Distinct per-stratum unit fingerprints over every cached configuration of a task."""
    # In-flight writes of CountsCache.save are <id>.<pid>.tmp.npz; only finished caches count.
    files = sorted(p for p in (cache_dir / task).glob("*.npz") if not p.name.endswith(".tmp.npz"))
    assert files, f"no bootstrap count cache in {cache_dir / task}"
    prints = set()
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"]))
        assert meta["version"] == CACHE_VERSION, f"cache {path} has version {meta['version']} != {CACHE_VERSION}"
        prints.add(tuple(tuple(stratum) for stratum in meta["strata"]))
    return prints


def assert_draws_paired(studies: Sequence[StudyFiles]) -> dict[str, Any]:
    """Assert every study's draws share every unit resample and are units-only; return the settings."""
    settings = read_settings(studies[0])
    assert all(read_settings(files) == settings for files in studies), "studies bootstrapped with different settings"
    assert settings.get("repetitions") == UNITS_ONLY_REPETITIONS, (
        "paired F1 contrasts need units-only draws (bootstrap tag with repetitions: fixed)"
    )
    tasks = set(studies[0].draws)
    assert all(set(files.draws) == tasks for files in studies), "studies cover different tasks"
    # Same seed + same stratum names + same unit order => identical multinomial unit counts.
    for task in sorted(tasks):
        prints = set().union(*(unit_fingerprints(files.cache_dir, task) for files in studies))
        assert len(prints) == 1, f"{task}: test units differ between configurations or studies"
    return settings


def labelled(frame: pd.DataFrame, labeler: CellLabeler, key_columns: Sequence[str]) -> pd.DataFrame:
    """Label one study's rows and normalise their cell keys."""
    return string_cells(labeler.label(frame), key_columns)


def study_draws(
    study: StudyCells, key_columns: Sequence[str], metric: str, n_boot: int
) -> dict[CellKey, np.ndarray]:
    """Draws of ``metric`` per cell of one study, every draw index exactly once."""
    out: dict[CellKey, np.ndarray] = {}
    for path in study.files.draws.values():
        draws = labelled(pd.read_parquet(path), study.labeler, key_columns)
        for key, group in draws.groupby(list(key_columns), sort=False, observed=True):
            group = group.sort_values(BOOTSTRAP_COLUMN)
            assert np.array_equal(group[BOOTSTRAP_COLUMN].to_numpy(), np.arange(n_boot)), f"{key}: incomplete draws"
            assert key not in out, f"{key}: cell in two tasks' draws"
            out[key] = group[metric].to_numpy(float)
    return out


def assert_estimates_match(
    study: StudyCells, key_columns: Sequence[str], metric: str, repetitions: pd.DataFrame
) -> None:
    """The bootstrap plug-in estimate of every cell equals the run-table mean: the two sources join correctly."""
    summary = pd.concat([pd.read_csv(path, sep="\t") for path in study.files.summaries.values()], ignore_index=True)
    summary = labelled(summary[summary["metric"] == metric], study.labeler, key_columns)
    repeated = summary[summary.duplicated(list(key_columns), keep=False)][list(key_columns)].drop_duplicates()
    assert repeated.empty, (
        f"{study.files.run_table}: several configurations per cell key {list(key_columns)} (the labeler pools them;"
        f" pin the serving cell): {repeated.to_dict('records')[:5]}"
    )
    summary = summary.set_index(list(key_columns))
    means = repetitions.groupby(list(key_columns))[metric].mean()
    assert set(summary.index) == set(means.index), "run table and bootstrap summary list different cells"
    estimates = summary["estimate"].reindex(means.index)
    assert np.allclose(estimates, means, rtol=ESTIMATE_RTOL, atol=1e-12), "bootstrap estimate != run-table mean"


def assert_unique_repetitions(repetitions: pd.DataFrame, key_columns: Sequence[str]) -> None:
    """One row per repetition per cell; otherwise configurations are being pooled into one cell."""
    duplicated = repetitions.duplicated([*key_columns, REPETITION_COLUMN])
    assert not duplicated.any(), f"cells pooling configurations: {repetitions[duplicated][list(key_columns)].drop_duplicates()}"


def load_cell_table(studies: Sequence[StudyCells], key_columns: Sequence[str], metric: str) -> CellTable:
    """Load every study's cells into one table, after checking that the draws pair and join.

    Args:
        studies: The compared studies (one for a within-study comparison).
        key_columns: Columns identifying a cell after labelling.
        metric: The metric whose draws are loaded (a run-table and draws column).
    """
    assert studies, "no study to load"
    settings = assert_draws_paired([study.files for study in studies])
    n_boot = int(settings["n_boot"])
    repetitions, draws = [], {}
    # Each study: repetitions, draws, and the estimate join check between them.
    for study in studies:
        rows = labelled(pd.read_parquet(study.files.run_table), study.labeler, key_columns)
        assert_estimates_match(study, key_columns, metric, rows)
        cells = study_draws(study, key_columns, metric, n_boot)
        row_cells = set(rows[list(key_columns)].drop_duplicates().itertuples(index=False, name=None))
        assert set(cells) == row_cells, "draws and run table list different cells"
        assert not set(cells) & set(draws), "a cell appears in two studies"
        repetitions.append(rows)
        draws.update(cells)
    table = pd.concat(repetitions, ignore_index=True)
    assert_unique_repetitions(table, key_columns)
    return CellTable(table, draws, tuple(key_columns), metric, n_boot)
