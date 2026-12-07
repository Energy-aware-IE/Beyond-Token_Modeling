"""One study per task: which study each task's cells come from, and loading cells per task.

A post-fix rerun replaces its task slice of B0 (``B0_serving_sweep_*_postfix``), so one analysis reads each
task from exactly one study (``TaskSource``). Bootstrap draws pair only within a task (the units are the
task's documents), so ``load_task_cells`` builds one ``paired_contrast`` cell table per task from the
studies that task is read from, each restricted to the task (``task_files``, ``TaskSliceLabeler``), and
merges them; ``load_cell_table`` keeps verifying per task that the paired studies share bootstrap settings
and unit fingerprints. Comparisons pair cells within a task, so only statements across tasks cross
studies; ``with_source_study`` makes that visible in a table.

Users: energy_time, quant_format (``BaselineSource``), serving_optimum, q0, ssm_state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd

from energy_ie_llm.aggregation.schema import TASK_COLUMN
from energy_ie_llm.analysis.paired_contrast.cells import (
    CellLabeler,
    CellTable,
    StudyCells,
    StudyFiles,
    load_cell_table,
)

SOURCE_STUDY_COLUMN = "source_study"


@dataclass(frozen=True)
class TaskSource:
    """The tasks one study contributes.

    Attributes:
        study: The study.
        tasks: Tasks read from it.
    """

    study: str
    tasks: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject an empty study or task list and repeated tasks."""
        object.__setattr__(self, "tasks", tuple(str(task) for task in self.tasks))
        assert self.study and self.tasks, f"empty field in {self}"
        assert len(set(self.tasks)) == len(self.tasks), f"{self.study}: repeated tasks {self.tasks}"

    @classmethod
    def from_config(cls, entries: Sequence[Mapping[str, object]]) -> tuple[TaskSource, ...]:
        """Every configured source (``[{study, tasks}]``, the rules' JSON form), in order."""
        return tuple(cls(str(entry["study"]), tuple(entry["tasks"])) for entry in entries)


def study_of_task(sources: Sequence[TaskSource]) -> Mapping[str, str]:
    """Return task -> study, failing when a study is listed twice or a task comes from two studies."""
    studies = [source.study for source in sources]
    assert len(set(studies)) == len(studies), f"study listed twice in {studies}"
    tasks = [task for source in sources for task in source.tasks]
    assert len(set(tasks)) == len(tasks), f"task read from two studies in {sources}"
    return {task: source.study for source in sources for task in source.tasks}


def merge_runs(tables: Mapping[str, pd.DataFrame], sources: Sequence[TaskSource]) -> pd.DataFrame:
    """Return the runs of every source's tasks as one table with the sources' common columns.

    Args:
        tables: Study -> its per-run table.
        sources: Which tasks each study contributes; each must be present in its table.
    """
    study_of_task(sources)
    parts = []
    for source in sources:
        table = tables[source.study]
        part = table[table[TASK_COLUMN].isin(source.tasks)]
        missing = sorted(set(source.tasks) - set(part[TASK_COLUMN]))
        assert not missing, f"{source.study} has no runs of {missing}"
        parts.append(part)
    columns = set(parts[0].columns)
    assert all(set(part.columns) == columns for part in parts), "the source tables have different columns"
    return pd.concat(parts, ignore_index=True)


def with_source_study(table: pd.DataFrame, sources: Sequence[TaskSource]) -> pd.DataFrame:
    """Return a per-task table with the study each row's task comes from."""
    return table.assign(**{SOURCE_STUDY_COLUMN: table[TASK_COLUMN].map(study_of_task(sources))})


@dataclass(frozen=True)
class TaskSliceLabeler(CellLabeler):
    """Another labeler applied to one task's rows: pairs with ``task_files`` (the bootstrap files of that task only).

    Attributes:
        inner: The labeler of the study's rows.
        task: The task kept.
    """

    inner: CellLabeler
    task: str

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the task's rows, then label them with ``inner``; the task must have rows."""
        rows = frame[frame[TASK_COLUMN].astype(str) == self.task]
        assert not rows.empty, f"no rows of task {self.task!r}"
        return self.inner.label(rows)


def task_files(files: StudyFiles, task: str) -> StudyFiles:
    """One study's inputs restricted to one task's bootstrap files (the run table stays whole)."""
    assert all(task in paths for paths in (files.draws, files.summaries, files.settings)), (
        f"no bootstrap of {task} in {files.run_table}"
    )
    pick = lambda paths: {task: paths[task]}  # noqa: E731 - three identical one-key restrictions
    return replace(files, draws=pick(files.draws), summaries=pick(files.summaries), settings=pick(files.settings))


def task_cells(files: StudyFiles, labeler: CellLabeler, task: str) -> StudyCells:
    """One study's cells of one task: its bootstrap files and rows restricted to the task."""
    return StudyCells(task_files(files, task), TaskSliceLabeler(labeler, task))


def load_task_cells(
    tasks: Sequence[str], studies_of: Callable[[str], Sequence[StudyCells]], key_columns: Sequence[str], metric: str
) -> CellTable:
    """One cell table over every task, each task loaded (and its draws paired) from its own studies.

    Args:
        tasks: The analysed tasks.
        studies_of: ``task -> the studies whose cells it holds``, each restricted to the task (``task_cells``).
        key_columns: Columns identifying a cell after labelling.
        metric: The metric with draws (``F1``).
    """
    assert tasks, "no task"
    # load_cell_table checks per task that the draws pair across the studies and that no cell repeats.
    tables = [load_cell_table(studies_of(task), key_columns, metric) for task in tasks]
    assert len({table.n_boot for table in tables}) == 1, "tasks bootstrapped with different draw counts"
    draws = {key: values for table in tables for key, values in table.draws.items()}
    assert len(draws) == sum(len(table.draws) for table in tables), "a cell appears under two tasks"
    repetitions = pd.concat([table.repetitions for table in tables], ignore_index=True)
    return CellTable(repetitions, draws, tuple(key_columns), metric, tables[0].n_boot)
