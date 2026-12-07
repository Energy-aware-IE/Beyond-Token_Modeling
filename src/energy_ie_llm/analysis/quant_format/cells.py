"""Cells of the format x quantization analysis: quantized weights (Q3, Q4) and BF16 weights (B0) at one serving cell.

The quantized studies run their schemes at one serving cell in three output formats and have no BF16
arm; the BF16 reference of each (task, model, format) is the B0-family cell at the same serving point.
Two ``CellLabeler`` strategies select each study's rows and add the factor column ``weights`` (the
weight scheme, or ``BF16``), so ``paired_contrast.load_cell_table`` builds one cell table keyed on
``(task, model, format, weights)``; ``assert_one_parallelism`` checks that the studies ran every
(task, model) with the same tensor parallelism.

The BF16 reference may come from several studies, each contributing whole tasks (``BaselineSource``):
a post-fix rerun replaces its task slice of B0 (``B0_serving_sweep_*_postfix``). Draws pair only within
a task (the units are the task's documents), so ``load_task_cells`` builds one cell table per task from
the quantized study and that task's reference study, then merges them (the pattern of
``format_effect``'s ``CellSource``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd

from energy_ie_llm.aggregation.schema import (
    FORMAT_COLUMN,
    MODEL_COLUMN,
    QUANTIZATION_COLUMN,
    TASK_COLUMN,
)
from energy_ie_llm.analysis.paired_contrast import (
    CellLabeler,
    CellTable,
    PinnedRowsLabeler,
)
from energy_ie_llm.analysis.paired_contrast.task_sources import (  # noqa: F401 - re-exported by the package
    TaskSliceLabeler,
    TaskSource,
    load_task_cells,
    task_files,
)
from energy_ie_llm.analysis.quantization.labels import (
    ALGORITHM_COLUMN,
    CALIBRATION_COLUMN,
    TP_COLUMN,
    WEIGHTS_COLUMN,
    assert_calibration,
    split_quantization_label,
)

# B0's unquantized weights: the ``quantization`` label of its rows and the ``weights`` level they get.
UNQUANTIZED_LABEL = "none"
BF16_WEIGHTS = "BF16"
# The cell key of the analysis: one output format at one weight level of one (task, model).
CELL_KEY_COLUMNS = (TASK_COLUMN, MODEL_COLUMN, FORMAT_COLUMN, WEIGHTS_COLUMN)
# Label of the effect family in the tables (the interaction family is ``interaction``).
QUANTIZATION_FAMILY = "quantization"


@dataclass(frozen=True)
class ServingSlice:
    """The rows one side contributes: its pinned serving cell in the analysed output formats.

    The study table keeps only the parameters a study sweeps, so a study that holds a pinned value
    constant (Q3 runs one serving cell) has no column for it. ``absent_is_constant`` accepts such a
    missing column as that study constant (the compute log names it; its value comes from the study
    config, not from the table); a present column must match its pin either way.

    Attributes:
        pinned: ``column -> value`` both studies hold constant (e.g. KV format, max_num_seqs).
        formats: Output formats of the analysis; every one must be present.
        absent_is_constant: Whether a pinned column the frame lacks is accepted (a study constant).
    """

    pinned: Mapping[str, object]
    formats: tuple[str, ...]
    absent_is_constant: bool = False

    def __post_init__(self) -> None:
        """Reject an empty pin, repeated formats and a pin on a cell column."""
        assert self.pinned, "nothing pinned"
        assert self.formats and len(set(self.formats)) == len(self.formats), f"formats {self.formats}"
        clash = sorted(set(self.pinned) & set(CELL_KEY_COLUMNS))
        assert not clash, f"the serving slice cannot pin cell columns {clash}"

    def present(self, frame: pd.DataFrame) -> dict[str, object]:
        """The pins whose column the frame carries; a missing one fails unless absence means a study constant."""
        absent = sorted(set(self.pinned) - set(frame.columns))
        assert self.absent_is_constant or not absent, f"rows lack pinned columns {absent}"
        return {column: value for column, value in self.pinned.items() if column not in absent}

    def select(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rows of the pinned cell in the analysed formats; fail when a format is absent."""
        present = self.present(frame)
        rows = PinnedRowsLabeler(present).label(frame) if present else frame
        rows = rows[rows[FORMAT_COLUMN].astype(str).isin(self.formats)]
        missing = sorted(set(self.formats) - set(rows[FORMAT_COLUMN].astype(str)))
        assert not missing, f"no rows of formats {missing} at {dict(self.pinned)}"
        return rows


@dataclass(frozen=True)
class ServingSliceLabeler(CellLabeler):
    """One study's rows of a serving slice, unlabelled: the study's own design columns are the cell key.

    Attributes:
        serving: The pinned serving cell and the analysed formats (a pinned column the study lacks may be accepted
            as a study constant, e.g. a baseline-cell view that never varies max_num_seqs).
    """

    serving: ServingSlice

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rows of the pinned cell in the analysed formats."""
        return self.serving.select(frame)


@dataclass(frozen=True)
class QuantizedWeightsLabeler(CellLabeler):
    """The quantized study's rows, labelled with their weight scheme.

    Every row must carry one of the configured schemes, made by one of the allowed algorithms with
    the expected calibration label (``<scheme>__<algorithm>__<calibration>``): the figures call
    a row by its scheme alone, so a second method of a scheme would be pooled unseen.

    Attributes:
        serving: The pinned serving cell and the analysed formats.
        schemes: The compared weight schemes.
        algorithms: Algorithms a row may carry (the per-model variants of one method, e.g. RTN).
        calibration: Expected ``<calibration>`` part: a literal (e.g. ``datafree``) or ``task`` (the row's
            own task, task-matched calibration).
    """

    serving: ServingSlice
    schemes: tuple[str, ...]
    algorithms: tuple[str, ...]
    calibration: str

    def __post_init__(self) -> None:
        """Reject empty settings and the BF16 level as a scheme."""
        assert self.schemes and self.algorithms and self.calibration, f"empty labeler setting in {self}"
        assert BF16_WEIGHTS not in self.schemes, f"{BF16_WEIGHTS} is the reference level, not a scheme"

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the serving slice; add ``weights``; every scheme, algorithm and calibration must be configured."""
        rows = self.serving.select(frame)
        parts = split_quantization_label(rows)
        for column, allowed in ((WEIGHTS_COLUMN, self.schemes), (ALGORITHM_COLUMN, self.algorithms)):
            unknown = sorted(set(parts[column]) - set(allowed))
            assert not unknown, f"quantized rows with {column} {unknown}; configured {list(allowed)}"
        assert_calibration(rows, parts[CALIBRATION_COLUMN], self.calibration)
        # One algorithm per (task, model, scheme): two RTN variants of a scheme would be pooled into one cell.
        methods = parts.assign(**{TASK_COLUMN: rows[TASK_COLUMN], MODEL_COLUMN: rows[MODEL_COLUMN]})
        counts = methods.groupby([TASK_COLUMN, MODEL_COLUMN, WEIGHTS_COLUMN], observed=True)[ALGORITHM_COLUMN].nunique()
        assert (counts == 1).all(), f"schemes made by several algorithms: {counts[counts > 1].index.tolist()}"
        return rows.assign(**{WEIGHTS_COLUMN: parts[WEIGHTS_COLUMN]})


@dataclass(frozen=True)
class SideRowsLabeler(CellLabeler):
    """A quantized side that is one arm of its study: keep its schemes by its algorithms, then label with ``inner``.

    A study with several arms (Q4: RTN and GPTQ W4A16, calibrated INT8 W8A8) holds rows ``inner`` would reject as
    unconfigured; they leave here, so ``inner``'s every-row check applies to the selected arm only.

    Attributes:
        inner: The labeler of the selected rows (its schemes and algorithms are the selection).
    """

    inner: QuantizedWeightsLabeler

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rows of the side's schemes made by its algorithms, labelled by ``inner``; the selection must be non-empty."""
        parts = split_quantization_label(frame)
        own = (parts[WEIGHTS_COLUMN].isin(self.inner.schemes) & parts[ALGORITHM_COLUMN].isin(self.inner.algorithms)).to_numpy()
        assert own.any(), f"no rows of {list(self.inner.schemes)} by {list(self.inner.algorithms)}"
        return self.inner.label(frame[own])


@dataclass(frozen=True)
class BaselineWeightsLabeler(CellLabeler):
    """The reference study's unquantized rows at the same serving slice, labelled ``BF16``.

    Attributes:
        serving: The pinned serving cell and the analysed formats.
    """

    serving: ServingSlice

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the serving slice's unquantized rows; add ``weights = BF16``."""
        rows = self.serving.select(frame)
        rows = rows[rows[QUANTIZATION_COLUMN].astype(str) == UNQUANTIZED_LABEL]
        assert not rows.empty, f"no unquantized rows at {dict(self.serving.pinned)}"
        return rows.assign(**{WEIGHTS_COLUMN: BF16_WEIGHTS})


# The tasks one study contributes to the BF16 reference: the shared one-study-per-task source.
BaselineSource = TaskSource


def task_sources(sources: Sequence[BaselineSource], tasks: Sequence[str]) -> dict[str, str]:
    """``task -> reference study``: every analysed task from exactly one source, no source task outside them."""
    assert sources, "no BF16 reference source"
    listed = [task for source in sources for task in source.tasks]
    assert len(set(listed)) == len(listed), f"a task comes from two BF16 sources: {listed}"
    assert set(listed) == set(tasks), f"BF16 sources cover {sorted(listed)}, the analysis needs {sorted(tasks)}"
    return {task: source.study for source in sources for task in source.tasks}


@dataclass(frozen=True)
class ExcludedCell:
    """A (task, model) block left out of a scheme contrast by name, with the reason the caption states.

    A block whose output is degenerate under one scheme (e.g. F1 = 0 in every repetition: constant
    values give no interval) cannot be tested; it is excluded explicitly, never silently.

    Attributes:
        task, model: The block (every format, both schemes).
        reason: Why it is excluded (data facts, printed in the caption).
    """

    task: str
    model: str
    reason: str

    def __post_init__(self) -> None:
        """Reject an empty field."""
        assert self.task and self.model and self.reason.strip(), f"empty exclusion field in {self}"

    @classmethod
    def from_config(cls, entries: Sequence[Mapping[str, str]]) -> tuple[ExcludedCell, ...]:
        """Every configured exclusion (``[{task, model, reason}]``); a block listed twice fails."""
        cells = tuple(cls(str(e["task"]), str(e["model"]), str(e["reason"])) for e in entries)
        blocks = [cell.block for cell in cells]
        assert len(set(blocks)) == len(blocks), f"a block is excluded twice: {blocks}"
        return cells

    @property
    def block(self) -> tuple[str, str]:
        """``(task, model)``."""
        return (self.task, self.model)


def assert_blocks_present(excluded: Sequence[ExcludedCell], rows: pd.DataFrame) -> None:
    """Every excluded (task, model) block has rows (else the exclusion config is stale)."""
    stale = sorted({cell.block for cell in excluded} - set(blocks_of(rows)))
    assert not stale, f"excluded blocks without rows at the serving slice: {stale}"


def blocks_of(rows: pd.DataFrame) -> pd.Series:
    """``(task, model)`` of every row, aligned on its index."""
    pairs = zip(rows[TASK_COLUMN].astype(str), rows[MODEL_COLUMN].astype(str), strict=True)
    return pd.Series(list(pairs), index=rows.index, dtype=object)


def assert_grid_except(repetitions: pd.DataFrame, excluded: Sequence[ExcludedCell]) -> None:
    """Every task holds every model, except exactly the excluded (task, model) blocks."""
    blocks = set(repetitions[[TASK_COLUMN, MODEL_COLUMN]].drop_duplicates().itertuples(index=False, name=None))
    tasks, models = {t for t, _ in blocks}, {m for _, m in blocks}
    missing = {(t, m) for t in tasks for m in models} - blocks
    assert missing == {cell.block for cell in excluded}, (
        f"(task, model) blocks absent {sorted(missing)}; excluded {sorted(c.block for c in excluded)}"
    )


def drop_blocks(cells: CellTable, excluded: Sequence[ExcludedCell]) -> CellTable:
    """The cell table without the excluded (task, model) blocks (e.g. F1 = 0 in every repetition); each must be present."""
    if not excluded:
        return cells
    reps = cells.repetitions
    assert_blocks_present(excluded, reps)
    blocks = {cell.block for cell in excluded}
    position = {column: i for i, column in enumerate(cells.key_columns)}
    keep = {key: values for key, values in cells.draws.items()
            if (key[position[TASK_COLUMN]], key[position[MODEL_COLUMN]]) not in blocks}
    return replace(cells, repetitions=reps[~blocks_of(reps).isin(blocks)].reset_index(drop=True), draws=keep)


def assert_full_grid(repetitions: pd.DataFrame) -> None:
    """Every task holds every model: a (task, model) block missing from both studies would draw a blank column."""
    assert_grid_except(repetitions, ())


def assert_one_parallelism(repetitions: pd.DataFrame, block: Sequence[str] = (TASK_COLUMN, MODEL_COLUMN)) -> None:
    """Both studies ran every (task, model) with one tensor-parallel size: a TP change would alias with weights."""
    sizes = repetitions.groupby(list(block))[TP_COLUMN].nunique()
    assert (sizes == 1).all(), f"blocks with several tensor-parallel sizes: {sizes[sizes > 1].index.tolist()}"
