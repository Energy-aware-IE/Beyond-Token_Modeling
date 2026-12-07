"""Cell labelling shared by the quantization contrasts: column names, the quantization label, the method labeler.

A quantized run's ``quantization`` label is ``<scheme>__<algorithm>__<calibration>``
(``split_quantization_label``). The Q0 analysis keys cells by scheme (``weights``); the
calibration analysis also pools per-model algorithms into methods (``MethodLabeler``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from energy_ie_llm.aggregation.schema import (
    F1_COLUMN,
    FORMAT_COLUMN,
    QUANTIZATION_COLUMN,
    TASK_COLUMN,
)
from energy_ie_llm.analysis.paired_contrast import CellLabeler, CellTable
from energy_ie_llm.analysis.quantization.schema import METRIC_COLUMN

KV_COLUMN = "kv_cache_format"
TP_COLUMN = "tensor_parallel_size"
WEIGHTS_COLUMN = "weights"
ALGORITHM_COLUMN = "algorithm"
METHOD_COLUMN = "method"
CALIBRATION_COLUMN = "calibration"
LABEL_PARTS = (WEIGHTS_COLUMN, ALGORITHM_COLUMN, CALIBRATION_COLUMN)
# ``MethodLabeler.calibration_data`` value meaning "the row's own task" (task-matched calibration).
TASK_MATCHED = "task"


def split_quantization_label(frame: pd.DataFrame) -> pd.DataFrame:
    """``weights``, ``algorithm`` and ``calibration`` of every row, aligned on its index."""
    parts = frame[QUANTIZATION_COLUMN].astype(str).str.split("__", expand=True)
    assert parts.shape[1] == len(LABEL_PARTS), "quantization label must be <scheme>__<algorithm>__<calibration>"
    return parts.set_axis(list(LABEL_PARTS), axis=1)


def assert_pinned_format(frame: pd.DataFrame, pinned_format: str) -> None:
    """Every row runs the one output format the study pins."""
    formats = sorted(set(frame[FORMAT_COLUMN].astype(str)) - {pinned_format})
    assert not formats, f"rows with formats {formats}; the study must run {pinned_format!r} only"


def assert_one_label_per_cell(repetitions: pd.DataFrame, key_columns: Sequence[str]) -> None:
    """One quantization label per cell: the cell key must not pool algorithms or calibrations."""
    labels = repetitions.groupby(list(key_columns))[QUANTIZATION_COLUMN].nunique()
    assert (labels == 1).all(), f"cells mixing algorithms/calibrations: {labels[labels > 1].index.tolist()}"


@dataclass(frozen=True)
class MethodLabeler(CellLabeler):
    """One study's rows of the configured schemes, labelled with weights, algorithm and method.

    Rows of other schemes leave the comparison (a study may run schemes the other did not);
    every remaining algorithm must map to a method this side may carry, and every calibration
    label must be the expected one.

    Attributes:
        pinned_format: The one output format both studies run.
        schemes: The compared weight schemes.
        method_of: ``algorithm -> method`` over every configured method.
        allowed: Methods this study may carry (calibrated methods, or the reference method).
        calibration_data: Expected ``<calibration>`` part: ``task`` (= the row's task) or a literal.
    """

    pinned_format: str
    schemes: tuple[str, ...]
    method_of: Mapping[str, str]
    allowed: frozenset[str]
    calibration_data: str

    def __post_init__(self) -> None:
        """Reject empty settings and allowed methods no algorithm maps to."""
        assert self.schemes and self.allowed and self.calibration_data, f"empty labeler setting in {self}"
        assert self.allowed <= set(self.method_of.values()), f"allowed methods {self.allowed} without algorithms"

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Keep the configured schemes; add weights, algorithm and method; check format and calibration."""
        assert_pinned_format(frame, self.pinned_format)
        parts = split_quantization_label(frame)
        keep = parts[WEIGHTS_COLUMN].isin(self.schemes)
        rows, parts = frame[keep], parts[keep]
        assert not rows.empty, f"no rows of the schemes {self.schemes}"
        unknown = sorted(set(parts[ALGORITHM_COLUMN]) - set(self.method_of))
        assert not unknown, f"algorithms not listed under the configured methods: {unknown}"
        methods = parts[ALGORITHM_COLUMN].map(self.method_of)
        assert set(methods) <= self.allowed, f"methods {sorted(set(methods) - self.allowed)} not allowed on this side"
        self.check_calibration(rows, parts[CALIBRATION_COLUMN])
        return rows.assign(
            **{WEIGHTS_COLUMN: parts[WEIGHTS_COLUMN], ALGORITHM_COLUMN: parts[ALGORITHM_COLUMN], METHOD_COLUMN: methods}
        )

    def check_calibration(self, rows: pd.DataFrame, calibration: pd.Series) -> None:
        """Every calibration label is the row's task (task-matched) or the configured literal."""
        assert_calibration(rows, calibration, self.calibration_data)


def assert_calibration(rows: pd.DataFrame, calibration: pd.Series, expected: str) -> None:
    """Every ``<calibration>`` label is the row's own task (``expected == TASK_MATCHED``) or the literal ``expected``."""
    wanted = rows[TASK_COLUMN].astype(str) if expected == TASK_MATCHED else expected
    mismatched = sorted(set(calibration[calibration != wanted]))
    assert not mismatched, f"calibration labels {mismatched} differ from the expected {expected!r}"


def method_of(methods: Sequence[tuple[str, Sequence[str]]]) -> dict[str, str]:
    """``algorithm -> method`` from ``(method, algorithms)`` pairs; an algorithm under two methods fails."""
    pairs = [(algorithm, method) for method, algorithms in methods for algorithm in algorithms]
    mapping = dict(pairs)
    assert len(mapping) == len(pairs), f"an algorithm is listed under two methods: {methods}"
    return mapping


def contrast_summary(table: pd.DataFrame, cells: CellTable, family: Sequence[str]) -> str:
    """The compute log's summary: rows, computed family sizes, F1 repetition share and draw shape."""
    families = table.groupby(list(family))[["family_computed", "family_size", "alpha_interval"]].first()
    f1 = table[table[METRIC_COLUMN] == F1_COLUMN]
    return "\n".join((
        f"{len(table)} contrast rows ({len(cells.draws)} cells, n_boot={cells.n_boot})",
        f"computed / designed intervals and per-interval alpha per family:\n{families.to_string()}",
        f"F1 repetition share of SE^2: median {f1['repetition_share'].median():.4f}, "
        f"max {f1['repetition_share'].max():.4f}; repetition SD max {f1[['sd_rep_num', 'sd_rep_ref']].max().max():.3f} pp",
        f"F1 draw shape: |skew| max {f1['draw_skew'].abs().max():.3f}, normal-vs-percentile gap "
        f"median {f1['normal_percentile_gap'].median():.3f} max {f1['normal_percentile_gap'].max():.3f} pp",
    ))
