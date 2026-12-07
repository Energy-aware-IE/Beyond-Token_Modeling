"""Cross-study cell contrasts of quantized serving cells: pairing, familywise level, the contrast table.

Shared by the Q0 analysis (each scheme against B0's BF16 weights) and the calibration analysis
(each calibrated method against RTN of the same scheme). Both load a ``CellTable`` of two
studies (``paired_contrast.load_cell_table``), define one ``CellContrast`` per row identity of the
table (the ``scheme`` column), pair its numerator and reference cells on ``ContrastDesign.match``
and estimate every metric with its ``CellDifferenceEstimator`` at the family's per-interval level:

    family          every interval of one ``ContrastDesign.family`` group (e.g. one (task, model)):
                    designed size = matched cells the compared studies ran in it x contrasts x
                    metrics (``designed_family_sizes``); a contrast skipped for missing
                    repetitions keeps its share of alpha.
    per interval    ``FamilywiseLevel.per_interval(family)``: an ``IntervalLevelAdjustment``
                    (Bonferroni) of the familywise alpha over that family's designed size.
    energy sample   ``EnergySample``: the energy metrics take each cell's repetitions without the
                    runs the shared exclusion policy drops (``energy_ie_llm.analysis.exclusion``,
                    the workflow's ``energy_exclusion``); F1 keeps every repetition.

The output is the long table ``contrasts.tsv``: one row per (match, scheme, metric), read by the
figures through ``schema.wide_contrasts``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.schema import MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.exclusion import ExclusionPolicy
from energy_ie_llm.analysis.paired_contrast import (
    CellDifferenceEstimator,
    CellSamples,
    CellTable,
    IntervalLevelAdjustment,
)
from energy_ie_llm.analysis.quantization.schema import METRIC_COLUMN, SCHEME_COLUMN

# Joins the levels of a composed row identity (e.g. scheme and calibration method).
ROW_LABEL_SEPARATOR = "__"
# Suffixes of the per-side provenance columns (``ContrastDesign.provenance``).
NUM_SUFFIX, REF_SUFFIX = "_num", "_ref"


def row_label(*parts: str) -> str:
    """Row identity composed of several levels, e.g. ``<scheme>__<method>``; no level may contain the separator."""
    assert parts and all(parts), f"empty level in {parts}"
    assert not any(ROW_LABEL_SEPARATOR in part for part in parts), f"a level of {parts} contains {ROW_LABEL_SEPARATOR!r}"
    return ROW_LABEL_SEPARATOR.join(parts)


class CellContrast(ABC):
    """Interface: one row identity of the contrast table and the two cell selections it compares."""

    @property
    @abstractmethod
    def label(self) -> str:
        """Return the row identity (the table's ``scheme`` column, the figures' row/colour level)."""

    @property
    @abstractmethod
    def numerator(self) -> Mapping[str, object]:
        """Return the ``column -> value`` filter selecting the compared cells."""

    @property
    @abstractmethod
    def reference(self) -> Mapping[str, object]:
        """Return the ``column -> value`` filter selecting the reference cells."""

    @property
    def columns(self) -> Mapping[str, str]:
        """Return descriptive columns the table carries after ``scheme`` (none by default)."""
        return {}


@dataclass(frozen=True)
class ContrastDesign:
    """Which columns pair two cells and which group one familywise family.

    Attributes:
        match: Columns a compared cell and its reference cell share (the pairing key).
        family: Columns of one familywise-error family; a subset of ``match``.
        metrics: Compared metric columns, in table order; each needs an estimator.
        provenance: Cell columns whose one value per side the table records as ``<column>_num`` and
            ``<column>_ref`` (e.g. the full quantization label behind a pooled method).
    """

    match: tuple[str, ...]
    family: tuple[str, ...]
    metrics: tuple[str, ...]
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject an empty design, a family outside the match key and repeated metrics."""
        assert self.match and self.family and self.metrics, f"empty contrast design {self}"
        assert set(self.family) <= set(self.match), f"family {self.family} is not part of the match key {self.match}"
        assert {TASK_COLUMN, MODEL_COLUMN} <= set(self.match), "figures need task and model in the match key"
        assert len(set(self.metrics)) == len(self.metrics), f"repeated metrics {self.metrics}"

    def family_size(self, contrasts: Sequence[CellContrast], cells: int) -> int:
        """Designed intervals of a family with ``cells`` matched cells: every cell x contrast x metric.

        A contrast that is skipped (too few repetitions) keeps its share of alpha, which leaves the
        family conservative.
        """
        assert cells >= 1, f"a family needs at least one matched cell, got {cells}"
        return cells * len(contrasts) * len(self.metrics)


@dataclass(frozen=True)
class FamilywiseLevel:
    """Familywise error control of the intervals.

    Attributes:
        familywise_alpha: Nominal probability that any interval of a family misses.
        adjustment: Strategy giving the per-interval miss probability for a family size.
        family_sizes: Designed intervals per family (``ContrastDesign.family`` values -> size).
    """

    familywise_alpha: float
    adjustment: IntervalLevelAdjustment
    family_sizes: Mapping[tuple[str, ...], int]

    def __post_init__(self) -> None:
        """Reject a non-strategy adjustment, an out-of-range level and an empty family."""
        assert isinstance(self.adjustment, IntervalLevelAdjustment), "adjustment is not an IntervalLevelAdjustment"
        assert 0.0 < self.familywise_alpha < 1.0, f"familywise alpha {self.familywise_alpha} outside (0, 1)"
        assert self.family_sizes and min(self.family_sizes.values()) >= 1, f"empty family in {dict(self.family_sizes)}"

    def size(self, family: tuple[str, ...]) -> int:
        """Return the designed size of one family; an undesigned family fails."""
        assert family in self.family_sizes, f"family {family} has no designed size"
        return self.family_sizes[family]

    def per_interval(self, family: tuple[str, ...]) -> float:
        """Return the per-interval miss probability of one family."""
        return self.adjustment.per_interval_alpha(self.familywise_alpha, self.size(family))


@dataclass(frozen=True)
class EnergySample:
    """Which compared metrics are energy metrics, and which runs leave their sample.

    Attributes:
        metrics: Energy metric columns; every other metric keeps all repetitions.
        exclusion: Policy marking the runs that leave the energy sample.
    """

    metrics: tuple[str, ...]
    exclusion: ExclusionPolicy

    def __post_init__(self) -> None:
        """Reject an empty metric set and a policy of the wrong kind."""
        assert self.metrics, "an energy sample needs at least one energy metric"
        assert isinstance(self.exclusion, ExclusionPolicy), "exclusion is not an ExclusionPolicy"

    def rows(self, rows: pd.DataFrame, metric: str) -> pd.DataFrame:
        """Return the repetitions ``metric`` is estimated on: without the excluded runs for an energy metric."""
        return rows[~self.exclusion.excluded(rows)] if metric in self.metrics else rows


def select(frame: pd.DataFrame, selection: Mapping[str, object]) -> pd.DataFrame:
    """Rows matching every ``column -> value`` pair (values compared as strings)."""
    assert selection, "empty selection"
    missing = sorted(set(selection) - set(frame.columns))
    assert not missing, f"selection on columns {missing} the cell table lacks"
    mask = np.logical_and.reduce([frame[col].astype(str) == str(value) for col, value in selection.items()])
    return frame[mask]


@dataclass(frozen=True)
class ContrastPair:
    """One metric of one contrast in one matched group: both cells' samples.

    Attributes:
        match: ``ContrastDesign.match`` column -> value.
        contrast: The compared row identity.
        metric: The compared metric column.
        num: Compared cell's samples.
        ref: Reference cell's samples.
        provenance: ``<column>_num`` / ``<column>_ref`` -> the side's value of each provenance column.
    """

    match: Mapping[str, str]
    contrast: CellContrast
    metric: str
    num: CellSamples
    ref: CellSamples
    provenance: Mapping[str, str]

    def family(self, design: ContrastDesign) -> tuple[str, ...]:
        """Values of ``design.family``: the familywise-error family the interval belongs to."""
        return tuple(self.match[column] for column in design.family)


def side_provenance(rows: pd.DataFrame, columns: Sequence[str], suffix: str) -> dict[str, str]:
    """The one value of every provenance column in one side's rows, keyed ``<column><suffix>``."""
    out = {}
    for column in columns:
        values = rows[column].astype(str).unique()
        assert len(values) == 1, f"cell has {len(values)} values of provenance column {column!r}: {values}"
        out[f"{column}{suffix}"] = str(values[0])
    return out


def designed_family_sizes(
    cells: CellTable, contrasts: Sequence[CellContrast], design: ContrastDesign
) -> Mapping[tuple[str, ...], int]:
    """Designed intervals per family: the matched cells the compared side ran in it x every contrast x metric.

    A matched cell counts when any contrast's compared selection has rows in it, whether or not
    its contrasts can be computed. Every family must have the same count: the captions state one m.
    """
    compared = pd.concat([select(cells.repetitions, contrast.numerator) for contrast in contrasts])
    matched = compared[list(design.match)].drop_duplicates()
    per_family = Counter(tuple(row) for row in matched[list(design.family)].itertuples(index=False))
    assert per_family, "no compared cell of any contrast"
    assert len(set(per_family.values())) == 1, f"families have different cell counts {dict(per_family)}; captions need one family size"
    return MappingProxyType({family: design.family_size(contrasts, n) for family, n in per_family.items()})


def contrast_pairs(
    cells: CellTable,
    contrast: CellContrast,
    estimators: Mapping[str, CellDifferenceEstimator],
    design: ContrastDesign,
    energy: EnergySample,
) -> list[ContrastPair]:
    """Pair one contrast's compared and reference cells per matched group, every metric.

    Pairs where either side has fewer than two finished repetitions are skipped (logged); so is
    one energy metric of a pair whose side keeps fewer than two repetitions after the energy
    sample's exclusion. The family keeps its designed size, so the remaining intervals stay
    conservative.
    """
    match = list(design.match)
    reference = dict(iter(select(cells.repetitions, contrast.reference).groupby(match)))
    pairs: list[ContrastPair] = []
    for key, num in select(cells.repetitions, contrast.numerator).groupby(match):
        ref = reference.get(key)
        if ref is None or len(num) < 2 or len(ref) < 2:
            print(f"{contrast.label} {key}: skipped, {len(num)} vs {0 if ref is None else len(ref)} repetitions")
            continue
        keys = dict(zip(match, (str(value) for value in key), strict=True))
        provenance = side_provenance(num, design.provenance, NUM_SUFFIX) | side_provenance(ref, design.provenance, REF_SUFFIX)
        for metric in design.metrics:
            # Energy metrics drop the excluded runs; F1 keeps every repetition.
            num_rows, ref_rows = energy.rows(num, metric), energy.rows(ref, metric)
            if len(num_rows) < 2 or len(ref_rows) < 2:
                print(f"{contrast.label} {key} {metric}: skipped, {len(num_rows)} vs {len(ref_rows)} kept repetitions")
                continue
            pairs.append(
                ContrastPair(
                    keys, contrast, metric,
                    cells.samples(num_rows, metric, estimators[metric].uses_draws),
                    cells.samples(ref_rows, metric, estimators[metric].uses_draws),
                    provenance,
                )
            )
    return pairs


@dataclass(frozen=True)
class DifferenceStats:
    """The numbers of one contrast-table row: a difference, its interval and its provenance.

    Attributes:
        metric: Compared metric column.
        unit: Reporting unit of estimate and interval.
        estimate, ci_low, ci_high: Difference and its interval at ``alpha_interval``.
        p_value: Two-sided p-value of "the difference is 0" from the interval's t reference (NaN when the
            estimator reports none).
        se, dof: Standard error (reporting unit; 100 x the log-scale SE for a % ratio) and its t df (NaN when
            not reported); a TOST or power column reads them.
        repetition_share: Repetition share of the difference variance, ``V_rep / (V_draws + V_rep)``
            (inside the interval for ``PropagatedVarianceEstimator``; NaN for repetition-only intervals).
        sd_rep_num, sd_rep_ref: Repetition SD of both cells in the reporting unit (draw-based
            intervals; NaN otherwise).
        draw_skew: Skewness of the paired draw differences (draw-based intervals; NaN otherwise).
        normal_percentile_gap: Largest gap between normal and percentile bounds of the draw
            differences at the per-interval level, reporting unit (draw-based; NaN otherwise).
        interval: Interval method.
        adjustment: Familywise strategy.
        family_size: Designed intervals per family.
        family_computed: Intervals actually computed in the family.
        alpha_familywise: Nominal familywise miss probability.
        alpha_interval: Per-interval miss probability.
        mean_num, mean_ref: Repetition means of the compared and the reference cell.
        n_num, n_ref: Repetitions of both cells.
        n_boot: Bootstrap draws (0 for repetition-only intervals).
    """

    metric: str
    unit: str
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    se: float
    dof: float
    repetition_share: float
    sd_rep_num: float
    sd_rep_ref: float
    draw_skew: float
    normal_percentile_gap: float
    interval: str
    adjustment: str
    family_size: int
    family_computed: int
    alpha_familywise: float
    alpha_interval: float
    mean_num: float
    mean_ref: float
    n_num: int
    n_ref: int
    n_boot: int


def repetition_sd(samples: CellSamples, estimator: CellDifferenceEstimator) -> float:
    """Repetition SD in the reporting unit for draw-based estimators (their ``scale``); NaN otherwise."""
    scale = getattr(estimator, "scale", None)
    if not estimator.uses_draws or scale is None:
        return float("nan")
    return float(scale) * float(samples.repetitions.std(ddof=1))


def optional(value: float | None) -> float:
    """``value``, or NaN where the estimator does not report it."""
    return np.nan if value is None else value


def evaluate_pair(
    pair: ContrastPair,
    estimator: CellDifferenceEstimator,
    level: FamilywiseLevel,
    design: ContrastDesign,
    computed: int,
    n_boot: int,
) -> dict[str, object]:
    """Estimate one pair at the family's per-interval level; return its table row.

    Column order: the match columns, ``scheme``, the contrast's descriptive columns, the per-side
    provenance columns, then the ``DifferenceStats`` fields.
    """
    family = pair.family(design)
    alpha = level.per_interval(family)
    diff = estimator.estimate(pair.num, pair.ref, alpha)
    stats = DifferenceStats(
        metric=pair.metric, unit=estimator.unit, estimate=diff.estimate, ci_low=diff.ci_low, ci_high=diff.ci_high,
        p_value=optional(diff.p_value), se=optional(diff.se), dof=optional(diff.dof),
        repetition_share=optional(diff.repetition_share),
        sd_rep_num=repetition_sd(pair.num, estimator),
        sd_rep_ref=repetition_sd(pair.ref, estimator),
        draw_skew=optional(diff.draw_skew),
        normal_percentile_gap=optional(diff.normal_percentile_gap),
        interval=estimator.name, adjustment=type(level.adjustment).__name__,
        family_size=level.size(family), family_computed=computed,
        alpha_familywise=level.familywise_alpha, alpha_interval=alpha,
        mean_num=float(pair.num.repetitions.mean()), mean_ref=float(pair.ref.repetitions.mean()),
        n_num=pair.num.repetitions.size, n_ref=pair.ref.repetitions.size,
        n_boot=n_boot if estimator.uses_draws else 0,
    )
    parts = (dict(pair.match), {SCHEME_COLUMN: pair.contrast.label}, dict(pair.contrast.columns), dict(pair.provenance), asdict(stats))
    names = [name for part in parts for name in part]
    assert len(set(names)) == len(names), f"contrast-table columns collide: {sorted(n for n in set(names) if names.count(n) > 1)}"
    return {name: value for part in parts for name, value in part.items()}


def contrast_table(
    cells: CellTable,
    contrasts: Sequence[CellContrast],
    estimators: Mapping[str, CellDifferenceEstimator],
    level: FamilywiseLevel,
    design: ContrastDesign,
    energy: EnergySample,
) -> pd.DataFrame:
    """Long table: one row per (match, scheme, metric), intervals at the familywise per-interval level.

    Energy metrics (``energy.metrics``) are estimated on the repetitions the energy sample keeps.
    """
    labels = [contrast.label for contrast in contrasts]
    assert labels and len(set(labels)) == len(labels), f"contrast labels must be distinct and non-empty: {labels}"
    assert set(estimators) == set(design.metrics), f"estimators {sorted(estimators)} != metrics {design.metrics}"
    assert set(energy.metrics) <= set(design.metrics), f"energy metrics {energy.metrics} are not compared metrics {design.metrics}"
    pairs = [pair for contrast in contrasts for pair in contrast_pairs(cells, contrast, estimators, design, energy)]
    assert pairs, "no comparable compared/reference cells"
    computed = Counter(pair.family(design) for pair in pairs)
    oversized = {family: n for family, n in computed.items() if n > level.size(family)}
    assert not oversized, f"families larger than designed: {oversized} vs {dict(level.family_sizes)}"
    rows = [evaluate_pair(p, estimators[p.metric], level, design, computed[p.family(design)], cells.n_boot) for p in pairs]
    table = pd.DataFrame(rows)
    # One point per (task, model, scheme, metric); a second value of another match column would overdraw it.
    duplicated = table.duplicated([TASK_COLUMN, MODEL_COLUMN, SCHEME_COLUMN, METRIC_COLUMN])
    assert not duplicated.any(), f"rows sharing a plot slot: {table[duplicated]}"
    return table
