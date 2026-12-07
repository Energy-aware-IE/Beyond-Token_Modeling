"""Columns, rows and familywise facts of the factor-effect tables (``effects`` and ``interactions``).

Both long tables have one row per (task, model, format, treatment[, reference format], metric):
the effect of one factor level (``treatment``) against the factor's reference level within one
output format, and the format interaction of that effect (``analysis``). The KV-effect analysis
(factor ``kv_cache_format``) and the Q3 format x quantization analysis (factor ``weights``) write
these rows; their figures read them back through ``family_level`` and ``designed_intervals``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energy_ie_llm.aggregation.schema import FORMAT_COLUMN, MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.paired_contrast.caption import single_value as single

REFERENCE_FORMAT_COLUMN = "reference_format"
TREATMENT_COLUMN, REFERENCE_COLUMN = "treatment", "reference"
METRIC_COLUMN = "metric"
# A (task, model) block: the unit of the design; families are cells, blocks, tasks or the whole figure.
BLOCK_COLUMNS = (TASK_COLUMN, MODEL_COLUMN)
# One row identity per table (with the metric): an effect is one treatment level within one format.
EFFECT_KEYS = (TASK_COLUMN, MODEL_COLUMN, FORMAT_COLUMN, TREATMENT_COLUMN)
INTERACTION_KEYS = (TASK_COLUMN, MODEL_COLUMN, FORMAT_COLUMN, REFERENCE_FORMAT_COLUMN, TREATMENT_COLUMN)
# Column stating which question a table answers (its familywise family); the interaction family's label.
FAMILY_LABEL_COLUMN = "family"
INTERACTION_FAMILY = "interaction"
# Target power of the ``mde_80``/``mde_eq_80`` columns (their names carry it).
MDE_POWER = 0.8
# Columns a family may additionally be split by (one family per treatment level and/or per metric),
# recorded comma-joined in the ``family_split`` column.
SPLIT_COLUMNS = (TREATMENT_COLUMN, METRIC_COLUMN)
FAMILY_SPLIT_COLUMN = "family_split"
# Columns of one family per scope value (``analysis.FamilyScope``), as the tables record it.
SCOPE_COLUMNS = {
    "cell": (TASK_COLUMN, MODEL_COLUMN, FORMAT_COLUMN),
    "block": (TASK_COLUMN, MODEL_COLUMN),
    "task": (TASK_COLUMN,),
    "figure": (),
}


@dataclass(frozen=True)
class FamilywiseLevel:
    """Familywise error control of one family of intervals, as read back from a table.

    Attributes:
        familywise_alpha: Nominal probability that any interval of the family misses.
        per_interval_alpha: Miss probability of each interval, from the adjustment.
        adjustment: Name of the interval-level strategy.
        family_size: Designed intervals per family.
        scope: Which cells share a family (``cell``, ``block``, ``task`` or ``figure``).
        split: Columns that further split each scope into one family per value (``SPLIT_COLUMNS``).
    """

    familywise_alpha: float
    per_interval_alpha: float
    adjustment: str
    family_size: int
    scope: str
    split: tuple[str, ...] = ()

    @property
    def scope_phrase(self) -> str:
        """Caption phrase of the scope."""
        return {
            "cell": "within each (task, model, format) cell (its compared levels and two metrics)",
            "block": "within each (task, model)",
            "task": "within each task (its models and shown formats)",
            "figure": "over every cell of the figure",
        }[self.scope] + "".join(f", one family per {column} level" for column in self.split)

    @property
    def key_columns(self) -> tuple[str, ...]:
        """Columns whose values identify one family in a table: the scope's, then the split."""
        return (*SCOPE_COLUMNS[self.scope], *self.split)

    def __post_init__(self) -> None:
        """Reject out-of-range levels, an empty family and an unknown scope."""
        assert 0.0 < self.per_interval_alpha <= self.familywise_alpha < 1.0, (
            f"levels out of range: {self}"
        )
        assert self.family_size >= 1, "empty family"
        assert self.scope in SCOPE_COLUMNS, f"unknown family scope {self.scope!r}"
        assert set(self.split) <= set(SPLIT_COLUMNS), f"unknown family split {self.split}"


@dataclass(frozen=True)
class ContrastRow:
    """One row of the effect table: one treatment level against the reference within one (task, model, format).

    Attributes:
        task, model, format: The cell pair's (task, model) and output format.
        treatment, reference: Compared levels of the factor (``treatment - reference``).
        metric: Compared column (the energy column or ``F1``).
        unit: Reporting unit of estimate and interval (``%`` or ``pp``).
        estimate, ci_low, ci_high: Contrast and its interval at ``alpha_interval``.
        excludes_zero: Whether the interval lies on one side of 0.
        se, dof: Standard error of the contrast and the df of its t reference; for energy ``se`` is
            100 x the log-scale SE (~ % for small changes), for F1 it is in pp.
        p_value: Two-sided per-cell p-value of "the contrast is 0" from the same t reference (energy: on
            the log scale); not adjusted for multiplicity.
        mde_80: Minimum detectable effect at 80 % power of the two-sided test at ``alpha_interval``,
            ``se * (t_{1 - alpha/2} + t_{0.8})`` (central t, observed SE: an approximation): the
            cell's sensitivity, a true change of this size is detected (bold) with 80 % probability.
            A non-bold cell detected no change; its interval bounds what remains compatible.
        mde_eq_80: Smallest equivalence margin at which two one-sided tests at ``alpha_interval``
            would declare equivalence with 80 % power at a true difference of 0,
            ``se * (t_{1 - alpha} + t_{0.9})``: the margin an equivalence claim of this cell needs.
        ci_low_unadj, ci_high_unadj: The same contrast's unadjusted interval at ``alpha_unadj`` (the
            familywise alpha taken per cell, 95 %): the estimand's own uncertainty, for a statement
            about this one cell; the figures read ``ci_low``/``ci_high``.
        repetition_share: Repetition share of the F1 contrast variance (NaN for energy).
        sd_rep_treatment, sd_rep_reference: Repetition SD of F1 in both cells (pp; NaN for energy).
        cv_rep_treatment, cv_rep_reference: Within-configuration CV (SD / mean of the kept repetitions)
            of the metric in both cells; for energy the spread one re-run of a configuration shows.
        draw_skew, normal_percentile_gap: Shape of the paired F1 draw contrast (NaN for energy).
        interval: Interval method.
        family: Which family the row belongs to (the factor's family label, e.g. ``kv``).
        family_scope: Which cells share a family (``cell``, ``block``, ``task`` or ``figure``).
        family_split: Comma-joined columns splitting the scope into one family per value (``treatment``,
            ``metric``; empty for none).
        adjustment, family_size, family_computed: Familywise strategy, designed and computed intervals.
        alpha_familywise, alpha_interval: Nominal familywise and per-interval miss probabilities.
        mean_treatment, mean_reference: Repetition means of both cells (metric unit).
        n_treatment, n_reference: Repetitions entering each cell.
        n_boot: Bootstrap draws behind the F1 interval (0 for energy).
    """

    task: str
    model: str
    format: str
    treatment: str
    reference: str
    metric: str
    unit: str
    estimate: float
    ci_low: float
    ci_high: float
    excludes_zero: bool
    se: float
    dof: float
    p_value: float
    mde_80: float
    mde_eq_80: float
    ci_low_unadj: float
    ci_high_unadj: float
    repetition_share: float
    sd_rep_treatment: float
    sd_rep_reference: float
    cv_rep_treatment: float
    cv_rep_reference: float
    draw_skew: float
    normal_percentile_gap: float
    interval: str
    family: str
    family_scope: str
    family_split: str
    adjustment: str
    family_size: int
    family_computed: int
    alpha_familywise: float
    alpha_interval: float
    alpha_unadj: float
    mean_treatment: float
    mean_reference: float
    n_treatment: int
    n_reference: int
    n_boot: int


@dataclass(frozen=True)
class InteractionRow:
    """One row of the interaction table: the treatment's effect under ``format`` minus under ``reference_format``.

    Attributes:
        task, model, format, reference_format: The two output formats whose effects are compared.
        treatment, reference: Compared factor levels of each effect.
        metric, unit: Compared column and reporting unit.
        estimate, ci_low, ci_high: Interaction contrast (coefficients ``+1, -1, -1, +1`` over the
            cells ``(format, treatment), (format, reference), (reference_format, treatment),
            (reference_format, reference)``) and its interval. In % for energy (the ratio of the two
            energy ratios minus 1), in pp for F1 (difference of the two differences).
        excludes_zero: Whether the interval lies on one side of 0.
        se, dof, p_value, mde_80, mde_eq_80: As in ``ContrastRow`` (energy ``se`` is 100 x the log-scale SE).
        ci_low_unadj, ci_high_unadj: The same contrast's unadjusted interval at ``alpha_unadj`` (the
            familywise alpha taken per cell, 95 %): the estimand's own uncertainty, for a statement
            about this one cell; the figures read ``ci_low``/``ci_high``.
        effect_format, effect_reference_format: The two effects the row compares (treatment against
            reference under ``format`` and under ``reference_format``), for reading, not a further test.
        repetition_share, draw_skew, normal_percentile_gap: As in ``ContrastRow`` (NaN for energy).
        interval, family, family_scope, family_split, adjustment, family_size, family_computed, alpha_familywise,
            alpha_interval: As in ``ContrastRow``; ``family`` is ``interaction``.
        n_min: Fewest repetitions over the four cells.
        n_boot: Bootstrap draws behind the F1 interval (0 for energy).
    """

    task: str
    model: str
    format: str
    reference_format: str
    treatment: str
    reference: str
    metric: str
    unit: str
    estimate: float
    ci_low: float
    ci_high: float
    excludes_zero: bool
    se: float
    dof: float
    p_value: float
    mde_80: float
    mde_eq_80: float
    ci_low_unadj: float
    ci_high_unadj: float
    effect_format: float
    effect_reference_format: float
    repetition_share: float
    draw_skew: float
    normal_percentile_gap: float
    interval: str
    family: str
    family_scope: str
    family_split: str
    adjustment: str
    family_size: int
    family_computed: int
    alpha_familywise: float
    alpha_interval: float
    alpha_unadj: float
    n_min: int
    n_boot: int


def split_columns(value: object) -> tuple[str, ...]:
    """The ``family_split`` column's value as a tuple (empty string or NaN: no split)."""
    text = "" if pd.isna(value) else str(value)
    return tuple(part for part in text.split(",") if part)


def family_level(table: pd.DataFrame) -> FamilywiseLevel:
    """The one familywise level a long table was computed at."""
    return FamilywiseLevel(
        float(single(table, "alpha_familywise")),
        float(single(table, "alpha_interval")),
        str(single(table, "adjustment")),
        int(single(table, "family_size")),
        str(single(table, "family_scope")),
        split_columns(single(table.fillna({FAMILY_SPLIT_COLUMN: ""}), FAMILY_SPLIT_COLUMN)),
    )


def designed_intervals(table: pd.DataFrame) -> int:
    """Designed intervals of a long table: its family size summed over its distinct families."""
    if table.empty:
        return 0
    level = family_level(table)
    columns = list(level.key_columns)
    families = table.drop_duplicates(columns) if columns else table.iloc[:1]
    return int(families["family_size"].sum())
