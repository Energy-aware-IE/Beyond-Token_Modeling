"""Typed view of the format x quantization tables (``effects.tsv``, ``interactions.tsv``) for the figures.

Both long tables come from ``factor_effect.FormatEffectAnalysis`` with the factor ``weights``: one
row per (task, model, format, treatment = scheme[, reference format], metric). The figures draw one
metric at a time (``QuantFormatTables.rows``), in the configured level orders (``QuantFormatLevels``),
and state the facts of that metric's intervals (``MetricFacts``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd

from energy_ie_llm.aggregation.schema import F1_COLUMN, FORMAT_COLUMN, MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.factor_effect import (
    EFFECT_KEYS,
    INTERACTION_KEYS,
    METRIC_COLUMN,
    REFERENCE_FORMAT_COLUMN,
    FamilywiseLevel,
    designed_intervals,
    family_level,
)
from energy_ie_llm.analysis.factor_effect.schema import REFERENCE_COLUMN, TREATMENT_COLUMN
from energy_ie_llm.analysis.paired_contrast.caption import single_value as single
from energy_ie_llm.analysis.pareto.plotting import ordered_levels
from energy_ie_llm.analysis.quant_format.inference import (
    DETECTION_COLUMNS,
    EQUIVALENCE_COLUMNS,
    PROTECTION_COLUMNS,
    assert_annotated,
)

# Level-order keys of the figure config (``orders``): the schemes are the ``treatment`` levels.
SCHEME_ORDER_KEY = "scheme"
ORDER_KEYS = (TASK_COLUMN, MODEL_COLUMN, FORMAT_COLUMN, SCHEME_ORDER_KEY)


class Metric(StrEnum):
    """Which metric a figure draws: the energy column of the tables or F1."""

    ENERGY = "energy"
    F1 = "F1"


@dataclass(frozen=True)
class QuantFormatTables:
    """Both long tables of the analysis.

    Attributes:
        effects: Long effect table (each scheme against BF16 within one format).
        interactions: Long interaction table (each scheme's effect under a format minus under the
            reference format).
        energy_metric: Energy column the tables report (``metric`` value of the energy rows).
    """

    effects: pd.DataFrame
    interactions: pd.DataFrame
    energy_metric: str

    def __post_init__(self) -> None:
        """Both tables hold rows of the same two metrics, each key once per metric, and the panel statement columns."""
        assert not self.effects.empty and not self.interactions.empty, "the figures need both tables"
        for table in (self.effects, self.interactions):
            assert_annotated(table, (*DETECTION_COLUMNS, *EQUIVALENCE_COLUMNS))
        assert_annotated(self.interactions, PROTECTION_COLUMNS)
        for table, keys in ((self.effects, EFFECT_KEYS), (self.interactions, INTERACTION_KEYS)):
            assert set(table[METRIC_COLUMN].astype(str)) == {self.energy_metric, F1_COLUMN}, (
                f"tables must report {self.energy_metric} and {F1_COLUMN}"
            )
            assert not table.duplicated([*keys, METRIC_COLUMN]).any(), f"a ({', '.join(keys)}, metric) appears twice"

    @classmethod
    def read(cls, effects: pd.DataFrame, interactions: pd.DataFrame) -> QuantFormatTables:
        """Build from the two long tables; the energy metric is the one that is not F1."""
        energy = set(effects[METRIC_COLUMN].astype(str)) - {F1_COLUMN}
        assert len(energy) == 1, f"expected F1 and one energy metric, got {sorted(energy)}"
        return cls(effects, interactions, energy.pop())

    def column(self, metric: Metric) -> str:
        """The ``metric`` value of a metric's rows."""
        return self.energy_metric if metric is Metric.ENERGY else F1_COLUMN

    def rows(self, table: pd.DataFrame, metric: Metric) -> pd.DataFrame:
        """One metric's rows of a long table."""
        return table[table[METRIC_COLUMN].astype(str) == self.column(metric)]


@dataclass(frozen=True)
class QuantFormatLevels:
    """Ordered levels of the tables.

    Attributes:
        tasks, models, formats, schemes: Levels present in the effect table, in the configured order.
        reference_format: The format the interaction rows compare against.
        reference: The reference weight level (BF16).
    """

    tasks: tuple[str, ...]
    models: tuple[str, ...]
    formats: tuple[str, ...]
    schemes: tuple[str, ...]
    reference_format: str
    reference: str

    def __post_init__(self) -> None:
        """Reject empty levels or a reference format that is not a level."""
        assert self.tasks and self.models and self.formats and self.schemes, "empty level"
        assert self.reference_format in self.formats, (
            f"reference format {self.reference_format!r} not in {self.formats}"
        )
        assert len(self.formats) > 1, "an interaction needs a second format"

    @classmethod
    def build(cls, tables: QuantFormatTables, orders: Mapping[str, Sequence[str]]) -> QuantFormatLevels:
        """Levels present in the effect table in the configured order; every level must be configured."""
        effects = tables.effects
        missing = sorted(set(ORDER_KEYS) - set(orders))
        assert not missing, f"orders lack {missing}"
        columns = {TASK_COLUMN: TASK_COLUMN, MODEL_COLUMN: MODEL_COLUMN, FORMAT_COLUMN: FORMAT_COLUMN,
                   SCHEME_ORDER_KEY: TREATMENT_COLUMN}
        for key, column in columns.items():
            unknown = sorted(set(effects[column].astype(str)) - set(orders[key]))
            assert not unknown, f"{key} values without a configured order: {unknown}"
        tasks, models, formats, schemes = (ordered_levels(effects[columns[key]], orders[key]) for key in ORDER_KEYS)
        return cls(
            tasks, models, formats, schemes,
            str(single(tables.interactions, REFERENCE_FORMAT_COLUMN)),
            str(single(effects, REFERENCE_COLUMN)),
        )

    @property
    def interaction_formats(self) -> tuple[str, ...]:
        """Formats compared against the reference format, in order."""
        return tuple(f for f in self.formats if f != self.reference_format)


@dataclass(frozen=True)
class MetricFacts:
    """What a caption states about one metric's intervals.

    Attributes:
        unit: Reporting unit of both tables' rows of the metric.
        effect, interaction: Familywise levels of the two questions (each family spans both metrics).
        n_boot: Bootstrap draws behind the F1 intervals.
        min_repetitions, max_repetitions: Range of repetitions per compared cell of the metric.
        n_skipped: Intervals of this metric not computed in both families (an energy cell below the floor).
        max_repetition_share: Largest repetition share of an F1 contrast's variance (NaN for energy).
        effect_mde_median, interaction_mde_median: Median smallest change detected at 80 % power
            (the ``mde_80`` columns) of the metric's effect and interaction contrasts.
    """

    unit: str
    effect: FamilywiseLevel
    interaction: FamilywiseLevel
    n_boot: int
    min_repetitions: int
    max_repetitions: int
    n_skipped: int
    max_repetition_share: float
    effect_mde_median: float
    interaction_mde_median: float

    @property
    def repetitions_text(self) -> str:
        """Repetitions per cell for a caption: one number, or the range."""
        if self.min_repetitions == self.max_repetitions:
            return str(self.min_repetitions)
        return f"{self.min_repetitions}–{self.max_repetitions}"

    @classmethod
    def from_tables(cls, tables: QuantFormatTables, metric: Metric) -> MetricFacts:
        """Read the facts off both long tables; fail when a fact is not unique."""
        effects, interactions = tables.rows(tables.effects, metric), tables.rows(tables.interactions, metric)
        repetitions = sorted({*effects["n_treatment"].astype(int), *effects["n_reference"].astype(int)})
        # Every candidate is designed once per metric, so a metric's designed share is half of each family.
        designed = designed_intervals(tables.effects) + designed_intervals(tables.interactions)
        assert designed % 2 == 0, f"{designed} designed intervals do not split over two metrics"
        shares = pd.concat([effects["repetition_share"], interactions["repetition_share"]])
        return cls(
            unit=str(single(pd.concat([effects, interactions]), "unit")),
            effect=family_level(tables.effects),
            interaction=family_level(tables.interactions),
            n_boot=int(tables.rows(tables.effects, Metric.F1)["n_boot"].max()),
            min_repetitions=repetitions[0],
            max_repetitions=repetitions[-1],
            n_skipped=designed // 2 - len(effects) - len(interactions),
            max_repetition_share=float(shares.max()),
            effect_mde_median=float(effects["mde_80"].median()),
            interaction_mde_median=float(interactions["mde_80"].median()),
        )


__all__ = [
    "ORDER_KEYS",
    "SCHEME_ORDER_KEY",
    "Metric",
    "MetricFacts",
    "QuantFormatLevels",
    "QuantFormatTables",
]
