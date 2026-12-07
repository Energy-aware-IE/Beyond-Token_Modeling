"""Effect of one factor per output format and its format interaction: per (task, model, format) contrasts.

Every (task, model, format) cell exists at every compared level of one factor (the KV-cache
format in B0, the weight scheme in Q3 against B0's BF16 weights), so the factor's effect is the
contrast ``treatment - reference`` within each output format, on the same test set and the same
serving point. Two metrics, one ``LinearContrastEstimator`` each (``paired_contrast``):

    energy  repetitions of the configured energy column (``energy_norm`` by default) after the
            energy-anomaly exclusion; ``LogLinearWelchEstimator`` gives the ratio of geometric
            means in % with a Welch-t interval (the rule of the Q0 energy contrast).
    F1      every repetition plus the paired units-only bootstrap draws;
            ``PropagatedLinearEstimator`` gives the difference in pp by the shared paired-F1 rule.

The format interaction asks whether a treatment's effect depends on the output format: for every
format but the reference, the contrast ``(t, f) - (ref, f) - (t, ref_f) + (ref, ref_f)`` with
coefficients ``+1, -1, -1, +1`` over four cells, on the same two rules (a ratio of the two
energy ratios in %, a difference of the two F1 differences in pp). An analysis of a single
format has no interactions.

Familywise error: one family per question and per ``FamilyScope``: a (task, model, format) cell,
a (task, model) block, a task (its models x formats) or the whole figure (every cell), optionally
split further into one family per treatment level and/or per metric (``family_split``, e.g. per
task, scheme and metric: the models of one task). The effect
family holds every treatment x format x both metrics of its scope; the interaction family every
treatment x non-reference format x both metrics. The configured ``IntervalLevelAdjustment``
(Bonferroni by default) turns the familywise alpha into the per-interval level; a contrast skipped
for too few kept energy repetitions keeps its share of alpha (the family stays conservative).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from typing import Any

import pandas as pd

from energy_ie_llm.aggregation.schema import F1_COLUMN, FORMAT_COLUMN, MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.exclusion import ExclusionPolicy
from energy_ie_llm.analysis.factor_effect.schema import (
    BLOCK_COLUMNS,
    INTERACTION_FAMILY,
    MDE_POWER,
    METRIC_COLUMN,
    SCOPE_COLUMNS,
    SPLIT_COLUMNS,
    TREATMENT_COLUMN,
    ContrastRow,
    InteractionRow,
    family_level,
)
from energy_ie_llm.analysis.paired_contrast import (
    CellDifference,
    CellSamples,
    CellTable,
    IntervalLevelAdjustment,
    LinearContrastEstimator,
    PowerApproximation,
    StudentPowerApproximation,
)

# Coefficients of the effect contrast (treatment, reference) and of the interaction
# ((format, treatment), (format, reference), (reference format, treatment), (reference format, reference)).
EFFECT_COEFFICIENTS = (1.0, -1.0)
INTERACTION_COEFFICIENTS = (1.0, -1.0, -1.0, 1.0)
# Metric key of the energy estimator in the configured estimators mapping.
ENERGY_KEY = "energy"


class FamilyScope(StrEnum):
    """Which cells share one familywise-error family (per question)."""

    CELL = "cell"  # one (task, model, format): its treatments x metrics
    BLOCK = "block"  # one (task, model): its treatments x formats x metrics
    TASK = "task"  # every model, treatment and format of one task
    FIGURE = "figure"  # every cell of the analysis

    @property
    def columns(self) -> tuple[str, ...]:
        """Columns whose values identify one family (none for the whole figure)."""
        return SCOPE_COLUMNS[self.value]

    def key(self, task: str, model: str, fmt: str) -> tuple[str, ...]:
        """Family key of one contrast (an interaction's format is the one compared with the reference)."""
        values = {TASK_COLUMN: task, MODEL_COLUMN: model, FORMAT_COLUMN: fmt}
        return tuple(values[column] for column in self.columns)


@dataclass(frozen=True)
class FactorContrast:
    """The compared factor: its cell-table column, its treatment levels and its reference level.

    Attributes:
        column: Cell-table column holding the factor's level (e.g. ``kv_cache_format``, ``weights``).
        family: Label of the effect family written to the tables (e.g. ``kv``, ``quantization``).
        treatments: Levels each compared against ``reference``, in table order.
        reference: Level subtracted (e.g. ``bf16`` KV, ``BF16`` weights).
    """

    column: str
    family: str
    treatments: tuple[str, ...]
    reference: str

    def __post_init__(self) -> None:
        """Reject an empty factor, repeated treatments, a level compared with itself, the interaction label."""
        assert self.column and self.family and self.reference, f"empty factor setting in {self}"
        assert self.treatments and len(set(self.treatments)) == len(self.treatments), (
            f"treatments must be distinct and non-empty: {self.treatments}"
        )
        assert self.reference not in self.treatments, f"contrast of {self.reference!r} with itself"
        assert self.family != INTERACTION_FAMILY, f"the effect family cannot be called {INTERACTION_FAMILY!r}"
        assert self.column not in (TASK_COLUMN, MODEL_COLUMN, FORMAT_COLUMN), (
            f"the factor column {self.column!r} is a design column"
        )

    @property
    def levels(self) -> tuple[str, ...]:
        """Every compared level: the treatments, then the reference."""
        return (*self.treatments, self.reference)

    def pair(self, treatment: str) -> tuple[str, str]:
        """``(treatment, reference)``, the order of ``EFFECT_COEFFICIENTS``."""
        assert treatment in self.treatments, f"{treatment!r} is not a treatment of {self.treatments}"
        return (treatment, self.reference)


@dataclass(frozen=True)
class Family:
    """Familywise error control of one question's intervals over one scope.

    Attributes:
        label: Family name written to the tables (the factor's family label or ``interaction``).
        scope: Which cells share a family.
        split: Columns splitting the scope into one family per value (``SPLIT_COLUMNS``).
        familywise_alpha: Nominal probability that any interval of a family misses.
        adjustment: Strategy giving the per-interval miss probability for a family size.
        size: Designed intervals in the family (every contrast of the scope, computable or not).
    """

    label: str
    scope: FamilyScope
    split: tuple[str, ...]
    familywise_alpha: float
    adjustment: IntervalLevelAdjustment
    size: int

    def __post_init__(self) -> None:
        """Reject a non-strategy adjustment, an out-of-range level and an empty family."""
        assert isinstance(self.adjustment, IntervalLevelAdjustment), (
            "adjustment is not an IntervalLevelAdjustment"
        )
        assert 0.0 < self.familywise_alpha < 1.0, (
            f"familywise alpha {self.familywise_alpha} outside (0, 1)"
        )
        assert self.size >= 1, "empty family"

    @property
    def per_interval(self) -> float:
        """Return the per-interval miss probability."""
        return self.adjustment.per_interval_alpha(self.familywise_alpha, self.size)

    def columns(self, computed: int) -> dict[str, object]:
        """Return the family columns of one table row."""
        assert 1 <= computed <= self.size, (
            f"{computed} computed intervals in a family of {self.size}"
        )
        return {
            "family": self.label,
            "family_scope": self.scope.value,
            "family_split": ",".join(self.split),
            "adjustment": type(self.adjustment).__name__,
            "family_size": self.size,
            "family_computed": computed,
            "alpha_familywise": self.familywise_alpha,
            "alpha_interval": self.per_interval,
        }


@dataclass(frozen=True)
class MetricSamples:
    """The samples of every cell of one (task, model) for one metric, after that metric's selection.

    Attributes:
        metric: Column compared.
        estimator: Contrast estimator of the metric.
        cells: ``(format, factor level) -> samples``; a cell with too few kept repetitions is absent.
    """

    metric: str
    estimator: LinearContrastEstimator
    cells: Mapping[tuple[str, str], CellSamples]

    def samples(self, keys: Sequence[tuple[str, str]]) -> list[CellSamples] | None:
        """Return the samples of ``keys`` in order, or None when any cell is absent."""
        if any(key not in self.cells for key in keys):
            return None
        return [self.cells[key] for key in keys]


@dataclass(frozen=True)
class Candidate:
    """One contrast to estimate: its cells (None when a cell was skipped) and where it belongs.

    Attributes:
        task, model: The block.
        format: The format of the effect, or the format compared against the reference format.
        treatment: The factor level compared against the reference level.
        metric: The metric's samples and estimator.
        cells: The contrast's cells in coefficient order, or None when any was skipped.
    """

    task: str
    model: str
    format: str
    treatment: str
    metric: MetricSamples
    cells: list[CellSamples] | None

    @property
    def computable(self) -> bool:
        """Whether every cell of the contrast has samples."""
        return self.cells is not None


def repetition_cv(cell: CellSamples) -> float:
    """Coefficient of variation of a cell's repetitions (SD / mean), the within-configuration spread."""
    assert cell.repetitions.mean() > 0, "a CV needs a positive mean"
    return float(cell.repetitions.std(ddof=1) / cell.repetitions.mean())


def nan_or(value: float | None) -> float:
    """Return ``value`` or NaN for an estimator that does not report it."""
    return float("nan") if value is None else float(value)


@dataclass(frozen=True)
class FormatEffectAnalysis:
    """Factor effects and their format interactions in every (task, model) of one cell table.

    Attributes:
        cells: Every (task, model, format, factor level) cell at the serving point (``load_cell_table``
            with the key ``cell_key_columns``); its repetitions table is the per-run energy table, so
            it carries the energy column and the anomaly class, and its draws are F1.
        factor: The compared factor (column, treatment levels, reference level).
        formats: Output formats compared, in table order; every (task, model) must hold each at
            every factor level. A single format gives effect contrasts only.
        reference_format: Format the interaction contrasts compare against.
        energy_column: Energy column of the repetitions table (``energy_norm`` or ``energy_corrected``).
        estimators: ``{"energy": estimator, "F1": estimator}``; the energy one must not use draws,
            the F1 one must.
        exclusion: Which runs leave the energy sample (energy-anomaly classes); F1 keeps every run,
            since its draws were bootstrapped over every repetition.
        min_repetitions: Fewest kept energy repetitions of a cell; below it the cell's energy
            contrasts are skipped (logged) and their family keeps its designed size.
        familywise_alpha: Nominal familywise miss probability of both families.
        adjustment: Interval-level strategy of both families.
        family_scope: Which cells share a family (per question): a (task, model, format) cell, a
            (task, model) block, a task, or the whole figure.
        family_split: Columns that split each scope into one family per value: ``treatment`` (one family
            per factor level) and/or ``metric`` (energy and F1 apart); empty keeps both inside one family.
        power: Resolution strategy behind the ``mde_80``/``mde_eq_80`` columns at the family's
            per-interval alpha; its target power must be ``MDE_POWER`` (the column names carry it).
    """

    cells: CellTable
    factor: FactorContrast
    formats: tuple[str, ...]
    reference_format: str
    energy_column: str
    estimators: Mapping[str, LinearContrastEstimator]
    exclusion: ExclusionPolicy
    min_repetitions: int
    familywise_alpha: float
    adjustment: IntervalLevelAdjustment
    family_scope: FamilyScope = FamilyScope.BLOCK
    family_split: tuple[str, ...] = ()
    power: PowerApproximation = field(
        default_factory=lambda: StudentPowerApproximation(MDE_POWER)
    )

    def __post_init__(self) -> None:
        """Check the estimators, the formats, the cell table's key, the repetition floor and the power target."""
        assert math.isclose(self.power.target, MDE_POWER), (
            f"the mde columns are named for {MDE_POWER:.0%} power, the strategy targets {self.power.target}"
        )
        assert set(self.estimators) == {ENERGY_KEY, F1_COLUMN}, (
            f"estimators must be {ENERGY_KEY} and {F1_COLUMN}"
        )
        assert not self.estimators[ENERGY_KEY].uses_draws, (
            "the energy estimator must work on repetitions"
        )
        assert self.estimators[F1_COLUMN].uses_draws, "the F1 estimator must use the paired draws"
        assert len(self.formats) >= 1 and len(set(self.formats)) == len(self.formats), (
            f"formats {self.formats}"
        )
        assert self.reference_format in self.formats, (
            f"reference format {self.reference_format!r} not in {self.formats}"
        )
        assert self.cells.key_columns == self.cell_key_columns, (
            f"cell key {self.cells.key_columns} != {self.cell_key_columns}"
        )
        assert self.cells.metric == F1_COLUMN, "the cell table must carry F1 draws"
        assert self.energy_column in self.cells.repetitions.columns, (
            f"no {self.energy_column!r} column"
        )
        assert self.min_repetitions >= 2, "need at least two repetitions per cell"
        assert isinstance(self.exclusion, ExclusionPolicy), "exclusion is not an ExclusionPolicy"
        assert isinstance(self.family_scope, FamilyScope), "family_scope is not a FamilyScope"
        object.__setattr__(self, "family_split", tuple(str(c) for c in self.family_split))
        assert set(self.family_split) <= set(SPLIT_COLUMNS) and len(set(self.family_split)) == len(self.family_split), (
            f"family_split {self.family_split} must be distinct columns of {SPLIT_COLUMNS}"
        )
        self.assert_complete_design()

    @property
    def cell_key_columns(self) -> tuple[str, ...]:
        """The cell key the analysis expects: the block, the output format and the factor."""
        return (*BLOCK_COLUMNS, FORMAT_COLUMN, self.factor.column)

    @property
    def metrics(self) -> tuple[str, str]:
        """``(energy column, F1)``: the metric names written to the tables."""
        return (self.energy_column, F1_COLUMN)

    @property
    def interaction_formats(self) -> tuple[str, ...]:
        """Formats compared against the reference format (none for a single-format analysis)."""
        return tuple(f for f in self.formats if f != self.reference_format)

    @property
    def repetitions(self) -> pd.DataFrame:
        """The cell table's rows of the analysed formats and factor levels (a cell table may hold more)."""
        table = self.cells.repetitions
        return table[table[FORMAT_COLUMN].isin(self.formats) & table[self.factor.column].isin(self.factor.levels)]

    def assert_complete_design(self) -> None:
        """Every (task, model) must hold every analysed format at every compared factor level."""
        expected = {(f, level) for f in self.formats for level in self.factor.levels}
        for key, rows in self.repetitions.groupby(list(BLOCK_COLUMNS)):
            present = set(
                rows[[FORMAT_COLUMN, self.factor.column]]
                .drop_duplicates()
                .itertuples(index=False, name=None)
            )
            assert present == expected, (
                f"{key}: cells {sorted(present)} != expected {sorted(expected)}"
            )

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the long effect table and the long interaction table (empty for one format)."""
        effect_candidates: list[Candidate] = []
        interaction_candidates: list[Candidate] = []
        for (task, model), rows in self.repetitions.groupby(list(BLOCK_COLUMNS), sort=True):
            samples = [self.metric_samples(rows, metric) for metric in self.metrics]
            effect_candidates += self.effect_candidates(task, model, samples)
            interaction_candidates += self.interaction_candidates(task, model, samples)
        contrasts = self.estimate_all(effect_candidates, self.factor.family, self.effect_row)
        interactions = self.estimate_all(
            interaction_candidates, INTERACTION_FAMILY, self.interaction_row
        )
        assert contrasts, "no contrast computed"
        return pd.DataFrame(contrasts), pd.DataFrame(
            interactions, columns=[f.name for f in fields(InteractionRow)]
        )

    def estimate_all(
        self,
        candidates: Sequence[Candidate],
        label: str,
        row: Callable[[Candidate, Family, int], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Estimate every computable candidate at its family's level; ``row`` builds the table row.

        A family's designed size is every candidate of its scope, computable or not, so a skipped
        contrast keeps its share of alpha.
        """
        if not candidates:
            return []
        designed: dict[tuple[str, ...], int] = {}
        computed: dict[tuple[str, ...], int] = {}
        for candidate in candidates:
            key = self.family_key(candidate)
            designed[key] = designed.get(key, 0) + 1
            computed[key] = computed.get(key, 0) + int(candidate.computable)
        families = {
            key: Family(label, self.family_scope, self.family_split, self.familywise_alpha, self.adjustment, size)
            for key, size in designed.items()
        }
        rows = []
        for candidate in candidates:
            if not candidate.computable:
                continue
            key = self.family_key(candidate)
            rows.append(row(candidate, families[key], computed[key]))
        return rows

    def family_key(self, candidate: Candidate) -> tuple[str, ...]:
        """Family of one contrast: its scope key, then the value of every split column."""
        split = {TREATMENT_COLUMN: candidate.treatment, METRIC_COLUMN: candidate.metric.metric}
        scope = self.family_scope.key(candidate.task, candidate.model, candidate.format)
        return (*scope, *(split[column] for column in self.family_split))

    def metric_samples(self, rows: pd.DataFrame, metric: str) -> MetricSamples:
        """Samples of every cell of one (task, model) for ``metric`` after its run selection.

        Energy keeps the runs the exclusion leaves and drops a cell below the repetition floor
        (logged); F1 keeps every run of every cell, since its draws cover every repetition.
        """
        energy = metric == self.energy_column
        estimator = self.estimators[ENERGY_KEY if energy else F1_COLUMN]
        cells: dict[tuple[str, str], CellSamples] = {}
        for (fmt, level), cell in rows.groupby([FORMAT_COLUMN, self.factor.column]):
            kept = cell[~self.exclusion.excluded(cell)] if energy else cell
            if energy and len(kept) < self.min_repetitions:
                key = cell[list(BLOCK_COLUMNS)].iloc[0].tolist()
                print(
                    f"{key} {fmt} {level}: {metric} skipped, {len(kept)} < {self.min_repetitions} kept repetitions"
                )
                continue
            cells[(str(fmt), str(level))] = self.cells.samples(kept, metric, with_draws=not energy)
        return MetricSamples(metric, estimator, cells)

    def effect_candidates(
        self, task: str, model: str, samples: Sequence[MetricSamples]
    ) -> list[Candidate]:
        """Every (treatment, format, metric) effect contrast of one block, computable or not."""
        return [
            Candidate(
                task, model, fmt, treatment, metric,
                metric.samples([(fmt, level) for level in self.factor.pair(treatment)]),
            )
            for treatment in self.factor.treatments
            for fmt in self.formats
            for metric in samples
        ]

    def interaction_candidates(
        self, task: str, model: str, samples: Sequence[MetricSamples]
    ) -> list[Candidate]:
        """Every (treatment, format vs reference format, metric) interaction of one block, computable or not."""
        return [
            Candidate(
                task, model, fmt, treatment, metric,
                metric.samples(self.interaction_cells(fmt, treatment)),
            )
            for treatment in self.factor.treatments
            for fmt in self.interaction_formats
            for metric in samples
        ]

    def effect_row(self, candidate: Candidate, family: Family, computed: int) -> dict[str, Any]:
        """The effect-table row of one computable effect contrast."""
        assert candidate.cells is not None
        metric, cells = candidate.metric, candidate.cells
        diff = metric.estimator.estimate(cells, EFFECT_COEFFICIENTS, family.per_interval)
        unadjusted = metric.estimator.estimate(cells, EFFECT_COEFFICIENTS, self.familywise_alpha)
        treatment, reference = cells
        return asdict(
            ContrastRow(
                task=candidate.task,
                model=candidate.model,
                format=candidate.format,
                treatment=candidate.treatment,
                reference=self.factor.reference,
                metric=metric.metric,
                unit=metric.estimator.unit,
                **difference_columns(diff, family.per_interval, self.power),
                **unadjusted_columns(unadjusted, self.familywise_alpha),
                sd_rep_treatment=metric.estimator.repetition_sd(treatment),
                sd_rep_reference=metric.estimator.repetition_sd(reference),
                cv_rep_treatment=repetition_cv(treatment),
                cv_rep_reference=repetition_cv(reference),
                interval=metric.estimator.name,
                **family.columns(computed),
                mean_treatment=float(treatment.repetitions.mean()),
                mean_reference=float(reference.repetitions.mean()),
                n_treatment=treatment.repetitions.size,
                n_reference=reference.repetitions.size,
                n_boot=self.cells.n_boot if metric.estimator.uses_draws else 0,
            )
        )

    def interaction_row(
        self, candidate: Candidate, family: Family, computed: int
    ) -> dict[str, Any]:
        """The interaction-table row of one computable interaction."""
        assert candidate.cells is not None
        metric, cells, alpha = candidate.metric, candidate.cells, family.per_interval
        diff = metric.estimator.estimate(cells, INTERACTION_COEFFICIENTS, alpha)
        unadjusted = metric.estimator.estimate(
            cells, INTERACTION_COEFFICIENTS, self.familywise_alpha
        )
        # The two effects the row compares, at the same level (for reading, not a further test).
        effect_format = metric.estimator.estimate(cells[:2], EFFECT_COEFFICIENTS, alpha).estimate
        effect_reference = metric.estimator.estimate(cells[2:], EFFECT_COEFFICIENTS, alpha).estimate
        return asdict(
            InteractionRow(
                task=candidate.task,
                model=candidate.model,
                format=candidate.format,
                reference_format=self.reference_format,
                treatment=candidate.treatment,
                reference=self.factor.reference,
                metric=metric.metric,
                unit=metric.estimator.unit,
                **difference_columns(diff, family.per_interval, self.power),
                **unadjusted_columns(unadjusted, self.familywise_alpha),
                effect_format=effect_format,
                effect_reference_format=effect_reference,
                interval=metric.estimator.name,
                **family.columns(computed),
                n_min=min(cell.repetitions.size for cell in cells),
                n_boot=self.cells.n_boot if metric.estimator.uses_draws else 0,
            )
        )

    def interaction_cells(self, fmt: str, treatment: str) -> tuple[tuple[str, str], ...]:
        """Cell keys of one interaction in the order of ``INTERACTION_COEFFICIENTS``."""
        return tuple(
            (f, level) for f in (fmt, self.reference_format) for level in self.factor.pair(treatment)
        )


def difference_columns(
    diff: CellDifference, alpha: float, power: PowerApproximation
) -> dict[str, object]:
    """Return the estimate, interval, shape, SE, df and resolution columns of one ``CellDifference`` at ``alpha``."""
    assert diff.se is not None and diff.dof is not None, "the estimator must report se and dof"
    assert diff.se >= 0.0, f"invalid standard error {diff.se}"
    return {
        "estimate": diff.estimate,
        "ci_low": diff.ci_low,
        "ci_high": diff.ci_high,
        "excludes_zero": bool(diff.ci_high < 0.0 or diff.ci_low > 0.0),
        "se": diff.se,
        "dof": diff.dof,
        "p_value": nan_or(diff.p_value),
        # A zero SE (cells scored identically on every unit) resolves every effect: nothing to detect.
        "mde_80": 0.0 if diff.se == 0.0 else power.mde_difference(diff.se, alpha, diff.dof),
        "mde_eq_80": 0.0 if diff.se == 0.0 else power.mde_equivalence(diff.se, alpha, diff.dof),
        "repetition_share": nan_or(diff.repetition_share),
        "draw_skew": nan_or(diff.draw_skew),
        "normal_percentile_gap": nan_or(diff.normal_percentile_gap),
    }


def unadjusted_columns(diff: CellDifference, alpha: float) -> dict[str, object]:
    """Return the per-cell (unadjusted, ``1 - alpha``) interval columns of one ``CellDifference``."""
    return {"ci_low_unadj": diff.ci_low, "ci_high_unadj": diff.ci_high, "alpha_unadj": alpha}


def assert_one_cell_per_key(table: pd.DataFrame, keys: Sequence[str]) -> None:
    """One row per key and metric: a second TP value or a pooled cell would overdraw a plot slot."""
    duplicated = table.duplicated([*keys, METRIC_COLUMN])
    assert not duplicated.any(), f"rows sharing a plot slot: {table[duplicated][list(keys)]}"


def family_summary(name: str, table: pd.DataFrame) -> str:
    """One log line: computed intervals per family of one table."""
    if table.empty:
        return f"{name}: no rows"
    level = family_level(table)
    columns = list(level.key_columns)
    computed = table.groupby(columns)["family_computed"].first() if columns else table["family_computed"].iloc[:1]
    split = f" split by {', '.join(level.split)}" if level.split else ""
    return f"{name} ({level.scope}{split}): computed intervals per family {computed.value_counts().to_dict()} of {int(table['family_size'].iloc[0])}"


def summarise(contrasts: pd.DataFrame, interactions: pd.DataFrame) -> str:
    """Return a short log of both tables: rows, computed intervals per family, F1 shape and repetition noise."""
    effect_family = str(contrasts["family"].iloc[0]) if not contrasts.empty else "effect"
    lines = [f"{len(contrasts)} effect-contrast rows, {len(interactions)} interaction rows"]
    lines += [family_summary(effect_family, contrasts), family_summary(INTERACTION_FAMILY, interactions)]
    f1 = contrasts[contrasts[METRIC_COLUMN] == F1_COLUMN]
    lines.append(
        f"F1 repetition share of SE^2: median {f1['repetition_share'].median():.4f}, max {f1['repetition_share'].max():.4f};"
        f" repetition SD max {f1[['sd_rep_treatment', 'sd_rep_reference']].max().max():.3f} pp"
    )
    lines.append(
        f"F1 draw shape: |skew| max {f1['draw_skew'].abs().max():.3f}, normal-vs-percentile gap median"
        f" {f1['normal_percentile_gap'].median():.3f} max {f1['normal_percentile_gap'].max():.3f} pp"
    )
    for name, table in (("effect contrasts", contrasts), ("interactions", interactions)):
        if table.empty:
            continue
        sig = table.groupby(METRIC_COLUMN)["excludes_zero"].mean()
        lines.append(
            f"share of {name} whose interval excludes 0: "
            + ", ".join(f"{m} {s:.2f}" for m, s in sig.items())
        )
    return "\n".join(lines)


def cell_counts(cells: CellTable) -> pd.Series:
    """Repetitions per cell of a cell table (for the log)."""
    return cells.repetitions.groupby(list(cells.key_columns)).size()


def kept_energy_counts(cells: CellTable, exclusion: ExclusionPolicy) -> pd.Series:
    """Kept energy repetitions per cell after the exclusion (for the log)."""
    kept = cells.repetitions[~exclusion.excluded(cells.repetitions)]
    counts = kept.groupby(list(cells.key_columns)).size()
    return counts.reindex(cell_counts(cells).index, fill_value=0)


__all__ = [
    "EFFECT_COEFFICIENTS",
    "ENERGY_KEY",
    "INTERACTION_COEFFICIENTS",
    "Candidate",
    "FactorContrast",
    "Family",
    "FamilyScope",
    "FormatEffectAnalysis",
    "MetricSamples",
    "assert_one_cell_per_key",
    "cell_counts",
    "kept_energy_counts",
    "summarise",
]
