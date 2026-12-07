"""Optimum-serving table: every (max_num_seqs, max_num_batched_tokens) cell against the serving baseline.

A family is one (task, model, KV-cache format) of one study at one pinned output format (B0:
``json__none__none``, BF16 weights). Within a family every grid cell is compared with the
baseline cell (B0: 512 sequences, 16384 batched tokens) on two metrics, by the Q0 estimators:

    ΔE   %  ``LogRatioWelchEstimator`` on the per-run energy table (E_norm by default) after the
            anomaly exclusion: ratio of geometric means, Welch-t on log energy.
    ΔF1  pp the shared paired-F1 rule (``PropagatedVarianceEstimator`` on units-only draws), every
            repetition (the anomaly classes concern the energy window, not the outputs).

Intervals are simultaneous within the family (``IntervalLevelAdjustment`` over
``2 x (cells - 1)`` intervals). Independently, a ``BestSubsetRule`` (Gupta's subset) gives the
confidence set for the lowest-energy cell over every cell of the family, the baseline included, on
the same log energies, and the cell with the lowest geometric mean is marked. A ``VerdictRule`` reads
each cell's intervals: for B0 ``EnergyOnlyVerdictRule`` (serving knobs assumed not to change the
outputs, so ΔF1 is a check, not a gate); Q0's ``MarginVerdictRule`` would gate on F1 first.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.schema import F1_COLUMN, MODEL_COLUMN, REPETITION_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.exclusion import ExclusionPolicy
from energy_ie_llm.analysis.paired_contrast import (
    CellDifference,
    CellDifferenceEstimator,
    CellLabeler,
    CellSamples,
    CellTable,
    Interval,
    IntervalLevelAdjustment,
    LogRatioWelchEstimator,
)
from energy_ie_llm.analysis.serving_optimum.selection import BestSubsetRule, SubsetMembership
from energy_ie_llm.analysis.serving_optimum.verdict import SERVING_VERDICTS, ServingVerdictRule

KV_COLUMN = "kv_cache_format"
SEQS_COLUMN = "max_num_seqs"
TOKENS_COLUMN = "max_num_batched_tokens"
# One family: every grid cell of one (task, model, KV format) shares the baseline and the best set.
FAMILY_COLUMNS = (TASK_COLUMN, MODEL_COLUMN, KV_COLUMN)
GRID_COLUMNS = (SEQS_COLUMN, TOKENS_COLUMN)
CELL_COLUMNS = (*FAMILY_COLUMNS, *GRID_COLUMNS)
# Verdict of the baseline cell itself (it is the reference, not a contrast).
BASELINE_VERDICT = "baseline"


@dataclass(frozen=True)
class PinnedCellLabeler(CellLabeler):
    """Rows of one pinned slice of a study (e.g. JSON output, BF16 weights).

    Attributes:
        pinned: ``column -> value`` every compared row must have (values compared as strings).
    """

    pinned: Mapping[str, object]

    def __post_init__(self) -> None:
        """Reject an empty slice (it would select nothing, or everything)."""
        assert self.pinned, "pinned must name at least one column"

    def label(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the rows of the pinned slice; fail when it is empty."""
        missing = sorted(set(self.pinned) - set(frame.columns))
        assert not missing, f"rows lack pinned columns {missing}"
        mask = np.logical_and.reduce([frame[col].astype(str) == str(value) for col, value in self.pinned.items()])
        selected = frame[mask]
        assert not selected.empty, f"no rows match {dict(self.pinned)}"
        return selected


@dataclass(frozen=True)
class OptimumSettings:
    """Everything one optimum table is computed with.

    Attributes:
        baseline: Grid values of the reference cell, ``{max_num_seqs: ..., max_num_batched_tokens: ...}``.
        energy_column: Per-run energy column (``energy_norm`` or ``energy_corrected``).
        exclusion: Which runs leave the energy sample.
        energy: Estimator of ΔE (repetitions only).
        f1: Estimator of ΔF1 (paired units-only draws).
        familywise_alpha: Nominal probability that any interval of a family misses.
        adjustment: Per-interval level from the family size.
        best_subset: Confidence set for the lowest-energy cell.
        verdict: Reading of a cell's two intervals.
        min_repetitions: Fewest kept energy repetitions a cell needs.
    """

    baseline: Mapping[str, object]
    energy_column: str
    exclusion: ExclusionPolicy
    energy: CellDifferenceEstimator
    f1: CellDifferenceEstimator
    familywise_alpha: float
    adjustment: IntervalLevelAdjustment
    best_subset: BestSubsetRule
    verdict: ServingVerdictRule
    min_repetitions: int

    def __post_init__(self) -> None:
        """Reject a baseline that does not pin the grid, mismatched estimators and bad levels."""
        assert set(self.baseline) == set(GRID_COLUMNS), f"baseline must pin exactly {GRID_COLUMNS}"
        # The best set and the captions read log energy, so ΔE must be the log-scale ratio too.
        assert isinstance(self.energy, LogRatioWelchEstimator), "ΔE must be a LogRatioWelchEstimator (log scale, as the best set)"
        # The verdict margin is in pp, so ΔF1 must be reported in pp.
        assert self.f1.uses_draws and self.f1.unit == "pp", "ΔF1 must use the paired test-set draws and report pp"
        assert 0.0 < self.familywise_alpha < 1.0, f"familywise alpha {self.familywise_alpha} outside (0, 1)"
        assert self.min_repetitions >= 2, "an interval needs two repetitions per cell"

    def baseline_key(self) -> tuple[str, str]:
        """Grid values of the baseline as cell-key strings."""
        return tuple(str(self.baseline[column]) for column in GRID_COLUMNS)

    def per_interval_alpha(self, cells: int) -> float:
        """Per-interval miss probability of a family of ``cells`` grid cells (2 metrics per contrast)."""
        return self.adjustment.per_interval_alpha(self.familywise_alpha, 2 * (cells - 1))


@dataclass(frozen=True)
class OptimumRow:
    """One grid cell of one family (a row of ``cells.tsv``).

    Attributes:
        task, model, kv_cache_format, max_num_seqs, max_num_batched_tokens: The cell.
        baseline: Whether the cell is the family's reference.
        verdict: ``ServingVerdictRule`` reading of the two intervals; ``baseline`` for the reference.
        e_estimate, e_ci_low, e_ci_high: ΔE in ``e_unit`` of the baseline geometric mean (NaN on the baseline).
        f1_estimate, f1_ci_low, f1_ci_high: ΔF1 in ``f1_unit`` (NaN on the baseline).
        e_unit, f1_unit: Reporting units of both contrasts.
        e_interval, f1_interval: Interval methods of both contrasts.
        f1_repetition_share: Repetition share of the ΔF1 variance (NaN on the baseline).
        energy_geomean: Geometric mean of the kept energy repetitions, J.
        energy_sd_log: Repetition SD of log energy (≈ CV), kept runs.
        f1_sd_rep: Repetition SD of F1 (fraction), every run.
        f1_mean: Mean F1 over every repetition (fraction).
        in_best_set: Member of the confidence set for the lowest energy.
        best_set_gap: Log-scale excess over the closest beating threshold; ``<= 0`` for members.
        minimum: Lowest geometric-mean energy of the family.
        n_energy: Kept energy repetitions.
        n_f1: F1 repetitions.
        energy_column: Per-run energy column the cell's energies come from.
        family_size: Intervals of the family.
        alpha_familywise, alpha_interval: Nominal familywise and per-interval miss probabilities.
        best_set_level: ``P*`` of the best set.
        n_boot: Draws behind the F1 intervals.
    """

    task: str
    model: str
    kv_cache_format: str
    max_num_seqs: str
    max_num_batched_tokens: str
    baseline: bool
    verdict: str
    e_estimate: float
    e_ci_low: float
    e_ci_high: float
    f1_estimate: float
    f1_ci_low: float
    f1_ci_high: float
    e_unit: str
    f1_unit: str
    e_interval: str
    f1_interval: str
    f1_repetition_share: float
    energy_geomean: float
    energy_sd_log: float
    f1_sd_rep: float
    f1_mean: float
    in_best_set: bool
    best_set_gap: float
    minimum: bool
    n_energy: int
    n_f1: int
    energy_column: str
    family_size: int
    alpha_familywise: float
    alpha_interval: float
    best_set_level: float
    n_boot: int


def energy_cells(runs: pd.DataFrame, labeler: CellLabeler, settings: OptimumSettings) -> pd.DataFrame:
    """Kept energy repetitions of the pinned slice, with cell columns as strings."""
    missing = sorted({*CELL_COLUMNS, settings.energy_column} - set(runs.columns))
    assert not missing, f"energy table lacks columns {missing}"
    rows = labeler.label(runs)
    # A factor varying inside the pinned slice would pool configurations into one cell.
    duplicated = rows.duplicated([*CELL_COLUMNS, REPETITION_COLUMN])
    assert not duplicated.any(), f"energy runs pooling configurations: {rows[duplicated][list(CELL_COLUMNS)].drop_duplicates()}"
    excluded = settings.exclusion.excluded(rows).to_numpy()
    kept = rows[~excluded]
    assert (kept[settings.energy_column] > 0).all(), "log energy needs positive energies"
    print(f"energy: {len(kept)} of {len(rows)} runs kept by {type(settings.exclusion).__name__}; excluded per cell:")
    print(rows[excluded].groupby(list(CELL_COLUMNS)).size().to_string())
    return kept.astype({column: str for column in CELL_COLUMNS})


@dataclass(frozen=True)
class FamilyCells:
    """Both samples of every grid cell of one family.

    Attributes:
        family: Values of ``FAMILY_COLUMNS``.
        energy: Grid key -> kept energy repetitions.
        f1: Grid key -> F1 repetitions and draws.
    """

    family: tuple[str, ...]
    energy: Mapping[tuple[str, ...], np.ndarray]
    f1: Mapping[tuple[str, ...], CellSamples]


def family_cells(cells: CellTable, energy: pd.DataFrame, energy_column: str) -> list[FamilyCells]:
    """Group both sources into families; their grid cells must agree."""
    assert cells.key_columns == CELL_COLUMNS, f"cell table keyed by {cells.key_columns}, expected {CELL_COLUMNS}"
    energy_groups = dict(iter(energy.groupby(list(FAMILY_COLUMNS))))
    families = []
    for family, rows in cells.repetitions.groupby(list(FAMILY_COLUMNS)):
        assert family in energy_groups, f"{family}: no kept energy runs"
        f1 = {grid: cells.samples(group, F1_COLUMN, True) for grid, group in rows.groupby(list(GRID_COLUMNS))}
        e = {grid: group[energy_column].to_numpy(float) for grid, group in energy_groups[family].groupby(list(GRID_COLUMNS))}
        assert set(e) == set(f1), f"{family}: energy cells {sorted(e)} != F1 cells {sorted(f1)}"
        families.append(FamilyCells(tuple(family), e, f1))
    assert set(energy_groups) == {f.family for f in families}, "energy table has families without F1 cells"
    return families


def family_rows(family: FamilyCells, settings: OptimumSettings, n_boot: int) -> list[OptimumRow]:
    """Rows of one family: contrasts against the baseline, best-set membership and verdicts."""
    base = settings.baseline_key()
    assert base in family.energy, f"{family.family}: no baseline cell {base}"
    short = {grid: v.size for grid, v in family.energy.items() if v.size < settings.min_repetitions}
    assert not short, f"{family.family}: cells below {settings.min_repetitions} kept repetitions: {short}"
    alpha = settings.per_interval_alpha(len(family.energy))
    members = settings.best_subset.select({grid: np.log(v) for grid, v in family.energy.items()})
    return [
        cell_row(family, grid, base, members[grid], alpha, settings, n_boot)
        for grid in sorted(family.energy, key=lambda g: tuple(int(v) for v in g))
    ]


def cell_row(
    family: FamilyCells,
    grid: tuple[str, ...],
    base: tuple[str, ...],
    member: SubsetMembership,
    alpha: float,
    settings: OptimumSettings,
    n_boot: int,
) -> OptimumRow:
    """One row; the baseline carries no contrast and the ``baseline`` verdict."""
    energy, f1 = family.energy[grid], family.f1[grid]
    contrast = None if grid == base else cell_contrast(family, grid, base, alpha, settings)
    task, model, kv = family.family
    return OptimumRow(
        task=task, model=model, kv_cache_format=kv, max_num_seqs=grid[0], max_num_batched_tokens=grid[1],
        baseline=contrast is None, verdict=BASELINE_VERDICT if contrast is None else contrast.verdict,
        **interval_fields("e", None if contrast is None else contrast.energy),
        **interval_fields("f1", None if contrast is None else contrast.f1),
        e_unit=settings.energy.unit, f1_unit=settings.f1.unit,
        e_interval=settings.energy.name, f1_interval=settings.f1.name,
        f1_repetition_share=math.nan if contrast is None or contrast.f1.repetition_share is None
        else contrast.f1.repetition_share,
        energy_geomean=float(np.exp(np.log(energy).mean())), energy_sd_log=float(np.log(energy).std(ddof=1)),
        f1_sd_rep=float(f1.repetitions.std(ddof=1)), f1_mean=float(f1.repetitions.mean()),
        in_best_set=member.in_set, best_set_gap=member.gap, minimum=member.minimum,
        n_energy=int(energy.size), n_f1=int(f1.repetitions.size), energy_column=settings.energy_column,
        family_size=2 * (len(family.energy) - 1), alpha_familywise=settings.familywise_alpha,
        alpha_interval=alpha, best_set_level=settings.best_subset.confidence, n_boot=n_boot,
    )


@dataclass(frozen=True)
class CellContrast:
    """Both intervals of one grid cell against the baseline and their verdict.

    Attributes:
        energy: ΔE with its interval.
        f1: ΔF1 with its interval.
        verdict: ``ServingVerdictRule`` reading of the two intervals.
    """

    energy: CellDifference
    f1: CellDifference
    verdict: str

    def __post_init__(self) -> None:
        """Reject a verdict the rule does not define (it would fail later, in a figure)."""
        assert self.verdict in SERVING_VERDICTS, f"unknown verdict {self.verdict!r}"


def cell_contrast(
    family: FamilyCells, grid: tuple[str, ...], base: tuple[str, ...], alpha: float, settings: OptimumSettings
) -> CellContrast:
    """ΔE and ΔF1 of one grid cell against the baseline at the family's per-interval level."""
    # Energy cells carry repetitions only; F1 cells carry their paired units-only draws too.
    e_num, e_ref = (CellSamples(family.energy[key], np.empty(0)) for key in (grid, base))
    energy = settings.energy.estimate(e_num, e_ref, alpha)
    f1 = settings.f1.estimate(family.f1[grid], family.f1[base], alpha)
    verdict = settings.verdict.verdict(Interval(energy.ci_low, energy.ci_high), Interval(f1.ci_low, f1.ci_high))
    return CellContrast(energy, f1, verdict)


def interval_fields(prefix: str, diff: CellDifference | None) -> dict[str, float]:
    """``<prefix>_estimate``, ``_ci_low``, ``_ci_high`` of a contrast; NaN for the baseline (no contrast)."""
    values = (math.nan,) * 3 if diff is None else (diff.estimate, diff.ci_low, diff.ci_high)
    return dict(zip((f"{prefix}_estimate", f"{prefix}_ci_low", f"{prefix}_ci_high"), values, strict=True))


def optimum_table(cells: CellTable, energy_runs: pd.DataFrame, labeler: CellLabeler, settings: OptimumSettings) -> pd.DataFrame:
    """Every family's rows, one per grid cell.

    Args:
        cells: F1 cell table of the pinned slice (``load_cell_table`` keyed by ``CELL_COLUMNS``).
        energy_runs: Per-run energy table of the same study (rules/energy_norm.smk).
        labeler: The pinned slice, applied to the energy table as to the F1 cells.
        settings: Estimators, levels and rules.
    """
    energy = energy_cells(energy_runs, labeler, settings)
    families = family_cells(cells, energy, settings.energy_column)
    rows = [row for family in families for row in family_rows(family, settings, cells.n_boot)]
    table = pd.DataFrame([asdict(row) for row in rows])
    assert not table.duplicated(list(CELL_COLUMNS)).any(), "a grid cell appears twice"
    assert (table.groupby(list(FAMILY_COLUMNS))["minimum"].sum() >= 1).all(), "a family without a minimum"
    assert table.loc[table["minimum"], "in_best_set"].all(), "the sample minimum must be in the best set"
    return table


def family_summary(table: pd.DataFrame) -> pd.DataFrame:
    """One line per family: best-set size and the minimum's grid cell and ΔE (for the log)."""
    rows = []
    for family, group in table.groupby(list(FAMILY_COLUMNS)):
        best = group[group["minimum"]].iloc[0]
        rows.append({
            **dict(zip(FAMILY_COLUMNS, family, strict=True)),
            "cells": len(group), "best_set": int(group["in_best_set"].sum()),
            "baseline_in_set": bool(group.loc[group["baseline"], "in_best_set"].iloc[0]),
            "minimum": f"{best[SEQS_COLUMN]}/{best[TOKENS_COLUMN]}", "minimum_de": best["e_estimate"],
        })
    return pd.DataFrame(rows)
