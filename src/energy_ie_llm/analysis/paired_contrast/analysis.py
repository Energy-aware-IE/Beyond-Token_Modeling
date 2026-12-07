"""Paired contrasts of one task's configurations: pairing, inference, power, multiplicity.

The cells come from ``energy_ie_llm.analysis.paired_contrast.cells``: run-table repetitions plus
units-only test-set bootstrap draws that share one unit resample across every configuration of
the task, so ``M_A[b] - M_B[b]`` cancels the test-set difficulty both configurations see in draw
``b``. Repetitions enter the difference variance through their Welch part
(``PropagatedVarianceInference``), not through the draws.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.bootstrap.schema import BOOTSTRAP_COLUMN
from energy_ie_llm.analysis.paired_contrast.adjustment import PValueAdjustment
from energy_ie_llm.analysis.paired_contrast.cell_difference import CellSamples
from energy_ie_llm.analysis.paired_contrast.cells import CellTable
from energy_ie_llm.analysis.paired_contrast.inference import PairedInference
from energy_ie_llm.analysis.paired_contrast.power import PowerApproximation
from energy_ie_llm.analysis.paired_contrast.schema import (
    Contrast,
    DifferenceInference,
    PairedSamples,
    PowerEstimate,
)

TASK_COLUMN = "task"


@dataclass(frozen=True)
class TaskDraws:
    """Bootstrap draws and summary of one task, design columns as strings.

    Attributes:
        task: Task name.
        draws: Long draws table (design columns, ``bootstrap_i``, one column per metric).
        summary: Bootstrap summary (design columns, ``metric``, ``estimate``, ...).
        design: Design columns identifying a configuration.
    """

    task: str
    draws: pd.DataFrame
    summary: pd.DataFrame
    design: tuple[str, ...]


def load_task_draws(task: str, draws_path: Path, summary_path: Path) -> TaskDraws:
    """Load one task's bootstrap draws and summary; check both cover the same configurations."""
    summary = pd.read_csv(summary_path, sep="\t")
    metrics = set(summary["metric"].unique())
    draws = pd.read_parquet(draws_path)
    design = tuple(c for c in draws.columns if c not in {BOOTSTRAP_COLUMN, *metrics})
    assert set(design) <= set(summary.columns), f"design columns {design} missing from the summary"
    draws, summary = (
        draws.astype({c: str for c in design}),
        summary.astype({c: str for c in design}),
    )
    assert set(draws[TASK_COLUMN]) == {task} == set(summary[TASK_COLUMN]), (
        f"draws of another task than {task!r}"
    )
    draw_keys = set(draws[list(design)].drop_duplicates().itertuples(index=False))
    summary_keys = set(summary[list(design)].drop_duplicates().itertuples(index=False))
    assert draw_keys == summary_keys, "draws and summary list different configurations"
    return TaskDraws(task, draws, summary, design)


def design_columns(tasks: Sequence[TaskDraws]) -> tuple[str, ...]:
    """Return the design columns every task's draws share (the cell key of a within-study comparison)."""
    designs = {task.design for task in tasks}
    assert len(designs) == 1, f"tasks have different design columns: {designs}"
    return designs.pop()


def config_label(key: Sequence[str], columns: Sequence[str]) -> str:
    """Return the ``column=value`` label of one configuration's cell key."""
    return ", ".join(f"{column}={value}" for column, value in zip(columns, key, strict=True))


def level_samples(cells: CellTable, task: str, factor: str, level: str, scale: float) -> tuple[CellSamples, str]:
    """Return the scaled samples and design label of the one cell of ``task`` at ``factor = level``."""
    assert factor in cells.key_columns, f"{factor!r} is not a cell column: {cells.key_columns}"
    table = cells.repetitions
    rows = table[(table[TASK_COLUMN] == task) & (table[factor] == level)]
    assert not rows.empty, f"{task}: no cell at {factor}={level}"
    raw = cells.samples(rows, cells.metric, with_draws=True)
    label = config_label(cells.cell(rows), cells.key_columns)
    return CellSamples(scale * raw.repetitions, scale * raw.draws), label


def pair(cells: CellTable, task: str, contrast: Contrast, scale: float) -> PairedSamples:
    """Return both cells of one contrast within one task, on the reporting scale."""
    treatment, treatment_label = level_samples(cells, task, contrast.factor, contrast.treatment, scale)
    reference, reference_label = level_samples(cells, task, contrast.factor, contrast.reference, scale)
    return PairedSamples(task, contrast, treatment, reference, treatment_label, reference_label)


@dataclass(frozen=True)
class ContrastResult:
    """Every number reported for one contrast of one task.

    Attributes:
        samples: Both cells of the contrast.
        inference: Intervals and p-values.
        power: Power and minimum detectable effects at the observed SE.
        p_difference_adj: Difference-test p adjusted over the task's contrasts.
        p_noninferiority_adj: Non-inferiority p adjusted over the task's non-inferiority
            contrasts; NaN for a contrast without that question.
        p_tost_adj: TOST p adjusted over the task's contrasts (secondary).
    """

    samples: PairedSamples
    inference: DifferenceInference
    power: PowerEstimate
    p_difference_adj: float
    p_noninferiority_adj: float
    p_tost_adj: float

    def difference_verdict(self, alpha: float) -> str:
        """Return the direction the adjusted two-sided test establishes at ``alpha``."""
        if self.p_difference_adj >= alpha:
            return "no detectable difference"
        return "higher" if self.samples.estimate > 0 else "lower"

    def noninferiority_verdict(self, alpha: float) -> str:
        """Return the adjusted non-inferiority decision at ``alpha`` (``not gated`` without that question)."""
        if not self.samples.contrast.noninferiority:
            return "not gated"
        return "non-inferior" if self.p_noninferiority_adj < alpha else "not shown non-inferior"

    def noninferiority_columns(self) -> dict[str, object]:
        """Return the non-inferiority columns; NaN for a contrast without that question."""
        asked = self.samples.contrast.noninferiority
        return {
            "noninferiority": asked,
            "ni_bound": self.inference.noninferiority_bound if asked else float("nan"),
            "p_noninferiority": self.inference.p_noninferiority if asked else float("nan"),
            "p_noninferiority_adj": self.p_noninferiority_adj,
            "power_noninferiority_at_zero": self.power.noninferiority_at_zero
            if asked
            else float("nan"),
        }

    def row(self, metric: str, margin: float, alpha: float) -> dict[str, object]:
        """Return the flat output row of the contrast."""
        samples, inference = self.samples, self.inference
        treatment, reference = samples.treatment.repetitions, samples.reference.repetitions
        return {
            "task": samples.task,
            "metric": metric,
            "factor": samples.contrast.factor,
            "contrast": samples.contrast.name,
            "treatment": samples.contrast.treatment,
            "reference": samples.contrast.reference,
            "treatment_estimate": samples.treatment_estimate,
            "reference_estimate": samples.reference_estimate,
            "estimate": samples.estimate,
            "estimate_rel_pct": 100.0 * samples.estimate / samples.reference_estimate,
            "draw_mean": float(samples.differences.mean()),
            "se": inference.se,
            "se_units": inference.se_units,
            "dof": inference.dof,
            "rep_var_share": inference.repetition_share,
            "sd_rep_treatment": float(treatment.std(ddof=1)),
            "sd_rep_reference": float(reference.std(ddof=1)),
            "n_rep_treatment": treatment.size,
            "n_rep_reference": reference.size,
            "skew": inference.skew,
            "ci_low": inference.ci.low,
            "ci_high": inference.ci.high,
            "rel_ci_low_pct": inference.relative_ci.low,
            "rel_ci_high_pct": inference.relative_ci.high,
            "p_difference": inference.p_difference,
            "p_difference_adj": self.p_difference_adj,
            "difference_verdict": self.difference_verdict(alpha),
            **self.noninferiority_columns(),
            "noninferiority_verdict": self.noninferiority_verdict(alpha),
            "power_difference_at_margin": self.power.difference_at_margin,
            "power_target": self.power.target,
            "mde_difference": self.power.mde_difference,
            # Secondary: two-sided equivalence (TOST), a function of the 1 - 2 alpha interval.
            "tost_ci_low": inference.tost_ci.low,
            "tost_ci_high": inference.tost_ci.high,
            "p_tost_lower": inference.p_tost_lower,
            "p_tost_upper": inference.p_tost_upper,
            "p_tost": inference.p_tost,
            "p_tost_adj": self.p_tost_adj,
            "power_tost_at_zero": self.power.tost_at_zero,
            "mde_equivalence": self.power.mde_equivalence,
            "margin": margin,
            "alpha": alpha,
            "n_boot": len(samples.differences),
            "treatment_config": samples.treatment_config,
            "reference_config": samples.reference_config,
        }


@dataclass(frozen=True)
class PairedContrastAnalysis:
    """Contrasts of one task's configurations with injected inference, power and adjustment.

    Attributes:
        contrasts: Compared level pairs. Per task, each test is one multiplicity family: the
            difference test and TOST over every contrast, non-inferiority over the contrasts
            that ask it.
        metric: Metric analysed (run-table and draws column, e.g. ``F1``).
        scale: Factor from the draws' unit to the reporting unit (100: F1 fraction -> pp).
        margin: Largest loss counted as negligible (non-inferiority; TOST uses +-margin), in the
            reporting unit.
        alpha: Two-sided level of the interval and the difference test; one-sided level of
            the non-inferiority test and of each TOST half.
        inference: Interval and test strategy.
        power: Power strategy.
        adjustment: Multiplicity strategy applied within the task.
    """

    contrasts: tuple[Contrast, ...]
    metric: str
    scale: float
    margin: float
    alpha: float
    inference: PairedInference
    power: PowerApproximation
    adjustment: PValueAdjustment

    def __post_init__(self) -> None:
        """Reject an empty or repeated contrast list and out-of-range numeric settings."""
        assert self.contrasts, "need at least one contrast"
        assert len({c.name for c in self.contrasts}) == len(self.contrasts), "repeated contrast"
        assert self.scale > 0 and self.margin > 0, "scale and margin must be positive"
        assert 0.0 < self.alpha < 0.5, (
            "alpha must lie in (0, 0.5) for the 1 - 2 alpha TOST interval"
        )

    def run(self, cells: CellTable, task: str) -> pd.DataFrame:
        """Return one row per contrast of ``task``, p-values adjusted within the task per test."""
        assert cells.metric == self.metric, f"cells carry draws of {cells.metric}, not {self.metric}"
        paired = [pair(cells, task, contrast, self.scale) for contrast in self.contrasts]
        inferred = [self.inference.infer(samples, self.alpha, self.margin) for samples in paired]
        p_difference = self.adjustment.adjust(np.array([i.p_difference for i in inferred]))
        p_noninferiority = self.adjusted_noninferiority(inferred)
        p_tost = self.adjustment.adjust(np.array([i.p_tost for i in inferred]))
        results = [
            ContrastResult(
                samples=samples,
                inference=inference,
                power=self.power.power(inference.se, self.margin, self.alpha),
                p_difference_adj=float(p_d),
                p_noninferiority_adj=float(p_ni),
                p_tost_adj=float(p_t),
            )
            for samples, inference, p_d, p_ni, p_t in zip(
                paired, inferred, p_difference, p_noninferiority, p_tost, strict=True
            )
        ]
        return pd.DataFrame([r.row(self.metric, self.margin, self.alpha) for r in results])

    def adjusted_noninferiority(self, inferred: list[DifferenceInference]) -> np.ndarray:
        """Return non-inferiority p adjusted over the contrasts that ask it; NaN for the others."""
        asked = np.array([c.noninferiority for c in self.contrasts])
        adjusted = np.full(len(self.contrasts), np.nan)
        if not asked.any():
            return adjusted
        raw = np.array([i.p_noninferiority for i in inferred])[asked]
        adjusted[asked] = self.adjustment.adjust(raw)
        return adjusted
