"""Typed containers of the paired test-set bootstrap contrasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from energy_ie_llm.analysis.paired_contrast.cell_difference import CellSamples


@dataclass(frozen=True)
class Contrast:
    """One pairwise comparison ``treatment - reference`` of two levels of one factor.

    Attributes:
        factor: Design column holding the compared levels (e.g. ``kv_cache_format``).
        treatment: Level whose metric is the minuend.
        reference: Level whose metric is subtracted.
        noninferiority: Whether the contrast gates on non-inferiority: the treatment must not
            lose more than the margin against the reference (one-sided test of
            ``delta <= -margin``). Off for contrasts that only ask for a direction and size.
    """

    factor: str
    treatment: str
    reference: str
    noninferiority: bool = False

    def __post_init__(self) -> None:
        """Reject a contrast of a level with itself."""
        assert self.treatment != self.reference, f"contrast of {self.treatment!r} with itself"

    @property
    def name(self) -> str:
        """Return the contrast label ``treatment - reference``."""
        return f"{self.treatment} - {self.reference}"


@dataclass(frozen=True)
class PairedSamples:
    """Both cells of one contrast within one task, on the reporting scale.

    Each side holds its per-repetition values (run table) and its units-only bootstrap draws
    ordered by ``bootstrap_i``; draw ``b`` of both sides scores the same document resample
    (``energy_ie_llm.analysis.paired_contrast.cells`` verifies it), so ``differences`` is the
    paired document bootstrap of the difference.

    Attributes:
        task: Task the cells belong to.
        contrast: The compared levels.
        treatment: Treatment cell's repetitions and draws.
        reference: Reference cell's repetitions and draws, draws aligned on ``bootstrap_i``.
        treatment_config: Design label of the treatment configuration (provenance).
        reference_config: Design label of the reference configuration (provenance).
    """

    task: str
    contrast: Contrast
    treatment: CellSamples
    reference: CellSamples
    treatment_config: str
    reference_config: str

    def __post_init__(self) -> None:
        """Fail early on misaligned or non-finite draws and a non-positive reference."""
        for side in (self.treatment, self.reference):
            assert side.draws.ndim == 1 and len(side.draws) > 1, "need at least two draws"
            assert np.isfinite(side.draws).all() and np.isfinite(side.repetitions).all(), "non-finite values"
            assert side.repetitions.size >= 2, "need at least two repetitions per side"
        assert self.treatment.draws.shape == self.reference.draws.shape, "draws are not aligned"
        assert self.reference_estimate > 0, "reference metric must be positive for the relative difference"

    @property
    def treatment_estimate(self) -> float:
        """Return the treatment's plug-in metric (mean over repetitions)."""
        return float(self.treatment.repetitions.mean())

    @property
    def reference_estimate(self) -> float:
        """Return the reference's plug-in metric (mean over repetitions)."""
        return float(self.reference.repetitions.mean())

    @property
    def estimate(self) -> float:
        """Return the plug-in difference ``treatment - reference``."""
        return self.treatment_estimate - self.reference_estimate

    @property
    def differences(self) -> np.ndarray:
        """Return the per-draw paired differences (document part of the variance)."""
        return self.treatment.draws - self.reference.draws


@dataclass(frozen=True)
class Interval:
    """Two-sided interval ``[low, high]``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        """Reject an inverted interval."""
        assert self.low <= self.high, f"inverted interval [{self.low}, {self.high}]"

    def inside(self, margin: float) -> bool:
        """Return whether the interval lies strictly inside ``(-margin, margin)``."""
        return -margin < self.low and self.high < margin

    def excludes_zero(self) -> bool:
        """Return whether the interval lies entirely on one side of 0."""
        return self.high < 0.0 or self.low > 0.0


@dataclass(frozen=True)
class DifferenceInference:
    """Interval, difference test and equivalence test of one contrast.

    Attributes:
        se: Standard error of the difference (documents + repetitions).
        se_units: Document part alone: SD of the paired units-only draw differences.
        dof: Degrees of freedom of the t reference distribution (inf: normal).
        repetition_share: Share of ``se^2`` carried by the repetition means.
        ci: ``1 - alpha`` interval of the difference.
        tost_ci: ``1 - 2 alpha`` interval; TOST at ``alpha`` rejects iff it lies inside the margin.
        relative_ci: ``1 - alpha`` interval of the difference in percent of the reference.
        p_difference: Two-sided p of ``H0: delta = 0``.
        p_tost_lower: One-sided p of ``H0: delta <= -margin``.
        p_tost_upper: One-sided p of ``H0: delta >= margin``.
        skew: Skewness of the difference draws (0 for a normal distribution).
    """

    se: float
    se_units: float
    dof: float
    repetition_share: float
    ci: Interval
    tost_ci: Interval
    relative_ci: Interval
    p_difference: float
    p_tost_lower: float
    p_tost_upper: float
    skew: float

    @property
    def p_tost(self) -> float:
        """Return the TOST p-value: the larger of the two one-sided p-values."""
        return max(self.p_tost_lower, self.p_tost_upper)

    @property
    def noninferiority_bound(self) -> float:
        """Return the one-sided ``1 - alpha`` lower bound of the difference (the ``1 - 2 alpha`` low end)."""
        return self.tost_ci.low

    @property
    def p_noninferiority(self) -> float:
        """Return the one-sided p of ``H0: delta <= -margin`` (the lower half of TOST)."""
        return self.p_tost_lower


@dataclass(frozen=True)
class PowerEstimate:
    """Approximate power of both tests at the observed SE of the difference.

    Attributes:
        tost_at_zero: Probability that TOST declares equivalence when the true difference is 0.
        noninferiority_at_zero: Probability that the non-inferiority test passes when the true
            difference is 0.
        difference_at_margin: Probability that the two-sided test rejects ``delta = 0`` when
            the true difference is one margin.
        target: Power the two resolution limits below are computed for (e.g. 0.8).
        mde_difference: Minimum detectable |delta|: the two-sided test reaches ``target`` power.
        mde_equivalence: Smallest margin at which TOST reaches ``target`` power when delta = 0.
    """

    tost_at_zero: float
    noninferiority_at_zero: float
    difference_at_margin: float
    target: float
    mde_difference: float
    mde_equivalence: float

    def __post_init__(self) -> None:
        """Reject a probability outside [0, 1]."""
        probabilities = (
            self.tost_at_zero,
            self.noninferiority_at_zero,
            self.difference_at_margin,
            self.target,
        )
        for value in probabilities:
            assert 0.0 <= value <= 1.0, f"power {value} outside [0, 1]"
        assert self.mde_difference > 0 and self.mde_equivalence > 0, (
            "resolution limits must be positive"
        )
