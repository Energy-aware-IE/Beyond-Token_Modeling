"""Typed view of a quantization contrast table (``contrasts.tsv`` of rules ``q0_compute``, ``calibration_compute``).

The long table has one row per (task, model, scheme, metric); ``scheme`` is the compared row's
identity (a quantization scheme, or a scheme x calibration method). The figures read it as one row
per (task, model, scheme) with the energy (``e_*``) and F1 (``f1_*``) estimate and interval
side by side (``wide_contrasts``), plus the facts every caption states (``ContrastFacts``) and the
comparison's wording (``ComparisonWording``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from energy_ie_llm.aggregation.schema import F1_COLUMN, MODEL_COLUMN, TASK_COLUMN
from energy_ie_llm.analysis.energy_norm.columns import ENERGY_NORM_COLUMN
from energy_ie_llm.analysis.paired_contrast import Interval
from energy_ie_llm.analysis.paired_contrast.caption import single_value as single

SCHEME_COLUMN = "scheme"
METRIC_COLUMN = "metric"
KEY_COLUMNS = (TASK_COLUMN, MODEL_COLUMN, SCHEME_COLUMN)
# Long-table columns copied per metric into the wide table, under the prefixes below.
INTERVAL_FIELDS = ("estimate", "ci_low", "ci_high")
ENERGY_PREFIX, F1_PREFIX = "e", "f1"
# Q0 compares the device-corrected energy E_norm (rules/energy_norm.smk), not the raw counter energy.
ENERGY_METRIC = ENERGY_NORM_COLUMN
METRIC_PREFIXES = ((ENERGY_METRIC, ENERGY_PREFIX), (F1_COLUMN, F1_PREFIX))
# The compared metrics, in table order: the one source for the compute scripts and the workflow checks.
QUANTIZATION_METRICS = tuple(metric for metric, _ in METRIC_PREFIXES)
# The interval methods (``interval`` column) the caption sentence describes, per metric.
CAPTIONED_INTERVALS = {ENERGY_METRIC: "log_ratio_welch", F1_COLUMN: "units_bootstrap_se_plus_welch_repetitions_t"}


def assert_metrics(table: pd.DataFrame, metrics: Sequence[str] = QUANTIZATION_METRICS) -> None:
    """The table holds exactly ``metrics`` (an older Q0 table on another energy column fails here)."""
    found = set(table[METRIC_COLUMN])
    assert found == set(metrics), f"contrast table metrics {sorted(found)} != {sorted(metrics)}"


def wide_contrasts(
    table: pd.DataFrame,
    keys: Sequence[str] = KEY_COLUMNS,
    metrics: Sequence[tuple[str, str]] = METRIC_PREFIXES,
) -> pd.DataFrame:
    """One row per ``keys`` with the estimate and interval of every ``(metric, prefix)`` side by side.

    Q0 keys rows by (task, model, scheme) and joins ``energy_norm`` as ``e_*`` with ``F1`` as
    ``f1_*``; another analysis (the B0 KV effect) passes its own keys and metric column names.
    """
    missing = sorted({*keys, METRIC_COLUMN, *INTERVAL_FIELDS} - set(table.columns))
    assert not missing, f"contrast table lacks columns {missing}"
    assert len(metrics) == 2, "a wide table joins exactly two metrics"
    assert_metrics(table, [metric for metric, _ in metrics])
    sides = [
        table[table[METRIC_COLUMN] == metric].set_index(list(keys))[list(INTERVAL_FIELDS)].add_prefix(f"{prefix}_")
        for metric, prefix in metrics
    ]
    assert all(side.index.is_unique for side in sides), f"a ({', '.join(keys)}, metric) appears twice"
    wide = sides[0].join(sides[1], how="outer")
    assert not wide.isna().any().any(), f"a ({', '.join(keys)}) has only one metric"
    return wide.reset_index()


def interval(row: pd.Series, prefix: str) -> Interval:
    """Return one metric's interval of a wide-table row."""
    return Interval(float(row[f"{prefix}_ci_low"]), float(row[f"{prefix}_ci_high"]))


@dataclass(frozen=True)
class ComparisonWording:
    """How captions and titles name the comparison; the defaults are the Q0 wording.

    Attributes:
        subject: What is compared, as a caption's bold lead (lower case; capitalised where it starts one).
        reference: The reference side in full.
        reference_short: The reference side in axis titles and the ΔE unit ("% of <reference_short>").
        item: One compared row (singular; captions pluralise it with "s").
        idle_note: What is known about P_idle across the compared sides (a caption sentence; empty: none).
        note: Further caption sentence on what the rows are (empty: none).
    """

    subject: str = "quantization (Q0)"
    reference: str = "BF16 weights"
    reference_short: str = "BF16"
    item: str = "quantization scheme"
    idle_note: str = (
        "quantization does not move P_idle (per-GPU medians 126.2–126.7 W for every scheme, 126.4 W for BF16)."
    )
    note: str = ""

    def __post_init__(self) -> None:
        """Reject empty names (the notes may be empty)."""
        assert all((self.subject, self.reference, self.reference_short, self.item)), f"empty wording in {self}"

    @property
    def lead(self) -> str:
        """The subject capitalised, for the start of a caption."""
        return self.subject[0].upper() + self.subject[1:]


@dataclass(frozen=True)
class ContrastFacts:
    """What every caption states about the contrast table.

    Attributes:
        energy_unit: Reporting unit of the energy contrast (``%``).
        f1_unit: Reporting unit of the F1 contrast (``pp``).
        familywise_level: Nominal familywise coverage in percent (e.g. 95).
        interval_level: Per-interval coverage in percent (e.g. 99.5 for m = 10 at 95 %).
        adjustment: Familywise strategy name.
        family_size: Designed intervals per familywise family (one (task, model)).
        n_boot: Bootstrap draws behind the F1 intervals.
        max_repetition_share: Largest repetition share of an F1 difference's variance.
        max_sd_rep: Largest repetition SD of F1 (pp) over both cells of every contrast.
        min_repetitions, max_repetitions: Range of repetitions per cell.
    """

    energy_unit: str
    f1_unit: str
    familywise_level: float
    interval_level: float
    adjustment: str
    family_size: int
    n_boot: int
    max_repetition_share: float
    max_sd_rep: float
    min_repetitions: int
    max_repetitions: int

    @classmethod
    def from_table(cls, table: pd.DataFrame) -> ContrastFacts:
        """Read the facts off the long contrast table; fail when a fact is not unique."""
        assert_metrics(table)
        # The caption sentence describes these interval methods; another configured estimator needs its own.
        intervals = {metric: str(single(table[table[METRIC_COLUMN] == metric], "interval")) for metric in QUANTIZATION_METRICS}
        assert intervals == CAPTIONED_INTERVALS, f"captions do not describe intervals {intervals}"
        units = {metric: str(single(table[table[METRIC_COLUMN] == metric], "unit")) for metric, _ in METRIC_PREFIXES}
        repetitions = sorted({*table["n_num"].astype(int), *table["n_ref"].astype(int)})
        f1_rows = table[table[METRIC_COLUMN] == F1_COLUMN]
        return cls(
            energy_unit=units[ENERGY_METRIC],
            f1_unit=units[F1_COLUMN],
            familywise_level=100.0 * (1.0 - float(single(table, "alpha_familywise"))),
            interval_level=100.0 * (1.0 - float(single(table, "alpha_interval"))),
            adjustment=str(single(table, "adjustment")),
            family_size=int(single(table, "family_size")),
            n_boot=int(f1_rows["n_boot"].max()),
            max_repetition_share=float(f1_rows["repetition_share"].max()),
            max_sd_rep=float(f1_rows[["sd_rep_num", "sd_rep_ref"]].max().max()),
            min_repetitions=repetitions[0],
            max_repetitions=repetitions[-1],
        )

    def interval_sentence(self, wording: ComparisonWording) -> str:
        """Return the shared caption sentence on the intervals and their familywise adjustment."""
        items = f"{wording.item}s"
        note = f"{wording.note} " if wording.note else ""
        idle = f"{wording.idle_note} " if wording.idle_note else ""
        return note + (
            "ΔE is the change in device-corrected energy E_norm per run (E − P_idle,run·T + P_static_ref·T: the "
            "corrected active-window GPU energy E over the active window T with the run's measured idle power "
            "replaced by P_static_ref, the B0 median-GPU reference; a project construction, not the earlier benchmark's ΔE) in "
            f"{self.energy_unit} of {wording.reference_short} "
            "(Welch-t interval of the difference of mean log energies, back-transformed: ratio of geometric means; "
            f"conditions on the fixed evaluation set; not normalised by output length). ΔF1 is the change in F1 in {self.f1_unit} on the test-set population "
            f"(t interval whose variance adds the bootstrap SE² of the paired document resample, B = {self.n_boot}, "
            f"repetitions averaged, to the Welch variance of the repetition means, Satterthwaite df; repetition SD of "
            f"F1 ≤ {self.max_sd_rep:.2f} {self.f1_unit}, repetitions carry at most {100 * self.max_repetition_share:.0f} % "
            "of a difference's variance, see contrasts.tsv; the document part is i.i.d.-based and too narrow for "
            "MasakhaNER's clustered sentences). Intervals are nominal simultaneous confidence intervals at "
            f"{self.familywise_level:g} % within each (task, model): {self.adjustment} over m = {self.family_size} "
            f"intervals (all {items}, both metrics), each at {self.interval_level:g} %; no level holds across "
            f"(task, model) families, and far-tail coverage is not established (R = {self.min_repetitions}–"
            f"{self.max_repetitions} repetitions; no pre-registered hypothesis). The compared studies ran on different dates "
            "and nodes. E_norm removes the idle-power term of the GPU each run landed on (within cells and between the "
            f"studies' node pools), not the GPU effect through dynamic power; {idle}The remaining study "
            f"offset, assumed to scale all {items} of one study within a (task, model) alike, is covered by no "
            f"interval; it leaves rankings among one study's {items} but can move a comparison against an absolute "
            "threshold."
        )
