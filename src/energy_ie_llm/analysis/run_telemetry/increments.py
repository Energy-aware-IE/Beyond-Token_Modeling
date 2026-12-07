"""Window arithmetic on counter series: growth inside a window, and safe ratios."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from energy_ie_llm.analysis.run_telemetry.wal import Sample, WalSeries


@dataclass(frozen=True)
class CounterIncrease:
    """Growth of one counter inside a window, with the interval it was measured over.

    A rate must be divided by this interval and not by the gauge window: WAL counters are
    scraped every 5 s, so for runs read from the WAL the gauge window can be 3x longer
    than the interval the counter actually covers.

    Attributes:
        value: Positive growth summed over the window, NaN when unmeasurable.
        seconds: Time between the first and last counter sample used, NaN when unmeasurable.
        n_samples: Counter samples found inside the window.
    """

    value: float = math.nan
    seconds: float = math.nan
    n_samples: int = 0

    def __add__(self, other: CounterIncrease) -> CounterIncrease:
        """Pool two windows, keeping value and measured interval consistent with each other."""
        if math.isnan(self.value):
            return other
        if math.isnan(other.value):
            return self
        return CounterIncrease(
            value=self.value + other.value,
            seconds=self.seconds + other.seconds,
            n_samples=self.n_samples + other.n_samples,
        )

    def per_minute(self) -> float:
        """Return the growth rate per minute over the measured interval."""
        if math.isnan(self.value) or math.isnan(self.seconds) or self.seconds <= 0.0:
            return math.nan
        return self.value / (self.seconds / 60.0)


def counter_increase(series: WalSeries | None, start: datetime, end: datetime) -> CounterIncrease:
    """Return how much a counter grew inside ``[start, end]``.

    Only samples inside the window are compared, so the growth that happened between the
    last pre-window scrape and the first in-window one is not charged to the window — the
    scrape period (1 s CSV, 5 s WAL) would otherwise attribute up to one interval of
    trimmed ramp-up to the steady state. The count is therefore a lower bound. Positive
    deltas are summed so that a counter reset (a restarted engine) contributes only its
    post-reset growth, which is the Prometheus convention.

    Args:
        series: The counter series, or ``None`` when it was never scraped.
        start: Window start.
        end: Window end.

    Returns:
        The increase and the interval it was measured over; both NaN when the counter is
        unavailable or the window holds fewer than two samples of it.
    """
    if series is None:
        return CounterIncrease()
    samples = finite_within(series.samples, start, end)
    if len(samples) < 2:
        # One scrape cannot show growth; reporting zero would look like a measured quiet window.
        return CounterIncrease(n_samples=len(samples))
    deltas = [later.value - earlier.value for earlier, later in zip(samples, samples[1:], strict=False)]
    return CounterIncrease(
        value=float(sum(delta for delta in deltas if delta > 0)),
        seconds=(samples[-1].timestamp - samples[0].timestamp).total_seconds(),
        n_samples=len(samples),
    )


def finite_within(samples: Sequence[Sample], start: datetime, end: datetime) -> list[Sample]:
    """Return the finite samples inside the window."""
    return [sample for sample in samples if start <= sample.timestamp <= end and not math.isnan(sample.value)]


def ratio(numerator: float, denominator: float) -> float:
    """Return the ratio, or NaN when either side is missing or the denominator vanishes."""
    if math.isnan(numerator) or math.isnan(denominator) or denominator <= 0.0:
        return math.nan
    return numerator / denominator
