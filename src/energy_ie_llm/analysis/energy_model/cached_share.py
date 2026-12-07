"""Which prefix-cache share each window uses for its computed prompt tokens.

The bracketed counter share is exact only when the bracket saw just the window's requests
(``counters_exact``). On short back-to-back language windows (pre-fix MasakhaNER) the next group's
first tokens enter the bracket. Validation on exact windows (2026-11-12, docs/handoff/decisions.md):

* the share is a property of (LLM, task, prompt style, language): constant across all serving
  cells and repetitions of NER (spread 0.0 percentage points), and transferable across client
  protocols; a donor mean from exact windows reproduces exact computed tokens with median error
  0.00-0.08 %, 95th percentile < 0.5 %;
* across languages it does not transfer (median error 7-14 %);
* the in-window share (samples inside the window only) has median error 0.6 %, 95th percentile
  3.3 %, with rare large outliers: used only when no donor exists.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import COUNTERS_EXACT, GROUP, MODEL, PROMPT, TASK

CACHED_SHARE = "cached_share"
CACHED_SHARE_INNER = "cached_share_inner"
CACHED_SHARE_USED = "cached_share_used"
CACHED_SHARE_SOURCE = "cached_share_source"
# Sources, in order of preference.
EXACT, DONOR, INNER, MISSING = "exact", "donor", "inner", "missing"


class CachedShareRule(ABC):
    """Interface: choose the cached share of every window and record where it came from."""

    @abstractmethod
    def resolve(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return the table with ``cached_share_used`` and ``cached_share_source``."""


@dataclass(frozen=True)
class ExactDonorInnerRule(CachedShareRule):
    """Exact bracket share; else the mean exact share of the same key; else the in-window share.

    Attributes:
        keys: Columns that identify windows with the same cached prefix.
    """

    keys: tuple[str, ...] = (MODEL, TASK, PROMPT, GROUP)

    def resolve(self, table: pd.DataFrame) -> pd.DataFrame:
        """Fill the share by source preference; a window with no usable share gets ``missing``."""
        exact = table[COUNTERS_EXACT].astype(bool)
        donors = table[exact].groupby(list(self.keys))[CACHED_SHARE].mean().rename("_donor")
        donor = table.join(donors, on=list(self.keys))["_donor"]
        inner = table[CACHED_SHARE_INNER] if CACHED_SHARE_INNER in table else pd.Series(np.nan, index=table.index)
        # Preference order: exact bracket, donor, in-window share.
        used = table[CACHED_SHARE].where(exact, donor.where(donor.notna(), inner))
        source = np.select(
            [exact.to_numpy(), donor.notna().to_numpy(), inner.notna().to_numpy()],
            [EXACT, DONOR, INNER],
            default=MISSING,
        )
        source = np.where(used.isna(), MISSING, source)
        assert used.dropna().between(0.0, 1.0).all(), "cached share outside [0, 1]"
        return table.assign(**{CACHED_SHARE_USED: used, CACHED_SHARE_SOURCE: source})
