"""Format and decoding-backend contrasts against a reference format, within LLM x task.

For each LLM x task, the mean window energy, time, power and generated tokens per request of every
output format (file type + decoding backend) is compared with the reference format at the same
serving cell. ``elasticity = dlog E / dlog N_out``: how much energy falls per relative cut in output
tokens. Both formats must cover the same request groups (asserted); they may come from different
studies of the same post-fix protocol (e.g. B1 formats against the B0 JSON reference), and means
are taken over all their windows (repetitions, prompt styles, languages).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import (
    DECODING,
    ENERGY_J,
    FILE_TYPE,
    GROUP,
    MODEL,
    N_GEN_TOKENS,
    N_REQUESTS,
    NO_CONSTRAINT,
    POWER_W,
    TASK,
    TIME_S,
)

FORMAT = "format"
OUT_PER_REQUEST = "out_per_request"
MEASURES = (ENERGY_J, TIME_S, POWER_W, OUT_PER_REQUEST)


@dataclass(frozen=True)
class FormatContrast:
    """Reference format of the contrast, written ``<file_type>/<decoding>``."""

    reference: str = f"json/{NO_CONSTRAINT}"

    def table(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return per LLM x task x format the % change of E, T, P and output tokens and the elasticity.

        Args:
            windows: Windows of one serving cell (the caller selects it).

        Returns:
            One row per non-reference format with ``d_<measure>_pct`` and ``elasticity``.
        """
        frame = windows.assign(
            **{
                FORMAT: windows[FILE_TYPE] + "/" + windows[DECODING],
                OUT_PER_REQUEST: windows[N_GEN_TOKENS] / windows[N_REQUESTS],
            }
        )
        # Both formats of a model x task must cover the same request groups (languages).
        groups = frame.groupby([MODEL, TASK, FORMAT])[GROUP].agg(frozenset)
        mismatched = groups.groupby(level=[0, 1]).nunique() > 1
        assert not mismatched.any(), f"formats cover different request groups: {list(mismatched[mismatched].index)}"
        means = frame.groupby([MODEL, TASK, FORMAT])[list(MEASURES)].mean().reset_index()
        reference = means[means[FORMAT] == self.reference].drop(columns=FORMAT)
        assert not reference.empty, f"reference format {self.reference} absent"
        others = means[means[FORMAT] != self.reference]
        joined = others.merge(reference, on=[MODEL, TASK], suffixes=("", "_ref"))
        assert len(joined) == len(others), "a model x task has formats but no reference format"
        # Percent change against the reference, and the log-log slope of energy on output tokens.
        for measure in MEASURES:
            joined[f"d_{measure}_pct"] = 100 * (joined[measure] / joined[f"{measure}_ref"] - 1)
        token_ratio = np.log(joined[OUT_PER_REQUEST] / joined[f"{OUT_PER_REQUEST}_ref"])
        joined["elasticity"] = np.log(joined[ENERGY_J] / joined[f"{ENERGY_J}_ref"]) / token_ratio.where(token_ratio != 0)
        keep = [MODEL, TASK, FORMAT, *(f"d_{measure}_pct" for measure in MEASURES), "elasticity"]
        return joined[keep].sort_values([TASK, FORMAT, MODEL]).reset_index(drop=True)
