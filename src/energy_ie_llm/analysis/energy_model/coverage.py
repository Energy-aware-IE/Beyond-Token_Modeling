"""Coverage of the window table: what each LLM x task has, and checks against the configuration.

Printed and written on every run so a missing serving grid or a wrong client protocol is visible
before any fit (e.g. MasakhaNER/RE measured at one serving cell only).
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    CLIENT_PROTOCOL,
    DECODING,
    FILE_TYPE,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    STUDY,
    TASK,
)

SERVING_CELLS = "serving_cells"


def coverage_table(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per LLM x task: serving cells, formats, cells, windows, studies and client protocols."""
    grouped = windows.groupby([MODEL, TASK])
    return pd.DataFrame(
        {
            SERVING_CELLS: grouped[[MAX_NUM_SEQS, MAX_BATCHED_TOKENS]].apply(lambda part: len(part.drop_duplicates())),
            "formats": grouped[[FILE_TYPE, DECODING]].apply(lambda part: len(part.drop_duplicates())),
            "cells": grouped[CELL].nunique(),
            "windows": grouped.size(),
            "studies": grouped[STUDY].agg(lambda values: ";".join(sorted(set(values)))),
            "client_protocols": grouped[CLIENT_PROTOCOL].agg(lambda values: ";".join(sorted(set(values)))),
        }
    ).reset_index()


def coverage_warnings(table: pd.DataFrame, expected: Mapping[str, int]) -> list[str]:
    """Return one message per LLM x task measured at fewer serving cells than expected for its LLM.

    Args:
        table: ``coverage_table`` output.
        expected: Expected serving cells per LLM, with a ``default`` entry.
    """
    wanted = table[MODEL].map(lambda model: expected.get(model, expected["default"]))
    short = table[table[SERVING_CELLS] < wanted]
    return [
        f"{row[MODEL]} x {row[TASK]}: {row[SERVING_CELLS]} serving cell(s) < {wanted[index]}"
        for index, row in short.iterrows()
    ]


def assert_protocols(windows: pd.DataFrame, declared: dict[str, str]) -> None:
    """Fail when a study's windows carry a client protocol other than the one declared in the config."""
    observed = windows.groupby(STUDY)[CLIENT_PROTOCOL].agg(lambda values: set(values))
    wrong = {study: sorted(values) for study, values in observed.items() if values != {declared[study]}}
    assert not wrong, f"client protocol differs from the configuration: {wrong} (declared {declared})"
