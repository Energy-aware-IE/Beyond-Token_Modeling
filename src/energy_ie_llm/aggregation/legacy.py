"""Descriptive prompt/repetition aggregation branch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_ie_llm.aggregation.schema import PromptRepetitionSummary
from energy_ie_llm.aggregation.statistics import finite_values, sample_sd


def prompt_repetition_summary(frame: pd.DataFrame, metric: str) -> PromptRepetitionSummary | None:
    """Return the descriptive prompt branch for multi-prompt runs.

    Prompts are averaged within each repetition. ``prompt_sd`` is the average
    within-repetition prompt SD. ``repetition_sd`` is the sample SD across
    prompt-averaged repetitions.

    Args:
        frame: Observations for one logical configuration.
        metric: Metric column to summarize.

    Returns:
        Descriptive branch, or ``None`` for single-prompt configurations.
    """
    if int(frame["prompt_style"].nunique()) <= 1:
        return None
    repetition_values = finite_repetition_prompt_means(frame, metric)
    if repetition_values.size == 0:
        return None
    return PromptRepetitionSummary(
        mean=float(repetition_values.mean()),
        prompt_sd=mean_within_repetition_prompt_sd(frame, metric),
        repetition_sd=sample_sd(repetition_values),
    )


def finite_repetition_prompt_means(frame: pd.DataFrame, metric: str) -> np.ndarray:
    """Return one finite prompt mean per physical repetition."""
    repetition_means = frame.groupby("repetition_index", dropna=False)[metric].mean(numeric_only=True)
    values = repetition_means.to_numpy(dtype=float)
    return finite_values(values)


def mean_within_repetition_prompt_sd(frame: pd.DataFrame, metric: str) -> float:
    """Return the average prompt SD inside physical repetitions.

    Args:
        frame: Observations for one logical configuration.
        metric: Metric column to summarize.

    Returns:
        Average within-repetition prompt SD, or zero when no finite values exist.
    """
    prompt_sds = [
        sample_sd(finite_values(repetition_df[metric].to_numpy(dtype=float)))
        for _, repetition_df in frame.groupby("repetition_index", dropna=False)
    ]
    values = finite_values(prompt_sds)
    if values.size == 0:
        return 0.0
    return float(values.mean())
