"""Caption of a front figure: its title, the study every task's units come from, and the analysis' notes.

An analysis pools sources that may give one task from several studies (BF16 units from a post-fix rerun,
quantized units from a pre-fix pilot), so the caption states, per task, which studies the units come from
and how many units each gives (read from units.tsv, not from the config).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

TASK_FIELD = "task"
STUDY_FIELD = "study"


def task_sources_sentence(units: pd.DataFrame, task_order: Sequence[str], label: Callable[[str], str]) -> str:
    """``Units per task and study: NER: <study> (n), <study> (n); ...`` in ``task_order`` (unlisted tasks last).

    Args:
        units: units.tsv rows (one per unit, with ``task`` and ``study``).
        task_order: Display order of the tasks.
        label: Display label of a task.
    """
    missing = sorted({TASK_FIELD, STUDY_FIELD} - set(units.columns))
    assert not missing, f"units lack columns {missing}"
    assert not units.empty, "no units"
    counts = units.groupby([TASK_FIELD, STUDY_FIELD]).size()
    tasks = [t for t in task_order if t in counts.index.get_level_values(0)]
    tasks += sorted(set(counts.index.get_level_values(0)) - set(tasks))
    parts = [f"{label(task)}: " + ", ".join(f"{study} ({n})" for study, n in counts[task].items()) for task in tasks]
    return "Units per task and study: " + "; ".join(parts) + "."


def front_caption(
    title: str, units: pd.DataFrame, task_order: Sequence[str], label: Callable[[str], str], notes: Sequence[str]
) -> str:
    """Markdown caption: bold title, the task-source sentence, then every configured note."""
    assert all(note.strip() for note in notes), "empty caption note"
    head = f"**{title.strip().rstrip('.')}.** " if title.strip() else ""
    return head + " ".join([task_sources_sentence(units, task_order, label), *(note.strip() for note in notes)]) + "\n"
