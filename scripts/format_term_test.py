"""Does the final energy equation (L4c-a) need a format or grammar term? (RQ2, statement in §5)

The format and backend terms (L5a / L5b) were tested only on the preemption rungs L4a / L4b, not on the final rung.
Here the same level shifts (extra energy per output token of DST / YAML and of a decoding backend, ``LevelShift``) are
added to the final rung, and the paired change of the cell errors against it is reported per evaluation with a 90 %
bootstrap interval over whole LLM x task clusters (as for every model error of the paper).

    uv run python scripts/format_term_test.py --ie-b0 <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --output-dir <data>/energy_model/<date>_format_term
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from format_f0_contrasts import BASELINE, prepared

from energy_ie_llm.analysis.energy_model.cli import ServingReference, evaluations, instantiate_spec
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import Ladder, LevelShift, Rung, rung_named
from energy_ie_llm.analysis.energy_model.report import ladder_results
from energy_ie_llm.env import load_environment

FORMAT_RUNG = "L5a format + backend (H1, H2), on L4a"
DRAWS, SEED = 2000, 0


def extended_rungs(rungs: Sequence[Rung], final: Rung) -> tuple[Rung, Rung]:
    """Return the final rung plus the format shift, and plus format and backend shifts."""
    shifts = [term for term in rung_named(rungs, FORMAT_RUNG).terms if isinstance(term, LevelShift)]
    assert [s.factor for s in shifts] == ["file_type", "decoding"], "expected the format and the backend shift"
    return tuple(dataclasses.replace(final, name=f"{final.name} + {label}", terms=(*final.terms, *terms))
                 for label, terms in (("format", shifts[:1]), ("format + backend", shifts)))


def cluster_change(difference: pd.DataFrame, rng: np.random.Generator) -> dict[str, float]:
    """Mean paired change of the cell error (points) with its 90 % LLM x task cluster bootstrap interval."""
    clusters = [part["d"].to_numpy() for _, part in difference.groupby(["model", "task"])]
    draws = [np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))]).mean() for _ in range(DRAWS)]
    low, high = np.percentile(draws, [5, 95])
    return {"change_points": difference["d"].mean(), "low": low, "high": high, "n_clusters": len(clusters),
            "n_clusters_lower": sum(c.mean() < 0 for c in clusters)}


def main(argv: Sequence[str] | None = None) -> None:
    """Write the paired changes of the held-out cell errors."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ie-b0", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    load_environment()
    config = load_config(DEFAULT_CONFIG)
    rungs = instantiate_spec(config.ladder, Ladder).rungs
    final = rung_named(rungs, config.final_rung)
    added = extended_rungs(rungs, final)
    windows = prepared(args.ie_b0, config)
    scored = evaluations(windows, ServingReference(*BASELINE), 10, 0)
    _, cells = ladder_results(scored, (final, *added), (instantiate_spec(config.estimator, Estimator),))
    rng, rows = np.random.default_rng(SEED), []
    for name, part in cells.groupby("evaluation"):
        wide = part.pivot_table(index=["model", "task", "study", "cell"], columns="rung", values="cell_ape_pct")
        for rung in added:
            change = (wide[rung.name] - wide[final.name]).dropna().reset_index(name="d")
            rows.append({"evaluation": name, "rung": rung.name, "final_mean_cell_ape": wide[final.name].mean(),
                         **cluster_change(change, rng)})
    table = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "format_term_changes.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
