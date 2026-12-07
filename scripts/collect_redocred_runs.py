"""Per-run Re-DocRED F1 of every RE repetition the ICS paper uses, from the ``rescore-redocred`` reports.

Decisions register 2026-11-25 / 2026-11-28: RE quality is reported twice, DocRED on all test documents (the stored
``re_f1``) and Re-DocRED on the 443 documents whose entity list is identical in both annotations (``*_identical``,
the maintainer's primary scope). A report (``report_<study>.tsv``, one row per responses file = configuration x
repetition x prompt variant) is averaged over the prompt variants per repetition, as the stored ``re_f1`` is.

Checks: every responses file joined all 500 documents and none is partial; the recomputed DocRED F1 on all documents
matches the stored one within 0.02 (the stored score uses the run's own scorer; the 2026-11-25 run showed ≤ 0.01).

    uv run python scripts/collect_redocred_runs.py --reports data/energy_model/2026-11-25_redocred \
        data/energy_model/2026-11-27_redocred_x0 data/energy_model/2026-11-28_redocred \
        --output data/quality/2026-11-28_redocred_runs.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

DOCUMENTS = 500
STORED_TOLERANCE = 0.02
SCORES = ["stored_docred_f1", "docred_f1_all", "docred_f1_identical", "redocred_f1_identical",
          "redocred_ign_f1_identical", "redocred_f1_all"]


def read_report(path: Path) -> pd.DataFrame:
    """Return one report with its study (from ``report_<study>.tsv``), checked for full, non-partial joins."""
    report = pd.read_csv(path, sep="\t")
    assert not report["partial"].any() and (report["n_joined"] == DOCUMENTS).all(), f"{path}: partial Re-DocRED scoring"
    return report.assign(study=path.stem.removeprefix("report_"))


def per_run(reports: pd.DataFrame) -> pd.DataFrame:
    """Return per study x configuration x repetition the scores averaged over the prompt variants."""
    runs = reports.groupby(["study", "config", "repetition"])[SCORES].mean()
    runs["n_prompts"] = reports.groupby(["study", "config", "repetition"]).size()
    runs = runs.reset_index().rename(columns={"config": "cell"})
    runs["repetition"] = runs["repetition"].str.removeprefix("rep").astype(int)
    gap = (runs["stored_docred_f1"] - runs["docred_f1_all"]).abs().max()
    assert gap <= STORED_TOLERANCE, f"recomputed DocRED differs from the stored F1 by {gap:.4f}"
    assert not runs.duplicated(["study", "cell", "repetition"]).any(), "a run appears in two reports"
    return runs


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, nargs="+", required=True, help="directories holding report_<study>.tsv")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the per-run Re-DocRED table and print its coverage per study."""
    args = parse_args(argv)
    paths = sorted(path for directory in args.reports for path in directory.glob("report_*.tsv"))
    assert paths, "no report_<study>.tsv found"
    runs = per_run(pd.concat([read_report(path) for path in paths], ignore_index=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output, index=False)
    print(runs.groupby("study").agg(runs=("cell", "size"), cells=("cell", "nunique"),
                                    redocred_identical=("redocred_f1_identical", "mean")).round(4).to_string())


if __name__ == "__main__":
    main()
