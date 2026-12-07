"""Methodology numbers for the ICS paper (§3): repetition noise of window energy and the shift between generations.

- **Repetition noise**: coefficient of variation of window energy over the repetitions of the same study × cell ×
  LLM × task × prompt × language (B0 ladder windows and B2 MFU windows; keys with at least two repetitions).
- **Generation shift**: mean window energy of the B2 MFU campaign vs the post-fix B0 studies at the same LLM × task ×
  prompt × language × serving cell (json, no constraint, bf16 KV; B1 extended formats left out), in % (B2 / B0 − 1).

    uv run python scripts/methodology_numbers.py --b0 data/energy_model/2026-11-14_ladder2/windows.csv \\
        --b2 data/energy_model/2026-11-17_mfu/windows.csv --output-dir data/energy_model/2026-11-28_methodology
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

KEY = ["model", "task", "prompt", "group", "max_num_seqs", "max_num_batched_tokens", "file_type", "constraint",
       "kv_dtype"]
MIN_REPETITIONS = 2


def repetition_cv(windows: pd.DataFrame) -> pd.Series:
    """Return the energy CV [%] over repetitions per window key (study and cell included)."""
    grouped = windows.groupby([*KEY, "study", "cell"])["energy_j"].agg(["mean", "std", "size"])
    grouped = grouped[grouped["size"] >= MIN_REPETITIONS]
    assert len(grouped), "no window key with repeated runs"
    return (100 * grouped["std"] / grouped["mean"]).rename("cv_pct")


def generation_shift(b0: pd.DataFrame, b2: pd.DataFrame) -> pd.Series:
    """Return per shared key the B2 / B0 (post-fix, json, unconstrained) mean window energy change [%]."""
    reference = b0[(b0["client_protocol"] == "post") & (b0["file_type"] == "json") & (b0["constraint"] == "none")
                   & (b0["study"] != "B1_extended_formats")]
    joined = pd.concat([reference.groupby(KEY)["energy_j"].mean().rename("b0"),
                        b2.groupby(KEY)["energy_j"].mean().rename("b2")], axis=1, join="inner")
    assert len(joined), "no key shared by B0 and B2"
    return (100 * (joined["b2"] / joined["b0"] - 1)).rename("shift_pct")


def describe(values: pd.Series, by: str) -> pd.DataFrame:
    """Return the median, quartiles, 90th percentile and count of a series, overall and per ``by`` level."""
    def stats(part: pd.Series) -> pd.Series:
        return pd.Series({"median": part.median(), "q25": part.quantile(0.25), "q75": part.quantile(0.75),
                          "p90": part.quantile(0.9), "median_abs": part.abs().median(), "n": len(part)})
    rows = {"all": stats(values)} | {str(level): stats(part) for level, part in values.groupby(level=by)}
    return pd.DataFrame(rows).T.rename_axis(by).reset_index()


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--b0", type=Path, required=True, help="windows.csv of the B0 ladder run")
    parser.add_argument("--b2", type=Path, required=True, help="windows.csv of the B2 MFU run")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the repetition-noise and generation-shift summaries."""
    args = parse_args(argv)
    b0, b2 = (pd.read_csv(path, low_memory=False) for path in (args.b0, args.b2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    noise = pd.concat([describe(repetition_cv(frame), "task").assign(source=name)
                       for name, frame in (("B0 all", b0), ("B0 post-fix", b0[b0["client_protocol"] == "post"]),
                                           ("B2", b2))], ignore_index=True)
    noise.to_csv(args.output_dir / "repetition_noise.csv", index=False)
    shift = generation_shift(b0, b2)
    table = pd.concat([describe(shift, "task"), describe(shift, "model")], ignore_index=True)
    table.to_csv(args.output_dir / "generation_shift.csv", index=False)
    print(noise.round(2).to_string(index=False))
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
