"""Check the B0 ladder on the B2 MFU grid (post-fix, all four tasks): same windows, transfer, coefficients.

B2_mfu_counters re-measured B0's serving grid (json, no backend, bf16 KV, 3 x 3 cells, 3 repetitions)
with the post-fix client for all four tasks, while B0 has MasakhaNER and RE only pre-fix on the grid
(post-fix only at the baseline cell). Tables written to ``<output-dir>``:

* ``window_agreement.csv``: per task x LLM x serving cell, mean energy per window of B2 / B0 on the same
  windows (task, LLM, serving cell, prompt, language group, json, no backend), with B0's client
  protocol; post vs post measures reproducibility, post vs pre the protocol effect on energy;
* ``transfer.csv``: per rung x direction x LLM x task x serving cell, the signed cell error when the rung
  is fitted per LLM on all windows of one generation and predicts the other (``B0 -> B2``: B0's model on
  post-fix data; ``B2 -> B0``: on B0's json / no-backend grid cells);
* ``transfer_summary.csv``: median / max absolute cell error per rung x direction x task;
* ``coefficients.csv``: per rung x LLM the coefficients fitted on B0 and on B2.

The B0 ladder, filter and estimator come from ``config/analysis/energy_model.yaml``; B2's windows are
read with ``config/analysis/energy_model_mfu.yaml`` (flag-off twins excluded). This compares generations,
it fits nothing on mixed data.

    uv run python scripts/compare_b0_b2.py --b0 data/energy_model/2026-11-14_ladder2/windows.csv \
        --b2 data/energy_model/2026-11-17_mfu/windows.csv --output-dir data/energy_model/2026-11-17_b0_vs_b2
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.energy_model.cli import (
    instantiate_spec,
    ladder_windows,
    reused_windows,
    usable_windows,
)
from energy_ie_llm.analysis.energy_model.collect import WindowFilter
from energy_ie_llm.analysis.energy_model.config import (
    DEFAULT_CONFIG,
    EnergyModelConfig,
    load_config,
)
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import Ladder, Rung, rung_named
from energy_ie_llm.env import load_environment

MFU_OVERRIDE = Path("config/analysis/energy_model_mfu.yaml")
SERVING = ["max_num_seqs", "max_num_batched_tokens"]
# One window of the B2 grid: the keys shared with B0 (B2 has json and no backend only).
WINDOW = ["task", "model", *SERVING, "prompt", "group"]
DEFAULT_RUNGS = ("L1 computed prompt (H5)", "L3 KV reads (H8)", "L3w KV reads, sliding window capped (H8)",
                 "L4c-a recompute as prefill, ours", "L4c-b recompute as prefill, maintainer")


@dataclass(frozen=True)
class Generation:
    """Windows of one measurement generation, prepared as the ladder sees them."""

    name: str
    windows: pd.DataFrame


def prepared(path: Path, config: EnergyModelConfig) -> pd.DataFrame:
    """Return a written ``windows.csv`` with the ladder's filter, cached-share and twin exclusions."""
    keep = instantiate_spec(config.filter, WindowFilter)
    return ladder_windows(usable_windows(reused_windows(path, config, keep)), config)


def json_grid(windows: pd.DataFrame) -> pd.DataFrame:
    """Return the json windows without a decoding backend (the format B2 measured)."""
    return windows[(windows["file_type"] == "json") & (windows["decoding"] == "none")]


def window_agreement(b0: pd.DataFrame, b2: pd.DataFrame) -> pd.DataFrame:
    """Return B2 / B0 mean window energy on shared windows per task x LLM x serving cell and B0 protocol."""
    mean0 = json_grid(b0).groupby([*WINDOW, "client_protocol"])[["energy_j", "time_s"]].mean().reset_index()
    mean2 = b2.groupby(WINDOW)[["energy_j", "time_s"]].mean().reset_index()
    shared = mean0.merge(mean2, on=WINDOW, suffixes=("_b0", "_b2"))
    assert len(shared), "no shared windows between B0 and B2"
    cells = shared.groupby(["task", "model", *SERVING, "client_protocol"]).agg(
        windows=("energy_j_b0", "size"), energy_b0=("energy_j_b0", "sum"), energy_b2=("energy_j_b2", "sum"),
        time_b0=("time_s_b0", "sum"), time_b2=("time_s_b2", "sum"),
    )
    cells["energy_b2_vs_b0_pct"] = 100 * (cells["energy_b2"] / cells["energy_b0"] - 1)
    cells["time_b2_vs_b0_pct"] = 100 * (cells["time_b2"] / cells["time_b0"] - 1)
    return cells.reset_index().rename(columns={"client_protocol": "b0_protocol"})


def transfer(rung: Rung, train: Generation, test: Generation, estimator: Estimator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit ``rung`` per LLM on ``train``, predict ``test``; return signed cell errors and the coefficients."""
    errors, coefficients = [], []
    for model, fit_windows in train.windows.groupby("model"):
        target = test.windows[test.windows["model"] == model]
        assert len(target), f"{test.name} has no windows of {model}"
        fitted = estimator.fit(rung.design(fit_windows), fit_windows["energy_j"])
        predicted = target.assign(predicted_j=fitted.predict(rung.design(target)[fitted.coefficients.index]))
        cells = predicted.groupby(["task", "study", *SERVING])[["energy_j", "predicted_j"]].sum().reset_index()
        errors.append(cells.assign(model=model, signed_error_pct=100 * (cells["predicted_j"] / cells["energy_j"] - 1)))
        coefficients.append(fitted.coefficients.rename("coefficient").rename_axis("term").reset_index().assign(model=model, fitted_on=train.name))
    direction = f"{train.name} -> {test.name}"
    return (pd.concat(errors).assign(rung=rung.name, direction=direction),
            pd.concat(coefficients).assign(rung=rung.name))


def summary(errors: pd.DataFrame) -> pd.DataFrame:
    """Return median and max absolute cell error per rung x direction x task."""
    absolute = errors.assign(abs_error_pct=errors["signed_error_pct"].abs())
    return absolute.groupby(["rung", "direction", "task"], sort=False).agg(
        cells=("abs_error_pct", "size"), median_pct=("abs_error_pct", "median"), max_pct=("abs_error_pct", "max"),
        median_signed_pct=("signed_error_pct", "median"),
    ).reset_index()


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--b0", type=Path, required=True, help="windows.csv of the B0 ladder run")
    parser.add_argument("--b2", type=Path, required=True, help="windows.csv of the B2 MFU run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rungs", nargs="*", default=list(DEFAULT_RUNGS))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the agreement, transfer and coefficient tables."""
    load_environment()
    args = parse_args(argv)
    config = load_config(DEFAULT_CONFIG)
    b0 = Generation("B0", prepared(args.b0, config))
    b2 = Generation("B2", prepared(args.b2, load_config(DEFAULT_CONFIG, [MFU_OVERRIDE])))
    estimator = instantiate_spec(config.estimator, Estimator)
    rungs = [rung_named(instantiate_spec(config.ladder, Ladder).rungs, name) for name in args.rungs]
    # Each direction predicts the other generation's json / no-backend windows only.
    pairs = [(b0, Generation("B2", b2.windows)), (b2, Generation("B0", json_grid(b0.windows)))]
    results = [transfer(rung, train, test, estimator) for rung in rungs for train, test in pairs]
    errors = pd.concat([result[0] for result in results], ignore_index=True)
    coefficients = pd.concat([result[1] for result in results], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    window_agreement(b0.windows, b2.windows).to_csv(args.output_dir / "window_agreement.csv", index=False)
    errors.to_csv(args.output_dir / "transfer.csv", index=False)
    summary(errors).to_csv(args.output_dir / "transfer_summary.csv", index=False)
    coefficients.to_csv(args.output_dir / "coefficients.csv", index=False)
    print(summary(errors).round(1).to_string(index=False))
    print(f"compare-b0-b2 -> {args.output_dir}")


if __name__ == "__main__":
    main()
