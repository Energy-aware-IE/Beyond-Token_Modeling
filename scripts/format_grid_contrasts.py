"""RQ2 format contrasts on EE and RE from the serving grid (B0), next to the F0 contrasts on NER and MasakhaNER.

F0_format_order (``scripts/format_f0_contrasts.py``) covers NER and MasakhaNER only. EE and RE have the same arms
(JSON, DST, JSON with an xgrammar schema) at the baseline cell (512 / 16384, bf16 KV) of the grid. An arm is compared
with plain JSON only **within one study and client protocol**, so no campaign and no pre / post fix is crossed; the
arms are not aligned one difference at a time as in F0.

Per LLM x task x arm: the measured change (Welch t on log run energy, 90 % interval, Holm over the family of all
EE / RE contrasts), the time / power split, the output tokens, the share of answers at the length limit, the F1 change
(maintainer's paired document bootstrap, ``repetitions: fixed``) and F1 per joule. The predicted change uses the final
rung fitted **without the windows of that task** (the grid is the training data, unlike F0). RE also gets the F1 on
Re-DocRED (decision: both annotations), as the difference of run means.

    uv run python scripts/format_grid_contrasts.py --ie-b0 <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --quality <data>/quality/2026-11-27_run_quality.csv --draws-root <analysis_agent> \
        --redocred <data>/energy_model/2026-11-25_redocred/report_B0_serving_sweep.tsv --output-dir <data>/energy_model/<date>_format_grid
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from format_f0_contrasts import (
    BASELINE,
    F0_PAIRING,
    REFERENCE,
    Contrast,
    contrast_row,
    frozen_contributions,
    prepared,
    run_table,
)

from energy_ie_llm.analysis.energy_model.cli import instantiate_spec
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.features import Ladder, rung_named
from energy_ie_llm.analysis.quant_format.inference import holm_adjusted
from energy_ie_llm.env import load_environment

ARMS = ("dst/none", "json/xgrammar")
DRAW_FORMATS = {"json__none__none": REFERENCE, "dst__none__none": "dst/none",
                "json__json_schema__xgrammar": "json/xgrammar"}
# The run-level F1 that the maintainer's draws resample, per task (asserted below).
RUN_F1 = {"ee": "ee_arg_c_f1", "re": "re_f1"}


@dataclass(frozen=True)
class GridFamily:
    """One task's runs of one study and client protocol: the only place where arms are compared."""

    task: str
    study: str
    client_protocol: str
    windows: pd.DataFrame


def families(windows: pd.DataFrame) -> list[GridFamily]:
    """Return the (task, study, protocol) groups that hold plain JSON and every arm at the baseline cell."""
    cell = windows[(windows["max_num_seqs"] == BASELINE[0]) & (windows["max_num_batched_tokens"] == BASELINE[1])]
    cell = cell[cell["task"].isin(RUN_F1) & cell["fmt"].isin((REFERENCE, *ARMS))]
    found = [GridFamily(task, study, protocol, part)
             for (task, study, protocol), part in cell.groupby(["task", "study", "client_protocol"], sort=True)
             if set(part["fmt"]) == {REFERENCE, *ARMS}]
    assert sorted(f.task for f in found) == sorted(RUN_F1), f"need one complete family per task, got {found}"
    return found


def family_draws(root: Path, family: GridFamily) -> pd.DataFrame:
    """Return the F1 bootstrap draws of the family's baseline cell (paired: ``repetitions: fixed``)."""
    directory = root / family.study / "bootstrap" / "n10k_s20260925_units"
    settings = json.loads((directory / f"{family.task}_bootstrap_settings.json").read_text())
    assert settings["repetitions"] == "fixed", "draws are not paired"
    draws = pd.read_parquet(directory / f"{family.task}_bootstrap_draws.parquet")
    draws = draws[(draws["quantization"].astype(str) == "none") & (draws["kv_cache_format"].astype(str) == "bf16")
                  & (draws["max_num_seqs"] == BASELINE[0]) & (draws["max_num_batched_tokens"] == BASELINE[1])]
    draws = draws.astype({"task": str, "model": str, "format": str})
    draws = draws.assign(fmt=draws["format"].map(DRAW_FORMATS))
    assert draws["fmt"].notna().all(), "unknown format label in the draws"
    return draws[["task", "model", "fmt", "bootstrap_i", "F1"]]


def assert_draws_match(draws: pd.DataFrame, quality: pd.DataFrame, runs: pd.DataFrame, family: GridFamily) -> None:
    """Assert that the mean F1 draw of every cell equals its run F1 (so both use the same score)."""
    column = RUN_F1[family.task]
    keys = runs[["study", "cell", "fmt", "model", "task"]].drop_duplicates()
    scored = quality.merge(keys, on=["study", "cell", "model", "task"])
    run_f1 = scored.groupby(["model", "fmt"])[column].mean()
    plug_in = draws.groupby(["model", "fmt"])["F1"].mean()
    joined = pd.concat([run_f1, plug_in], axis=1, join="inner")
    assert len(joined) == len(run_f1) == 12, f"{family.task}: draws miss cells"
    gap = (joined[column] - joined["F1"]).abs().max()
    assert gap < 5e-3, f"{family.task}: bootstrap F1 differs from run F1 by {gap:.4f}"


def redocred_f1(report: pd.DataFrame, cell: str) -> float:
    """Return one RE cell's mean Re-DocRED F1 on the 443 documents with identical entity lists (7 runs x 3 prompts).

    Decisions register 2026-11-28 (Re-DocRED scope): this scope only; the 500-document variant is not reported.
    """
    part = report[report["config"] == cell]
    assert len(part) == 21 and not part["partial"].any(), f"{cell}: expected 21 complete re-scored rows, got {len(part)}"
    return float(part["redocred_f1_identical"].mean())


def family_rows(family: GridFamily, runs: pd.DataFrame, draws: pd.DataFrame, redocred: pd.DataFrame | None) -> list[dict[str, object]]:
    """Return one row per LLM x arm: contrasts, answers at the length limit and (RE) the Re-DocRED change."""
    rows = []
    for model, part in runs.groupby("model", sort=True):
        reference = part[part["fmt"] == REFERENCE]
        assert len(reference) == 7, f"{family.task} {model}: 7 repetitions expected"
        for arm in ARMS:
            arm_runs = part[part["fmt"] == arm]
            row = contrast_row(Contrast(model, family.task, arm, F0_PAIRING, arm_runs, reference), draws)
            caps = [family.windows[(family.windows["model"] == model) & (family.windows["fmt"] == f)] for f in (arm, REFERENCE)]
            row |= {"pairing": "grid arm vs grid plain JSON", "study": family.study, "client_protocol": family.client_protocol,
                    "cap_share_arm_pct": 100 * caps[0]["cap_hits"].sum() / caps[0]["n_requests"].sum(),
                    "cap_share_ref_pct": 100 * caps[1]["cap_hits"].sum() / caps[1]["n_requests"].sum()}
            if family.task == "re" and redocred is not None:
                arm_f1, ref_f1 = (redocred_f1(redocred, r["cell"].iloc[0]) for r in (arm_runs, reference))
                row |= {"redocred_identical_f1_ref": ref_f1, "redocred_identical_f1_delta_pp": 100 * (arm_f1 - ref_f1)}
            rows.append(row)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    """Write the EE / RE contrasts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--ie-b0", "--quality", "--draws-root", "--output-dir"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--redocred", type=Path, default=None)
    args = parser.parse_args(argv)
    load_environment()
    config = load_config(DEFAULT_CONFIG)
    rung = rung_named(instantiate_spec(config.ladder, Ladder).rungs, config.final_rung)
    estimator = instantiate_spec(config.estimator, Estimator)
    windows = prepared(args.ie_b0, config)
    quality = pd.read_csv(args.quality, low_memory=False)
    redocred = pd.read_csv(args.redocred, sep="\t") if args.redocred else None
    rows: list[dict[str, object]] = []
    for family in families(windows):
        # Held-out task: the grid is the training data, so the predicted task is left out of the fit.
        train = windows[windows["task"] != family.task]
        runs = run_table(family.windows, frozen_contributions(rung, train, family.windows, estimator))
        draws = family_draws(args.draws_root, family)
        assert_draws_match(draws, quality, runs, family)
        rows += family_rows(family, runs, draws, redocred)
    table = pd.DataFrame(rows)
    assert len(table) == 16, "expected 2 tasks x 4 LLMs x 2 arms"
    table["measured_p_holm"] = holm_adjusted(table["measured_p"].to_numpy())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "grid_contrasts.csv", index=False)
    print(table.round(2).T.to_string())


if __name__ == "__main__":
    main()
