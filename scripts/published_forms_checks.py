"""RQ1: why the published energy forms differ from the final equation (ablations on 13 evaluations).

Uses the forms of ``published_forms.py`` and writes:

* ``checks.csv``: every form on every evaluation (B0: held-out cells, task, task at the baseline cell, serving cell; the
  same with task-balanced weights for cells and task; B2: cells, task, serving cell; frozen B0 -> B2, B2 -> B0,
  B0 -> BFCL, B2 -> BFCL): mean / median / maximum cell error, the paired change against a named reference form and its
  90 % LLM x task cluster interval (BFCL: LLM x protocol);
* ``clusters.csv``: mean cell error per LLM x task of every form and evaluation;
* ``preempted_cells.csv``: the B0 evaluations split into cells with and without preemptions;
* ``time_prediction.csv``: the work-time form with the run time predicted from our work terms (fit on the training
  windows), which needs no measured time of the predicted run;
* ``time_share.csv``: share of the energy the fitted time term takes in the work-time forms.

No multiplicity correction is applied; a count of significant evaluations is descriptive.

    uv run python scripts/published_forms_checks.py --ie-b0 <data>/energy_model/2026-11-14_ladder2/windows.csv \
        --ie-b2 <data>/energy_model/2026-11-17_mfu/windows.csv \
        --bfcl <data>/energy_model/2026-11-18_bfcl/windows.csv --output-dir <data>/energy_model/<date>_published_forms
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from bfcl_transfer import BFCL_OVERRIDE, MFU_OVERRIDE, prepared
from published_forms import BASELINE, CELL, SEED, cluster_interval, published_rungs, with_intercepts

from energy_ie_llm.analysis.energy_model.cli import ServingReference, evaluations, instantiate_spec
from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.estimators import Estimator
from energy_ie_llm.analysis.energy_model.evaluation import (
    RowWeighting,
    TaskBalancedWeighting,
    cross_validate,
)
from energy_ie_llm.analysis.energy_model.features import (
    ActiveTime,
    Column,
    Intercept,
    Ladder,
    Rung,
    rung_named,
)
from energy_ie_llm.analysis.energy_model.report import Evaluation, cell_errors
from energy_ie_llm.env import load_environment

SCORE = "cell_ape_pct"
TIME_PREDICTED = "P Niu + prompt (time predicted)"
BALANCED_ON = ("held-out cells", "held-out task")
BASELINE_EVALUATION = "held-out task (baseline cell)"
# Extra paired comparisons besides "against ours": (form, reference form).
PAIRS = (("P Ours + time + c0", "P Niu + prompt"), ("P Niu + prompt", "P Niu + all prompt"),
         ("P Luo + prefix cache + recompute", "P Luo + prefix cache"))


def without_intercept(rung: Rung, name: str) -> Rung:
    """Return the rung without its constant."""
    return dataclasses.replace(rung, name=name, terms=tuple(t for t in rung.terms if not isinstance(t, Intercept)))


def check_rungs(rungs: Sequence[Rung], final: Rung) -> tuple[Rung, ...]:
    """Return the final rung, the published forms and the single-term steps between them and the final rung."""
    published = {rung.name: rung for rung in with_intercepts(published_rungs(final))}
    ladder = rung_named(rungs, "L3 KV reads (H8)")
    niu = published["P Niu"]
    extra = (
        without_intercept(final, "ours - c0"),
        ladder,
        without_intercept(ladder, "ours - c0 - recompute (= Niu + prompt - time = Luo + cache - p2)"),
        dataclasses.replace(niu, name="P Niu + all prompt", terms=(*niu.terms, Column("n_prompt_tokens"))),
    )
    baselines = tuple(rung_named(rungs, name) for name in ("B Wilkins + c0", "B Vellaisamy + c0"))
    return (final, *baselines, *published.values(), *extra)


@dataclasses.dataclass(frozen=True)
class Scored:
    """Cell errors of all forms on one evaluation."""

    label: str
    cells: pd.DataFrame

    def wide(self) -> pd.DataFrame:
        """Return the cell errors, one column per form."""
        table = self.cells.pivot_table(index=CELL, columns="rung", values=SCORE)
        assert table.notna().all().all(), f"{self.label}: forms are not scored on the same cells"
        return table


def cross_validated(label: str, evaluation: Evaluation, rungs: Sequence[Rung], estimator: Estimator,
                    weighting: RowWeighting | None = None) -> Scored:
    """Return the out-of-fold cell errors of every form."""
    parts = [cell_errors(cross_validate(evaluation.windows, r, estimator, evaluation.splitter, weighting=weighting))
             .assign(rung=r.name) for r in rungs]
    return Scored(label, pd.concat(parts))


def frozen(label: str, source: pd.DataFrame, target: pd.DataFrame, rungs: Sequence[Rung], estimator: Estimator) -> Scored:
    """Return the cell errors of every form fitted per LLM on ``source`` and applied to ``target`` without refitting."""
    parts = []
    for rung in rungs:
        for model, windows in target.groupby("model"):
            train = source[source["model"] == model]
            assert len(train), f"{label}: no training windows of {model}"
            fitted = estimator.fit(rung.design(train), train["energy_j"])
            predicted = fitted.predict(rung.design(windows)[fitted.coefficients.index])
            parts.append(cell_errors(windows.assign(predicted_j=predicted, unfitted=False)).assign(rung=rung.name))
    return Scored(label, pd.concat(parts))


def predicted_time_errors(evaluation: Evaluation, form: Rung, work: Rung, estimator: Estimator) -> tuple[pd.DataFrame, float]:
    """Return the cell errors of ``form`` with the held-out run time predicted from ``work``, and the time error [%]."""
    parts = []
    for _, windows in evaluation.windows.groupby("model"):
        folds = evaluation.splitter.folds(windows)
        for fold in folds.unique():
            test, train = windows[folds == fold], windows[folds != fold]
            time_fit = estimator.fit(work.design(train), train["time_s"])
            time = time_fit.predict(work.design(test)[time_fit.coefficients.index])
            fitted = estimator.fit(form.design(train), train["energy_j"])
            energy = fitted.predict(form.design(test.assign(time_s=time))[fitted.coefficients.index])
            parts.append(test.assign(predicted_j=energy, unfitted=False, time_predicted=time))
    joined = pd.concat(parts)
    times = joined.groupby(CELL)[["time_s", "time_predicted"]].mean()
    error = float((100 * (times["time_predicted"] / times["time_s"] - 1).abs()).mean())
    return cell_errors(joined).assign(rung=TIME_PREDICTED), error


def rows_of(scored: Scored, reference: str, names: Sequence[str], rng: np.random.Generator) -> list[dict[str, object]]:
    """Return per form the error and the paired change against ``reference`` with its cluster interval."""
    wide = scored.wide()
    rows = []
    for name in names:
        frame = wide[name].rename("ape").reset_index()
        frame["change"] = (wide[name] - wide[reference]).to_numpy()
        change = cluster_interval(frame, "change", rng)
        # A generator of its own keeps the draws of the paired change independent of this interval.
        score = cluster_interval(frame, "ape", np.random.default_rng(SEED))
        rows.append({"evaluation": scored.label, "rung": name, "reference": reference, "n_cells": len(frame),
                     "mean": frame["ape"].mean(), "mean_low": score["low"], "mean_high": score["high"], "median": frame["ape"].median(), "max": frame["ape"].max(),
                     "reference_mean": wide[reference].mean(), "change": change["mean"], "change_low": change["low"],
                     "change_high": change["high"], "excludes_zero": change["low"] > 0 or change["high"] < 0})
    return rows


def cluster_table(scored: Scored) -> pd.DataFrame:
    """Return the mean cell error per LLM x task of every form."""
    return scored.cells.groupby(["rung", "model", "task"], as_index=False)[SCORE].mean().assign(evaluation=scored.label)


def time_shares(windows: pd.DataFrame, rungs: Sequence[Rung], estimator: Estimator) -> pd.DataFrame:
    """Return per form with a time term and LLM the fitted power, the mean and idle power and the energy share of time."""
    rows = []
    for rung in (r for r in rungs if any(isinstance(t, ActiveTime) for t in r.terms)):
        for model, part in windows.groupby("model"):
            power = estimator.fit(rung.design(part), part["energy_j"]).coefficients["time_s"]
            total, seconds = part["energy_j"].sum(), part["time_s"].sum()
            rows.append({"rung": rung.name, "model": model, "fitted_power_w": power, "mean_power_w": total / seconds,
                         "idle_power_w": part["p_idle_w"].mean(), "time_share_of_energy": power * seconds / total})
    return pd.DataFrame(rows)


def preempted(scored: Scored, rates: pd.Series, names: Sequence[str], reference: str, rng: np.random.Generator) -> list[dict[str, object]]:
    """Return the form errors on the cells with and without preemptions."""
    cells = scored.cells.merge(rates.rename("rate").reset_index(), on=CELL, validate="many_to_one")
    parts = {"with preemptions": cells[cells["rate"] > 0], "without preemptions": cells[cells["rate"] == 0]}
    return [row | {"cells": label} for label, part in parts.items()
            for row in rows_of(Scored(scored.label, part), reference, names, rng)]


def main(argv: Sequence[str] | None = None) -> None:
    """Score the forms on the 13 evaluations and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--ie-b0", "--ie-b2", "--bfcl", "--output-dir"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    load_environment()
    config = load_config(DEFAULT_CONFIG)
    ladder = instantiate_spec(config.ladder, Ladder).rungs
    final, estimator = rung_named(ladder, config.final_rung), instantiate_spec(config.estimator, Estimator)
    rungs = check_rungs(ladder, final)
    b0, b2 = prepared(args.ie_b0, config), prepared(args.ie_b2, load_config(DEFAULT_CONFIG, (MFU_OVERRIDE,)))
    bfcl = prepared(args.bfcl, load_config(DEFAULT_CONFIG, (BFCL_OVERRIDE,)))
    # BFCL clusters are LLM x protocol: the protocol takes the place of the task.
    bfcl = bfcl.assign(task=bfcl["file_type"].astype(str))
    reference = ServingReference(*BASELINE)
    b0_evaluations = evaluations(b0, reference, 10, 0)
    b2_evaluations = [e for e in evaluations(b2, reference, 10, 0) if e.name != BASELINE_EVALUATION]
    crossed = [("B0", e) for e in b0_evaluations] + [("B2", e) for e in b2_evaluations]
    scored = [cross_validated(f"{data} {e.name}", e, rungs, estimator) for data, e in crossed]
    scored += [cross_validated(f"B0 task-balanced {e.name}", e, rungs, estimator, TaskBalancedWeighting())
               for e in b0_evaluations if e.name in BALANCED_ON]
    transfers = (("B0 -> B2", b0, b2), ("B2 -> B0", b2, b0), ("B0 -> BFCL", b0, bfcl), ("B2 -> BFCL", b2, bfcl))
    scored += [frozen(label, source, target, rungs, estimator) for label, source, target in transfers]
    assert len(scored) == 13, f"expected 13 evaluations, got {len(scored)}"
    rng, names = np.random.default_rng(SEED), [r.name for r in rungs]
    rows = [row for s in scored for row in rows_of(s, final.name, names, rng)]
    rows += [row for s in scored for form, base in PAIRS for row in rows_of(s, base, [form], rng)]
    form = rung_named(rungs, "P Niu + prompt")
    time_rows = []
    for (_, evaluation), base in zip(crossed, scored[: len(crossed)], strict=True):
        errors, time_error = predicted_time_errors(evaluation, form, final, estimator)
        joined = Scored(base.label, pd.concat([base.cells, errors]))
        time_rows += [row | {"time_error_pct": time_error} for row in rows_of(joined, final.name, [TIME_PREDICTED], rng)]
    rates = b0.groupby(CELL)["preemptions"].sum() / b0.groupby(CELL)["n_requests"].sum()
    split = [row for s in scored[:4] for row in preempted(s, rates, names, final.name, rng)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"checks": pd.DataFrame(rows), "clusters": pd.concat([cluster_table(s) for s in scored]),
              "preempted_cells": pd.DataFrame(split), "time_prediction": pd.DataFrame(time_rows),
              "time_share": time_shares(b0, rungs, estimator)}
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
