"""Per-run idle power (``idle_power.json``) of one study, outside the analysis Snakemake workflow.

Same analyzer and the same default strategies as ``notebooks/workflow/rules/idle_power.smk``
(``idle_power.strategies`` of ``notebooks/workflow/config.yaml``), so the files match the other
studies' ``settings`` block, which ``energy_model.static_power.IdlePowerJsonReader`` asserts. Used for
studies the workflow does not list (B2_mfu_*, B3_bfcl_*, run in an own data root). ``--overrides-as
<study>`` merges that listed study's ``study_overrides`` exactly as the rule does (B3_bfcl_* use
T2_bfcl_transfer's: BFCL runs are one short request group, so the idle windows hold 80-100 samples).
Output: ``<output-root>/<study>/idle_power/<cell>__rep<k>/idle_power.json``.

    uv run python scripts/idle_power_for_study.py --runs-root <root>/outputs/runs --study B2_mfu_counters \
        --output-root data/energy_model/<date>_mfu/analysis
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from omegaconf import OmegaConf

from energy_ie_llm.analysis.idle_power.run import build_analyzer, write_run_idle_power
from energy_ie_llm.analysis.pareto.units import REPETITION_SUFFIX

WORKFLOW_CONFIG = Path("notebooks/workflow/config.yaml")


def strategies(config: Path, overrides_as: str | None = None) -> dict:
    """Return the workflow's idle-power strategies, with a listed study's overrides merged per strategy."""
    raw = OmegaConf.to_container(OmegaConf.load(config), resolve=False)
    assert isinstance(raw, dict), f"{config}: expected a mapping"
    section = raw["idle_power"]
    if overrides_as is None:
        return section["strategies"]
    overrides = section.get("study_overrides", {}).get(overrides_as)
    assert overrides, f"{config}: idle_power.study_overrides has no entry {overrides_as}"
    assert set(overrides) <= set(section["strategies"]), f"unknown strategies in {overrides_as}'s overrides"
    # Parameters only, as the workflow rule enforces (the strategy class stays).
    assert all("_target_" not in params for params in overrides.values()), "an override must not set the class"
    return {name: {**spec, **overrides.get(name, {})} for name, spec in section["strategies"].items()}


def run_id_of(rep_dir: Path) -> str:
    """Return the manifest run id ``<cell>__rep<k>`` of a repetition directory."""
    assert rep_dir.name.startswith("rep"), f"not a repetition directory: {rep_dir}"
    return f"{rep_dir.parent.name}{REPETITION_SUFFIX}{int(rep_dir.name[3:])}"


def one_run(rep_dir: Path, output: Path, config: dict) -> str:
    """Write the idle power of one finished repetition; return its run id."""
    run_id = run_id_of(rep_dir)
    result = build_analyzer(config).analyze(run_id, rep_dir / "artifacts")
    write_run_idle_power(result, output / run_id / "idle_power.json")
    return run_id


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=WORKFLOW_CONFIG)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overrides-as", help="merge this workflow study's idle_power.study_overrides")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``idle_power.json`` for every finished repetition of the study."""
    args = parse_args(argv)
    config = strategies(args.config, args.overrides_as)
    reps = sorted(path.parent for path in (args.runs_root / args.study).glob("*__*/rep*/done.marker"))
    assert reps, f"no finished repetition under {args.runs_root / args.study}"
    output = args.output_root / args.study / "idle_power"
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        written = list(pool.map(one_run, reps, [output] * len(reps), [config] * len(reps)))
    print(f"idle power: {len(written)} runs of {args.study} -> {output}")


if __name__ == "__main__":
    main()
