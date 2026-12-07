"""Confidence intervals of the equation's error and how much of it is repetition noise (§4, explanatory use).

The equation predicts the expected energy of a window from its measured inputs; a cell's error compares the mean
prediction with the mean measurement over all windows and repetitions of the cell (``report.cell_errors``). So the
noise that enters it is the noise of the *cell mean*, not of one window (decided 2026-11-28, user + colleague).

Per evaluation (held-out cells, held-out serving cell, held-out task) of the config's final rung and estimator:

- **error with confidence intervals** (mandatory in the paper, user 2026-11-28): mean cell APE with 90 % percentile
  bootstrap intervals over cells and over whole LLM × task clusters (``predictive_uncertainty`` resamplers; the
  cluster interval is the conservative one: cells of one LLM and task share coefficients);
- **noise share**: per cell the standard error of the measured cell mean over repetitions (repetition means over the
  cell's windows, SE = sd / sqrt(n)); the part of the mean squared error that noise alone would give
  (mean SE² / MSE), the systematic RMSE (sqrt(MSE − mean SE²)) and the MAE that noise alone would give if the model
  were exact (sqrt(2/pi) · mean SE, an upper bound of noise's share of the MAE); with the same bootstrap intervals.

BFCL (RQ4, optional inputs): per LLM the median absolute cell error (the pre-set threshold statistic) of the final rung
fitted on IE B0, with a 90 % percentile bootstrap interval over the LLM's serving cells, both with measured inputs
(``transfer_cells.csv``) and before the run (``predictive_transfer_draws.csv``: per resample the median of every pilot
draw, averaged over the draws, i.e. the interval of the draw-mean headline). The same per LLM and calling protocol in
``bfcl_protocol_error_intervals.csv`` (descriptive: the pre-set threshold stays on the median per LLM).

Upper bound in a second sense: the inputs are measured per run, so part of the run-to-run spread is explained by the
equation itself and the noise left in the error is smaller still.

    uv run python scripts/model_error_intervals.py --cells data/energy_model/2026-11-14_ladder2/cell_errors.csv \\
        --windows data/energy_model/2026-11-14_ladder2/windows.csv --output-dir data/energy_model/2026-11-28_model_error \\
        --bfcl-cells data/energy_model/2026-11-28_bfcl_intervals/transfer_cells.csv \\
        --bfcl-draws data/energy_model/2026-11-28_bfcl_predictive/predictive_transfer_draws.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config
from energy_ie_llm.analysis.energy_model.predictive_uncertainty import (
    CELL_KEY,
    CONFIDENCE,
    CellBootstrap,
    ClusterBootstrap,
    Resampler,
)
from energy_ie_llm.analysis.energy_model.report import CELL_APE
from energy_ie_llm.analysis.energy_model.schema import ENERGY_J, TASK

REPETITION = "repetition"
SE = "se_pct"
N_REP = "n_rep"
MIN_REPETITIONS = 2
EVALUATIONS = ("held-out cells", "held-out serving cell", "held-out task")
N_BOOTSTRAP = 2000
BFCL_SOURCE = "IE B0"
AVERAGE = "average"  # row label of the mean over the cells of all LLMs
BFCL_CELL = ("model", "file_type", "max_num_seqs", "max_num_batched_tokens")


@dataclass(frozen=True)
class ErrorScores:
    """Error of the equation on a set of cells and its noise part [%]."""

    mae: float
    rmse: float
    noise_se: float
    noise_only_mae: float
    noise_share_mse: float
    systematic_rmse: float

    @classmethod
    def of(cls, ape: np.ndarray, se: np.ndarray) -> ErrorScores:
        """Return the scores of cells with absolute errors ``ape`` and cell-mean standard errors ``se``."""
        assert len(ape) == len(se) and len(ape) > 0, "no cells"
        mse, noise_ms = float(np.mean(ape**2)), float(np.mean(se**2))
        assert mse > 0, "zero error"
        return cls(mae=float(ape.mean()), rmse=float(np.sqrt(mse)), noise_se=float(np.median(se)),
                   noise_only_mae=float(np.sqrt(2 / np.pi) * se.mean()), noise_share_mse=100 * noise_ms / mse,
                   systematic_rmse=float(np.sqrt(max(mse - noise_ms, 0.0))))


@dataclass(frozen=True)
class IntervalRow:
    """One score of one evaluation (and task), with its bootstrap interval over one resampling unit."""

    evaluation: str
    task: str
    unit: str
    n_cells: int
    score: str
    value: float
    low: float
    high: float


def cell_mean_noise(windows: pd.DataFrame) -> pd.DataFrame:
    """Return per cell the number of repetitions and the SE [%] of the measured cell mean over repetitions."""
    per_repetition = windows.groupby([*CELL_KEY, REPETITION])[ENERGY_J].mean()
    grouped = per_repetition.groupby(level=list(CELL_KEY))
    noise = pd.DataFrame({N_REP: grouped.size(),
                          SE: 100 * grouped.std(ddof=1) / grouped.mean() / np.sqrt(grouped.size())})
    return noise.reset_index()


def final_cells(cells: pd.DataFrame, noise: pd.DataFrame, evaluation: str) -> pd.DataFrame:
    """Return the final rung's cells of one evaluation with their noise (cells with repeated runs only)."""
    config = load_config(DEFAULT_CONFIG)
    estimator = str(config.estimator["_target_"]).rsplit(".", 1)[-1]
    assert config.final_rung, "config has no final_rung"
    part = cells[(cells["rung"] == config.final_rung) & (cells["estimator"] == estimator)
                 & (cells["evaluation"] == evaluation)]
    assert len(part), f"no cells of {config.final_rung} / {estimator} on {evaluation}"
    joined = part.merge(noise, on=list(CELL_KEY), how="left", validate="one_to_one")
    assert joined[N_REP].notna().all(), f"{evaluation}: a cell without windows"
    kept = joined[joined[N_REP] >= MIN_REPETITIONS].reset_index(drop=True)
    # Cells with one repetition have no noise estimate; they must stay rare or the scores change meaning.
    assert len(kept) >= 0.95 * len(joined), f"{evaluation}: {len(joined) - len(kept)} cells without repetitions"
    return kept


def score_intervals(part: pd.DataFrame, evaluation: str, task: str, resampler: Resampler, seed: int
                    ) -> list[IntervalRow]:
    """Return every score of ``part`` with its percentile bootstrap interval over the resampler's unit."""
    ape, se = part[CELL_APE].to_numpy(float), part[SE].to_numpy(float)
    point = asdict(ErrorScores.of(ape, se))
    draws = [asdict(ErrorScores.of(ape[i], se[i])) for i in resampler.draws(part, N_BOOTSTRAP, np.random.default_rng(seed))]
    tail = (1 - CONFIDENCE) / 2
    return [IntervalRow(evaluation=evaluation, task=task, unit=resampler.name, n_cells=len(part), score=name,
                        value=value, low=float(np.quantile([d[name] for d in draws], tail)),
                        high=float(np.quantile([d[name] for d in draws], 1 - tail)))
            for name, value in point.items()]


def evaluation_rows(part: pd.DataFrame, evaluation: str, seed: int) -> list[IntervalRow]:
    """Return pooled rows (cell and cluster bootstrap) and per-task rows (cell bootstrap) of one evaluation."""
    rows = [row for resampler in (CellBootstrap(), ClusterBootstrap())
            for row in score_intervals(part, evaluation, "all", resampler, seed)]
    # Within one task only four LLM clusters exist, too few for a cluster bootstrap: cells only.
    for task, cells in part.groupby(TASK, sort=True):
        rows += score_intervals(cells.reset_index(drop=True), evaluation, str(task), CellBootstrap(), seed)
    return rows


@dataclass(frozen=True)
class BfclInterval:
    """Median absolute cell error of one LLM on BFCL with its bootstrap interval over serving cells [%]."""

    model: str
    inputs: str
    n_cells: int
    n_draws: int
    median: float
    low: float
    high: float


def protocol_frame(cells: dict[str, pd.DataFrame], rung: str, seed: int) -> pd.DataFrame:
    """Return the mean and median error with intervals per LLM and calling protocol (descriptive split)."""
    rows = []
    for inputs, table in cells.items():
        for protocol, part in table.groupby("file_type", sort=True):
            matrix = bfcl_matrix(part, rung)
            for score, statistic in (("mean", np.mean), ("median", np.median)):
                rows += [{"protocol": protocol, "score": score} | asdict(row)
                         for row in bfcl_intervals(matrix, inputs, seed, statistic)]
            rows.append({"protocol": protocol, "score": "mean"} | asdict(average_interval(matrix, inputs, seed)))
    return pd.DataFrame(rows).rename(columns={"median": "value"})


def average_interval(matrices: dict[str, np.ndarray], inputs: str, seed: int) -> BfclInterval:
    """Return the draw-mean of the mean error over the cells of all LLMs; cells are resampled within each LLM.

    The LLMs are fixed (three or four are too few to resample), so the interval holds for these LLMs.
    """
    rng, tail = np.random.default_rng(seed), (1 - CONFIDENCE) / 2
    per_cell = [errors.mean(axis=0) for errors in matrices.values()]
    draws = [np.concatenate([c[rng.integers(0, len(c), len(c))] for c in per_cell]).mean() for _ in range(N_BOOTSTRAP)]
    pooled = np.concatenate(per_cell)
    return BfclInterval(model=AVERAGE, inputs=inputs, n_cells=len(pooled), n_draws=next(iter(matrices.values())).shape[0],
                        median=float(pooled.mean()), low=float(np.quantile(draws, tail)),
                        high=float(np.quantile(draws, 1 - tail)))


def bfcl_matrix(cells: pd.DataFrame, rung: str) -> dict[str, np.ndarray]:
    """Return per LLM a draws × cells matrix of absolute errors, cells aligned across draws.

    Cells without a ``pilot_seed`` column (measured inputs) form a single draw.
    """
    part = cells[(cells["rung"] == rung) & (cells["source"] == BFCL_SOURCE)]
    assert len(part), f"no BFCL cells of {rung} from {BFCL_SOURCE}"
    part = part if "pilot_seed" in part.columns else part.assign(pilot_seed=0)
    matrices = {}
    for model, rows in part.groupby("model", sort=True):
        table = rows.pivot_table(index="pilot_seed", columns=list(BFCL_CELL[1:]), values="signed_error_pct",
                                 aggfunc="first")
        assert not table.isna().to_numpy().any(), f"{model}: pilot draws scored different cells"
        matrices[str(model)] = np.abs(table.to_numpy(float))
    return matrices


def bfcl_intervals(matrices: dict[str, np.ndarray], inputs: str, seed: int,
                   statistic: Callable[..., np.ndarray] = np.median) -> list[BfclInterval]:
    """Return per LLM the draw-mean of ``statistic`` (default median) over cells with its cell bootstrap interval."""
    tail, rows = (1 - CONFIDENCE) / 2, []
    for model, errors in matrices.items():
        rng = np.random.default_rng(seed)
        n_cells = errors.shape[1]
        # Resample serving cells; the same cells enter every pilot draw of a resample.
        draws = [statistic(errors[:, rng.integers(0, n_cells, n_cells)], axis=1).mean() for _ in range(N_BOOTSTRAP)]
        rows.append(BfclInterval(model=model, inputs=inputs, n_cells=n_cells, n_draws=errors.shape[0],
                                 median=float(statistic(errors, axis=1).mean()), low=float(np.quantile(draws, tail)),
                                 high=float(np.quantile(draws, 1 - tail))))
    return rows


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=Path, required=True, help="cell_errors.csv of the energy-model run")
    parser.add_argument("--windows", type=Path, required=True, help="windows.csv of the same run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bfcl-cells", type=Path, help="transfer_cells.csv of scripts/bfcl_transfer.py (measured inputs)")
    parser.add_argument("--bfcl-draws", type=Path, help="predictive_transfer_draws.csv (inputs before the run)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the error intervals and noise shares of the final rung per evaluation."""
    args = parse_args(argv)
    cells = pd.read_csv(args.cells)
    windows = pd.read_csv(args.windows, usecols=[*CELL_KEY, REPETITION, ENERGY_J], low_memory=False)
    noise = cell_mean_noise(windows)
    rows = [row for evaluation in EVALUATIONS
            for row in evaluation_rows(final_cells(cells, noise, evaluation), evaluation, args.seed)]
    table = pd.DataFrame([asdict(row) for row in rows])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "model_error_intervals.csv", index=False)
    pooled = table[table["task"] == "all"].pivot_table(index=["evaluation", "score"], columns="unit",
                                                       values=["value", "low", "high"])
    print(pooled.round(2).to_string())
    # BFCL: per-LLM median error with its interval, measured and before the run.
    assert (args.bfcl_cells is None) == (args.bfcl_draws is None), "give both BFCL inputs or none"
    if args.bfcl_cells is not None:
        rung = load_config(DEFAULT_CONFIG).final_rung
        tables = {"measured": pd.read_csv(args.bfcl_cells), "before the run": pd.read_csv(args.bfcl_draws)}
        bfcl = [row for inputs, part in tables.items()
                for row in bfcl_intervals(bfcl_matrix(part, rung), inputs, args.seed)]
        protocols = protocol_frame(tables, rung, args.seed)
        protocols.to_csv(args.output_dir / "bfcl_protocol_error_intervals.csv", index=False)
        print(protocols.round(2).to_string(index=False))
        frame = pd.DataFrame([asdict(row) for row in bfcl])
        frame.to_csv(args.output_dir / "bfcl_error_intervals.csv", index=False)
        print(frame.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
