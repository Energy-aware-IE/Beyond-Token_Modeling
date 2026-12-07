"""Plan the BMC telemetry downloads: one row per run of an energy-model window table."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Window-table columns this module reads (energy_model.collect writes them).
RUN_KEY = ["study", "cell", "repetition"]
WINDOW_COLUMNS = [*RUN_KEY, "node", "n_gpus", "active_start", "active_end", "energy_j"]
# Run timestamps are naive local times on the cluster (DCGM CSV and window table alike).
LOCAL_TZ = "Europe/Berlin"


@dataclass(frozen=True)
class RunGpus:
    """Node and GPUs one run measured, from its ``logs/selected_gpus.json``.

    Attributes:
        node: Compute node name, e.g. ``c81``.
        pci_bus_ids: PCI bus ids of the run's GPUs, in the order the runner selected them.
    """

    node: str
    pci_bus_ids: tuple[str, ...]


def read_run_gpus(run_dir: Path) -> RunGpus:
    """Read node and GPU PCI bus ids of one repetition directory; fail if the record is missing or empty."""
    path = run_dir / "logs" / "selected_gpus.json"
    assert path.is_file(), f"no GPU selection record: {path}"
    record = json.loads(path.read_text())
    gpus = tuple(str(gpu["pci_bus_id"]) for gpu in record["selected_gpus"])
    assert gpus, f"empty GPU selection: {path}"
    return RunGpus(node=str(record["node"]), pci_bus_ids=gpus)


@dataclass(frozen=True)
class StudyRoots:
    """Where each study's runs live (``<root>/outputs/runs/<study>/<cell>/rep<k>``).

    Attributes:
        roots: Data root per study name.
    """

    roots: Mapping[str, str]

    def run_dir(self, study: str, cell: str, repetition: int) -> Path:
        """Return the repetition directory of one run."""
        assert study in self.roots, f"no data root configured for study {study}"
        return Path(self.roots[study]) / "outputs" / "runs" / study / cell / f"rep{int(repetition)}"


def local_epoch(stamps: pd.Series) -> pd.Series:
    """Convert naive local ISO timestamps to POSIX seconds."""
    # The window table mixes ISO stamps with and without microseconds.
    parsed = pd.to_datetime(stamps, format="ISO8601").dt.tz_localize(LOCAL_TZ)
    return (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def plan_runs(windows: pd.DataFrame, roots: StudyRoots, pad_s: float) -> pd.DataFrame:
    """One row per run: run directory, node, PCI bus ids and the padded span of its windows (POSIX s).

    Asserts that the node in the window table equals the node the run recorded, and that the number of recorded
    GPUs equals the table's ``n_gpus``.
    """
    missing = sorted(set(WINDOW_COLUMNS) - set(windows.columns))
    assert not missing, f"window table lacks {missing}"
    assert pad_s >= 0, "pad_s must be >= 0"
    spans = windows.assign(t0=local_epoch(windows["active_start"]), t1=local_epoch(windows["active_end"]))
    runs = spans.groupby(RUN_KEY).agg(node=("node", "first"), n_gpus=("n_gpus", "first"),
                                      t0=("t0", "min"), t1=("t1", "max")).reset_index()
    rows = []
    for run in runs.itertuples(index=False):
        run_dir = roots.run_dir(run.study, run.cell, run.repetition)
        gpus = read_run_gpus(run_dir)
        assert gpus.node == run.node, f"{run_dir}: node {gpus.node} != window table {run.node}"
        assert len(gpus.pci_bus_ids) == int(run.n_gpus), f"{run_dir}: {len(gpus.pci_bus_ids)} GPUs != n_gpus {run.n_gpus}"
        rows.append({**run._asdict(), "run_dir": str(run_dir), "pci_bus_ids": ",".join(gpus.pci_bus_ids),
                     "fetch_t0": run.t0 - pad_s, "fetch_t1": run.t1 + pad_s})
    return pd.DataFrame(rows)
