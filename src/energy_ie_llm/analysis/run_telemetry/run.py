"""Every telemetry source of one completed run, read once."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.run_telemetry.activity import GpuActivity, read_gpu_activity
from energy_ie_llm.analysis.run_telemetry.counters import CounterSource, CounterSourceSelector
from energy_ie_llm.analysis.run_telemetry.vllm import ServingConfig, read_gauges, read_serving_config, read_vllm_long
from energy_ie_llm.analysis.run_telemetry.windows import RequestGroup, read_request_groups


@dataclass(frozen=True)
class RunTelemetry:
    """The sources a run's serving description is computed from.

    Attributes:
        run_dir: The repetition directory holding ``artifacts/``.
        gauges: Running, waiting and KV-usage gauges at 1 s, indexed by timestamp.
        counters: The run's counter source (scraper CSV or Prometheus WAL).
        config: The served capacity and attention backend.
        activity: Per-GPU DCGM samples at 0.1 s.
        groups: Request groups ordered by start time.
    """

    run_dir: Path
    gauges: pd.DataFrame
    counters: CounterSource
    config: ServingConfig
    activity: GpuActivity
    groups: tuple[RequestGroup, ...]

    @property
    def artifacts(self) -> Path:
        """Return ``<run>/artifacts``."""
        return self.run_dir / "artifacts"


def load_run_telemetry(run_dir: Path, selector: CounterSourceSelector) -> RunTelemetry:
    """Read every telemetry source of one run.

    Args:
        run_dir: The repetition directory holding ``artifacts/`` and ``monitoring/``.
        selector: Strategy choosing where the run's counters are read from.

    Returns:
        The run's telemetry.
    """
    artifacts = run_dir / "artifacts"
    vllm_long = read_vllm_long(artifacts / "vllm_metrics.csv")
    counters = selector.open(run_dir, vllm_long)
    return RunTelemetry(
        run_dir=run_dir,
        gauges=read_gauges(vllm_long, artifacts / "vllm_metrics.csv"),
        counters=counters,
        config=read_serving_config(artifacts, counters),
        activity=read_gpu_activity(artifacts / "gpu_metrics.csv"),
        groups=read_request_groups(artifacts),
    )
