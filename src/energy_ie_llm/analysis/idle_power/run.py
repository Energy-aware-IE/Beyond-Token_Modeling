"""Idle power and dynamic energy of one completed run, written as ``idle_power.json``."""

from __future__ import annotations

import json
import os
import statistics
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from hydra.utils import instantiate

from energy_ie_llm.analysis.idle_power.dynamic import (
    PromptDynamicEnergy,
    read_prompt_energies,
    split_energy,
)
from energy_ie_llm.analysis.idle_power.estimator import (
    GpuIdlePower,
    IdlePowerEstimator,
    read_gpu_samples,
    samples_within,
    total_idle_power,
)
from energy_ie_llm.analysis.idle_power.windows import IdleWindow, IdleWindowSelector
from energy_ie_llm.analysis.run_telemetry.windows import read_request_groups

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RunIdlePower:
    """Idle power of one run, the windows it came from, and the per-prompt energy split.

    Attributes:
        run_id: Manifest identifier of the repetition.
        gpus: Per-GPU idle estimates.
        windows: Idle windows the samples were taken from.
        prompts: Static/dynamic split of every prompt style's corrected energy.
        settings: Strategy targets and parameters that produced the estimate
            (opaque provenance, read-only).
    """

    run_id: str
    gpus: tuple[GpuIdlePower, ...]
    windows: tuple[IdleWindow, ...]
    prompts: tuple[PromptDynamicEnergy, ...]
    settings: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Require at least one GPU, window, and prompt style."""
        assert self.gpus, f"{self.run_id}: no GPU idle estimates"
        assert self.windows, f"{self.run_id}: no idle windows"
        assert self.prompts, f"{self.run_id}: no prompt styles"

    @property
    def p_idle_w(self) -> float:
        """Idle power of the run, summed over GPUs like the corrected energy."""
        return total_idle_power(self.gpus)

    @property
    def energy_dynamic_j(self) -> float:
        """Prompt-style mean of the dynamic energy (the study table's prompt reduction)."""
        return statistics.fmean(prompt.energy_dynamic_j for prompt in self.prompts)

    @property
    def energy_static_j(self) -> float:
        """Prompt-style mean of the static energy."""
        return statistics.fmean(prompt.energy_static_j for prompt in self.prompts)

    def to_json(self) -> dict[str, Any]:
        """Return the ``idle_power.json`` payload."""
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "p_idle_w": self.p_idle_w,
            "energy_static_j": self.energy_static_j,
            "energy_dynamic_j": self.energy_dynamic_j,
            "idle_seconds": sum(window.seconds for window in self.windows),
            "gpus": [{**asdict(gpu), "iqr_w": gpu.iqr_w, "counter_gap": gpu.counter_gap} for gpu in self.gpus],
            "prompts": [prompt.to_json() for prompt in self.prompts],
            "windows": [window.to_json() for window in self.windows],
            "settings": {name: dict(value) for name, value in self.settings.items()},
        }


@dataclass(frozen=True)
class IdlePowerAnalyzer:
    """Compose window selection, idle estimation, and the energy split for one run."""

    window_selector: IdleWindowSelector
    estimator: IdlePowerEstimator

    def analyze(self, run_id: str, artifacts_dir: Path) -> RunIdlePower:
        """Estimate the idle power of one run and split its corrected energy.

        Args:
            run_id: Manifest identifier of the repetition.
            artifacts_dir: ``<run>/artifacts``.

        Returns:
            The run's idle power result.
        """
        samples = read_gpu_samples(artifacts_dir)
        windows = self.window_selector.select(
            read_request_groups(artifacts_dir),
            telemetry_start=samples["timestamp"].iloc[0].to_pydatetime(),
            telemetry_end=samples["timestamp"].iloc[-1].to_pydatetime(),
        )
        assert windows, f"{run_id}: the request groups leave no idle window inside the telemetry span"
        gpus = self.estimator.estimate(samples_within(samples, windows))
        # The corrected energy sums every GPU of the run, so the idle power must too.
        assert {gpu.gpu for gpu in gpus} == set(samples["gpu"].astype(str)), (
            f"{run_id}: idle estimate does not cover every GPU of the telemetry"
        )
        p_idle_w = total_idle_power(gpus)
        prompts = tuple(split_energy(energy, p_idle_w) for energy in read_prompt_energies(artifacts_dir))
        return RunIdlePower(run_id=run_id, gpus=gpus, windows=windows, prompts=prompts, settings=self.settings())

    def settings(self) -> Mapping[str, Mapping[str, Any]]:
        """Return the strategy configs, in the form ``build_analyzer`` instantiates."""
        return MappingProxyType(
            {
                "window_selector": MappingProxyType(self.window_selector.settings()),
                "estimator": MappingProxyType(self.estimator.settings()),
            }
        )


def build_analyzer(config: Mapping[str, Any]) -> IdlePowerAnalyzer:
    """Instantiate the analyzer from ``{window_selector: {_target_...}, estimator: {_target_...}}``.

    Args:
        config: Strategy configs in Hydra ``_target_`` form.

    Returns:
        Analyzer composed of the configured strategies.
    """
    missing = sorted({"window_selector", "estimator"} - set(config))
    assert not missing, f"idle power config lacks {missing}"
    selector = instantiate(dict(config["window_selector"]))
    estimator = instantiate(dict(config["estimator"]))
    assert isinstance(selector, IdleWindowSelector), f"window_selector must be an IdleWindowSelector, got {selector!r}"
    assert isinstance(estimator, IdlePowerEstimator), f"estimator must be an IdlePowerEstimator, got {estimator!r}"
    return IdlePowerAnalyzer(window_selector=selector, estimator=estimator)


def write_run_idle_power(result: RunIdlePower, output: Path) -> None:
    """Write ``idle_power.json`` atomically (temporary file, then rename).

    Args:
        result: The run's idle power result.
        output: Destination path.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result.to_json(), indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
