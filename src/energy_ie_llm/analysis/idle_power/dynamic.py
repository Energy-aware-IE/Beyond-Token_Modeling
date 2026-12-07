"""Split each prompt style's corrected energy into a static (idle) and a dynamic part.

``energy_corrected`` integrates the DCGM counter between the first and last active
sample, so it contains the idle draw over ``latency_corrected``. With the run's idle
power ``P_idle`` (summed over GPUs, like the corrected energy):

    E_static = P_idle * latency_corrected
    E_dyn    = energy_corrected - E_static

For multilingual tasks both inputs are unweighted language means, so the split is
the language mean of the per-language splits. The positivity check therefore sees
only the language mean, because the split reads the prompt-level means only; a
single language with a non-positive split would pass unnoticed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MEAN_METRICS_GLOB = "mean_metrics_prompt*.json"
MEAN_METRICS_PREFIX = "mean_metrics_prompt"
ENERGY_FIELD = "energy_corrected"
LATENCY_FIELD = "latency_corrected"


@dataclass(frozen=True)
class PromptEnergy:
    """Corrected energy and active time of one prompt style, as the evaluator wrote them."""

    prompt_style: str
    energy_corrected_j: float
    latency_corrected_s: float

    def __post_init__(self) -> None:
        """Reject values the split cannot use."""
        assert math.isfinite(self.energy_corrected_j) and self.energy_corrected_j > 0.0, (
            f"prompt {self.prompt_style}: energy_corrected must be finite and positive"
        )
        assert math.isfinite(self.latency_corrected_s) and self.latency_corrected_s > 0.0, (
            f"prompt {self.prompt_style}: latency_corrected must be finite and positive"
        )


@dataclass(frozen=True)
class PromptDynamicEnergy:
    """Static/dynamic split of one prompt style's corrected energy.

    Attributes:
        energy: The evaluator's corrected energy and active time.
        energy_static_j: ``P_idle * latency_corrected``.
        energy_dynamic_j: ``energy_corrected - energy_static``.
    """

    energy: PromptEnergy
    energy_static_j: float
    energy_dynamic_j: float

    @property
    def dynamic_fraction(self) -> float:
        """Share of the corrected energy above the idle draw."""
        return self.energy_dynamic_j / self.energy.energy_corrected_j

    def to_json(self) -> dict[str, object]:
        """Return a JSON-serializable mapping."""
        return {
            "prompt_style": self.energy.prompt_style,
            "energy_corrected_j": self.energy.energy_corrected_j,
            "latency_corrected_s": self.energy.latency_corrected_s,
            "energy_static_j": self.energy_static_j,
            "energy_dynamic_j": self.energy_dynamic_j,
            "dynamic_fraction": self.dynamic_fraction,
        }


def split_energy(energy: PromptEnergy, p_idle_w: float) -> PromptDynamicEnergy:
    """Split one prompt style's corrected energy at the idle power.

    Args:
        energy: Corrected energy and active time of the prompt style.
        p_idle_w: Idle power of the run, summed over its GPUs.

    Returns:
        The static/dynamic split.
    """
    assert math.isfinite(p_idle_w) and p_idle_w > 0.0, f"idle power must be finite and positive: {p_idle_w}"
    static = p_idle_w * energy.latency_corrected_s
    dynamic = energy.energy_corrected_j - static
    # The active window averages several hundred watts; a non-positive remainder means
    # the idle estimate or the corrected window is wrong, not a cheap prompt style.
    assert dynamic > 0.0, (
        f"prompt {energy.prompt_style}: idle energy {static:.1f} J exceeds corrected energy "
        f"{energy.energy_corrected_j:.1f} J"
    )
    return PromptDynamicEnergy(energy=energy, energy_static_j=static, energy_dynamic_j=dynamic)


def read_prompt_energies(artifacts_dir: Path) -> tuple[PromptEnergy, ...]:
    """Read the corrected energy and active time of every prompt style of one run.

    Args:
        artifacts_dir: ``<run>/artifacts``.

    Returns:
        One entry per ``mean_metrics_prompt*.json``, ordered by prompt style.
    """
    paths = sorted(artifacts_dir.glob(MEAN_METRICS_GLOB))
    assert paths, f"no per-prompt mean metrics under {artifacts_dir}"
    return tuple(prompt_energy(path) for path in paths)


def prompt_energy(path: Path) -> PromptEnergy:
    """Read one ``mean_metrics_prompt<style>.json`` file."""
    assert path.stem.startswith(MEAN_METRICS_PREFIX), f"unexpected mean metrics filename {path.name}"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, Mapping), f"mean metrics must be a mapping: {path}"
    missing = [field for field in (ENERGY_FIELD, LATENCY_FIELD) if field not in payload]
    assert not missing, f"{path} lacks {missing}"
    return PromptEnergy(
        prompt_style=path.stem[len(MEAN_METRICS_PREFIX) :],
        energy_corrected_j=float(payload[ENERGY_FIELD]),
        latency_corrected_s=float(payload[LATENCY_FIELD]),
    )
