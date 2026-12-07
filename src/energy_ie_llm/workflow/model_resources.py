"""Model-specific resource resolution strategies for sweep materialization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from energy_ie_llm.workflow.interfaces import ModelResourceResolver
from energy_ie_llm.workflow.sweep_model import as_str

REQUIRED_SLURM_FIELDS = ("account", "nodes", "cpus_per_task", "gpus", "mem_mb", "runtime")
OPTIONAL_STEP_CPU_FIELDS = ("dcgm", "prometheus", "grafana", "vllm", "inference")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogModelResourceResolver(ModelResourceResolver):
    """Resolve model and scheme resources from an explicit in-config catalog.

    Attributes:
        catalog: Mapping keyed by concrete model name. Each model must contain a
            ``schemes`` mapping keyed by compression scheme. ``none`` identifies
            the uncompressed base model.
    """

    catalog: dict[str, Any]

    def resolve(self, model: str, scheme: str = "none") -> dict[str, Any]:
        """Return the validated resource profile for one model variant.

        Args:
            model: Concrete model axis value from a materialized sweep.
            scheme: Compression scheme selected for the run.

        Returns:
            Validated profile with copied ``slurm`` and ``vllm_defaults`` mappings.
        """
        assert model in self.catalog, f"missing model resource profile: {model}"
        base_profile = self.catalog[model]
        assert isinstance(base_profile, dict), f"model resource profile must be a mapping: {model}"
        label = f"{model}/{scheme}"
        profile = self._scheme_profile(model, scheme, base_profile)
        assert "slurm" in profile, f"model resource profile missing slurm: {label}"
        assert "vllm_defaults" in profile, f"model resource profile missing vllm_defaults: {label}"
        slurm = profile["slurm"]
        vllm_defaults = profile["vllm_defaults"]
        assert isinstance(slurm, dict), f"slurm profile must be a mapping: {label}"
        assert isinstance(vllm_defaults, dict), f"vllm_defaults must be a mapping: {label}"
        for field in REQUIRED_SLURM_FIELDS:
            assert field in slurm, f"slurm profile missing {field}: {label}"
        assert "tensor_parallel_size" in vllm_defaults, f"vllm_defaults missing tensor_parallel_size: {label}"

        gpus = int(slurm["gpus"])
        tensor_parallel_size = int(vllm_defaults["tensor_parallel_size"])
        assert gpus >= 1, f"slurm.gpus must be >= 1: {label}"
        assert tensor_parallel_size >= 1, f"tensor_parallel_size must be >= 1: {label}"
        # the earlier benchmark A.6 declares tensor_parallel_size "equal to physical GPU
        # count". An over-allocated GPU still draws idle power inside the
        # measured window, so an inequality here would silently inflate energy.
        assert gpus == tensor_parallel_size, (
            f"slurm.gpus must equal tensor_parallel_size for {label}: "
            f"{gpus} != {tensor_parallel_size}"
        )
        if "excluded_nodes" in slurm:
            excluded_nodes = slurm["excluded_nodes"]
            assert isinstance(excluded_nodes, (list, tuple, str)), (
                f"slurm.excluded_nodes must be a list or string: {label}"
            )
            if isinstance(excluded_nodes, (list, tuple)):
                assert all(isinstance(node, str) and node for node in excluded_nodes), (
                    f"slurm.excluded_nodes must contain nonempty strings: {label}"
                )
        # Whole-node allocation (sbatch --exclusive): node-level power (BMC telemetry) is
        # attributable to the job only when no other job shares the node.
        if "exclusive" in slurm:
            exclusive = slurm["exclusive"]
            assert isinstance(exclusive, bool), f"slurm.exclusive must be a YAML bool: {label}"
        if "step_cpus" in slurm:
            step_cpus = slurm["step_cpus"]
            assert isinstance(step_cpus, dict), f"slurm.step_cpus must be a mapping: {label}"
            for field in OPTIONAL_STEP_CPU_FIELDS:
                assert field in step_cpus, f"slurm.step_cpus missing {field}: {label}"
                value = step_cpus[field]
                assert isinstance(value, int) and not isinstance(value, bool), (
                    f"slurm.step_cpus.{field} must be an integer: {label}"
                )
                assert value >= 1, f"slurm.step_cpus.{field} must be >= 1: {label}"

        return {
            "profile": as_str(profile.get("profile", label)),
            "slurm": dict(slurm),
            "vllm_defaults": dict(vllm_defaults),
        }

    def _scheme_profile(self, model: str, scheme: str, base_profile: dict[str, Any]) -> dict[str, Any]:
        """Return the resource profile for one model/scheme pair.

        Args:
            model: Base model name.
            scheme: Compression scheme name.
            base_profile: Catalog entry for ``model``.

        Returns:
            Resource profile for the requested scheme, or the default
            unquantized ``none`` profile when the scheme-specific profile is
            absent.
        """
        schemes = base_profile.get("schemes", {})
        assert isinstance(schemes, dict), f"model schemes must be a mapping: {model}"
        if scheme not in schemes:
            LOGGER.warning(
                "missing model resource profile: %s/%s; falling back to %s/none",
                model,
                scheme,
                model,
            )
            assert "none" in schemes, f"missing model resource profile: {model}/none"
            scheme = "none"
        scheme_profile = schemes[scheme]
        assert isinstance(scheme_profile, dict), f"scheme resource profile must be a mapping: {model}/{scheme}"
        return scheme_profile
