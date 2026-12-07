"""Shared artifact filename strategies for evaluation runs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class ArtifactNameStrategy(ABC):
    """Interface for artifact filenames written inside one run directory."""

    @abstractmethod
    def gpu_metrics_csv(self) -> str:
        """Return the GPU metrics CSV filename."""

    @abstractmethod
    def vllm_metrics_csv(self) -> str:
        """Return the vLLM metrics CSV filename."""

    @abstractmethod
    def telemetry_audit_json(self) -> str:
        """Return the scraper startup and sampling-interval audit JSON filename."""

    @abstractmethod
    def server_config_json(self) -> str:
        """Return the server configuration JSON filename."""

    @abstractmethod
    def attention_backend_json(self) -> str:
        """Return the attention-backend decision and observation JSON filename."""

    @abstractmethod
    def allreduce_fusion_json(self) -> str:
        """Return the fused-allreduce decision and observation JSON filename."""

    @abstractmethod
    def quant_fp8_op_json(self) -> str:
        """Return the FP8 activation-quant request and observation JSON filename."""

    @abstractmethod
    def out_inference_json(self) -> str:
        """Return the inference wrapper metadata JSON filename."""

    @abstractmethod
    def prompt_cache_reset_report_json(self) -> str:
        """Return the between-prompt cache-reset report filename."""

    @abstractmethod
    def responses_json(self, prompt_label: str, variant_label: str | None = None) -> str:
        """Return the generated responses JSON filename."""

    @abstractmethod
    def task_metrics_json(
        self,
        task_key: str,
        prompt_label: str,
        variant_label: str | None = None,
    ) -> str:
        """Return the task-specific metric JSON filename."""

    @abstractmethod
    def telemetry_json(self, prompt_label: str, variant_label: str | None = None) -> str:
        """Return the request-window telemetry JSON filename."""

    @abstractmethod
    def mean_metrics_json(self, prompt_label: str, variant_label: str | None = None) -> str:
        """Return the canonical mean metrics JSON filename."""

    @abstractmethod
    def generated_results_json(
        self, language_label: str, prompt_label: str, variant_label: str | None = None
    ) -> str:
        """Return a Masakha generated-results JSON filename."""

    @abstractmethod
    def classification_report_txt(
        self, language_label: str, prompt_label: str, variant_label: str | None = None
    ) -> str:
        """Return a Masakha classification-report filename."""


@dataclass(frozen=True)
class StableRunArtifactNameStrategy(ArtifactNameStrategy):
    """Artifact names scoped by run directory rather than Slurm job id."""

    def gpu_metrics_csv(self) -> str:
        """Return the GPU metrics CSV filename."""
        return "gpu_metrics.csv"

    def vllm_metrics_csv(self) -> str:
        """Return the vLLM metrics CSV filename."""
        return "vllm_metrics.csv"

    def telemetry_audit_json(self) -> str:
        """Return the scraper startup and sampling-interval audit JSON filename."""
        return "telemetry_audit.json"

    def server_config_json(self) -> str:
        """Return the server configuration JSON filename."""
        return "server_config.json"

    def attention_backend_json(self) -> str:
        """Return the attention-backend decision and observation JSON filename."""
        return "attention_backend.json"

    def allreduce_fusion_json(self) -> str:
        """Return the fused-allreduce decision and observation JSON filename."""
        return "allreduce_fusion.json"

    def quant_fp8_op_json(self) -> str:
        """Return the FP8 activation-quant request and observation JSON filename."""
        return "quant_fp8_op.json"

    def prompt_cache_reset_report_json(self) -> str:
        """Return the between-prompt cache-reset report filename."""
        return "prompt_cache_reset_report.json"

    def out_inference_json(self) -> str:
        """Return the inference wrapper metadata JSON filename."""
        return "out_inference.json"

    def responses_json(self, prompt_label: str, variant_label: str | None = None) -> str:
        """Return the generated responses JSON filename."""
        return f"responses_{self._label(prompt_label, variant_label)}.json"

    def task_metrics_json(
        self,
        task_key: str,
        prompt_label: str,
        variant_label: str | None = None,
    ) -> str:
        """Return the task-specific metric JSON filename."""
        assert task_key in {"ner", "ee", "re", "bfcl"}, f"unsupported task metric prefix: {task_key}"
        return f"{task_key}_metrics_{self._label(prompt_label, variant_label)}.json"

    def telemetry_json(self, prompt_label: str, variant_label: str | None = None) -> str:
        """Return the request-window telemetry JSON filename."""
        return f"telemetry_{self._label(prompt_label, variant_label)}.json"

    def mean_metrics_json(self, prompt_label: str, variant_label: str | None = None) -> str:
        """Return the canonical mean metrics JSON filename."""
        return f"mean_metrics_{self._label(prompt_label, variant_label)}.json"

    def generated_results_json(
        self, language_label: str, prompt_label: str, variant_label: str | None = None
    ) -> str:
        """Return a Masakha generated-results JSON filename."""
        return f"generated_results_{language_label}_{self._label(prompt_label, variant_label)}.json"

    def classification_report_txt(
        self, language_label: str, prompt_label: str, variant_label: str | None = None
    ) -> str:
        """Return a Masakha classification-report filename."""
        return f"cls_report_{language_label}_{self._label(prompt_label, variant_label)}.txt"

    def _label(self, prompt_label: str, variant_label: str | None) -> str:
        """Return the prompt label with an optional format or decoding suffix."""
        assert prompt_label, "prompt_label must be non-empty"
        if not variant_label:
            return prompt_label
        return f"{prompt_label}_{variant_label}"


def stable_artifact_names() -> ArtifactNameStrategy:
    """Return the default stable artifact naming strategy."""
    return StableRunArtifactNameStrategy()
