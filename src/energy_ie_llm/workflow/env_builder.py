"""Runtime environment builder strategies for materialized sweep configs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from energy_ie_llm.compression.vllm_quant_fp8_op import DEFAULT_QUANT_FP8_OP_LEVEL
from energy_ie_llm.evaluation.artifact_names import stable_artifact_names
from energy_ie_llm.evaluation.generation_policy import GREEDY_SAMPLING
from energy_ie_llm.workflow.interfaces import RuntimeEnvBuilder
from energy_ie_llm.workflow.runtime_context import (
    RuntimeEndpoints,
    RuntimePaths,
    RuntimeVllmMetricsSettings,
    SweepRunEnvironment,
)
from energy_ie_llm.workflow.sweep_model import (
    POLICY_ATTENTION_BACKEND,
    PROFILED_NUM_GPU_BLOCKS,
    as_str,
    assert_no_task_config_runtime_env,
    attention_backend_as_str,
    enable_mfu_metrics_as_str,
    format_label,
    num_gpu_blocks_override_as_str,
    positive_int_as_str,
    prefix_nonce_as_str,
    sampling_as_str,
    tool_catalogue_size_as_str,
)


def prompt_styles_tuple(value: Any) -> tuple[str, ...]:
    """Normalize prompt style config values to a typed tuple.

    Args:
        value: Prompt style selector from a materialized run config. New configs
            provide a list; older configs may still provide a comma-separated
            string.

    Returns:
        Non-empty tuple of prompt style identifiers as strings.
    """
    if isinstance(value, str):
        styles = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        styles = tuple(as_str(item) for item in value)
    assert styles, "prompt_styles must contain at least one style"
    return styles


def languages_tuple(value: Any) -> tuple[str, ...]:
    """Normalize a language-list value to a tuple of language codes.

    Args:
        value: Comma-separated string or iterable of language codes.

    Returns:
        Ordered tuple of language codes, or an empty tuple for no value.
    """
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    return tuple(as_str(item) for item in value)


def grouped_params(params: dict[str, Any]) -> dict[str, Any]:
    """Return grouped params from new or legacy materialized configs.

    Args:
        params: Parameter mapping from a materialized run config. New configs
            group values under ``inference``, ``decoding``, and ``vllm``;
            older configs may provide one flat mapping.

    Returns:
        Grouped parameter mapping with the three runtime families required by
        the current runner.
    """
    if {"inference", "decoding", "vllm"}.issubset(params):
        return params
    return {
        "inference": {
            "prompt_styles": params["prompt_styles"],
            "max_concurrency": params["max_concurrency"],
            "max_new_tokens": params["max_new_tokens"],
            "sample_limit": params["sample_limit"],
            "sampling": params.get("sampling", GREEDY_SAMPLING),
            "tool_catalogue_size": params.get("tool_catalogue_size", 0),
            "prefix_nonce": params.get("prefix_nonce", "none"),
        },
        "decoding": {"format": params["format"]},
        "vllm": {
            "max_model_len": params["max_model_len"],
            "max_num_seqs": params["max_num_seqs"],
            "max_num_batched_tokens": params["max_num_batched_tokens"],
            "kv_cache_dtype": params["kv_cache_dtype"],
            "block_size": params["block_size"],
            "dtype": params["dtype"],
            "enable_prefix_caching": params["enable_prefix_caching"],
            "enable_chunked_prefill": params["enable_chunked_prefill"],
            "calculate_kv_scales": params["calculate_kv_scales"],
            "enforce_eager": params.get("enforce_eager", True),
            "language_model_only": params.get("language_model_only", False),
            "async_scheduling": params.get("async_scheduling", "auto"),
            "mamba_ssm_cache_dtype": params.get("mamba_ssm_cache_dtype", "auto"),
            "quant_fp8_op": params.get("quant_fp8_op", DEFAULT_QUANT_FP8_OP_LEVEL),
            "num_gpu_blocks_override": params.get(
                "num_gpu_blocks_override", PROFILED_NUM_GPU_BLOCKS
            ),
            "attention_backend": params.get("attention_backend", POLICY_ATTENTION_BACKEND),
            "enable_mfu_metrics": params.get("enable_mfu_metrics", False),
            "enable_thinking": params.get("enable_thinking", "auto"),
            "tensor_parallel_size": params["tensor_parallel_size"],
            "gpu_memory_util": params["gpu_memory_util"],
        },
    }


@dataclass(frozen=True)
class LegacySweepEnvBuilder(RuntimeEnvBuilder):
    """Build the current ``SWEEP_*`` environment contract.

    The active shell inference wrappers still read environment variables rather
    than typed Python objects. This strategy keeps that compatibility layer
    explicit and replaceable.
    """

    def build(self, cfg: dict[str, Any]) -> SweepRunEnvironment:
        """Return typed sweep environment values for one run config.

        Args:
            cfg: Materialized config containing ``run``, ``params``, and
                optional ``runtime_env`` mappings.

        Returns:
            Typed sweep environment consumed by the runner and rendered to
            legacy ``SWEEP_*`` values at process boundaries.
        """
        params = grouped_params(cfg["params"])
        inference = params["inference"]
        decoding = params["decoding"]
        vllm = params["vllm"]
        run = cfg["run"]
        runtime_env = {key: as_str(value) for key, value in cfg.get("runtime_env", {}).items()}
        assert_no_task_config_runtime_env(
            runtime_env,
            "runtime_env cannot contain task config keys; use top-level materialized config fields instead",
        )
        runtime_languages = languages_tuple(runtime_env.pop("SWEEP_LANGUAGES", None))
        assert "SWEEP_LANGUAGE" not in runtime_env, "SWEEP_LANGUAGE is not supported; use SWEEP_LANGUAGES"
        assert "language" not in run, "run.language is not supported; use run.languages"
        languages = languages_tuple(run.get("languages")) or runtime_languages
        return SweepRunEnvironment(
            model=as_str(run["model"]),
            base_model=as_str(run.get("base_model", run["model"])),
            scheme=as_str(run.get("scheme", "none")),
            algorithm=as_str(run.get("algorithm", "none")),
            calibration_dataset=as_str(run.get("calibration_dataset", "none")),
            compression_artifact_id=as_str(run.get("compression_artifact_id", "")),
            serving_quantization=as_str(run.get("serving_quantization", "")),
            param_changed=as_str(run["param_changed"]),
            param_value=as_str(run["param_value"]),
            artifact_experiment=as_str(run["artifact_experiment"]),
            artifacts_base=as_str(run["artifacts_base"]),
            repetition_index=as_str(run.get("repetition_index", 1)),
            repetition_count=as_str(run.get("repetition_count", 1)),
            repetition_seed=as_str(run["repetition_seed"]),
            prompt_styles=prompt_styles_tuple(inference["prompt_styles"]),
            max_concurrency=positive_int_as_str(
                inference["max_concurrency"],
                "params.inference.max_concurrency",
            ),
            max_new_tokens=as_str(inference["max_new_tokens"]),
            sample_limit=as_str(inference["sample_limit"]),
            sampling=sampling_as_str(
                inference.get("sampling", GREEDY_SAMPLING), "params.inference.sampling"
            ),
            tool_catalogue_size=tool_catalogue_size_as_str(
                inference.get("tool_catalogue_size", 0), "params.inference.tool_catalogue_size"
            ),
            prefix_nonce=prefix_nonce_as_str(inference.get("prefix_nonce", "none"), "params.inference.prefix_nonce"),
            format_mode=format_label(decoding["format"]),
            max_model_len=as_str(vllm["max_model_len"]),
            max_num_seqs=as_str(vllm["max_num_seqs"]),
            max_num_batched_tokens=as_str(vllm["max_num_batched_tokens"]),
            kv_cache_dtype=as_str(vllm["kv_cache_dtype"]),
            block_size=as_str(vllm["block_size"]),
            dtype=as_str(vllm["dtype"]),
            enable_prefix_caching=as_str(vllm["enable_prefix_caching"]),
            enable_chunked_prefill=as_str(vllm["enable_chunked_prefill"]),
            calculate_kv_scales=as_str(vllm["calculate_kv_scales"]),
            enforce_eager=as_str(vllm.get("enforce_eager", True)),
            language_model_only=as_str(vllm.get("language_model_only", False)),
            enable_thinking=as_str(vllm.get("enable_thinking", "auto")),
            tensor_parallel_size=as_str(vllm["tensor_parallel_size"]),
            gpu_memory_util=as_str(vllm["gpu_memory_util"]),
            async_scheduling=as_str(vllm.get("async_scheduling", "auto")),
            mamba_ssm_cache_dtype=as_str(vllm.get("mamba_ssm_cache_dtype", "auto")),
            quant_fp8_op=as_str(vllm.get("quant_fp8_op", DEFAULT_QUANT_FP8_OP_LEVEL)),
            num_gpu_blocks_override=num_gpu_blocks_override_as_str(
                vllm.get("num_gpu_blocks_override", PROFILED_NUM_GPU_BLOCKS),
                "params.vllm.num_gpu_blocks_override",
            ),
            attention_backend=attention_backend_as_str(
                vllm.get("attention_backend", POLICY_ATTENTION_BACKEND),
                "params.vllm.attention_backend",
            ),
            enable_mfu_metrics=enable_mfu_metrics_as_str(
                vllm.get("enable_mfu_metrics", False), "params.vllm.enable_mfu_metrics"
            ),
            languages=languages,
            extra=tuple(sorted(runtime_env.items())),
        )


def render_process_env(
    sweep_env: SweepRunEnvironment,
    paths: RuntimePaths,
    endpoints: RuntimeEndpoints,
    slurm_job_id: str,
    node_name: str,
    metrics_interval_ms: int,
    metrics_http_timeout_seconds: float,
    vllm_metrics: RuntimeVllmMetricsSettings,
    file_type: str,
    constraint: str,
    backend: str,
    experiment_subdir: Path,
    inference_keepalive_timeout: float = 15.0,
) -> dict[str, str]:
    """Render typed runtime values to the legacy process environment.

    Args:
        sweep_env: Typed sweep values for the run.
        paths: Typed filesystem paths for this run.
        endpoints: Runtime HTTP endpoints for this run.
        slurm_job_id: Slurm job id or ``"local"``.
        node_name: Allocated node name or local hostname.
        metrics_interval_ms: GPU metrics polling interval.
        metrics_http_timeout_seconds: Per-request DCGM scraper HTTP timeout.
        vllm_metrics: Project-owned vLLM metrics scraper settings.
        file_type: Output file type from ``format_mode``.
        constraint: Constraint payload type from ``format_mode``.
        backend: Structured-output backend from ``format_mode``.
        experiment_subdir: Runtime-relative task experiment directory.
        inference_keepalive_timeout: Idle HTTP connection lifetime for vLLM
            client sessions.

    Returns:
        String-only environment mapping passed to shell wrappers and
        subprocesses.
    """
    artifact_names = stable_artifact_names()
    env = sweep_env.sweep_env()
    env.update(
        {
            "REPO_ROOT": str(paths.repo_root),
            "RUN_DIR": str(paths.run_dir),
            "ENV_FILE": str(paths.env_file),
            "VENV_PATH": str(paths.venv_path),
            "MODEL_NAME": sweep_env.model,
            "BASE_MODEL_NAME": sweep_env.base_model,
            "MODEL_BASE_DIR": str(paths.model_base_dir),
            "HOST_MODEL": str(paths.host_model),
            "ARTIFACTS_DIR": str(paths.artifacts_dir),
            "CACHE_ROOT_DIR": str(paths.cache_root_dir),
            "METRICS_INTERVAL_MS": str(metrics_interval_ms),
            "ENERGY_IE_METRICS_HTTP_TIMEOUT_SECONDS": str(metrics_http_timeout_seconds),
            "ENERGY_IE_VLLM_CLIENT_KEEPALIVE_TIMEOUT": str(inference_keepalive_timeout),
            "METRICS_VLLM_URL": endpoints.vllm_metrics_url,
            "METRICS_VLLM_CSV": str(paths.artifacts_dir / artifact_names.vllm_metrics_csv()),
            "METRICS_VLLM_ALLOWLIST": ",".join(vllm_metrics.names),
            "METRICS_VLLM_INTERVAL_MS": str(vllm_metrics.interval_ms),
            "METRICS_VLLM_HTTP_TIMEOUT_S": str(vllm_metrics.http_timeout_s),
            "SLURM_JOB_ID": slurm_job_id,
            "JOB_ID": slurm_job_id,
            "NODE_NAME": node_name,
            "CHAT_URL": endpoints.chat_url,
            "COMPLETIONS_URL": endpoints.completions_url,
            "ENERGY_URL": endpoints.energy_url,
            "PROMETHEUS_URL": endpoints.prometheus_url,
            "GRAFANA_URL": endpoints.grafana_url,
            "METRICS_CSV": str(paths.artifacts_dir / artifact_names.gpu_metrics_csv()),
            "ARTIFACT_EXPERIMENT_NAME": sweep_env.artifact_experiment,
            "SWEEP_FILE_TYPE": file_type,
            "SWEEP_CONSTRAINT": constraint,
            "SWEEP_STRUCTURED_OUTPUTS_BACKEND": backend,
            "INFERENCE_TASK": str(paths.inference_task),
        }
    )
    return env
