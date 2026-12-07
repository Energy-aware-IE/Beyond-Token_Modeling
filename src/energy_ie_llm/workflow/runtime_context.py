"""Typed runtime context objects for one supervised sweep run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from energy_ie_llm.compression.vllm_allreduce_fusion import AllReduceFusionDecision
from energy_ie_llm.compression.vllm_attention_backend import AttentionBackendDecision
from energy_ie_llm.compression.vllm_quant_fp8_op import (
    DEFAULT_QUANT_FP8_OP_LEVEL,
    QuantFp8OpStrategy,
)
from energy_ie_llm.evaluation.generation_policy import GREEDY_SAMPLING
from energy_ie_llm.evaluation.quality_checks import QualityCheckConfig
from energy_ie_llm.telemetry.staging import StagedDirectory
from energy_ie_llm.telemetry.validation import TelemetryValidationConfig
from energy_ie_llm.workflow.cpu_pinning import CoreOrderingStrategy
from energy_ie_llm.workflow.interfaces import TaskRuntime
from energy_ie_llm.workflow.ports import RuntimePortLease
from energy_ie_llm.workflow.sweep_model import (
    MAMBA_SSM_CACHE_DTYPES,
    POLICY_ATTENTION_BACKEND,
    PROFILED_NUM_GPU_BLOCKS,
    attention_backend_as_str,
    enable_mfu_metrics_as_str,
    num_gpu_blocks_override_as_str,
    positive_int_as_str,
    prefix_nonce_as_str,
    sampling_as_str,
    tool_catalogue_size_as_str,
)


@dataclass(frozen=True)
class RuntimeImages:
    """Container images used by supervised runtime stages.

    Attributes:
        vllm_sif: Singularity image used for the vLLM serving stage.
        dcgm_exporter: DCGM exporter image reference.
        prometheus: Prometheus image reference.
        grafana: Grafana image reference.
    """

    vllm_sif: Path
    dcgm_exporter: str
    prometheus: str
    grafana: str


@dataclass(frozen=True)
class RuntimeMounts:
    """Container mount targets used by runtime command templates.

    Attributes:
        monitoring: In-container monitoring directory.
        templates: In-container prompt or chat template directory.
        cache_root: In-container root for all writable runtime caches.
        triton_cache: In-container Triton cache directory.
        dcgm_exporter_collectors: In-container DCGM exporter collectors CSV path.
    """

    monitoring: str
    templates: str
    cache_root: str
    triton_cache: str
    dcgm_exporter_collectors: str


@dataclass(frozen=True)
class RuntimePorts:
    """Network ports exposed by supervised runtime stages.

    Attributes:
        vllm: vLLM OpenAI-compatible server port.
        dcgm: DCGM exporter metrics port.
        prometheus: Prometheus HTTP port.
        grafana: Grafana HTTP port.
        lease: Optional node-local lease backing these ports.
    """

    vllm: int
    dcgm: int
    prometheus: int
    grafana: int
    lease: RuntimePortLease | None = None


@dataclass(frozen=True)
class RuntimeStepCpus:
    """CPU budgets of the supervised stages, each pinned to its own cores.

    Attributes:
        dcgm: CPU count for the DCGM exporter step.
        prometheus: CPU count for the Prometheus step.
        grafana: CPU count for the Grafana step.
        vllm: CPU count for the vLLM serving step.
        inference: CPU count for the Python inference step.
    """

    dcgm: int
    prometheus: int
    grafana: int
    vllm: int
    inference: int


@dataclass(frozen=True)
class SweepRunEnvironment:
    """Typed sweep/runtime values derived from one materialized config.

    Attributes:
        model: Served model identifier selected for the run.
        base_model: Uncompressed source model identifier.
        scheme: Compression scheme or ``"none"``.
        algorithm: Compression algorithm or ``"none"``.
        calibration_dataset: Calibration dataset or ``"none"``.
        compression_artifact_id: Shared compressed artifact identifier.
        serving_quantization: vLLM quantization backend selector, when needed.
        param_changed: Sweep parameter changed for this run, or ``"BASELINE"``.
        param_value: Human-readable changed parameter value label.
        artifact_experiment: artifact experiment name for the run.
        artifacts_base: Run artifact directory retained for compatibility env.
        repetition_index: One-based physical repetition index.
        repetition_count: Total repetitions configured for this sweep.
        repetition_seed: vLLM server seed selected for this repetition.
        prompt_styles: Prompt style identifiers selected for this run.
        max_concurrency: Maximum concurrent inference requests.
        max_new_tokens: Maximum generated token count.
        sample_limit: Dataset sample limit.
        format_mode: Semantic ``file_type__constraint__backend`` format label.
        max_model_len: vLLM maximum model length.
        max_num_seqs: vLLM maximum sequence count.
        max_num_batched_tokens: vLLM maximum batched token count.
        kv_cache_dtype: vLLM KV-cache dtype.
        block_size: vLLM block size.
        dtype: vLLM model dtype.
        enable_prefix_caching: Whether vLLM prefix caching is enabled.
        enable_chunked_prefill: Whether vLLM chunked prefill is enabled.
        calculate_kv_scales: Whether vLLM should calculate KV scales.
        enforce_eager: Whether vLLM should disable graph compilation/capture.
        language_model_only: Whether vLLM should disable multimodal inputs.
        sampling: Evaluator sampling level (``greedy`` or ``model_default``).
        tool_catalogue_size: Extra BFCL function docs before each item's own (prefix-cache study).
        prefix_nonce: ``none`` or ``timestamp`` at the top of the BFCL system prompt (prefix-cache study).
        enable_thinking: Whether vLLM should force chat-template thinking on,
            force it off, or leave model/template defaults unchanged.
        tensor_parallel_size: vLLM tensor parallel size.
        gpu_memory_util: vLLM GPU memory utilization fraction.
        async_scheduling: Whether vLLM async scheduling is forced on, forced
            off, or left to vLLM auto-selection.
        mamba_ssm_cache_dtype: dtype of the Mamba/GDN recurrent (SSM) state cache
            for hybrid models (``auto``, ``float32``, ``bfloat16``, ``float16``);
            ``auto`` leaves vLLM's model-config default (``float32`` for Qwen3.5).
        quant_fp8_op: How vLLM quantizes FP8 activations (``auto``, ``native``,
            ``cuda``, ``cuda_fused``); see ``compression.vllm_quant_fp8_op``.
        num_gpu_blocks_override: KV-cache block count replacing vLLM's profiled
            one, or ``"none"`` to keep the profiled count.
        attention_backend: Backend pinned for every KV-cache group, or ``"auto"``
            to let ``runtime.attention_backend_pin`` decide.
        enable_mfu_metrics: ``"true"`` serves with ``--enable-mfu-metrics`` (vLLM's
            estimated FLOPs / read / write bytes per GPU counters, added to the scraper
            allowlist); ``"false"`` (default) leaves vLLM's default off.
        languages: Optional task language list for multilingual NER tasks.
        extra: Additional task-specific ``SWEEP_*`` key/value pairs.
    """

    model: str
    base_model: str
    scheme: str
    algorithm: str
    calibration_dataset: str
    compression_artifact_id: str
    serving_quantization: str
    param_changed: str
    param_value: str
    artifact_experiment: str
    artifacts_base: str
    repetition_index: str
    repetition_count: str
    repetition_seed: str
    prompt_styles: tuple[str, ...]
    max_concurrency: str
    max_new_tokens: str
    sample_limit: str
    format_mode: str
    max_model_len: str
    max_num_seqs: str
    max_num_batched_tokens: str
    kv_cache_dtype: str
    block_size: str
    dtype: str
    enable_prefix_caching: str
    enable_chunked_prefill: str
    calculate_kv_scales: str
    enforce_eager: str
    language_model_only: str
    tensor_parallel_size: str
    gpu_memory_util: str
    async_scheduling: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    quant_fp8_op: str = DEFAULT_QUANT_FP8_OP_LEVEL
    num_gpu_blocks_override: str = PROFILED_NUM_GPU_BLOCKS
    attention_backend: str = POLICY_ATTENTION_BACKEND
    enable_mfu_metrics: str = "false"
    enable_thinking: str = "auto"
    sampling: str = GREEDY_SAMPLING
    tool_catalogue_size: str = "0"
    prefix_nonce: str = "none"
    languages: tuple[str, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Validate runtime invariants that would otherwise fail late."""
        positive_int_as_str(self.max_concurrency, "max_concurrency")
        assert self.mamba_ssm_cache_dtype in MAMBA_SSM_CACHE_DTYPES, (
            f"params.vllm.mamba_ssm_cache_dtype must be one of {sorted(MAMBA_SSM_CACHE_DTYPES)}: "
            f"{self.mamba_ssm_cache_dtype}"
        )
        # Canonical values only: the runner compares them to the sentinels verbatim.
        assert self.num_gpu_blocks_override == num_gpu_blocks_override_as_str(
            self.num_gpu_blocks_override, "params.vllm.num_gpu_blocks_override"
        ), f"num_gpu_blocks_override is not canonical: {self.num_gpu_blocks_override!r}"
        assert self.attention_backend == attention_backend_as_str(
            self.attention_backend, "params.vllm.attention_backend"
        ), f"attention_backend is not canonical: {self.attention_backend!r}"
        assert self.enable_mfu_metrics == enable_mfu_metrics_as_str(
            self.enable_mfu_metrics, "params.vllm.enable_mfu_metrics"
        ), f"enable_mfu_metrics is not canonical: {self.enable_mfu_metrics!r}"
        assert self.sampling == sampling_as_str(self.sampling, "params.inference.sampling"), (
            f"sampling is not canonical: {self.sampling!r}"
        )
        assert self.tool_catalogue_size.isdigit(), f"tool_catalogue_size is not a count: {self.tool_catalogue_size!r}"
        assert self.tool_catalogue_size == tool_catalogue_size_as_str(
            int(self.tool_catalogue_size), "params.inference.tool_catalogue_size"
        ), f"tool_catalogue_size is not canonical: {self.tool_catalogue_size!r}"
        assert self.prefix_nonce == prefix_nonce_as_str(self.prefix_nonce, "params.inference.prefix_nonce"), (
            f"prefix_nonce is not canonical: {self.prefix_nonce!r}"
        )

    def extra_env(self) -> dict[str, str]:
        """Return task-specific extra environment values.

        Returns:
            Dictionary copy of the immutable ``extra`` key/value pairs.
        """
        return dict(self.extra)

    def sweep_env(self) -> dict[str, str]:
        """Render this typed environment to the legacy ``SWEEP_*`` mapping.

        Returns:
            String-only mapping consumed by current shell wrappers.
        """
        env = {
            "SWEEP_MODEL": self.model,
            "SWEEP_BASE_MODEL": self.base_model,
            "SWEEP_COMPRESSION_SCHEME": self.scheme,
            "SWEEP_COMPRESSION_ALGORITHM": self.algorithm,
            "SWEEP_CALIBRATION_DATASET": self.calibration_dataset,
            "SWEEP_COMPRESSION_ARTIFACT_ID": self.compression_artifact_id,
            "SWEEP_SERVING_QUANTIZATION": self.serving_quantization,
            "SWEEP_PARAM_CHANGED": self.param_changed,
            "SWEEP_PARAM_VALUE": self.param_value,
            "SWEEP_ARTIFACT_EXPERIMENT": self.artifact_experiment,
            "SWEEP_ARTIFACTS_BASE": self.artifacts_base,
            "SWEEP_REPETITION_INDEX": self.repetition_index,
            "SWEEP_REPETITION_COUNT": self.repetition_count,
            "SWEEP_REPETITION_SEED": self.repetition_seed,
            "SWEEP_VLLM_SEED": self.repetition_seed,
            "SWEEP_PROMPT_STYLES": ",".join(self.prompt_styles),
            "SWEEP_MAX_CONCURRENCY": self.max_concurrency,
            "SWEEP_MAX_NEW_TOKENS": self.max_new_tokens,
            "SWEEP_SAMPLE_LIMIT": self.sample_limit,
            "SWEEP_FORMAT_MODE": self.format_mode,
            "SWEEP_MAX_MODEL_LEN": self.max_model_len,
            "SWEEP_MAX_NUM_SEQS": self.max_num_seqs,
            "SWEEP_MAX_NUM_BATCHED_TOKENS": self.max_num_batched_tokens,
            "SWEEP_KV_CACHE_DTYPE": self.kv_cache_dtype,
            "SWEEP_BLOCK_SIZE": self.block_size,
            "SWEEP_DTYPE": self.dtype,
            "SWEEP_ENABLE_PREFIX_CACHING": self.enable_prefix_caching,
            "SWEEP_ENABLE_CHUNKED_PREFILL": self.enable_chunked_prefill,
            "SWEEP_CALCULATE_KV_SCALES": self.calculate_kv_scales,
            "SWEEP_ENFORCE_EAGER": self.enforce_eager,
            "SWEEP_LANGUAGE_MODEL_ONLY": self.language_model_only,
            "SWEEP_ENABLE_THINKING": self.enable_thinking,
            "SWEEP_SAMPLING": self.sampling,
            "SWEEP_TOOL_CATALOGUE_SIZE": self.tool_catalogue_size,
            "SWEEP_PREFIX_NONCE": self.prefix_nonce,
            "SWEEP_TENSOR_PARALLEL_SIZE": self.tensor_parallel_size,
            "SWEEP_GPU_MEMORY_UTIL": self.gpu_memory_util,
            "SWEEP_ASYNC_SCHEDULING": self.async_scheduling,
            "SWEEP_MAMBA_SSM_CACHE_DTYPE": self.mamba_ssm_cache_dtype,
            "SWEEP_QUANT_FP8_OP": self.quant_fp8_op,
            "SWEEP_NUM_GPU_BLOCKS_OVERRIDE": self.num_gpu_blocks_override,
            "SWEEP_ATTENTION_BACKEND": self.attention_backend,
            "SWEEP_ENABLE_MFU_METRICS": self.enable_mfu_metrics,
        }
        if self.languages:
            env["SWEEP_LANGUAGES"] = ",".join(self.languages)
        env.update(self.extra_env())
        return env


@dataclass(frozen=True)
class RuntimePaths:
    """Filesystem paths derived from a materialized run config.

    Attributes:
        repo_root: Repository root recorded in the run config.
        run_dir: Root directory for this run's logs, artifacts, state, and marker.
        venv_path: Python virtual environment used by shell wrappers.
        model_base_dir: Host directory containing model weights.
        host_model: Host path to selected model weights.
        service_logs_dir: Writable service log directory.
        monitoring_state_dir: Writable monitoring state directory.
        host_mon: Compatibility alias for ``service_logs_dir``.
        monitoring_config_dir: Source-controlled monitoring definitions.
        generated_monitoring_config_dir: Per-run rendered monitoring definitions.
        templates_dir: Host directory containing vLLM template files.
        cache_root_dir: Host root for persistent writable runtime caches.
        triton_cache_dir: Host Triton cache directory.
        singularity_cache_dir: Host Singularity or Apptainer cache directory.
        outlines_cache_dir: Host outlines cache directory.
        dcgm_exporter_collectors: Host DCGM exporter collectors CSV path.
        inference_task: Full path to the task inference entrypoint.
        slurm_out_dir: Full path to task Slurm output directory.
        artifacts_dir: Full path to run artifact directory.
        env_file: Path to shell-sourceable environment trace file.
        done_path: Path to the Snakemake done marker.
        server_config_file: Artifact-local server config JSON path.
        allreduce_fusion_file: Artifact-local path recording the fused-allreduce
            decision and what vLLM logged about it.
        attention_backend_file: Artifact-local path recording the attention backends
            this run requested and the ones vLLM logged selecting.
        quant_fp8_op_file: Artifact-local path recording the requested FP8
            activation-quant path and the compilation config vLLM resolved.
    """

    repo_root: Path
    run_dir: Path
    venv_path: Path
    model_base_dir: Path
    host_model: Path
    service_logs_dir: Path
    monitoring_state_dir: Path
    host_mon: Path
    monitoring_config_dir: Path
    generated_monitoring_config_dir: Path
    templates_dir: Path
    cache_root_dir: Path
    triton_cache_dir: Path
    singularity_cache_dir: Path
    outlines_cache_dir: Path
    dcgm_exporter_collectors: Path
    inference_task: Path
    slurm_out_dir: Path
    artifacts_dir: Path
    env_file: Path
    done_path: Path
    server_config_file: Path
    attention_backend_file: Path
    allreduce_fusion_file: Path
    quant_fp8_op_file: Path

    def host_cache_dirs(self) -> tuple[Path, ...]:
        """Return host cache directories required before services start.

        Returns:
            Tuple of repository-local cache directories used by vLLM,
            dependency libraries, container runtimes, and temporary files.
        """
        return (
            self.cache_root_dir,
            self.cache_root_dir / "home",
            self.cache_root_dir / "xdg",
            self.cache_root_dir / "config",
            self.cache_root_dir / "vllm",
            self.cache_root_dir / "vllm" / "config",
            self.cache_root_dir / "vllm" / "assets",
            self.cache_root_dir / "vllm" / "xla",
            self.cache_root_dir / "vllm" / "flashinfer",
            self.cache_root_dir / "vllm" / "flashinfer" / "workspace",
            self.cache_root_dir / "flashinfer",
            self.cache_root_dir / "xgrammar",
            self.cache_root_dir / "huggingface",
            self.cache_root_dir / "huggingface" / "hub",
            self.cache_root_dir / "huggingface" / "transformers",
            self.cache_root_dir / "huggingface" / "datasets",
            self.cache_root_dir / "torch",
            self.cache_root_dir / "torch" / "inductor",
            self.cache_root_dir / "cuda",
            self.triton_cache_dir,
            self.singularity_cache_dir,
            self.outlines_cache_dir,
        )


@dataclass(frozen=True)
class RuntimeEndpoints:
    """HTTP endpoints exposed by the supervised runtime.

    Attributes:
        chat_url: vLLM chat-completions endpoint.
        completions_url: vLLM completions endpoint.
        energy_url: DCGM exporter metrics endpoint.
        vllm_metrics_url: vLLM metrics endpoint.
        vllm_health_url: Local vLLM health-check endpoint.
        prometheus_url: Prometheus endpoint.
        grafana_url: Grafana endpoint.
    """

    chat_url: str
    completions_url: str
    energy_url: str
    vllm_metrics_url: str
    vllm_health_url: str
    prometheus_url: str
    grafana_url: str


@dataclass(frozen=True)
class RuntimeInferenceSettings:
    """Python inference client runtime settings.

    Attributes:
        keepalive_timeout: Idle pooled HTTP connection lifetime in seconds.
    """

    keepalive_timeout: float


@dataclass(frozen=True)
class RuntimeVllmMetricsSettings:
    """Project-owned vLLM metrics scraper settings.

    Attributes:
        names: Exact vLLM Prometheus metric names to persist.
        interval_ms: Scrape interval in milliseconds.
        http_timeout_s: Per-request scraper timeout in seconds.
    """

    names: tuple[str, ...]
    interval_ms: int
    http_timeout_s: float

    def with_names(self, extra: tuple[str, ...]) -> RuntimeVllmMetricsSettings:
        """Return the settings with ``extra`` names appended (each must be new)."""
        repeated = sorted(set(extra) & set(self.names))
        assert not repeated, f"vLLM metric names already in the allowlist: {repeated}"
        return RuntimeVllmMetricsSettings(self.names + extra, self.interval_ms, self.http_timeout_s)


@dataclass(frozen=True)
class PrefixedEnvironment:
    """One validated block of environment variables sharing a name prefix.

    Attributes:
        variables: Immutable, sorted key/value pairs.
    """

    variables: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict[str, str]:
        """Return a mutable copy for command rendering.

        Returns:
            Dictionary copy of the configured environment variables.
        """
        return dict(self.variables)


@dataclass(frozen=True)
class RuntimeVllmEnvironment(PrefixedEnvironment):
    """``VLLM_*`` server-only environment variables injected into ``vllm serve``."""


@dataclass(frozen=True)
class RuntimeNcclEnvironment(PrefixedEnvironment):
    """``NCCL_*`` variables injected into the vLLM container only when the run
    uses tensor parallelism."""


@dataclass(frozen=True)
class RunContext:
    """Typed context for one materialized Snakemake run.

    Attributes:
        cfg: Original materialized run config mapping.
        config_path: Original materialized run config path when known.
        sweep_env: Typed sweep/runtime values derived from ``cfg``.
        task: Materialized task key.
        task_runtime: Runtime strategy selected for ``task``.
        paths: Typed filesystem paths used by the runner.
        images: Container images used by runtime stages.
        mounts: In-container mount targets used by runtime stages.
        ports: Network ports used by runtime stages.
        endpoints: HTTP endpoints advertised to inference scripts.
        slurm_job_id: Slurm job id or ``"local"`` for smoke checks.
        node_name: Slurm node name or local hostname.
        metrics_interval_ms: GPU metrics polling interval.
        metrics_http_timeout_seconds: Per-request DCGM scraper timeout.
        vllm_metrics: Project-owned vLLM metrics scraper settings.
        step_cpus: CPU budgets of the supervised stages.
        vllm_optional_flags: Extra vLLM CLI flags implied by sweep params.
        attention_backend_decision: Attention backends this run requests explicitly,
            with the reasoning behind them. Already realized as a flag inside
            ``vllm_optional_flags``; kept typed so the run records what it asked for.
        allreduce_fusion_decision: Whether this run asks vLLM to fuse the tensor-parallel
            allreduce with the following RMS-norm, and on which kernel backend. Already
            realized in ``vllm_optional_flags`` and the container environment; kept typed
            so the run records the kernel path it requested. What vLLM then logged is
            written separately to ``paths.allreduce_fusion_file``.
        quant_fp8_op_strategy: How this run asks vLLM to quantize FP8 activations.
            Already realized in ``vllm_optional_flags``; the resolved config vLLM logged
            is written separately to ``paths.quant_fp8_op_file``.
        core_ordering: Strategy ranking the job's cores before they are sliced per
            stage; see ``cpu_pinning``.
        vllm_env: Server-only environment variables for ``vllm serve``.
        nccl_env: NCCL environment variables injected only for TP>1 runs.
        inference_settings: Runtime settings for Python inference clients.
        fail_fast: Whether evaluator failures should abort the run instead of
            being converted to empty outputs.
        telemetry_validation: Thresholds for hard telemetry-invalid failures.
        quality_checks: Thresholds for hard mean_metrics quality-gate failures.
        vllm_startup_timeout: Maximum vLLM health-check wait time in seconds.
        vllm_log_stall_timeout: Seconds the vLLM log may stay unchanged during
            startup before the run is failed as hung.
        grafana_enabled: Whether the Grafana dashboard stage is started.
        prometheus_tsdb: Node-local Prometheus TSDB and the run directory it is
            published to after Prometheus stops.
        exclusive_node: The job holds the whole node (``slurm.exclusive``, sbatch
            ``--exclusive``): the batch step sees every GPU of the node, and the
            runner keeps ``tensor_parallel_size`` of them for vLLM and telemetry.
    """

    cfg: dict[str, Any]
    config_path: Path | None
    sweep_env: SweepRunEnvironment
    task: str
    task_runtime: TaskRuntime
    paths: RuntimePaths
    images: RuntimeImages
    mounts: RuntimeMounts
    ports: RuntimePorts
    endpoints: RuntimeEndpoints
    slurm_job_id: str
    node_name: str
    metrics_interval_ms: int
    metrics_http_timeout_seconds: float
    vllm_metrics: RuntimeVllmMetricsSettings
    step_cpus: RuntimeStepCpus
    vllm_optional_flags: list[str]
    attention_backend_decision: AttentionBackendDecision
    allreduce_fusion_decision: AllReduceFusionDecision
    quant_fp8_op_strategy: QuantFp8OpStrategy
    core_ordering: CoreOrderingStrategy
    vllm_env: RuntimeVllmEnvironment
    nccl_env: RuntimeNcclEnvironment
    inference_settings: RuntimeInferenceSettings
    fail_fast: bool
    telemetry_validation: TelemetryValidationConfig
    quality_checks: QualityCheckConfig
    vllm_startup_timeout: int
    vllm_log_stall_timeout: int
    grafana_enabled: bool
    prometheus_tsdb: StagedDirectory
    exclusive_node: bool = False
