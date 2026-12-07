"""Decide whether vLLM may fuse the tensor-parallel allreduce with the RMSNorm.

vLLM builds ``AllReduceFusionPass`` when ``tensor_parallel_size > 1`` on a CUDA device of
capability family 90 or 100 with FlashInfer installed, at optimization level ``O2`` or
above (``vllm/config/vllm.py``: ``enable_allreduce_rms_fusion``, and the ``O0``/``O1``
defaults that force the flag off). Every model this project serves meets all of that on
the cluster, so the decisions below gate on the two conditions a run config can state on its
own -- parallel size and ``enforce_eager`` -- and treat the rest as given. A non-SM90/100
device would make the recorded ``fusion_pass_eligible`` optimistic and the override a
no-op that still costs a compile-cache entry.

The pass rewrites each decoder layer's allreduce + residual-add + RMS-norm into one
FlashInfer custom op (``vllm::flashinfer_trtllm_fused_allreduce_norm``) and picks the
kernel backend in ``_resolve_fi_ar_backend``: ``mnnvl`` for single- and multi-node alike,
falling back to ``trtllm`` only when workspace *creation* raises.

The pass is not the only caller of that op: ``fused_allreduce_gemma_rms_norm`` invokes it
eagerly, outside ``torch.compile`` and outside ``pass_config``, for a few architectures
(MiniMax-M3, DeepSeek-V3.2). None is in this project's model matrix; for those,
disabling the pass would not remove the kernel and only the backend pin would.

On this cluster (H100, no NVSwitch multicast) creation succeeds and the kernel then faults.
Measured 2026-09-21 on c50/c74/c85 with ``vllm-openai v0.26.0``, TP=2, one variant per
allocation and a fresh compile cache each time:

===========================================  ==========================================
variant                                      outcome
===========================================  ==========================================
vLLM defaults (FP8-block weights)            first forward dies in
                                             ``trtllm_mnnvl_allreduce_fusion``
                                             (``CUDA_ERROR_ILLEGAL_ADDRESS``); the engine
                                             either exits or hangs until the timeout
``VLLM_USE_DEEP_GEMM=0``                     same fault with CUTLASS GEMMs, so no
                                             quantization kernel is involved
bf16 base checkpoint, study serve command    same fault, hanging in CUDA-graph capture
``pass_config.fuse_allreduce_rms=False``     serves and generates
``VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`` serves and generates, fusion still enabled
``enforce_eager=True``                       serves (no compile pass, so no fused op)
===========================================  ==========================================

Both working variants are exposed as policies. ``UnfusedAllReduceFusionPolicy`` is the
default because the archived TP=2 runs of this project never executed a fused allreduce:
their logs carry no workspace-initialisation line, so their collective was the unfused
custom/PyNCCL one plus a separate RMS-norm. Keeping that collective keeps new TP>1 runs
comparable to them *in the allreduce*, which is the part this defect touches; the rest of
the graph is recompiled by today's container either way, so a new-versus-archived energy
comparison still needs its own bf16 anchor. Switching to
``FlashInferTrtllmAllReduceFusionPolicy`` additionally changes the collective itself, and
is a deliberate re-baseline.

``VllmDefaultAllReduceFusionPolicy`` requests nothing and is the policy to select once
the upstream defect is fixed.

Nothing here applies below ``tensor_parallel_size = 2``: vLLM disables the fusion pass
itself, so a TP=1 run keeps a byte-identical command and container environment.

Every rule above is read off vLLM 0.26.0. ``pass_config.fuse_allreduce_rms``,
``VLLM_FLASHINFER_ALLREDUCE_BACKEND`` and the log markers parsed by
``parse_allreduce_fusion_observation`` are all upstream names: re-read them from the
container after a vLLM upgrade, and re-run the measurements in
``docs/vllm_allreduce_fusion.md`` before trusting the default. A run's recorded
observation is what shows the requested path was the one actually taken.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Final

# vLLM reads the fused-allreduce kernel backend from this variable; "trtllm" selects the
# single-node TRT-LLM kernels instead of the MNNVL ones that fault on the cluster.
FLASHINFER_ALLREDUCE_BACKEND_ENV_VAR: Final = "VLLM_FLASHINFER_ALLREDUCE_BACKEND"
# Backend name accepted by vLLM's env var and known to work on this cluster.
TRTLLM_BACKEND: Final = "trtllm"
# Minimum tensor-parallel size at which vLLM constructs the allreduce fusion pass.
MIN_FUSED_TENSOR_PARALLEL_SIZE: Final = 2


@dataclass(frozen=True)
class AllReduceFusionRequest:
    """What a run asks to serve, as far as the allreduce fusion is concerned.

    Attributes:
        tensor_parallel_size: vLLM tensor-parallel size this run serves with.
        enforce_eager: Whether the run disables ``torch.compile`` entirely. An eager run
            builds no compiled graph, so no fusion pass runs in it either.
    """

    tensor_parallel_size: int
    enforce_eager: bool = False

    def __post_init__(self) -> None:
        """Validate the requested parallel size."""
        assert self.tensor_parallel_size > 0, (
            f"tensor_parallel_size must be positive: {self.tensor_parallel_size}"
        )

    @property
    def fusion_pass_eligible(self) -> bool:
        """Return whether vLLM would construct the allreduce fusion pass at all."""
        if self.enforce_eager:
            return False
        return self.tensor_parallel_size >= MIN_FUSED_TENSOR_PARALLEL_SIZE


@dataclass(frozen=True)
class AllReduceFusionConditions:
    """Facts the decision was taken on, recorded alongside it.

    Attributes:
        tensor_parallel_size: Parallel size the decision was taken for.
        enforce_eager: Whether the run skips ``torch.compile``.
        fusion_pass_eligible: Whether vLLM would construct the fusion pass, i.e.
            whether any override could take effect.
    """

    tensor_parallel_size: int
    enforce_eager: bool
    fusion_pass_eligible: bool

    @classmethod
    def from_request(cls, request: AllReduceFusionRequest) -> AllReduceFusionConditions:
        """Return the conditions one request implies.

        Args:
            request: What the run asks to serve.

        Returns:
            Conditions mirroring the request, so a report states what it was decided on.
        """
        return cls(
            tensor_parallel_size=request.tensor_parallel_size,
            enforce_eager=request.enforce_eager,
            fusion_pass_eligible=request.fusion_pass_eligible,
        )

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable conditions block."""
        return {
            "tensor_parallel_size": self.tensor_parallel_size,
            "enforce_eager": self.enforce_eager,
            "fusion_pass_eligible": self.fusion_pass_eligible,
        }


@dataclass(frozen=True)
class AllReduceFusionDecision:
    """What one run requests of vLLM's fused allreduce, and why.

    ``fuse_requested`` is what the policy asks of vLLM; ``fused_in_effect`` is whether a
    fused allreduce can exist in this run at all. They differ wherever vLLM builds no
    fusion pass -- below TP=2, or in an eager run -- and a report exposes both, because
    partitioning an archive on the request alone misclassifies every such run.

    Attributes:
        fuse_requested: Whether the policy asks for the fused FlashInfer
            allreduce+RMSNorm to stay enabled.
        flashinfer_backend: Kernel backend pinned for the fused op, or ``None`` to leave
            vLLM's own ``auto`` selection. Only meaningful when the fusion is in effect.
        reason: Why this run requests what it requests.
        conditions: Facts the decision was taken on.
    """

    fuse_requested: bool
    flashinfer_backend: str | None
    reason: str
    conditions: AllReduceFusionConditions

    def __post_init__(self) -> None:
        """Validate that a decision explains itself and pins nothing it cannot use."""
        assert self.reason, "allreduce-fusion decision must carry a reason"
        assert not (self.flashinfer_backend and not self.fuse_requested), (
            f"a backend pin is meaningless with the fusion disabled: {self.flashinfer_backend}"
        )
        # A pin that cannot reach a kernel must fail here rather than be dropped by
        # to_container_env, which would serve one path and record another.
        assert not (self.flashinfer_backend and not self.conditions.fusion_pass_eligible), (
            "a backend pin is meaningless where vLLM builds no fusion pass: "
            f"{self.flashinfer_backend} with {self.conditions.to_report()}"
        )

    @property
    def fused_in_effect(self) -> bool:
        """Return whether a fused allreduce can run in this configuration at all."""
        return self.fuse_requested and self.conditions.fusion_pass_eligible

    def to_vllm_compilation_config(self) -> dict[str, Any]:
        """Return the ``CompilationConfig`` payload that realizes this decision.

        Returns:
            The mapping vLLM parses into its typed ``CompilationConfig``, empty when the
            run keeps vLLM's own pass configuration. Only ``pass_config.fuse_allreduce_rms``
            is ever set, so every other compilation setting stays at vLLM's default.
        """
        if self.fuse_requested:
            return {}
        # An override where vLLM builds no pass anyway would invalidate the compile cache
        # of every such run to disable something that never runs in it.
        if not self.conditions.fusion_pass_eligible:
            return {}
        return {"pass_config": {"fuse_allreduce_rms": False}}

    def to_container_env(self) -> dict[str, str]:
        """Return the container environment that realizes this decision.

        Returns:
            The FlashInfer backend pin, empty when the run leaves vLLM's automatic
            backend selection. ``__post_init__`` already refused a pin that could not
            take effect, so no eligibility check is needed here.
        """
        if not self.flashinfer_backend:
            return {}
        return {FLASHINFER_ALLREDUCE_BACKEND_ENV_VAR: self.flashinfer_backend}

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable decision block."""
        return {
            "fuse_requested": self.fuse_requested,
            "fused_in_effect": self.fused_in_effect,
            "flashinfer_backend": self.flashinfer_backend,
            "reason": self.reason,
            "conditions": self.conditions.to_report(),
            "compilation_config": self.to_vllm_compilation_config(),
            "env": self.to_container_env(),
        }


def _no_fusion_pass_reason(request: AllReduceFusionRequest) -> str:
    """Return the reason recorded when no fusion pass can run at all.

    Args:
        request: Request vLLM would build no allreduce fusion pass for.

    Returns:
        Explanation naming the cause, for the run's recorded report.
    """
    cause = (
        "enforce_eager skips torch.compile"
        if request.enforce_eager
        else f"tensor_parallel_size={request.tensor_parallel_size} is below TP=2"
    )
    return f"{cause}, so vLLM builds no allreduce fusion pass and this run requests nothing"


class AllReduceFusionPolicy(ABC):
    """Interface for deciding how a run performs the tensor-parallel allreduce."""

    @abstractmethod
    def resolve(self, request: AllReduceFusionRequest) -> AllReduceFusionDecision:
        """Return the fused-allreduce decision for one requested parallel size."""


class VllmDefaultAllReduceFusionPolicy(AllReduceFusionPolicy):
    """Request nothing: let vLLM enable and back the fused allreduce as it sees fit.

    Selected with ``--allreduce-fusion vllm-default`` by the kernel-check probe and by
    ``runtime.allreduce_fusion`` in a study. This is the policy to use once the upstream
    MNNVL defect is fixed, and to reproduce a run exactly as vLLM serves it without
    repository intervention. On this cluster today it reproduces the crash documented in the
    module docstring.
    """

    def resolve(self, request: AllReduceFusionRequest) -> AllReduceFusionDecision:
        """Return a decision that overrides neither the pass nor the kernel backend.

        Args:
            request: Parallel size this run serves with.

        Returns:
            A decision leaving vLLM's own configuration in place.
        """
        return AllReduceFusionDecision(
            fuse_requested=True,
            flashinfer_backend=None,
            reason="vLLM decides whether to fuse the allreduce and which kernel backs it",
            conditions=AllReduceFusionConditions.from_request(request),
        )


class UnfusedAllReduceFusionPolicy(AllReduceFusionPolicy):
    """Disable the fused allreduce for ``tensor_parallel_size > 1``.

    The allreduce then runs as vLLM's custom all-reduce (PyNCCL fallback) with a
    separate RMS-norm, which is the kernel path every archived TP=2 measurement in this
    project was served with. This is the default: it avoids the faulting MNNVL kernel
    without changing which kernels the numbers describe.
    """

    def resolve(self, request: AllReduceFusionRequest) -> AllReduceFusionDecision:
        """Return a decision disabling the fusion pass where vLLM would build it.

        Args:
            request: Parallel size this run serves with.

        Returns:
            A decision that disables the pass at TP>1 and requests nothing below it.
        """
        if not request.fusion_pass_eligible:
            return AllReduceFusionDecision(
                fuse_requested=False,
                flashinfer_backend=None,
                reason=_no_fusion_pass_reason(request),
                conditions=AllReduceFusionConditions.from_request(request),
            )
        return AllReduceFusionDecision(
            fuse_requested=False,
            flashinfer_backend=None,
            reason=(
                "FlashInfer's MNNVL fused allreduce faults on this cluster and vLLM's "
                "auto backend selects it; the unfused allreduce is also the kernel path "
                "this project's archived tensor-parallel runs were served with"
            ),
            conditions=AllReduceFusionConditions.from_request(request),
        )


class FlashInferTrtllmAllReduceFusionPolicy(AllReduceFusionPolicy):
    """Keep the fused allreduce but pin FlashInfer's single-node TRT-LLM backend.

    Measured at TP=2 on the cluster to start an engine and generate text, which is all the
    probe checks; its latency and energy relative to the unfused path are unmeasured here,
    and the fused path is expected to win only by construction. Selecting it re-baselines
    tensor-parallel serving onto a collective the archived runs never used, so it belongs
    to a study that regenerates those arms.
    """

    def resolve(self, request: AllReduceFusionRequest) -> AllReduceFusionDecision:
        """Return a decision keeping the fusion with the ``trtllm`` backend pinned.

        Args:
            request: Parallel size this run serves with.

        Returns:
            A decision pinning the backend at TP>1 and requesting nothing below it.
        """
        if not request.fusion_pass_eligible:
            return AllReduceFusionDecision(
                fuse_requested=True,
                flashinfer_backend=None,
                reason=_no_fusion_pass_reason(request),
                conditions=AllReduceFusionConditions.from_request(request),
            )
        return AllReduceFusionDecision(
            fuse_requested=True,
            flashinfer_backend=TRTLLM_BACKEND,
            reason=(
                "keep the fused allreduce, but on FlashInfer's single-node TRT-LLM "
                "kernels: vLLM's auto selection picks the MNNVL ones, which fault on "
                "this cluster"
            ),
            conditions=AllReduceFusionConditions.from_request(request),
        )


# vLLM logs the fusion passes it enabled from the compilation config, before any of them
# runs; this is config-level evidence only.
_ENABLED_FUSIONS_PATTERN = re.compile(r"Enabled custom fusions:\s*(?P<fusions>[^\n]+)")
# The workspace is created the first time the fused op executes, so this line - and only
# this line - proves the fused allreduce is in the executed graph.
_WORKSPACE_PATTERN = re.compile(
    r"Initialized FlashInfer Allreduce norm fusion workspace with backend=(?P<backend>\S+)"
)


@dataclass(frozen=True)
class AllReduceFusionObservation:
    """What vLLM logged about the fused allreduce during one run.

    Attributes:
        enabled_fusions: Fusion names vLLM reported enabling from its compilation config.
            Config-level evidence: the archived TP=2 runs log ``allreduce_rms`` here while
            their compiled graph contains no fused op.
        workspace_backends: Backends a FlashInfer allreduce workspace was initialized
            with. Execution-level evidence, because the workspace is only created when
            the fused op actually runs.
    """

    enabled_fusions: tuple[str, ...] = ()
    workspace_backends: tuple[str, ...] = ()

    @property
    def fused_allreduce_observed(self) -> bool:
        """Return whether a fused allreduce was actually exercised."""
        return bool(self.workspace_backends)

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable observation fields."""
        return {
            "enabled_fusions": list(self.enabled_fusions),
            "workspace_backends": list(self.workspace_backends),
            "fused_allreduce_observed": self.fused_allreduce_observed,
        }


@dataclass(frozen=True)
class AllReduceFusionReport:
    """The ``allreduce_fusion`` section of one run's or artifact's report.

    Decision and observation are serialized together so the section keeps one shape in
    every outcome: a run that never launched reports an empty observation rather than
    omitting the key.
    """

    decision: AllReduceFusionDecision
    observation: AllReduceFusionObservation = AllReduceFusionObservation()

    def observed(self, observation: AllReduceFusionObservation) -> AllReduceFusionReport:
        """Return this report with the observation attached.

        Args:
            observation: What vLLM logged for this run.

        Returns:
            A new report carrying the same decision and the given observation.
        """
        return AllReduceFusionReport(self.decision, observation)

    def contradicts_decision(self) -> bool:
        """Return whether the run demonstrably took a path other than the requested one.

        Only a positive observation can contradict: a missing workspace line is also what
        an engine that died before the first forward pass produces, so it proves nothing.
        """
        return self.observation.fused_allreduce_observed and not self.decision.fused_in_effect

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable section."""
        return {
            **self.decision.to_report(),
            "observed": self.observation.to_report(),
            "contradicts_decision": self.contradicts_decision(),
        }


def parse_allreduce_fusion_observation(log_text: str) -> AllReduceFusionObservation:
    """Return what vLLM logged about the fused allreduce.

    Args:
        log_text: Combined server or probe stdout and stderr.

    Returns:
        The observation, empty when vLLM logged neither marker (an engine that died
        early, a TP=1 run, or a changed log format).
    """
    fusions: list[str] = []
    for match in _ENABLED_FUSIONS_PATTERN.finditer(log_text):
        for fusion in match.group("fusions").split(","):
            name = fusion.strip()
            if name and name not in fusions:
                fusions.append(name)
    backends: list[str] = []
    for match in _WORKSPACE_PATTERN.finditer(log_text):
        backend = match.group("backend")
        if backend not in backends:
            backends.append(backend)
    return AllReduceFusionObservation(
        enabled_fusions=tuple(fusions),
        workspace_backends=tuple(backends),
    )
