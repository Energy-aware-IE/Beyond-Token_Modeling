"""Attention-backend pinning and observation for vLLM, shared by the probe and serving.

vLLM selects the attention backend itself, and that selection is kept here: it is
upstream's default ranking for the device, and neither a screening probe nor a serving
run has a measurement of its own to overrule it with. Two configurations are the
exception, and both are defects rather than preferences.

The same decision serves two callers. The kernel-check probe asks about an exported
artifact whose compressed-tensors ``kv_cache_scheme`` makes vLLM serve an FP8 KV cache
without being asked to; a study run asks about a served checkpoint together with the
``--kv-cache-dtype`` its ``vllm.kv_cache_format`` derives. Both reach the same defect
through the same chain, so both ask the same policy through
``AttentionBackendRequest``.

A checkpoint carrying a compressed-tensors ``kv_cache_scheme`` makes vLLM promote
``kv_cache_dtype`` from ``auto`` to ``fp8`` while building attention layers
(``vllm/model_executor/layers/attention/attention.py``), after the engine banner is
logged and before backend selection runs. Unlike modelopt checkpoints, which resolve
earlier in ``resolve_kv_cache_dtype_string``, a compressed-tensors scheme is promoted
at layer-build time, so the engine config still prints ``kv_cache_dtype=auto`` for a
run that serves FP8.

FP8 then narrows the candidate set. ``FLEX_ATTENTION`` declares no FP8 KV dtype at
all. ``FLASH_ATTN`` accepts one only through FlashAttention 3 on SM90
(``FlashAttentionBackend.supports_kv_cache_dtype`` requires
``get_flash_attn_version() == 3``), so it stays eligible for models FA3 serves and
drops out for models that force FA4 - Gemma 4 among them, because its heterogeneous
head dimensions (``head_dim`` 256, ``global_head_dim`` 512) make vLLM select FA4 for
every layer. When FLASH_ATTN drops out, ``FLASHINFER`` is the highest-ranked
remaining candidate, ahead of ``TRITON_ATTN``. FlashInfer then refuses to build on
SM90 for a layer group carrying a finite window, raising ``NotImplementedError:
FlashInfer backend on SM90 currently crashes with sliding-window attention layers``
(https://github.com/flashinfer-ai/flashinfer/issues/3578) from
``FlashInferMetadataBuilder.__init__``, and the engine dies during KV-cache
initialisation.

That refusal is not declared where the selector can see it:
``FlashInferBackend.supports_sliding_window()`` returns ``True`` and no
``supports_combination`` clause covers it, so the selector never learns the backend is
invalid for this configuration and never falls through to the next candidate.

The same gap appears a second time, in the other KV-cache group. FlashInfer's SM90
prefill kernels instantiate head dimensions 64, 128 and 256 only - every Hopper template
asserts it, the FP8 ones in ``hopper/quantization/prefill_sm90.cuh`` and the BF16 ones in
``hopper/prefill_sm90.cuh`` - while ``get_supported_head_sizes()`` returns a flat,
capability-independent ``[64, 128, 256, 512]``. Gemma 4's global layers are 512 wide, so
the selector accepts FlashInfer for the full-attention group and nvcc rejects it minutes
later with ``static_assert`` during the JIT build. The head-dimension limit is not itself
FP8-specific; FP8 is what removes FLASH_ATTN and promotes FlashInfer into a slot it
cannot fill, which is why the pin is conditioned on an FP8 KV cache all the same.

Pinning ``TRITON_ATTN`` for exactly these groups reproduces the choice vLLM's own
selector would make if both constraints were declared alongside the other capabilities.

Three conditions keep the pin from doing harm. It is applied per KV-cache group through
``backend_per_kind``, so a group FlashInfer can serve keeps whatever vLLM picks for it -
a model with 128-wide global heads has only its sliding group pinned. It never fires
for a checkpoint whose scales are per attention head
(``strategy: attn_head``): ``TritonAttentionBackend`` does not declare
``supports_per_head_quant_scales``, and an explicitly selected backend that fails
validation raises rather than falling through, so pinning there would replace one
engine error with a worse one. And it fires only for a checkpoint FlashAttention cannot
serve at FP8, because FLASH_ATTN outranks FlashInfer and a pin would otherwise downgrade
a working run.

That last condition reads exactly what upstream reads. ``FLASH_ATTN`` serves an FP8 KV
cache on SM90 through FA3 only, and two things rule that out. Heterogeneous head
dimensions, because ``Gemma4Config.verify_and_update_config``
(``vllm/model_executor/models/config.py``) then forces ``flash_attn_version = 4``
process-wide and ``supports_kv_cache_dtype`` sees the override. And the spelling
``fp8_e5m2``, which ``supports_kv_cache_dtype`` never routes through FA3 at all. A
sliding-window stack with uniform heads - gemma-3, for instance - keeps FLASH_ATTN as a
valid, higher-ranked candidate at ``fp8``, so FlashInfer is never selected for it and
nothing is pinned.

Head size is deliberately not part of that condition, even though FA3 does not
instantiate above 256: ``supports_kv_cache_dtype`` calls ``get_flash_attn_version()``
with no ``head_size``, so the SM90 upgrade inside that function cannot fire during
selection, and a uniform wide stack keeps FLASH_ATTN. Modelling it as excluded would
pin - and so downgrade - a run vLLM serves with FlashAttention.

The same restraint decides the unstated case. Head dimensions can only be heterogeneous
when the config states both, so a checkpoint that states neither is treated as
FlashAttention-servable and left unpinned even where it has sliding-window layers. The
asymmetry of the two errors is what settles it: pinning a checkpoint FA3 serves silently
downgrades a working run to a slower kernel, while failing to pin one FlashInfer cannot
build fails loudly at KV-cache initialisation with the decision and its reason already
recorded. The gemma-3 snapshots here are exactly this case - they omit ``head_dim`` and
let the model config class default it - and FA3 serves them, so leaving them alone is
also the right outcome for the current matrix.

Known limitation. The decision is still predictive: it infers the candidate ranking from
the checkpoint rather than observing it, and a future upstream change to either
capability rule would make it stale. ``observed.selected`` in the report is what exposes
that, by recording the backend vLLM actually chose next to the pin that was requested.

Every upstream rule quoted above was read from the served build,
``vllm-openai_v0.26.0-cu129-ubuntu2404.sif`` (vLLM 0.26.0), not from the ``.vendor/vllm``
checkout, which tracks a different revision and resolves gemma-4 differently. Re-read
them from the container after a vLLM upgrade: this policy predicts a candidate ranking
from capability rules, so a changed rule makes it wrong rather than merely outdated.

The mechanism above is the single description of this defect; the class docstring, the
recorded reason, and README.md point back here instead of restating it. Both the
decision and the backend vLLM actually selected are recorded, so a run never hides
which kernel produced its evidence, and a pin that outlives the upstream fix stays
visible rather than silent.
"""

from __future__ import annotations

import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from energy_ie_llm.compression.exported_config import (
    SLIDING_ATTENTION_LAYER_TYPE,
    ExportedTextConfig,
    read_json,
)

# Backend pinned for the combination FlashInfer declares supported but cannot build.
TRITON_ATTENTION_BACKEND = "TRITON_ATTN"

# Compute capability whose FlashInfer prefill paths overstate what they can build.
SM90_COMPUTE_CAPABILITY = (9, 0)

# Seconds allowed for the compute-capability query before treating it as unavailable.
CAPABILITY_QUERY_TIMEOUT_S = 30

# Automatic selection: "Using FLASHINFER attention backend out of potential
# backends: ['FLASHINFER', 'TRITON_ATTN']."
_AUTOMATIC_SELECTION_PATTERN = re.compile(
    r"Using (?P<backend>[A-Z0-9_]+) attention backend out of potential backends: "
    r"\[(?P<candidates>[^\]]*)\]"
)

# Explicit selection, logged instead of the line above when a backend is pinned:
# "Using AttentionBackendEnum.TRITON_ATTN backend."
_EXPLICIT_SELECTION_PATTERN = re.compile(
    r"Using AttentionBackendEnum\.(?P<backend>[A-Z0-9_]+) backend\."
)

# Backend names inside the candidate list are single-quoted.
_CANDIDATE_PATTERN = re.compile(r"'([A-Z0-9_]+)'")


@dataclass(frozen=True)
class DeviceCapability:
    """CUDA compute capability of the device a probe will run on."""

    major: int
    minor: int

    @classmethod
    def parse(cls, value: str) -> DeviceCapability | None:
        """Return the capability parsed from an ``nvidia-smi`` ``compute_cap`` value.

        Args:
            value: Reported capability such as ``"9.0"``.

        Returns:
            Parsed capability, or ``None`` when the value is not two integers.
        """
        parts = value.strip().split(".")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            return None
        return cls(major=int(parts[0]), minor=int(parts[1]))

    def is_sm90(self) -> bool:
        """Return whether this is the Hopper capability FlashInfer mishandles."""
        return (self.major, self.minor) == SM90_COMPUTE_CAPABILITY

    def __str__(self) -> str:
        """Return the capability in ``major.minor`` form for reports."""
        return f"{self.major}.{self.minor}"


class DeviceCapabilityProbe(ABC):
    """Interface for reading the compute capability of the local GPU."""

    @abstractmethod
    def capability(self) -> DeviceCapability | None:
        """Return the local compute capability, or ``None`` when unavailable."""


@dataclass(frozen=True)
class NvidiaSmiDeviceCapabilityProbe(DeviceCapabilityProbe):
    """Read compute capability from ``nvidia-smi`` on the current node."""

    command: tuple[str, ...] = (
        "nvidia-smi",
        "--query-gpu=compute_cap",
        "--format=csv,noheader",
    )
    timeout_s: int = CAPABILITY_QUERY_TIMEOUT_S

    def capability(self) -> DeviceCapability | None:
        """Return the capability shared by every visible GPU.

        Returns:
            The parsed capability, or ``None`` when ``nvidia-smi`` is missing, fails,
            reports nothing, or reports GPUs of differing capabilities. An unknown
            capability leaves vLLM's automatic selection untouched, which is the safe
            default for a screening probe: the run then either works or fails loudly
            with the backend it chose recorded in the report.
        """
        try:
            completed = subprocess.run(
                list(self.command),
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_s,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        # A heterogeneous node cannot be reasoned about from one value, so only a
        # single reported capability is accepted.
        reported = {line.strip() for line in completed.stdout.splitlines() if line.strip()}
        if len(reported) != 1:
            return None
        return DeviceCapability.parse(reported.pop())


# Compressed-tensors KV scale granularity that only FlashAttention 3 can serve.
PER_HEAD_KV_SCALE_STRATEGY = "attn_head"

# KV-cache groups the pin can cover, named as vLLM's ``KVCacheSpecKind`` values.
SLIDING_WINDOW_KV_CACHE_KIND = "sliding_window"
FULL_ATTENTION_KV_CACHE_KIND = "full_attention"

# Head dimensions FlashInfer's SM90 prefill kernels actually instantiate. The backend
# advertises 512 as well through a flat, capability-independent list, but every Hopper
# prefill template - FP8 and BF16 alike - asserts one of these three.
FLASHINFER_SM90_PREFILL_HEAD_DIMS: frozenset[int] = frozenset({64, 128, 256})

# ``--kv-cache-dtype`` values that serve an FP8 KV cache. ``fp8`` is what
# ``vllm.kv_cache_format`` derives; the explicit spellings are accepted so a request
# never depends on which alias a caller passes.
FP8_KV_CACHE_DTYPES: frozenset[str] = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})

# The subset FlashAttention accepts, and only through FA3 on SM90
# (``FlashAttentionBackend.supports_kv_cache_dtype``). ``fp8_e5m2`` is not among them,
# so it drops FLASH_ATTN for every model rather than only for the FA4-forced ones.
FLASH_ATTENTION_FP8_KV_CACHE_DTYPES: frozenset[str] = frozenset({"fp8", "fp8_e4m3"})

# Dtype vLLM promotes a checkpoint's own KV scheme to, and the request values that let
# it: the promotion in ``vllm/model_executor/layers/attention/attention.py`` fires only
# while the run asks for ``auto``.
PROMOTED_FP8_KV_CACHE_DTYPE = "fp8"
CHECKPOINT_DEFERRING_KV_CACHE_DTYPE = "auto"


def requests_fp8_kv_cache(kv_cache_dtype: str | None) -> bool:
    """Return whether a requested ``--kv-cache-dtype`` serves an FP8 KV cache.

    Args:
        kv_cache_dtype: Value a caller passes to vLLM, or ``None`` when the caller
            requests nothing and leaves the dtype to the checkpoint.

    Returns:
        ``True`` for an FP8 spelling. ``auto`` is not one: it defers to the
        checkpoint, which the checkpoint-side condition answers instead.
    """
    if kv_cache_dtype is None:
        return False
    return kv_cache_dtype.strip().lower() in FP8_KV_CACHE_DTYPES


@dataclass(frozen=True)
class AttentionBackendRequest:
    """One attention-backend question: a served checkpoint and the KV dtype asked for.

    Attributes:
        model_dir: Directory of the checkpoint that will be served.
        requested_kv_cache_dtype: ``--kv-cache-dtype`` the caller passes to vLLM, or
            ``None`` when it passes none. The kernel-check probe passes none and lets
            the checkpoint's own KV scheme decide; a study run passes the value its
            ``vllm.kv_cache_format`` derives.
    """

    model_dir: Path
    requested_kv_cache_dtype: str | None = None


@dataclass(frozen=True)
class CheckpointAttentionProperties:
    """Serving-relevant attention properties read from a checkpoint config.

    Attributes:
        declares_fp8_kv_cache: Whether the checkpoint carries a compressed-tensors
            ``kv_cache_scheme``, which makes vLLM serve FP8 unasked.
        has_sliding_window_layers: Whether any decoder layer attends over a window.
        kv_scale_strategy: Granularity of the checkpoint's KV scales, when it has any.
        full_attention_head_dim: Head dimension of the full-attention layers.
        sliding_window_head_dim: Head dimension of the sliding-window layers, equal to
            the previous one for a stack with uniform heads.
    """

    declares_fp8_kv_cache: bool
    has_sliding_window_layers: bool
    kv_scale_strategy: str | None = None
    full_attention_head_dim: int | None = None
    sliding_window_head_dim: int | None = None

    def uses_per_head_kv_scales(self) -> bool:
        """Return whether the checkpoint carries one KV scale per attention head."""
        return self.kv_scale_strategy == PER_HEAD_KV_SCALE_STRATEGY

    def has_heterogeneous_head_dims(self) -> bool:
        """Return whether full and sliding layers use different head dimensions.

        This is the exact condition ``Gemma4Config.verify_and_update_config`` tests
        before forcing ``flash_attn_version = 4`` for every layer of the stack.
        """
        dims = (self.full_attention_head_dim, self.sliding_window_head_dim)
        return all(dim is not None for dim in dims) and dims[0] != dims[1]

    def kv_cache_head_size(self) -> int | None:
        """Return the head size vLLM sizes the KV cache with, or ``None`` if unstated.

        A heterogeneous stack is served with one KV-cache head size for all of it, the
        larger of the two (``Gemma4ModelArchConfigConvertor.get_head_size``). Reported
        for the record; the pin decision does not read it.
        """
        dims = [
            dim
            for dim in (self.full_attention_head_dim, self.sliding_window_head_dim)
            if dim is not None
        ]
        return max(dims) if dims else None

    def flash_attention_serves_fp8_kv(self, served_kv_cache_dtype: str | None) -> bool:
        """Return whether FLASH_ATTN stays an eligible candidate at an FP8 KV cache.

        Args:
            served_kv_cache_dtype: FP8 dtype the run will serve, or ``None`` when it
                serves no FP8 KV cache.

        Returns:
            ``True`` when FlashAttention can serve this checkpoint, which keeps it
            ahead of FlashInfer in the ranking and makes the pin unnecessary and
            harmful. Two things answer ``False``. Heterogeneous head dimensions, which
            make ``Gemma4Config.verify_and_update_config`` force
            ``flash_attn_version = 4`` process-wide, and FA4 declares no FP8 KV dtype.
            And an FP8 spelling FlashAttention never accepts, ``fp8_e5m2``.

            Head size is deliberately *not* a condition, faithful to upstream:
            ``supports_kv_cache_dtype`` calls ``get_flash_attn_version()`` with no
            ``head_size``, so the SM90 "above 256 needs FA4" upgrade inside that
            function cannot fire there and a wide, uniform stack keeps FLASH_ATTN.
        """
        if self.has_heterogeneous_head_dims():
            return False
        if served_kv_cache_dtype is None:
            return True
        return served_kv_cache_dtype in FLASH_ATTENTION_FP8_KV_CACHE_DTYPES

    def flashinfer_blocked_kinds(self) -> tuple[str, ...]:
        """Return the KV-cache groups FlashInfer cannot serve on SM90.

        Returns:
            The affected group names, empty when FlashInfer can serve the checkpoint.
            An unknown head dimension blocks nothing: the pin only fires on a property
            the checkpoint states.
        """
        kinds: list[str] = []
        if self.has_sliding_window_layers:
            kinds.append(SLIDING_WINDOW_KV_CACHE_KIND)
        head_dim = self.full_attention_head_dim
        if head_dim is not None and head_dim not in FLASHINFER_SM90_PREFILL_HEAD_DIMS:
            kinds.append(FULL_ATTENTION_KV_CACHE_KIND)
        return tuple(kinds)


def read_checkpoint_attention_properties(model_dir: Path) -> CheckpointAttentionProperties:
    """Return the attention properties that decide whether FlashInfer is usable.

    Args:
        model_dir: Directory of the checkpoint that will be served, an exported
            artifact or a base model snapshot alike.

    Returns:
        The checkpoint-side conditions of the pin. A directory without a
        ``config.json`` reports no FP8 scheme and no window: such a checkpoint cannot
        be served at all, the probe's own preflight validation reports that with a
        precise message, and this decision must never be the thing that fails a report
        the checker is still required to write.
    """
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return CheckpointAttentionProperties(
            declares_fp8_kv_cache=False,
            has_sliding_window_layers=False,
        )
    # One read answers every condition: the KV scheme sits at the top level, the
    # window and the head dimensions in the text stack of a multimodal export.
    config = read_json(config_path)
    text_config = ExportedTextConfig.from_payload(config_path, config)
    return CheckpointAttentionProperties(
        declares_fp8_kv_cache=_declares_fp8_kv_cache(config),
        has_sliding_window_layers=_has_sliding_window_layers(text_config),
        kv_scale_strategy=_kv_scale_strategy(config),
        full_attention_head_dim=_full_attention_head_dim(text_config),
        # The sliding layers use the plain ``head_dim``; a uniform stack states only
        # that one, and then both groups report the same value.
        sliding_window_head_dim=_optional_head_dim(text_config, "head_dim"),
    )


def _full_attention_head_dim(text_config: ExportedTextConfig) -> int | None:
    """Return the head dimension of the checkpoint's full-attention layers.

    Models with heterogeneous attention state the wide dimension separately: gemma-4
    declares ``head_dim`` 256 for its sliding layers and ``global_head_dim`` 512 for its
    global ones. A uniform stack states ``head_dim`` only, and that applies everywhere.
    """
    for key in ("global_head_dim", "head_dim"):
        head_dim = _optional_head_dim(text_config, key)
        if head_dim is not None:
            return head_dim
    return None


def _optional_head_dim(text_config: ExportedTextConfig, key: str) -> int | None:
    """Return one declared head dimension, or ``None`` when the stack omits it."""
    value = text_config.section.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _kv_scale_strategy(config: dict[str, Any]) -> str | None:
    """Return the granularity of the checkpoint's KV-cache scales, when it has any."""
    quantization_config = config.get("quantization_config")
    if not isinstance(quantization_config, dict):
        return None
    kv_cache_scheme = quantization_config.get("kv_cache_scheme")
    if not isinstance(kv_cache_scheme, dict):
        return None
    strategy = kv_cache_scheme.get("strategy")
    return str(strategy) if strategy is not None else None


def _declares_fp8_kv_cache(config: dict[str, Any]) -> bool:
    """Return whether the exported config carries a compressed-tensors KV scheme.

    The scheme alone decides the served KV dtype: vLLM promotes ``auto`` to ``fp8`` for
    any checkpoint that declares one, so the probe serves an FP8 KV cache without being
    asked to.
    """
    quantization_config = config.get("quantization_config")
    if not isinstance(quantization_config, dict):
        return False
    return isinstance(quantization_config.get("kv_cache_scheme"), dict)


def _has_sliding_window_layers(text_config: ExportedTextConfig) -> bool:
    """Return whether any decoder layer attends over a finite window.

    Stacks that declare ``layer_types`` are answered from that list. A stack without it
    is uniform, and then a ``sliding_window`` value applies to every layer unless the
    config disables it: Qwen-style checkpoints ship a window together with
    ``use_sliding_window: false`` and serve full attention.
    """
    layer_types = text_config.optional_layer_types()
    if layer_types is not None:
        return SLIDING_ATTENTION_LAYER_TYPE in layer_types
    if text_config.section.get("use_sliding_window") is False:
        return False
    return bool(text_config.section.get("sliding_window"))


@dataclass(frozen=True)
class AttentionBackendConditions:
    """The facts one pin decision is made from.

    Attributes:
        fp8_kv_cache: Whether the run serves an FP8 KV cache, from the checkpoint's own
            scheme or from the dtype the caller requested.
        sliding_window_layers: Whether any decoder layer attends over a finite window.
        device_capability: Compute capability of the serving device, when known.
        kv_scale_strategy: Granularity of the checkpoint's KV scales, when it has any.
        full_attention_head_dim: Head dimension of the full-attention layers.
        sliding_window_head_dim: Head dimension of the sliding-window layers.
        requested_kv_cache_dtype: ``--kv-cache-dtype`` the caller asked for, or ``None``.
        served_kv_cache_dtype: FP8 dtype the run ends up serving, or ``None`` for a run
            that serves no FP8 KV cache.
        flash_attention_serves_fp8_kv: Whether FLASH_ATTN stays eligible at FP8 and
            therefore keeps FlashInfer from ever being selected.
        checkpoint_inspected: Whether the checkpoint-derived fields above were read from
            a config. ``False`` marks every one of them as a default rather than a fact,
            so a report from a policy that inspects nothing is never mistaken for a
            measured one.
    """

    fp8_kv_cache: bool
    sliding_window_layers: bool
    device_capability: DeviceCapability | None
    kv_scale_strategy: str | None = None
    full_attention_head_dim: int | None = None
    sliding_window_head_dim: int | None = None
    requested_kv_cache_dtype: str | None = None
    served_kv_cache_dtype: str | None = None
    flash_attention_serves_fp8_kv: bool = False
    checkpoint_inspected: bool = True

    @classmethod
    def from_properties(
        cls,
        properties: CheckpointAttentionProperties,
        capability: DeviceCapability | None,
        request: AttentionBackendRequest | None = None,
    ) -> AttentionBackendConditions:
        """Return the conditions recorded for one decision.

        Args:
            properties: Attention properties read from the served checkpoint.
            capability: Compute capability of the serving device, when it was queried.
            request: Question the decision answers, when one was asked. ``None`` records
                the checkpoint-derived facts alone, for a caller that has no request to
                report.
        """
        requested = request.requested_kv_cache_dtype if request is not None else None
        served_fp8_dtype = (
            served_fp8_kv_cache_dtype(properties, request) if request is not None else None
        )
        return cls(
            fp8_kv_cache=served_fp8_dtype is not None,
            sliding_window_layers=properties.has_sliding_window_layers,
            device_capability=capability,
            kv_scale_strategy=properties.kv_scale_strategy,
            full_attention_head_dim=properties.full_attention_head_dim,
            sliding_window_head_dim=properties.sliding_window_head_dim,
            requested_kv_cache_dtype=requested,
            served_kv_cache_dtype=served_fp8_dtype,
            flash_attention_serves_fp8_kv=properties.flash_attention_serves_fp8_kv(
                served_fp8_dtype
            ),
        )

    def to_report(self) -> dict[str, Any]:
        """Return YAML-serializable conditions."""
        return {
            "fp8_kv_cache": self.fp8_kv_cache,
            "sliding_window_layers": self.sliding_window_layers,
            "device_capability": (
                str(self.device_capability) if self.device_capability is not None else None
            ),
            "kv_scale_strategy": self.kv_scale_strategy,
            "full_attention_head_dim": self.full_attention_head_dim,
            "sliding_window_head_dim": self.sliding_window_head_dim,
            "requested_kv_cache_dtype": self.requested_kv_cache_dtype,
            "served_kv_cache_dtype": self.served_kv_cache_dtype,
            "flash_attention_serves_fp8_kv": self.flash_attention_serves_fp8_kv,
            "checkpoint_inspected": self.checkpoint_inspected,
        }


@dataclass(frozen=True)
class AttentionBackendPin:
    """One KV-cache group whose backend the probe requests explicitly."""

    kv_cache_kind: str
    backend: str
    reason: str

    def __post_init__(self) -> None:
        """Validate that a pin names a group, a backend, and its justification."""
        assert self.kv_cache_kind.strip(), "a pin must name a KV-cache group"
        assert self.backend.strip(), "a pinned attention backend must be a non-empty name"
        assert self.reason, "a pin must carry a reason"

    def to_report(self) -> dict[str, Any]:
        """Return YAML-serializable pin fields."""
        return {
            "kv_cache_kind": self.kv_cache_kind,
            "backend": self.backend,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AttentionBackendDecision:
    """Backends the probe requests per KV-cache group, with the reasoning behind them.

    Each group is pinned for its own defect, so each pin carries its own reason: when one
    upstream defect is fixed, exactly one pin is dropped.
    """

    pins: tuple[AttentionBackendPin, ...]
    reason: str
    conditions: AttentionBackendConditions

    def __post_init__(self) -> None:
        """Validate that a decision explains itself and pins each group once."""
        assert self.reason, "attention-backend decision must carry a reason"
        kinds = [pin.kv_cache_kind for pin in self.pins]
        assert len(kinds) == len(set(kinds)), f"a KV-cache group is pinned twice: {kinds}"

    def backend_per_kind(self) -> dict[str, str]:
        """Return the pinned backends keyed by KV-cache group."""
        return {pin.kv_cache_kind: pin.backend for pin in self.pins}

    def to_vllm_attention_config(self) -> dict[str, Any]:
        """Return the ``AttentionConfig`` payload that realizes this decision.

        Returns:
            The mapping vLLM parses into its typed ``AttentionConfig``, empty when
            nothing is pinned. Only ``backend_per_kind`` is set: an entry overrides
            the backend for its own KV-cache group and leaves every other group, and
            every other attention setting, to vLLM's own selection.
        """
        if not self.pins:
            return {}
        return {"backend_per_kind": self.backend_per_kind()}

    def to_report(self) -> dict[str, Any]:
        """Return YAML-serializable decision fields."""
        return {
            "pinned": [pin.to_report() for pin in self.pins],
            "reason": self.reason,
            "conditions": self.conditions.to_report(),
        }


@dataclass(frozen=True)
class AttentionBackendObservation:
    """Attention backends vLLM reported selecting during one probe."""

    selected: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()

    def to_report(self) -> dict[str, Any]:
        """Return YAML-serializable observation fields."""
        return {
            "selected": list(self.selected),
            "candidates": list(self.candidates),
        }


@dataclass(frozen=True)
class AttentionBackendReport:
    """The ``attention_backend`` section of one kernel-check report.

    Decision and observation are serialized together so the section keeps one shape in
    every outcome: a run that never launched reports an empty observation rather than
    omitting the key.
    """

    decision: AttentionBackendDecision
    observation: AttentionBackendObservation = field(default_factory=AttentionBackendObservation)

    def observed(self, observation: AttentionBackendObservation) -> AttentionBackendReport:
        """Return this report with the backends vLLM logged selecting."""
        return AttentionBackendReport(decision=self.decision, observation=observation)

    def to_report(self) -> dict[str, Any]:
        """Return the YAML-serializable section."""
        return {**self.decision.to_report(), "observed": self.observation.to_report()}


class AttentionBackendPolicy(ABC):
    """Interface for deciding which attention backend a run should request."""

    @abstractmethod
    def resolve(self, request: AttentionBackendRequest) -> AttentionBackendDecision:
        """Return the backend decision for one checkpoint and requested KV dtype."""


class AutomaticAttentionBackendPolicy(AttentionBackendPolicy):
    """Never pin: let vLLM select the attention backend for every run.

    Selected with ``--attention-backend-pin off`` by the probe and by
    ``runtime.attention_backend_pin`` in a study. This is the policy to use once the
    upstream FlashInfer defects are fixed, and to reproduce a run exactly as vLLM
    serves it without repository intervention.
    """

    def resolve(self, request: AttentionBackendRequest) -> AttentionBackendDecision:
        """Return a decision that pins nothing, without inspecting the checkpoint.

        The recorded conditions carry only what the request itself states. Every
        checkpoint-derived field stays at its default, because this policy reads no
        config: a report from it says what was asked for, never what was inspected.
        """
        return AttentionBackendDecision(
            pins=(),
            reason="pinning disabled; vLLM selects the attention backend",
            conditions=AttentionBackendConditions(
                fp8_kv_cache=requests_fp8_kv_cache(request.requested_kv_cache_dtype),
                sliding_window_layers=False,
                device_capability=None,
                requested_kv_cache_dtype=request.requested_kv_cache_dtype,
                checkpoint_inspected=False,
            ),
        )


class UniformAttentionBackendPolicy(AttentionBackendPolicy):
    """Pin one backend for every attention KV-cache group of the checkpoint, at any KV dtype.

    "Every group" means the full-attention group and, where present, the sliding-window
    group; Mamba/GDN state groups of hybrid models carry no attention backend and stay
    untouched.

    Selected per run by ``vllm.attention_backend`` rather than per study, so a single
    arm can isolate a kernel effect: a BF16 run pinned to ``TRITON_ATTN`` serves the
    kernel the SM90 FP8 pin gives gemma-4, without the FP8 cache. The pins use the same
    ``backend_per_kind`` mechanism as that pin, so the two arms request the kernel
    identically. No validity check is made: an explicit backend that cannot serve the
    checkpoint fails at engine start with the decision already recorded. This replaces
    ``runtime.attention_backend_pin`` entirely, its SM90 FP8 safety pin included:
    ``FLASHINFER`` on gemma-4 at FP8 KV recreates the defect that pin works around.
    """

    def __init__(self, backend: str) -> None:
        """Create the policy.

        Args:
            backend: vLLM ``AttentionBackendEnum`` member name to pin.
        """
        assert backend.strip(), "a uniform attention-backend pin must name a backend"
        self._backend = backend

    def resolve(self, request: AttentionBackendRequest) -> AttentionBackendDecision:
        """Return a decision pinning the backend for each group the checkpoint has.

        Args:
            request: Checkpoint to be served and the ``--kv-cache-dtype`` asked for.

        Returns:
            A decision with one pin for the full-attention group and, for a stack with
            windowed layers, one for the sliding-window group.
        """
        # The reader treats a missing config as "no windowed layers", which here would
        # silently leave a sliding group on vLLM's own selection.
        config_path = request.model_dir / "config.json"
        assert config_path.is_file(), (
            f"vllm.attention_backend needs the checkpoint config to name its KV-cache "
            f"groups: {config_path} is missing"
        )
        properties = read_checkpoint_attention_properties(request.model_dir)
        kinds = (FULL_ATTENTION_KV_CACHE_KIND,) + (
            (SLIDING_WINDOW_KV_CACHE_KIND,) if properties.has_sliding_window_layers else ()
        )
        pins = tuple(
            AttentionBackendPin(
                kv_cache_kind=kind,
                backend=self._backend,
                reason=f"vllm.attention_backend requests {self._backend} for this run",
            )
            for kind in kinds
        )
        return AttentionBackendDecision(
            pins=pins,
            reason=(
                f"vllm.attention_backend pins {self._backend} for all {len(pins)} "
                "KV-cache group(s), replacing the study's pin policy"
            ),
            conditions=AttentionBackendConditions.from_properties(properties, None, request),
        )


class Sm90Fp8KvSlidingWindowAttentionBackendPolicy(AttentionBackendPolicy):
    """Pin ``TRITON_ATTN`` for the groups vLLM's selector hands to FlashInfer in error.

    Every other checkpoint, device, and KV dtype keeps vLLM's automatic selection. See
    the module docstring for the two upstream defects this works around.
    """

    def __init__(self, capability_probe: DeviceCapabilityProbe | None = None) -> None:
        """Create the policy.

        Args:
            capability_probe: Source of the local compute capability. Defaults to
                ``nvidia-smi`` on the node running the model.
        """
        self._capability_probe = capability_probe or NvidiaSmiDeviceCapabilityProbe()

    def resolve(self, request: AttentionBackendRequest) -> AttentionBackendDecision:
        """Return the backend decision for one checkpoint and requested KV dtype.

        Args:
            request: Checkpoint to be served and the ``--kv-cache-dtype`` asked for.

        Returns:
            A decision pinning ``TRITON_ATTN`` for each KV-cache group FlashInfer would
            be handed and could not build, and a decision with no pins otherwise.
        """
        properties = read_checkpoint_attention_properties(request.model_dir)
        # An FP8 KV cache is what removes FLASH_ATTN and promotes FlashInfer. It is
        # served either because the checkpoint declares a KV scheme or because the run
        # asks for the dtype outright; both reach the same selection.
        served_fp8_dtype = served_fp8_kv_cache_dtype(properties, request)
        if served_fp8_dtype is None:
            return _unpinned(
                properties,
                capability=None,
                request=request,
                reason=(
                    "neither the checkpoint nor the request selects an FP8 KV cache; "
                    "FLASH_ATTN stays eligible and FlashInfer is not selected"
                ),
            )
        if properties.uses_per_head_kv_scales():
            # TRITON_ATTN does not declare per-head quant-scale support, and an
            # explicitly selected invalid backend raises instead of falling through.
            return _unpinned(
                properties,
                capability=None,
                request=request,
                reason=(
                    "checkpoint carries per-head KV scales, which TRITON_ATTN cannot serve; "
                    "pinning it would replace the engine error with a worse one"
                ),
            )
        if properties.flash_attention_serves_fp8_kv(served_fp8_dtype):
            # FLASH_ATTN outranks FlashInfer, so pinning would downgrade a run that
            # FA3 serves rather than rescue one FlashInfer cannot build.
            return _unpinned(
                properties,
                capability=None,
                request=request,
                reason=(
                    f"FlashAttention 3 serves this checkpoint at {served_fp8_dtype}: its "
                    "head dimensions are uniform, so nothing forces FA4; FLASH_ATTN "
                    "outranks FlashInfer and is selected instead"
                ),
            )
        blocked_kinds = properties.flashinfer_blocked_kinds()
        if not blocked_kinds:
            return _unpinned(
                properties,
                capability=None,
                request=request,
                reason="FlashInfer can build every KV-cache group of this checkpoint",
            )
        # The checkpoint conditions hold, so the device decides. It is queried only here
        # to keep an unrelated checkpoint from paying for a subprocess call.
        capability = self._capability_probe.capability()
        if capability is None:
            return _unpinned(
                properties,
                capability=None,
                request=request,
                reason="compute capability is unknown; leaving vLLM's automatic selection",
            )
        if not capability.is_sm90():
            return _unpinned(
                properties,
                capability=capability,
                request=request,
                reason=(
                    f"compute capability {capability} is not SM90; neither FlashInfer "
                    "defect applies"
                ),
            )
        pins = tuple(_pin_for_kind(kind, properties) for kind in blocked_kinds)
        return AttentionBackendDecision(
            pins=pins,
            reason=(
                f"SM90 with an FP8 KV cache: FlashInfer would be selected for "
                f"{len(pins)} KV-cache group(s) it cannot build, so each is pinned to "
                f"{TRITON_ATTENTION_BACKEND}"
            ),
            conditions=AttentionBackendConditions.from_properties(properties, capability, request),
        )


def served_fp8_kv_cache_dtype(
    properties: CheckpointAttentionProperties,
    request: AttentionBackendRequest,
) -> str | None:
    """Return the FP8 KV dtype the run will serve, or ``None`` when it serves none.

    Args:
        properties: Attention properties read from the served checkpoint.
        request: Checkpoint and the ``--kv-cache-dtype`` the caller asks for.

    Returns:
        The dtype the engine ends up with. A request for an FP8 spelling is served as
        asked. A checkpoint KV scheme is promoted to ``fp8`` only while the request
        defers to it - vLLM promotes ``auto`` and nothing else - so a calibrated
        checkpoint served at an explicit non-FP8 dtype reports ``None``.
    """
    requested = request.requested_kv_cache_dtype
    if requests_fp8_kv_cache(requested):
        assert requested is not None
        return requested.strip().lower()
    defers_to_checkpoint = (
        requested is None or requested.strip().lower() == CHECKPOINT_DEFERRING_KV_CACHE_DTYPE
    )
    if properties.declares_fp8_kv_cache and defers_to_checkpoint:
        return PROMOTED_FP8_KV_CACHE_DTYPE
    return None


def _pin_for_kind(
    kv_cache_kind: str,
    properties: CheckpointAttentionProperties,
) -> AttentionBackendPin:
    """Return the pin for one blocked KV-cache group, with the defect it works around."""
    if kv_cache_kind == SLIDING_WINDOW_KV_CACHE_KIND:
        return AttentionBackendPin(
            kv_cache_kind=kv_cache_kind,
            backend=TRITON_ATTENTION_BACKEND,
            reason=(
                "FlashInfer declares sliding-window support but its SM90 metadata builder "
                "raises for a windowed group (flashinfer-ai/flashinfer#3578)"
            ),
        )
    assert kv_cache_kind == FULL_ATTENTION_KV_CACHE_KIND, (
        f"no pin is defined for KV-cache group {kv_cache_kind!r}"
    )
    return AttentionBackendPin(
        kv_cache_kind=kv_cache_kind,
        backend=TRITON_ATTENTION_BACKEND,
        reason=(
            f"FlashInfer's SM90 prefill kernels instantiate head dimensions "
            f"{sorted(FLASHINFER_SM90_PREFILL_HEAD_DIMS)} only, and this group is "
            f"{properties.full_attention_head_dim} wide"
        ),
    )


def _unpinned(
    properties: CheckpointAttentionProperties,
    capability: DeviceCapability | None,
    reason: str,
    request: AttentionBackendRequest | None = None,
) -> AttentionBackendDecision:
    """Return a decision that leaves vLLM's automatic selection untouched."""
    return AttentionBackendDecision(
        pins=(),
        reason=reason,
        conditions=AttentionBackendConditions.from_properties(properties, capability, request),
    )


def parse_attention_backend_observation(log_text: str) -> AttentionBackendObservation:
    """Return the attention backends vLLM logged during a probe.

    Both selection paths are recognised: the automatic one, which also names the
    candidates it chose between, and the explicit one logged when a backend is pinned.
    A model whose layers split across several KV-cache groups logs one line per group,
    so every distinct backend is reported in the order it was logged.

    Args:
        log_text: Combined probe stdout and stderr.

    Returns:
        The observed selections, empty when vLLM logged none (an engine that died
        before backend selection, or a changed log format).
    """
    selected: list[str] = []
    candidates: list[str] = []
    # Both patterns are scanned together and ordered by position, so the report keeps
    # the order the engine logged its selections in.
    matches = sorted(
        [
            *_AUTOMATIC_SELECTION_PATTERN.finditer(log_text),
            *_EXPLICIT_SELECTION_PATTERN.finditer(log_text),
        ],
        key=lambda match: match.start(),
    )
    for match in matches:
        _append_unique(selected, match.group("backend"))
        if "candidates" not in match.groupdict():
            continue
        for candidate in _CANDIDATE_PATTERN.findall(match.group("candidates")):
            _append_unique(candidates, candidate)
    return AttentionBackendObservation(
        selected=tuple(selected),
        candidates=tuple(candidates),
    )


def _append_unique(values: list[str], value: str) -> None:
    """Append ``value`` to ``values`` when it is not already recorded."""
    if value not in values:
        values.append(value)
