"""Choose how vLLM quantizes FP8 activations: torch-native, CUDA op, or CUDA op + fusion.

Every dynamic FP8 linear layer quantizes its input activation before the GEMM through
vLLM's ``QuantFP8`` custom op (``layers/quantization/input_quant_fp8.py``). Under
``torch.compile`` with the inductor backend vLLM 0.26.0 sets ``custom_ops=["none"]``
(``vllm/config/vllm.py`` ~1251), so ``QuantFP8.forward_native`` is traced and lowered by
inductor instead of calling the CUDA ``scaled_fp8_quant`` kernel. Two exceptions shape
what the project's quantized runs actually executed:

* ``has_blocked_weights()`` (``vllm/config/vllm.py`` ~1227-1234 and again ~1657-1660)
  force-appends ``+quant_fp8`` for block-quantized FP8 checkpoints, citing vLLM issue
  #25094 ("On H100 the CUDA kernel is faster than native implementation"). A literal
  ``-quant_fp8`` in ``custom_ops`` suppresses it.
* ``enable_norm_fusion`` / ``enable_act_fusion`` (same file) default
  ``pass_config.fuse_norm_quant`` / ``fuse_act_quant`` to on only when ``quant_fp8`` is an
  enabled custom op ("otherwise Inductor handles fusion").

So with vLLM defaults an FP8-BLOCK checkpoint is configured with the CUDA quant op and both
quant-fusion passes, while an FP8 per-channel/per-token checkpoint gets inductor-native
quant. In Q0_quant_pilot_1_rep the per-channel scheme was 15-30 % slower than FP8-BLOCK
and INT8 W8A8 on the dense models; this module exposes the quant path as an explicit study
factor (``params.vllm.quant_fp8_op``) so its share of that gap can be measured.

Levels and what they actually execute for FP8 per-channel/per-token:

==========  ==============  ====================  ===========================================
level       ``custom_ops``  fuse_norm/act_quant   executed activation quant
==========  ==============  ====================  ===========================================
auto        (not set)       (not set)             vLLM default (= native for per-channel)
native      ``-quant_fp8``  False / False         native torch quant lowered by inductor,
                                                  which may fuse it with the native
                                                  RMSNorm / activation into Triton kernels
cuda        ``+quant_fp8``  False / False         opaque CUDA ``scaled_fp8_quant``, which
                                                  blocks inductor's fusion (can be slower)
cuda_fused  ``+quant_fp8``  True / True           CUDA quant plus vLLM's hand-fused
                                                  RMSNorm+per-token-quant kernel
==========  ==============  ====================  ===========================================

``fuse_act_quant`` is a no-op for this scheme on every model: ``ActivationQuantFusionPass``
registers only static per-tensor, NVFP4 and per-block patterns, no per-token dynamic FP8
(``compilation/passes/fusion/act_quant_fusion.py``). ``cuda_fused`` therefore adds the
RMSNorm+quant fusion only. INT8 and weight-only schemes never call ``QuantFP8``, so the
factor is a no-op for them apart from a separate compile-cache entry.

The same holds for FP8-BLOCK on H100: the selected
``FlashInferFp8DeepGEMMDynamicBlockScaledKernel`` sets ``apply_input_quant = False`` and
quantizes inside its own op (``per_token_group_quant_fp8`` in a closure,
``kernels/linear/scaled_mm/flashinfer.py``), so its dense linears never reach ``QuantFP8``
and the fusion passes find no pattern. Its fast Q0 numbers therefore come from that kernel,
not from the forced ``+quant_fp8``; in a study, FP8-BLOCK serves as a negative control for
the compile-config toggle itself. This holds while every quantized linear satisfies the
FlashInfer shape rule (N % 64 == 0, K % 128 == 0, ``vllm/utils/flashinfer.py``); otherwise
vLLM falls back to ``CutlassFp8BlockScaledMMKernel``, which does call ``QuantFP8``.

The run artifact verifies the resolved *config*, not that a fusion pattern matched; match
counts are logged only at DEBUG on a cold compile cache ("fusion pass matches").

Measured effect and recommendations: ``docs/vllm_quant_fp8_op.md``.

Every rule above is read off vLLM 0.26.0; re-read ``vllm/config/vllm.py`` after an upgrade.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

# Custom-op name of vLLM's FP8 input-quantization op.
QUANT_FP8_CUSTOM_OP: Final = "quant_fp8"
# Level used when a run config does not mention the factor: request nothing.
DEFAULT_QUANT_FP8_OP_LEVEL: Final = "auto"


class QuantFp8OpStrategy(ABC):
    """Interface for one way of serving FP8 activation quantization."""

    @property
    @abstractmethod
    def level(self) -> str:
        """Return the study-facing level name."""

    @abstractmethod
    def custom_op_entry(self) -> str | None:
        """Return the ``custom_ops`` entry this level requests, or ``None`` for none."""

    @abstractmethod
    def fuse_quant(self) -> bool | None:
        """Return the requested norm/act quant-fusion state, or ``None`` for vLLM's."""

    def to_vllm_compilation_config(self) -> dict[str, Any]:
        """Return the ``CompilationConfig`` payload that realizes this level.

        Returns:
            Mapping vLLM parses into its typed ``CompilationConfig``; empty for ``auto``.
        """
        payload: dict[str, Any] = {}
        # The op toggle and the fusion toggle are independent leaves of the payload.
        if (entry := self.custom_op_entry()) is not None:
            payload["custom_ops"] = [entry]
        if (fuse := self.fuse_quant()) is not None:
            payload["pass_config"] = {"fuse_norm_quant": fuse, "fuse_act_quant": fuse}
        return payload

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable request block."""
        return {
            "level": self.level,
            "custom_op_entry": self.custom_op_entry(),
            "fuse_quant": self.fuse_quant(),
            "compilation_config": self.to_vllm_compilation_config(),
        }

    def contradicted_by(self, observation: QuantFp8OpObservation) -> bool:
        """Return whether vLLM demonstrably served something other than this level.

        Args:
            observation: What vLLM logged as its resolved compilation config.

        Returns:
            ``True`` only on positive evidence; an empty observation (engine died before
            logging its config, changed log format) proves nothing.
        """
        if not observation.config_logged or not self.to_vllm_compilation_config():
            return False
        # An engine line without these fields means vLLM changed its config repr; fail
        # with that cause instead of reporting a bogus quant-path contradiction.
        assert observation.custom_ops and observation.fuse_norm_quant is not None, (
            "vLLM engine-init line lacks custom_ops/fuse_*_quant in the expected repr; "
            "re-check parse_quant_fp8_op_observation after a vLLM upgrade"
        )
        # Requested op entry must survive into vLLM's resolved custom_ops list.
        entry = self.custom_op_entry()
        if entry is not None and entry not in observation.custom_ops:
            return True
        fuse = self.fuse_quant()
        if fuse is None:
            return False
        return (observation.fuse_norm_quant, observation.fuse_act_quant) != (fuse, fuse)


@dataclass(frozen=True)
class AutoQuantFp8Op(QuantFp8OpStrategy):
    """Request nothing: vLLM picks the quant path (CUDA+fused only for block FP8)."""

    @property
    def level(self) -> str:
        """Return the study-facing level name."""
        return "auto"

    def custom_op_entry(self) -> str | None:
        """Return no ``custom_ops`` entry."""
        return None

    def fuse_quant(self) -> bool | None:
        """Return no fusion override."""
        return None


@dataclass(frozen=True)
class NativeQuantFp8Op(QuantFp8OpStrategy):
    """Inductor-native quant, no quant fusion; ``-quant_fp8`` overrides the block default."""

    @property
    def level(self) -> str:
        """Return the study-facing level name."""
        return "native"

    def custom_op_entry(self) -> str | None:
        """Return the entry disabling the CUDA quant op."""
        return f"-{QUANT_FP8_CUSTOM_OP}"

    def fuse_quant(self) -> bool | None:
        """Return fusion off."""
        return False


@dataclass(frozen=True)
class CudaQuantFp8Op(QuantFp8OpStrategy):
    """CUDA ``scaled_fp8_quant`` op, with norm/act quant fusion explicitly off."""

    @property
    def level(self) -> str:
        """Return the study-facing level name."""
        return "cuda"

    def custom_op_entry(self) -> str | None:
        """Return the entry enabling the CUDA quant op."""
        return f"+{QUANT_FP8_CUSTOM_OP}"

    def fuse_quant(self) -> bool | None:
        """Return fusion off."""
        return False


@dataclass(frozen=True)
class CudaFusedQuantFp8Op(QuantFp8OpStrategy):
    """CUDA quant op plus norm/act quant fusion: vLLM's own block-FP8 default."""

    @property
    def level(self) -> str:
        """Return the study-facing level name."""
        return "cuda_fused"

    def custom_op_entry(self) -> str | None:
        """Return the entry enabling the CUDA quant op."""
        return f"+{QUANT_FP8_CUSTOM_OP}"

    def fuse_quant(self) -> bool | None:
        """Return fusion on."""
        return True


def _strategy_registry(*strategies: QuantFp8OpStrategy) -> Mapping[str, QuantFp8OpStrategy]:
    """Return strategies keyed by level, refusing duplicated level names.

    Args:
        strategies: One instance per level.

    Returns:
        Level name -> strategy mapping.
    """
    registry = {strategy.level: strategy for strategy in strategies}
    assert len(registry) == len(strategies), "quant_fp8_op levels must be unique"
    return registry


# Study-facing level name -> strategy; the single place a level is defined.
QUANT_FP8_OP_STRATEGIES: Final[Mapping[str, QuantFp8OpStrategy]] = _strategy_registry(
    AutoQuantFp8Op(),
    NativeQuantFp8Op(),
    CudaQuantFp8Op(),
    CudaFusedQuantFp8Op(),
)
assert DEFAULT_QUANT_FP8_OP_LEVEL in QUANT_FP8_OP_STRATEGIES


def resolve_quant_fp8_op_strategy(level: str) -> QuantFp8OpStrategy:
    """Return the strategy for one ``params.vllm.quant_fp8_op`` value.

    Args:
        level: Study-facing level name.

    Returns:
        The matching strategy.
    """
    assert level in QUANT_FP8_OP_STRATEGIES, (
        f"params.vllm.quant_fp8_op must be one of {sorted(QUANT_FP8_OP_STRATEGIES)}: {level!r}"
    )
    return QUANT_FP8_OP_STRATEGIES[level]


# vLLM logs its fully resolved CompilationConfig once, in the engine-init line.
_ENGINE_INIT_PATTERN = re.compile(r"Initializing a V1 LLM engine[^\n]*")
_CUSTOM_OPS_PATTERN = re.compile(r"'custom_ops': (?P<ops>\[[^\]]*\])")
_FUSE_PATTERN = re.compile(r"'(?P<name>fuse_norm_quant|fuse_act_quant)': (?P<value>True|False)")


@dataclass(frozen=True)
class QuantFp8OpObservation:
    """The quant-related part of the compilation config vLLM logged as resolved.

    Attributes:
        config_logged: Whether the engine-init line carrying the config was found.
        custom_ops: Resolved ``custom_ops`` list (vLLM appends ``none`` itself).
        fuse_norm_quant: Resolved ``pass_config.fuse_norm_quant``.
        fuse_act_quant: Resolved ``pass_config.fuse_act_quant``.
    """

    config_logged: bool = False
    custom_ops: tuple[str, ...] = ()
    fuse_norm_quant: bool | None = None
    fuse_act_quant: bool | None = None

    @property
    def cuda_quant_op_enabled(self) -> bool:
        """Return whether vLLM resolved the CUDA quant op as enabled."""
        return f"+{QUANT_FP8_CUSTOM_OP}" in self.custom_ops and (
            f"-{QUANT_FP8_CUSTOM_OP}" not in self.custom_ops
        )

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable observation fields."""
        return {
            "config_logged": self.config_logged,
            "custom_ops": list(self.custom_ops),
            "cuda_quant_op_enabled": self.cuda_quant_op_enabled,
            "fuse_norm_quant": self.fuse_norm_quant,
            "fuse_act_quant": self.fuse_act_quant,
        }


def parse_quant_fp8_op_observation(log_text: str) -> QuantFp8OpObservation:
    """Return the resolved quant settings from vLLM's engine-init log line.

    Args:
        log_text: Combined server stdout and stderr.

    Returns:
        The observation; empty when the engine-init line is absent.
    """
    line_match = _ENGINE_INIT_PATTERN.search(log_text)
    if line_match is None:
        return QuantFp8OpObservation()
    line = line_match.group(0)
    ops_match = _CUSTOM_OPS_PATTERN.search(line)
    fuse = {m.group("name"): m.group("value") == "True" for m in _FUSE_PATTERN.finditer(line)}
    # The list is logged as a Python repr of plain strings, so literal_eval is exact.
    custom_ops = tuple(ast.literal_eval(ops_match.group("ops"))) if ops_match else ()
    return QuantFp8OpObservation(
        config_logged=True,
        custom_ops=custom_ops,
        fuse_norm_quant=fuse.get("fuse_norm_quant"),
        fuse_act_quant=fuse.get("fuse_act_quant"),
    )


@dataclass(frozen=True)
class QuantFp8OpReport:
    """The ``quant_fp8_op`` artifact of one run: request, observation, verdict."""

    strategy: QuantFp8OpStrategy
    observation: QuantFp8OpObservation = QuantFp8OpObservation()

    def observed(self, observation: QuantFp8OpObservation) -> QuantFp8OpReport:
        """Return this report with the observation attached.

        Args:
            observation: What vLLM logged for this run.

        Returns:
            A new report carrying the same request and the given observation.
        """
        return QuantFp8OpReport(self.strategy, observation)

    def contradicts_request(self) -> bool:
        """Return whether vLLM demonstrably resolved a different quant path."""
        return self.strategy.contradicted_by(self.observation)

    def to_report(self) -> dict[str, Any]:
        """Return the JSON/YAML-serializable section."""
        return {
            **self.strategy.to_report(),
            "observed": self.observation.to_report(),
            "contradicts_request": self.contradicts_request(),
        }
