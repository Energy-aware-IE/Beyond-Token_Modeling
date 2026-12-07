"""Structural reading of an exported Hugging Face config for KV-cache validation.

Which decoder layers own a KV cache, and which of them borrow another layer's K/V,
is decided entirely by the exported config. Both the post-export scale check and the
shared-layer scale propagation need the same answers, so the parsing and the layer
arithmetic live here once rather than in each consumer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Decoder layer index inside an exported parameter name, e.g.
# ``model.language_model.layers.7.self_attn.k_scale``.
LAYER_INDEX_PATTERN = re.compile(r"\.layers\.(\d+)\.")

# Attention layer type that attends over a finite window rather than the whole prefix.
SLIDING_ATTENTION_LAYER_TYPE = "sliding_attention"

# Attention layer types that own a standard KV cache and therefore carry one
# ``k_scale``/``v_scale`` pair each in a served checkpoint.
KV_CACHE_LAYER_TYPES: frozenset[str] = frozenset({"full_attention", SLIDING_ATTENTION_LAYER_TYPE})

# Attention layer types that keep a recurrent linear state instead of a KV cache
# (Qwen3.5 interleaves these with ``full_attention`` every ``full_attention_interval``
# layers). They hold nothing to quantize and carry no scales.
CACHE_FREE_LAYER_TYPES: frozenset[str] = frozenset({"linear_attention"})


def read_json(path: Path) -> dict[str, Any]:
    """Return a JSON mapping read from disk."""
    assert path.is_file(), f"prepared artifact is missing {path.name}: {path}"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict), f"{path} must contain a mapping"
    return payload


@dataclass(frozen=True)
class ExportedTextConfig:
    """Text-stack section of an exported Hugging Face config, read once per artifact.

    Multimodal exports repeat structural keys such as ``num_hidden_layers`` in their
    vision and audio sections, so the text section is resolved once and every
    structural lookup is answered from it. Resolving per key would let one validation
    mix values from two different sub-configs.
    """

    path: Path
    section: dict[str, Any]

    @classmethod
    def read(cls, model_dir: Path) -> ExportedTextConfig:
        """Return the text section of the config exported into ``model_dir``."""
        path = model_dir / "config.json"
        return cls.from_payload(path, read_json(path))

    @classmethod
    def from_payload(cls, path: Path, config: dict[str, Any]) -> ExportedTextConfig:
        """Return the text section of a config already read from disk.

        Args:
            path: Source config path, kept for assertion messages.
            config: Parsed exported config.

        Returns:
            The ``text_config`` section of a multimodal export, or the config itself
            for a text-only one.
        """
        text_config = config.get("text_config")
        section = text_config if isinstance(text_config, dict) else config
        return cls(path=path, section=section)

    def int_value(self, key: str) -> int:
        """Return a required integer value declared by the text section."""
        value = self.section.get(key)
        assert isinstance(value, int) and not isinstance(value, bool), (
            f"exported config.json must define an integer {key}: {self.path}"
        )
        return value

    def optional_int(self, key: str, default: int) -> int:
        """Return an integer value, or ``default`` when the key is absent or null."""
        value = self.section.get(key)
        if value is None:
            return default
        assert isinstance(value, int) and not isinstance(value, bool), (
            f"exported config.json must define an integer {key}: {self.path}"
        )
        return value

    def optional_layer_types(self) -> tuple[str, ...] | None:
        """Return declared per-layer attention types, or ``None`` for uniform stacks."""
        layer_types = self.section.get("layer_types")
        if layer_types is None:
            return None
        assert isinstance(layer_types, list), (
            f"exported config.json layer_types must be a list: {self.path}"
        )
        return tuple(str(layer_type) for layer_type in layer_types)


def layer_types_of(text_config: ExportedTextConfig) -> tuple[str, ...]:
    """Return one validated attention layer type per decoder layer.

    A checkpoint without ``layer_types`` has one homogeneous attention stack, so every
    decoder layer is reported as ordinary cached attention (Llama 3.3 and every other
    non-hybrid model).
    """
    num_hidden_layers = text_config.int_value("num_hidden_layers")
    layer_types = text_config.optional_layer_types()
    if layer_types is None:
        return ("full_attention",) * num_hidden_layers
    assert len(layer_types) == num_hidden_layers, (
        f"exported config.json layer_types must list {num_hidden_layers} entries, got "
        f"{len(layer_types)}: {text_config.path}"
    )
    unknown = sorted(set(layer_types) - KV_CACHE_LAYER_TYPES - CACHE_FREE_LAYER_TYPES)
    assert not unknown, (
        f"exported config.json declares unclassified attention layer types {unknown}; "
        f"decide whether they carry a KV cache before validating scales: {text_config.path}"
    )
    return layer_types


def kv_cache_layers(text_config: ExportedTextConfig) -> frozenset[int]:
    """Return the indices of decoder layers served with a standard KV cache.

    Every such layer needs its own ``k_scale``/``v_scale`` in the served checkpoint,
    including layers that borrow another layer's K/V: the serving runtime builds a
    full attention module for those too and descales with their own scale.
    """
    layer_types = layer_types_of(text_config)
    return frozenset(
        index for index, layer_type in enumerate(layer_types) if layer_type in KV_CACHE_LAYER_TYPES
    )


def kv_sharing_targets(text_config: ExportedTextConfig) -> dict[int, int]:
    """Return each KV-sharing layer mapped to the layer whose K/V it reuses.

    Gemma 4 lets its trailing ``num_kv_shared_layers`` layers reuse the K/V of the
    last earlier layer of the same attention type, which is why those layers own no
    ``k_proj``/``v_proj`` and calibration produces no scale for them. This reproduces
    the rule that both Transformers and vLLM apply when they wire the sharing up, so
    a propagated scale lands on the layer the runtime will actually read with it.

    Args:
        text_config: Parsed text section of the exported model config.

    Returns:
        Mapping from borrowing layer index to lending layer index, empty when the
        checkpoint shares no K/V.
    """
    num_hidden_layers = text_config.int_value("num_hidden_layers")
    shared_count = text_config.optional_int("num_kv_shared_layers", default=0)
    assert 0 <= shared_count < num_hidden_layers, (
        f"exported config.json num_kv_shared_layers must be below num_hidden_layers "
        f"({shared_count} of {num_hidden_layers}): {text_config.path}"
    )
    if shared_count == 0:
        return {}
    layer_types = layer_types_of(text_config)
    first_shared_index = num_hidden_layers - shared_count
    lending_types = layer_types[:first_shared_index]
    targets: dict[int, int] = {}
    for index in range(first_shared_index, num_hidden_layers):
        layer_type = layer_types[index]
        # A trailing layer that keeps a recurrent state borrows no KV cache and needs
        # no scale, so it is not a propagation target even though it sits in the
        # shared block.
        if layer_type not in KV_CACHE_LAYER_TYPES:
            continue
        targets[index] = _last_index_of(lending_types, layer_type, text_config)
    return targets


def _last_index_of(
    lending_types: tuple[str, ...],
    layer_type: str,
    text_config: ExportedTextConfig,
) -> int:
    """Return the last index in ``lending_types`` holding ``layer_type``."""
    assert layer_type in lending_types, (
        f"exported config.json shares K/V for a {layer_type!r} layer, but no earlier "
        f"layer of that type can lend it: {text_config.path}"
    )
    return len(lending_types) - 1 - lending_types[::-1].index(layer_type)
