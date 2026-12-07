"""Data helpers for OmegaConf-to-Snakemake sweep materialization."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from energy_ie_llm.evaluation.bfcl.categories import PREFIX_NONCE_NAMES
from energy_ie_llm.evaluation.generation_policy import SAMPLING_LEVELS

DEFAULT_TASK_KEYS = {"axes", "model_matrix", "params", "run_config", "runtime_env", "sweep_design"}
TASK_CONFIG_RUNTIME_ENV_KEYS = frozenset(
    {"SWEEP_SPLIT", "SWEEP_RAMS_DIR", "SWEEP_MASAKHANER2_DIR", "SWEEP_BFCL_DIR", "SWEEP_TASK"}
)
# Values vLLM accepts for --mamba-ssm-cache-dtype (vllm.config.cache.MambaDType).
MAMBA_SSM_CACHE_DTYPES = frozenset({"auto", "float32", "bfloat16", "float16"})
# ``vllm.num_gpu_blocks_override`` value that keeps vLLM's profiled block count.
PROFILED_NUM_GPU_BLOCKS = "none"
# ``vllm.attention_backend`` value that leaves the choice to the study's pin policy.
POLICY_ATTENTION_BACKEND = "auto"
# Backends ``vllm.attention_backend`` may pin for every KV-cache group, named as
# vLLM's ``AttentionBackendEnum`` members.
ATTENTION_BACKEND_NAMES = frozenset({"FLASH_ATTN", "TRITON_ATTN", "FLASHINFER", "FLEX_ATTENTION"})


def assert_no_task_config_runtime_env(runtime_env: dict[str, Any], message: str) -> None:
    """Reject task configuration fields from a runtime environment mapping.

    Args:
        runtime_env: Runtime environment mapping from a sweep or materialized config.
        message: Assertion message prefix describing the expected replacement.
    """
    forbidden = sorted(set(runtime_env) & TASK_CONFIG_RUNTIME_ENV_KEYS)
    assert not forbidden, message + ": " + ", ".join(forbidden)


def slug(value: Any) -> str:
    """Return a filesystem-safe label for a manifest identity component.

    Args:
        value: Arbitrary value to render into a run id component.

    Returns:
        ASCII label containing only letters, numbers, dots, underscores, and
        dashes. Empty labels become ``"none"``.
    """
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "none"


def as_str(value: Any) -> str:
    """Format Python scalar values as shell-friendly strings.

    Args:
        value: Scalar value from OmegaConf or a materialized config.

    Returns:
        Lowercase ``"true"`` or ``"false"`` for booleans; ``str(value)`` for
        all other values.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def positive_int_as_str(value: Any, field_name: str) -> str:
    """Return a positive integer config value as a normalized string.

    Args:
        value: Config value expected to be a positive integer.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        Canonical decimal string representation.
    """
    assert not isinstance(value, bool), f"{field_name} must be a positive integer"
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        assert stripped.isdecimal(), f"{field_name} must be a positive integer"
        parsed = int(stripped)
    else:
        raise AssertionError(f"{field_name} must be a positive integer")
    assert parsed > 0, f"{field_name} must be a positive integer"
    return str(parsed)


def enable_mfu_metrics_as_str(value: Any, field_name: str) -> str:
    """Return a ``vllm.enable_mfu_metrics`` value in canonical form.

    Args:
        value: YAML boolean switching vLLM's estimated FLOPs / bytes counters on.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        ``"true"`` or ``"false"``.
    """
    assert isinstance(value, bool) or str(value) in {"true", "false"}, (
        f"{field_name} must be a YAML boolean: {value!r}"
    )
    return as_str(value)


def num_gpu_blocks_override_as_str(value: Any, field_name: str) -> str:
    """Return a ``vllm.num_gpu_blocks_override`` value in canonical form.

    Args:
        value: ``"none"`` to keep the profiled block count, or a positive block count.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        ``"none"`` or the canonical decimal block count.
    """
    if isinstance(value, str) and value.strip().lower() == PROFILED_NUM_GPU_BLOCKS:
        return PROFILED_NUM_GPU_BLOCKS
    return positive_int_as_str(value, f"{field_name} (or {PROFILED_NUM_GPU_BLOCKS!r})")


def enable_thinking_as_str(value: Any, field_name: str) -> str:
    """Return a ``vllm.enable_thinking`` value as ``"auto"``, ``"true"``, or ``"false"``.

    Shared by the chat-template flag, the reasoning-parser selection, and the
    evaluator's stop-string policy, so the three can never disagree.

    Args:
        value: Configured value, in any case and with surrounding whitespace.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        The canonical lowercase level.
    """
    normalized = str(value).strip().lower()
    assert normalized in {"auto", "true", "false"}, f"{field_name} must be auto/true/false: {value}"
    return normalized


def sampling_as_str(value: Any, field_name: str) -> str:
    """Return a ``inference.sampling`` value in canonical form.

    Args:
        value: ``greedy`` or ``model_default``.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        The canonical level name.
    """
    normalized = str(value).strip().lower()
    assert normalized in SAMPLING_LEVELS, f"{field_name} must be one of {SAMPLING_LEVELS}: {value!r}"
    return normalized


def tool_catalogue_size_as_str(value: Any, field_name: str) -> str:
    """Return a ``inference.tool_catalogue_size`` value in canonical form.

    Args:
        value: Non-negative number of extra BFCL function docs (0 = none).
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        The count as a decimal string.
    """
    assert isinstance(value, int) and not isinstance(value, bool), f"{field_name} must be an integer: {value!r}"
    assert value >= 0, f"{field_name} must be non-negative: {value!r}"
    return str(value)


def prefix_nonce_as_str(value: Any, field_name: str) -> str:
    """Return a ``inference.prefix_nonce`` value in canonical form.

    Args:
        value: ``none`` or ``timestamp``.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        The canonical name.
    """
    normalized = str(value).strip().lower()
    assert normalized in PREFIX_NONCE_NAMES, f"{field_name} must be one of {PREFIX_NONCE_NAMES}: {value!r}"
    return normalized


def attention_backend_as_str(value: Any, field_name: str) -> str:
    """Return a ``vllm.attention_backend`` value in canonical form.

    Args:
        value: ``"auto"`` to defer to ``runtime.attention_backend_pin``, or a vLLM
            backend name to pin for every KV-cache group of the run.
        field_name: Human-readable dotted field path used in assertion errors.

    Returns:
        ``"auto"`` or the upper-case backend name.
    """
    assert isinstance(value, str), f"{field_name} must be a string"
    if value.strip().lower() == POLICY_ATTENTION_BACKEND:
        return POLICY_ATTENTION_BACKEND
    backend = value.strip().upper()
    assert backend in ATTENTION_BACKEND_NAMES, (
        f"{field_name} must be {POLICY_ATTENTION_BACKEND!r} or one of "
        f"{sorted(ATTENTION_BACKEND_NAMES)}: {value}"
    )
    return backend


def as_plain(cfg: Any) -> Any:
    """Convert an OmegaConf object into resolved primitive containers.

    Args:
        cfg: OmegaConf object or primitive value.

    Returns:
        Resolved Python container structure suitable for assertions and YAML
        serialization.
    """
    return OmegaConf.to_container(cfg, resolve=True)


def csv_tasks(value: Any) -> list[str]:
    """Normalize a comma-separated or list-style task selector.

    Args:
        value: Either a comma-separated string or an iterable of task names.

    Returns:
        List of non-empty task names.
    """
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return list(value)


def rooted(path: str | Path, root: Path) -> Path:
    """Resolve a possibly relative path against a root directory.

    Args:
        path: Absolute or relative path.
        root: Directory used to resolve relative paths.

    Returns:
        ``path`` unchanged when absolute, otherwise ``root / path``.
    """
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return root / candidate


def absolute_data_root(value: Any, repo_root: Path) -> Path:
    """Resolve a configured data root against the repository root.

    Args:
        value: Configured ``data_root`` value.
        repo_root: Absolute repository root used for relative data roots.

    Returns:
        Absolute shared data directory.
    """
    assert value not in (None, ""), "data_root must be set (e.g. via DATA_ROOT in .env)"
    return rooted(str(value), repo_root).resolve()


def with_absolute_data_root(cfg: Any, repo_root: Path) -> Any:
    """Return a config with ``data_root`` normalized to an absolute path.

    Args:
        cfg: OmegaConf config or primitive config mapping.
        repo_root: Absolute repository root used for relative data roots.

    Returns:
        Config merged with an absolute top-level ``data_root``.
    """
    plain = as_plain(cfg)
    assert isinstance(plain, dict), "config must resolve to a mapping"
    absolute_root = absolute_data_root(plain.get("data_root"), repo_root)
    return OmegaConf.merge(cfg, OmegaConf.create({"data_root": str(absolute_root)}))


def render_template(template: Any, values: dict[str, Any]) -> str:
    """Render a simple Python format string from concrete axis values.

    Args:
        template: Value containing ``str.format_map`` placeholders.
        values: Concrete axis and task values available to the template.

    Returns:
        Rendered string.
    """
    return str(template).format_map(values)


def render_mapping(templates: dict[str, Any], values: dict[str, Any]) -> dict[str, str]:
    """Render all non-empty values in a mapping of format strings.

    Args:
        templates: Mapping from output keys to format-string templates.
        values: Concrete axis and task values available to each template.

    Returns:
        Mapping with rendered, non-empty string values.
    """
    rendered = {
        key: render_template(template, values)
        for key, template in templates.items()
        if render_template(template, values)
    }
    return rendered


def digest(payload: dict[str, Any]) -> str:
    """Return a short stable digest for a run identity payload.

    Args:
        payload: JSON-serializable run identity fields.

    Returns:
        First ten hexadecimal characters of the SHA-256 digest.
    """
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:10]


def canonical_value(value: Any) -> str:
    """Serialize a sweep value for baseline equality checks.

    Args:
        value: Sweep parameter value, including nested mappings for format specs.

    Returns:
        Stable string representation used to compare variation values with the
        baseline value.
    """
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return as_str(value)


NONE_LABEL = "none"
# Native function calling: the only file type whose serving flags depend on the model family.
NATIVE_FC_FILE_TYPE = "fc"
NO_CONSTRAINT_VALUES = frozenset({None, False, "false", "none", "null"})
# An xgrammar structural tag the client sends: BFCL fc's per-item tool-call syntax.
STRUCTURAL_TAG_CONSTRAINT = "structural_tag"
SUPPORTED_CONSTRAINTS = frozenset({NONE_LABEL, "json_schema", "ebnf", "regex", STRUCTURAL_TAG_CONSTRAINT})
SUPPORTED_BACKENDS = frozenset({NONE_LABEL, "xgrammar", "outlines", "guidance"})
SUPPORTED_FORMAT_TRIPLES = frozenset(
    {
        ("json", NONE_LABEL, NONE_LABEL),
        ("json", "json_schema", "xgrammar"),
        ("json", "json_schema", "guidance"),
        ("dst", NONE_LABEL, NONE_LABEL),
        ("dst", "ebnf", "xgrammar"),
        ("dst", "ebnf", "guidance"),
        ("dst", "regex", "outlines"),
        ("xml", NONE_LABEL, NONE_LABEL),
        ("xml", "ebnf", "xgrammar"),
        ("yaml", NONE_LABEL, NONE_LABEL),
        ("yaml", "ebnf", "xgrammar"),
        ("yaml", "ebnf", "guidance"),
        # BFCL prompt-mode Python call syntax, free or under the per-item call grammar.
        ("pycall", NONE_LABEL, NONE_LABEL),
        ("pycall", "ebnf", "xgrammar"),
        # BFCL native function calling: tools field plus the model's vLLM tool parser,
        # free or under the client's per-item tool-call structural tag.
        (NATIVE_FC_FILE_TYPE, NONE_LABEL, NONE_LABEL),
        (NATIVE_FC_FILE_TYPE, STRUCTURAL_TAG_CONSTRAINT, "xgrammar"),
    }
)


# Output file types bound to one task: BFCL answers are function calls, not IE records.
TASK_FILE_TYPES: dict[str, frozenset[str]] = {"bfcl": frozenset({"pycall", NATIVE_FC_FILE_TYPE})}
TASK_BOUND_FILE_TYPES = frozenset({"pycall", NATIVE_FC_FILE_TYPE})


def assert_task_supports_file_types(task: str, format_specs: list[Any]) -> None:
    """Fail at materialization when a study pairs a task with a file type it cannot evaluate.

    Args:
        task: Materialized task key.
        format_specs: ``decoding.format`` baseline and candidate mappings of the task.
    """
    file_types = {str(spec["file_type"]) for spec in format_specs}
    if task in TASK_FILE_TYPES:
        unsupported = sorted(file_types - TASK_FILE_TYPES[task])
    else:
        unsupported = sorted(file_types & TASK_BOUND_FILE_TYPES)
    assert not unsupported, f"task {task} cannot evaluate decoding file types {unsupported}"


def normalized_optional_label(value: Any) -> str:
    """Normalize nullable decoding fields into artifact-safe labels.

    Args:
        value: Config value for an optional decoding field.

    Returns:
        ``"none"`` for disabled values, otherwise the string value.
    """
    if value in NO_CONSTRAINT_VALUES:
        return NONE_LABEL
    return as_str(value)


@dataclass(frozen=True)
class DecodingFormatSpec:
    """Explicit output format, constraint payload, and vLLM backend selection.

    Attributes:
        file_type: Output serialization family, for example ``"json"``.
        constraint: Constraint payload family, or ``"none"`` when disabled.
        backend: vLLM structured-output backend, or ``"none"`` when disabled.
    """

    file_type: str
    constraint: str
    backend: str

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> DecodingFormatSpec:
        """Build and validate a decoding format from config data.

        Args:
            value: Mapping with ``file_type``, ``constraint``, and ``backend``.

        Returns:
            Validated decoding format spec.
        """
        assert "guided_backend" not in value, (
            "decoding.format.guided_backend is no longer supported; use "
            "constraint and backend"
        )
        assert "file_type" in value, "format entries must include file_type"
        assert "constraint" in value, "format entries must include constraint"
        assert "backend" in value, "format entries must include backend"

        spec = cls(
            file_type=as_str(value["file_type"]),
            constraint=normalized_optional_label(value["constraint"]),
            backend=normalized_optional_label(value["backend"]),
        )
        spec.validate()
        return spec

    @classmethod
    def from_label(cls, format_mode: str) -> DecodingFormatSpec:
        """Build a decoding format from a semantic artifact label.

        Args:
            format_mode: Label such as ``"json__none__none"``.

        Returns:
            Decoding format spec parsed from the label.
        """
        parts = format_mode.split("__")
        assert len(parts) == 3, (
            "format_mode must use file_type__constraint__backend, got "
            f"{format_mode!r}"
        )
        spec = cls(file_type=parts[0], constraint=parts[1], backend=parts[2])
        spec.validate()
        return spec

    def validate(self) -> None:
        """Validate supported constraint/backend combinations."""
        assert self.file_type, "file_type cannot be empty"
        assert self.constraint in SUPPORTED_CONSTRAINTS, (
            f"unsupported decoding constraint {self.constraint!r}; expected one "
            f"of {sorted(SUPPORTED_CONSTRAINTS)}"
        )
        assert self.backend in SUPPORTED_BACKENDS, (
            f"unsupported structured-output backend {self.backend!r}; expected "
            f"one of {sorted(SUPPORTED_BACKENDS)}"
        )
        assert (self.constraint == NONE_LABEL) == (self.backend == NONE_LABEL), (
            "constraint and backend must either both be disabled or both be set"
        )
        triple = (self.file_type, self.constraint, self.backend)
        assert triple in SUPPORTED_FORMAT_TRIPLES, (
            f"unsupported decoding format triple {triple!r}; expected one of "
            f"{sorted(SUPPORTED_FORMAT_TRIPLES)}"
        )

    def triple(self) -> tuple[str, str, str]:
        """Return the explicit decoding tuple."""
        return (self.file_type, self.constraint, self.backend)

    def label(self) -> str:
        """Return semantic artifact/status label for this format."""
        return f"{self.file_type}__{self.constraint}__{self.backend}"


def format_label(value: dict[str, Any]) -> str:
    """Convert a structured format spec into the format-mode label.

    Args:
        value: Mapping with ``file_type``, ``constraint``, and ``backend`` keys.

    Returns:
        Semantic label such as ``"json__none__none"`` or
        ``"dst__ebnf__xgrammar"``.
    """
    return DecodingFormatSpec.from_mapping(value).label()


def param_label(param: str, value: Any) -> str:
    """Return the manifest label for a changed parameter value.

    Args:
        param: Sweep parameter name.
        value: Concrete value selected for the run.

    Returns:
        Human-readable value label for run ids and manifest rows.
    """
    if param == "format" or param.endswith(".format"):
        assert isinstance(value, dict), "format sweep values must be mappings"
        return format_label(value)
    if isinstance(value, list):
        return ",".join(as_str(item) for item in value)
    return as_str(value)
