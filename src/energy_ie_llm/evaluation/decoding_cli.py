"""Shared command-line helpers for explicit decoding format selection."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from energy_ie_llm.evaluation.grammar_terminator import GrammarTerminator
from energy_ie_llm.workflow.sweep_model import (
    NONE_LABEL,
    STRUCTURAL_TAG_CONSTRAINT,
    SUPPORTED_BACKENDS,
    SUPPORTED_CONSTRAINTS,
    SUPPORTED_FORMAT_TRIPLES,
    DecodingFormatSpec,
    normalized_optional_label,
)

DecodingTriple = tuple[str, str, str]

JSON_BASELINE_TRIPLES: frozenset[DecodingTriple] = frozenset(
    {("json", NONE_LABEL, NONE_LABEL)}
)
NER_GUIDED_TRIPLES: frozenset[DecodingTriple] = frozenset(
    {
        ("json", "json_schema", "xgrammar"),
        ("json", "json_schema", "guidance"),
        ("dst", "ebnf", "xgrammar"),
        ("dst", "ebnf", "guidance"),
        ("dst", "regex", "outlines"),
        ("xml", "ebnf", "xgrammar"),
        ("yaml", "ebnf", "xgrammar"),
        ("yaml", "ebnf", "guidance"),
    }
)
NER_OTHER_FORMAT_TRIPLES: frozenset[DecodingTriple] = frozenset(
    {
        ("dst", NONE_LABEL, NONE_LABEL),
        ("xml", NONE_LABEL, NONE_LABEL),
        ("yaml", NONE_LABEL, NONE_LABEL),
    }
)
RE_EE_GUIDED_TRIPLES: frozenset[DecodingTriple] = frozenset(
    {
        ("json", "json_schema", "xgrammar"),
        ("json", "json_schema", "guidance"),
        ("dst", "ebnf", "xgrammar"),
        ("dst", "ebnf", "guidance"),
        ("yaml", "ebnf", "xgrammar"),
        ("yaml", "ebnf", "guidance"),
    }
)
RE_EE_OTHER_FORMAT_TRIPLES: frozenset[DecodingTriple] = frozenset(
    {
        ("dst", NONE_LABEL, NONE_LABEL),
        ("yaml", NONE_LABEL, NONE_LABEL),
    }
)

# BFCL's two benchmark protocols: prompt mode (Python call syntax) and native function
# calling through the tools field and the model's vLLM tool parser. Each runs free (the
# protocol) or constrained: a per-item call grammar (pycall) or tool-call structural tag (fc)
# over the same request, so the constrained arm differs from the protocol only in the mask.
BFCL_TRIPLES: frozenset[DecodingTriple] = frozenset(
    {
        ("pycall", NONE_LABEL, NONE_LABEL),
        ("pycall", "ebnf", "xgrammar"),
        ("fc", NONE_LABEL, NONE_LABEL),
        ("fc", STRUCTURAL_TAG_CONSTRAINT, "xgrammar"),
    }
)

FORMAT_SHORT_LABELS: Mapping[DecodingTriple, str] = MappingProxyType({
    ("json", NONE_LABEL, NONE_LABEL): "json",
    ("json", "json_schema", "xgrammar"): "gj",
    ("json", "json_schema", "guidance"): "gjg",
    ("dst", NONE_LABEL, NONE_LABEL): "dst",
    ("dst", "ebnf", "xgrammar"): "gd",
    ("dst", "ebnf", "guidance"): "gdg",
    ("dst", "regex", "outlines"): "gdo",
    ("xml", NONE_LABEL, NONE_LABEL): "xml",
    ("xml", "ebnf", "xgrammar"): "gx",
    ("yaml", NONE_LABEL, NONE_LABEL): "yaml",
    ("yaml", "ebnf", "xgrammar"): "gy",
    ("yaml", "ebnf", "guidance"): "gyg",
    ("pycall", NONE_LABEL, NONE_LABEL): "pycall",
    ("pycall", "ebnf", "xgrammar"): "gpycall",
    ("fc", NONE_LABEL, NONE_LABEL): "fc",
    ("fc", STRUCTURAL_TAG_CONSTRAINT, "xgrammar"): "gfc",
})


def add_decoding_format_args(
    parser: argparse.ArgumentParser,
    *,
    default_file_type: str,
    default_constraint: str = NONE_LABEL,
    default_backend: str = NONE_LABEL,
) -> None:
    """Register the canonical decoding format CLI flags.

    Args:
        parser: Parser that owns the decoding flags.
        default_file_type: Default output serialization family.
        default_constraint: Default structured-output payload constraint.
        default_backend: Default vLLM structured-output backend.
    """
    parser.add_argument(
        "--decoding-file-type",
        type=str,
        choices=["json", "dst", "yaml", "xml", "pycall", "fc"],
        default=default_file_type,
        help="Output serialization family requested from the evaluator.",
    )
    parser.add_argument(
        "--decoding-constraint",
        type=str,
        choices=sorted(SUPPORTED_CONSTRAINTS),
        default=default_constraint,
        help="Structured-output payload constraint. Use 'none' for unconstrained decoding.",
    )
    parser.add_argument(
        "--structured-outputs-backend",
        type=str,
        choices=sorted(SUPPORTED_BACKENDS),
        default=default_backend,
        help="vLLM structured-output backend selected for constrained runs.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("benchmark", "warmup"),
        default="benchmark",
        help="Run the full benchmark or request-only synchronous warmup.",
    )


def parse_decoding_spec_from_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    *,
    allowed_triples: Iterable[DecodingTriple],
    context: str,
) -> DecodingFormatSpec:
    """Build a decoding spec and report validation failures as CLI errors.

    Args:
        parser: Parser used to report command-line errors.
        args: Parsed command-line namespace.
        allowed_triples: Task/script-specific triples accepted by this entrypoint.
        context: Human-readable entrypoint name for error messages.

    Returns:
        Validated decoding format spec.
    """
    spec = DecodingFormatSpec(
        file_type=str(args.decoding_file_type),
        constraint=normalized_optional_label(args.decoding_constraint),
        backend=normalized_optional_label(args.structured_outputs_backend),
    )
    error = decoding_spec_error(spec)
    if error:
        parser.error(error)
    allowed = frozenset(allowed_triples)
    if spec.triple() not in allowed:
        parser.error(
            f"unsupported {context} decoding format {spec.label()!r}; expected one of "
            f"{sorted('__'.join(item) for item in allowed)}"
        )
    return spec


def add_grammar_terminator_args(parser: argparse.ArgumentParser) -> None:
    """Register ``--grammar-end-literal``; only guided evaluators send EBNF grammars.

    Args:
        parser: Parser of a guided evaluator.
    """
    parser.add_argument(
        "--grammar-end-literal",
        action="append",
        default=None,
        help=(
            "End-of-turn token text admitted after an EBNF answer; repeat per "
            "generation-config stop token. Required for EBNF constraints."
        ),
    )


def grammar_terminator_from_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    spec: DecodingFormatSpec,
) -> GrammarTerminator:
    """Build the EBNF grammar terminator and reject EBNF runs without end literals.

    Args:
        parser: Parser used to report command-line errors.
        args: Parsed command-line namespace.
        spec: Validated decoding spec of this run.

    Returns:
        Terminator holding the ``--grammar-end-literal`` values.
    """
    terminator = GrammarTerminator.from_cli(args.grammar_end_literal)
    # Without the model's end-of-turn literal xgrammar masks it (Gemma: <turn|>).
    if spec.constraint == "ebnf" and not terminator.literals:
        parser.error("EBNF decoding needs --grammar-end-literal for every model stop token")
    if spec.constraint != "ebnf" and terminator.literals:
        parser.error(f"--grammar-end-literal applies only to EBNF decoding, not {spec.label()!r}")
    return terminator


def decoding_spec_error(spec: DecodingFormatSpec) -> str | None:
    """Return a validation error for ``spec`` without relying on assertions.

    Args:
        spec: Decoding format spec to validate.

    Returns:
        Error message, or ``None`` when valid globally.
    """
    if not spec.file_type:
        return "file_type cannot be empty"
    if spec.constraint not in SUPPORTED_CONSTRAINTS:
        return (
            f"unsupported decoding constraint {spec.constraint!r}; expected one "
            f"of {sorted(SUPPORTED_CONSTRAINTS)}"
        )
    if spec.backend not in SUPPORTED_BACKENDS:
        return (
            f"unsupported structured-output backend {spec.backend!r}; expected "
            f"one of {sorted(SUPPORTED_BACKENDS)}"
        )
    if (spec.constraint == NONE_LABEL) != (spec.backend == NONE_LABEL):
        return "constraint and backend must either both be disabled or both be set"
    if spec.triple() not in SUPPORTED_FORMAT_TRIPLES:
        return (
            f"unsupported decoding format triple {spec.triple()!r}; expected one of "
            f"{sorted(SUPPORTED_FORMAT_TRIPLES)}"
        )
    return None


def format_short_label(spec: DecodingFormatSpec) -> str:
    """Return a compact artifact suffix for a validated decoding spec.

    Args:
        spec: Decoding format spec.

    Returns:
        Short stable label for filenames and run names.
    """
    return FORMAT_SHORT_LABELS.get(spec.triple(), spec.label())


def format_mode_from_env(env: dict[str, str], spec: DecodingFormatSpec) -> str:
    """Return the semantic label after checking optional env consistency.

    Args:
        env: Process environment mapping.
        spec: Evaluator CLI decoding spec.

    Returns:
        Semantic format label.
    """
    expected = spec.label()
    observed = env.get("SWEEP_FORMAT_MODE")
    assert observed in (None, expected), (
        f"SWEEP_FORMAT_MODE {observed!r} does not match evaluator decoding CLI "
        f"{expected!r}"
    )
    return expected


def all_supported_triples() -> frozenset[DecodingTriple]:
    """Return all globally supported decoding triples.

    Returns:
        Frozen set of globally valid decoding triples.
    """
    return SUPPORTED_FORMAT_TRIPLES
