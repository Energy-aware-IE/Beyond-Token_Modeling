"""Supported model identifiers and routing policies for evaluation entry points."""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from dataclasses import dataclass

COMPRESSED_MODEL_LABEL_SEPARATOR = "__"


@dataclass(frozen=True)
class EvaluationModelRoute:
    """Transport, prompting, and parser policy for one served evaluation model."""

    model_name: str
    uses_chat_completions: bool
    uses_system_prompt_template: bool
    uses_robust_json_entity_parser: bool


class EvaluationModelRegistry(ABC):
    """Interface for model choices and routing policies used by eval scripts."""

    @abstractmethod
    def evaluation_model_choices(self) -> tuple[str, ...]:
        """Return model choices accepted by chat-based evaluation scripts."""

    @abstractmethod
    def gollie_model_choices(self) -> tuple[str, ...]:
        """Return model choices accepted by eval scripts that still support GoLLIE."""

    @abstractmethod
    def is_chat_completion_model(self, model_name: str) -> bool:
        """Return whether a model should use the chat completions endpoint."""

    @abstractmethod
    def uses_system_prompt_template(self, model_name: str) -> bool:
        """Return whether system-prompt variants are supported for the model."""

    @abstractmethod
    def uses_robust_json_entity_parser(self, model_name: str) -> bool:
        """Return whether Gemma/Llama-style JSON cleanup should parse responses."""


@dataclass(frozen=True)
class StaticEvaluationModelRegistry(EvaluationModelRegistry):
    """Immutable model registry backed by explicit per-model route records."""

    routes: tuple[EvaluationModelRoute, ...]

    def __post_init__(self) -> None:
        """Validate route uniqueness when a registry is constructed."""
        model_names = [route.model_name for route in self.routes]
        assert len(model_names) == len(set(model_names)), "Evaluation model routes must be unique"

    def evaluation_model_choices(self) -> tuple[str, ...]:
        """Return model choices accepted by chat-based evaluation scripts."""
        return tuple(route.model_name for route in self.routes if route.uses_chat_completions)

    def gollie_model_choices(self) -> tuple[str, ...]:
        """Return model choices accepted by eval scripts that still support GoLLIE."""
        return tuple(route.model_name for route in self.routes)

    def is_chat_completion_model(self, model_name: str) -> bool:
        """Return whether a model should use the chat completions endpoint."""
        return self._route_for(model_name).uses_chat_completions

    def uses_system_prompt_template(self, model_name: str) -> bool:
        """Return whether system-prompt variants are supported for the model."""
        return self._route_for(model_name).uses_system_prompt_template

    def uses_robust_json_entity_parser(self, model_name: str) -> bool:
        """Return whether Gemma/Llama-style JSON cleanup should parse responses."""
        return self._route_for(model_name).uses_robust_json_entity_parser

    def _route_for(self, model_name: str) -> EvaluationModelRoute:
        """Return the route for a supported model, failing fast for unknown IDs."""
        route_model_name = route_model_name_for(model_name)
        for route in self.routes:
            if route.model_name == route_model_name:
                return route
        raise ValueError(f"Unsupported evaluation model: {model_name}")


def route_model_name_for(model_name: str) -> str:
    """Return the base registry key for a served model identifier.

    Args:
        model_name: Base model ID or compressed artifact ID as passed to vLLM.

    Returns:
        Registry key used for transport, prompting, and parser policy.
    """
    normalized = str(model_name).strip()
    assert normalized, "evaluation model name must not be empty"
    if COMPRESSED_MODEL_LABEL_SEPARATOR not in normalized:
        return normalized
    prefix = "/" if normalized.startswith("/") else ""
    body = normalized[1:] if prefix else normalized
    base_model, *_ = body.split(COMPRESSED_MODEL_LABEL_SEPARATOR)
    assert base_model, f"compressed evaluation model label must include base model: {model_name}"
    return f"{prefix}{base_model}"


def _chat_route(model_name: str, *, robust_json_parser: bool = True) -> EvaluationModelRoute:
    """Create a chat-completions route for instruction-tuned eval models."""
    return EvaluationModelRoute(
        model_name=model_name,
        uses_chat_completions=True,
        uses_system_prompt_template=True,
        uses_robust_json_entity_parser=robust_json_parser,
    )


def _completion_route(model_name: str) -> EvaluationModelRoute:
    """Create a completions-route record for legacy GoLLIE-style eval models."""
    return EvaluationModelRoute(
        model_name=model_name,
        uses_chat_completions=False,
        uses_system_prompt_template=False,
        uses_robust_json_entity_parser=False,
    )


def build_default_evaluation_model_registry() -> EvaluationModelRegistry:
    """Build the default registry of vLLM-served model routes."""
    return StaticEvaluationModelRegistry(
        routes=(
            _chat_route("/gemma-3-4b-it"),
            _chat_route("/gemma-3-12b-it"),
            _chat_route("/gemma-3-27b-it"),
            _chat_route("/gemma-4-E2B-it"),
            _chat_route("/gemma-4-E4B-it"),
            _chat_route("/gemma-4-12B-it"),
            _chat_route("/gemma-4-26B-A4B-it"),
            _chat_route("/gemma-4-31B-it"),
            _chat_route("/mistral", robust_json_parser=False),
            _chat_route("/llama-3-3-70B-it"),
            _chat_route("/qwen-3-next-80B-A3B-instruct"),
            _chat_route("/qwen-3.5-35B-A3B"),
            _chat_route("/qwen-3.5-122B-A10B"),
            _completion_route("/gollie"),
        )
    )


def evaluation_model_choices() -> tuple[str, ...]:
    """Return model choices accepted by current chat-based eval scripts."""
    return build_default_evaluation_model_registry().evaluation_model_choices()


def valid_evaluation_model_name(model_name: str) -> str:
    """Return a supported base or compressed model ID for argparse.

    Args:
        model_name: CLI model argument.

    Returns:
        The original model argument when it routes through a known base model.
    """
    try:
        build_default_evaluation_model_registry().is_chat_completion_model(model_name)
    except (AssertionError, ValueError) as exc:
        choices = ", ".join(evaluation_model_choices())
        msg = (
            f"Unsupported evaluation model: {model_name}. Expected one of "
            f"{choices}, or a compressed artifact label prefixed by one of them."
        )
        raise argparse.ArgumentTypeError(msg) from exc
    return model_name


def gollie_model_choices() -> tuple[str, ...]:
    """Return model choices accepted by eval scripts that support GoLLIE."""
    return build_default_evaluation_model_registry().gollie_model_choices()


def is_chat_completion_model(model_name: str) -> bool:
    """Return whether a model should use the chat completions endpoint."""
    return build_default_evaluation_model_registry().is_chat_completion_model(model_name)


def uses_system_prompt_template(model_name: str) -> bool:
    """Return whether system-prompt variants are supported for the model."""
    return build_default_evaluation_model_registry().uses_system_prompt_template(model_name)


def uses_robust_json_entity_parser(model_name: str) -> bool:
    """Return whether Gemma/Llama-style JSON cleanup should parse responses."""
    return build_default_evaluation_model_registry().uses_robust_json_entity_parser(model_name)
