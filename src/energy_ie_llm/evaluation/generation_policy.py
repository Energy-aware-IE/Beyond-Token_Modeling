"""Sampling and stop-string policy applied to every evaluator chat request payload.

Evaluators build payloads with greedy decoding (``temperature: 0.0``) and, for JSON
NER/MasakhaNER, ``stop: ["}"]``. Both defaults break a thinking-enabled server:

- vLLM matches stop strings against all generated text, thought included, so a ``}``
  written while thinking ends the request before any answer (R0 pilot: 98-100 % empty
  NER/MasakhaNER answers for Gemma 4 12B and Qwen3.5). :class:`DropStopStrings`
  removes them; the answer then ends with the model's own end token, and the JSON
  parsers re-close braces either way.
- Greedy decoding loops in long thoughts (R0: Gemma 4 12B EE hit the 16k cap on 16 %
  of documents repeating one check). :class:`ModelDefaultSampling` removes the
  sampling fields so vLLM applies the model's ``generation_config.json`` (Gemma 4:
  temperature 1.0, top_p 0.95, top_k 64; Qwen3.5: temperature 1.0, top_p 0.95, top_k 20).

A :class:`GenerationPolicy` composes one strategy of each kind. It is applied when a
request group is prepared (:mod:`energy_ie_llm.evaluation.request_dispatch`), so every
chat evaluator shares it without changing its payload builders; the GoLLIE completion
path of the base-model NER evaluators posts its own payloads and rejects a non-default
policy. The default policy (greedy, stop strings kept) returns every payload unchanged.

Strategies are selected by a level string rather than ``hydra.utils.instantiate``: the
choice crosses the evaluator subprocess CLI, like ``--prompting-strategy``.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

# Sampling levels exposed as params.inference.sampling and the evaluator --sampling flag.
GREEDY_SAMPLING = "greedy"
MODEL_DEFAULT_SAMPLING = "model_default"

# Payload fields that override the server's default sampling parameters.
_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p")


class SamplingStrategy(ABC):
    """How a request chooses its next tokens."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable level name recorded with the run."""

    @abstractmethod
    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of ``payload`` with this strategy's sampling fields."""


@dataclass(frozen=True)
class GreedySampling(SamplingStrategy):
    """Greedy decoding, as every evaluator payload is built (``temperature: 0.0``)."""

    @property
    def name(self) -> str:
        """Return the greedy level name."""
        return GREEDY_SAMPLING

    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Keep the payload, asserting it already decodes greedily."""
        assert payload.get("temperature") == 0.0, (
            f"greedy sampling expects payloads built with temperature 0.0: {payload.get('temperature')!r}"
        )
        return dict(payload)


@dataclass(frozen=True)
class ModelDefaultSampling(SamplingStrategy):
    """Sample with the served model's ``generation_config.json`` defaults."""

    @property
    def name(self) -> str:
        """Return the model-default level name."""
        return MODEL_DEFAULT_SAMPLING

    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Drop the payload's sampling fields so vLLM falls back to the model defaults."""
        return {key: value for key, value in payload.items() if key not in _SAMPLING_FIELDS}


class StopStringPolicy(ABC):
    """Whether a request keeps the stop strings its evaluator set."""

    @abstractmethod
    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of ``payload`` with this policy's stop strings."""


@dataclass(frozen=True)
class KeepStopStrings(StopStringPolicy):
    """Keep the evaluator's stop strings (servers without thinking)."""

    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return the payload unchanged."""
        return dict(payload)


@dataclass(frozen=True)
class DropStopStrings(StopStringPolicy):
    """Remove stop strings, which vLLM would also match inside the thought."""

    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return the payload without its ``stop`` field."""
        return {key: value for key, value in payload.items() if key != "stop"}


@dataclass(frozen=True)
class GenerationPolicy:
    """Sampling strategy and stop-string policy of one evaluator run."""

    sampling: SamplingStrategy = field(default_factory=GreedySampling)
    stop_strings: StopStringPolicy = field(default_factory=KeepStopStrings)

    def apply(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of a chat payload with this run's generation settings."""
        return self.stop_strings.apply(self.sampling.apply(payload))


_SAMPLING_STRATEGIES: Mapping[str, SamplingStrategy] = MappingProxyType(
    {GREEDY_SAMPLING: GreedySampling(), MODEL_DEFAULT_SAMPLING: ModelDefaultSampling()}
)
SAMPLING_LEVELS = tuple(_SAMPLING_STRATEGIES)


def sampling_strategy(level: str) -> SamplingStrategy:
    """Return the sampling strategy of a configured level.

    Args:
        level: ``greedy`` or ``model_default``.

    Returns:
        The matching strategy.
    """
    assert level in _SAMPLING_STRATEGIES, f"sampling must be one of {SAMPLING_LEVELS}: {level!r}"
    return _SAMPLING_STRATEGIES[level]


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    """Register the evaluator CLI flags that select the generation policy."""
    parser.add_argument("--sampling", choices=SAMPLING_LEVELS, default=GREEDY_SAMPLING)
    parser.add_argument(
        "--server-thinking",
        action="store_true",
        help="The server runs with chat-template thinking on: drop stop strings.",
    )


def generation_policy_from_args(args: argparse.Namespace) -> GenerationPolicy:
    """Build the generation policy selected on an evaluator command line."""
    stop_strings: StopStringPolicy = DropStopStrings() if args.server_thinking else KeepStopStrings()
    return GenerationPolicy(sampling=sampling_strategy(args.sampling), stop_strings=stop_strings)
