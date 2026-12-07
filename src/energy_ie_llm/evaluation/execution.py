"""Pluggable evaluator execution strategies for benchmark and warmup modes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar, cast

ResultT = TypeVar("ResultT")


class EvaluationExecutionStrategy[ResultT](ABC):
    """Interface separating response completion from benchmark processing."""

    @abstractmethod
    def execute(
        self,
        responses: Sequence[object],
        benchmark_action: Callable[[], ResultT],
    ) -> ResultT | None:
        """Handle completed responses according to the execution mode."""


@dataclass(frozen=True)
class WarmupExecutionStrategy(EvaluationExecutionStrategy[ResultT]):
    """Validate every completed response and discard it without scoring."""

    def execute(
        self,
        responses: Sequence[object],
        benchmark_action: Callable[[], ResultT],
    ) -> ResultT | None:
        """Fail on any request exception, otherwise stop benchmark processing."""
        assert responses, "warmup must issue at least one request"
        failures = [response for response in responses if _response_failure(response)]
        if failures:
            first_failure = failures[0]
            cause = first_failure if isinstance(first_failure, BaseException) else None
            raise RuntimeError(
                f"warmup failed for {len(failures)} of {len(responses)} requests"
            ) from cause
        return None


@dataclass(frozen=True)
class BenchmarkExecutionStrategy(EvaluationExecutionStrategy[ResultT]):
    """Continue parsing, scoring, telemetry attachment, and artifact writes."""

    def execute(
        self,
        responses: Sequence[object],
        benchmark_action: Callable[[], ResultT],
    ) -> ResultT:
        """Delegate response processing to the evaluator's benchmark pipeline."""
        return benchmark_action()


def execution_strategy(mode: str) -> EvaluationExecutionStrategy[None]:
    """Return the execution strategy selected by a validated CLI mode."""
    if mode == "warmup":
        return WarmupExecutionStrategy()
    assert mode == "benchmark", f"unsupported execution mode: {mode}"
    return BenchmarkExecutionStrategy()


def discard_warmup_responses(mode: str, responses: Sequence[object]) -> bool:
    """Validate and discard warmup responses, returning whether parsing must stop."""
    benchmark_selected = False

    def select_benchmark_processing() -> None:
        """Record that the evaluator must continue its benchmark pipeline."""
        nonlocal benchmark_selected
        benchmark_selected = True

    execution_strategy(mode).execute(responses, select_benchmark_processing)
    return not benchmark_selected


def _response_failure(response: object) -> bool:
    """Return whether a completed raw or extracted request response failed."""
    if isinstance(response, BaseException):
        return True
    if isinstance(response, str):
        return _extracted_text_failure(response)
    if not isinstance(response, dict):
        return True
    payload = cast(dict[str, object], response)
    if payload.get("error"):
        return True
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return True
    return any(_choice_failure(choice) for choice in choices)


def _extracted_text_failure(response: str) -> bool:
    """Return whether evaluator-extracted completion text represents a failure."""
    return not response.strip()


def _choice_failure(choice: object) -> bool:
    """Return whether one chat- or completion-style choice lacks usable text."""
    if not isinstance(choice, dict):
        return True
    choice_payload = cast(dict[str, object], choice)
    completion_text = choice_payload.get("text")
    if isinstance(completion_text, str):
        return not completion_text.strip()
    message = choice_payload.get("message")
    if not isinstance(message, dict):
        return True
    # A thinking run whose thought reached the cap has no content, only the reasoning
    # the server's parser separated from it; the server still answered the request.
    message_payload = cast(dict[str, object], message)
    # A native function-calling answer carries its calls in tool_calls and content null.
    tool_calls = message_payload.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        return False
    return not any(isinstance(message_payload.get(key), str) for key in ("content", "reasoning"))


CAP_HIT_FINISH_REASON = "length"


@dataclass(frozen=True)
class ResponseOutcome:
    """Termination facts of one chat/completion response as reported by the server."""

    finish_reason: str | None
    completion_tokens: int | None
    reasoning: str | None = None

    @classmethod
    def from_response(cls, response: object) -> ResponseOutcome:
        """Read finish reason, completion token count, and the thought of a thinking run.

        ``usage.completion_tokens`` counts thought and answer together; ``reasoning`` is
        the text vLLM's reasoning parser moved out of ``message.content``. Unknown shapes
        yield ``None`` fields.
        """
        if not isinstance(response, dict):
            return cls(finish_reason=None, completion_tokens=None)
        payload = cast(dict[str, object], response)
        choices = payload.get("choices")
        # usage.completion_tokens is summed over all choices, so pairing it with
        # choices[0].finish_reason is only meaningful for single-choice (n=1) requests.
        assert not isinstance(choices, list) or len(choices) <= 1, "ResponseOutcome requires n=1 requests"
        first_choice = choices[0] if isinstance(choices, list) and choices else None
        finish_reason = (
            first_choice.get("finish_reason") if isinstance(first_choice, dict) else None
        )
        usage = payload.get("usage")
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        message = first_choice.get("message") if isinstance(first_choice, dict) else None
        reasoning = message.get("reasoning") if isinstance(message, dict) else None
        return cls(
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            completion_tokens=(
                int(completion_tokens)
                if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool)
                else None
            ),
            reasoning=reasoning if isinstance(reasoning, str) else None,
        )

    @property
    def hit_cap(self) -> bool:
        """Return whether generation stopped because it reached ``max_tokens``."""
        return self.finish_reason == CAP_HIT_FINISH_REASON

    def record_fields(self) -> dict[str, str | int | None]:
        """Return the fields persisted next to ``raw_output`` in generated-response records.

        ``reasoning`` is persisted only when the server returned one, so records of runs
        without a reasoning parser keep their two-field shape.
        """
        fields: dict[str, str | int | None] = {
            "finish_reason": self.finish_reason,
            "completion_tokens": self.completion_tokens,
        }
        if self.reasoning is not None:
            fields["reasoning"] = self.reasoning
        return fields


def completion_text(response: object) -> str:
    """Return the generated text of a chat/completion payload; failures and unknown shapes yield ''."""
    if not isinstance(response, dict):
        return ""
    choices = cast(dict[str, object], response).get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    choice = cast(dict[str, object], choices[0])
    message = choice.get("message")
    content = cast(dict[str, object], message).get("content") if isinstance(message, dict) else None
    if isinstance(content, str) and content:
        return content
    text = choice.get("text")
    return text if isinstance(text, str) else ""


def cap_hit_count(responses: Sequence[object]) -> int:
    """Count responses that stopped at the decode cap; failed requests never count.

    Pre-extracted text carries no termination facts, so passing strings is a caller bug.
    """
    assert not any(isinstance(response, str) for response in responses), (
        "cap_hit_count needs raw response payloads, not extracted text"
    )
    return sum(ResponseOutcome.from_response(response).hit_cap for response in responses)


def validate_warmup_dataset_size(mode: str, actual: int, expected: int) -> None:
    """Require the configured deterministic prefix to exist in warmup mode."""
    if mode == "benchmark":
        return
    assert mode == "warmup", f"unsupported execution mode: {mode}"
    assert expected > 0, "warmup requires a positive --limit"
    assert actual == expected, (
        f"warmup expected {expected} examples for the configured indices, loaded {actual}"
    )
