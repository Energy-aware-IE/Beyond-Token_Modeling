"""Shared evaluator-side prompting strategies and strict Jinja rendering."""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from aiohttp import ClientTimeout
from jinja2 import Environment, StrictUndefined

from energy_ie_llm.evaluation.dst_format import DST_LINE_PROTOCOL
from energy_ie_llm.evaluation.generation_policy import (
    GenerationPolicy,
    add_generation_args,
    generation_policy_from_args,
)
from energy_ie_llm.evaluation.request_dispatch import (
    RequestGroupDispatchStrategy,
    TransformedPayloadDispatch,
    request_dispatch_for_prompting_strategy,
)
from energy_ie_llm.evaluation.request_timeout import (
    RequestTimeout,
    add_request_timeout_args,
    request_timeout_from_args,
)
from energy_ie_llm.inference_sweep.prompting import CURRENT_PROMPT_STYLES, JINJA_PROMPT_STYLES


@dataclass(frozen=True)
class PromptExample:
    """One normalized prompt example."""

    user: str
    assistant: object


@dataclass(frozen=True)
class RenderedPrompt:
    """Rendered system prompt and optional separate few-shot turns."""

    system: str
    examples: tuple[PromptExample, ...]

    def messages(self, user_message: str) -> list[dict[str, object]]:
        """Return OpenAI-compatible messages ending with the current query."""
        assert user_message, "prompt user message must not be empty"
        messages: list[dict[str, object]] = [{"role": "system", "content": self.system}]
        for example in self.examples:
            messages.extend(
                [
                    {"role": "user", "content": example.user},
                    {"role": "assistant", "content": example.assistant},
                ]
            )
        messages.append({"role": "user", "content": user_message})
        return messages


@dataclass(frozen=True)
class PromptRenderRequest:
    """Immutable inputs needed to render one evaluator prompt."""

    task: str
    prompt_style: str
    current_system: str | None = None
    current_examples: tuple[PromptExample, ...] = ()
    language_code: str | None = None
    language_name: str | None = None
    template_path: Path | None = None
    examples_path: Path | None = None
    output_format: str = "json"

    def __post_init__(self) -> None:
        """Validate task-independent request invariants."""
        assert self.task in {"ner_xtreme", "ner_masakha", "ee", "re"}, (
            f"unsupported prompting task: {self.task}"
        )


@dataclass(frozen=True)
class EvaluatorPromptConfig:
    """Resolved evaluator prompting selection passed through evaluation functions."""

    strategy: EvaluatorPromptingStrategy
    prompt_style: str
    template_path: Path | None = None
    examples_path: Path | None = None
    output_format: str = "json"
    generation: GenerationPolicy = field(default_factory=GenerationPolicy)
    request_timeout: RequestTimeout = field(default_factory=RequestTimeout)

    @property
    def strategy_name(self) -> str:
        """Return the stable strategy name for artifact metadata."""
        return self.strategy.name

    @property
    def requires_current_prompt(self) -> bool:
        """Return whether this configuration needs a legacy prompt prefix."""
        return self.strategy.requires_current_prompt

    def build_messages(
        self,
        *,
        task: str,
        current_messages: list[dict[str, object]] | None,
        user_message: str,
        language_code: str | None = None,
        language_name: str | None = None,
    ) -> list[dict[str, object]]:
        """Render a prompt with an optional legacy system/few-shot prefix.

        Args:
            task: Evaluator task identifier.
            current_messages: Legacy prompt prefix required by strategies that
                preserve existing prompts, or ``None`` for independent strategies.
            user_message: Current dataset request.
            language_code: Optional dataset language code.
            language_name: Optional resolved language name.

        Returns:
            OpenAI-compatible messages ending with the current request.
        """
        current_system, current_examples = self._legacy_prompt(current_messages)
        rendered = self.strategy.render(
            PromptRenderRequest(
                task=task,
                prompt_style=self.prompt_style,
                current_system=current_system,
                current_examples=current_examples,
                language_code=language_code,
                language_name=language_name,
                template_path=self.template_path,
                examples_path=self.examples_path,
                output_format=self.output_format,
            )
        )
        return rendered.messages(user_message)

    def _legacy_prompt(
        self,
        current_messages: list[dict[str, object]] | None,
    ) -> tuple[str | None, tuple[PromptExample, ...]]:
        """Normalize an optional legacy prompt prefix for the selected strategy."""
        if current_messages is None:
            assert not self.strategy.requires_current_prompt, (
                f"{self.strategy.name} prompting strategy requires current messages"
            )
            return None, ()
        assert current_messages and current_messages[0].get("role") == "system", (
            "current prompt must start with a system message"
        )
        current_system = current_messages[0].get("content")
        assert isinstance(current_system, str), "current system prompt content must be text"
        return current_system, _examples_from_messages(current_messages[1:])


def assert_jinja_prompt_for_format(
    prompt_config: EvaluatorPromptConfig | None, file_type: str, context: str
) -> None:
    """Fail fast unless a grammar arm renders the Jinja template of its own format.

    Grammar arms are compared with their unconstrained arm, which only holds when
    both render the same format-specific Jinja template; legacy prompts have none.

    Args:
        prompt_config: Resolved evaluator prompt configuration, ``None`` for legacy calls.
        file_type: Output serialization family the grammar constrains.
        context: Evaluator name for the error message, e.g. ``"EE guided"``.
    """
    assert prompt_config is not None and prompt_config.strategy_name == "jinja", (
        f"{context} {file_type} decoding requires the jinja prompting strategy"
    )
    assert prompt_config.output_format == file_type, (
        f"{context} {file_type} grammar needs the {file_type} Jinja template, "
        f"got {prompt_config.output_format!r}"
    )


class EvaluatorPromptingStrategy(ABC):
    """Render one evaluator prompt without changing dataset or decoding behavior."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable strategy identifier."""

    @property
    @abstractmethod
    def requires_current_prompt(self) -> bool:
        """Return whether rendering requires a legacy prompt prefix."""

    @abstractmethod
    def render(self, request: PromptRenderRequest) -> RenderedPrompt:
        """Render and validate one prompt request."""


@dataclass(frozen=True)
class CurrentEvaluatorPromptingStrategy(EvaluatorPromptingStrategy):
    """Return existing system prompts and separate few-shot turns unchanged."""

    @property
    def name(self) -> str:
        """Return the stable strategy identifier."""
        return "current"

    @property
    def requires_current_prompt(self) -> bool:
        """Return that current rendering preserves a legacy prompt prefix."""
        return True

    def render(self, request: PromptRenderRequest) -> RenderedPrompt:
        """Return the existing prompt representation byte-for-byte."""
        style = str(request.prompt_style)
        assert style in CURRENT_PROMPT_STYLES, (
            f"current prompting strategy does not support prompt style {style!r}"
        )
        assert request.current_system, "current system prompt must not be empty"
        return RenderedPrompt(system=request.current_system, examples=request.current_examples)


@dataclass(frozen=True)
class _JinjaRenderKey:
    """The request fields a Jinja render depends on (legacy prompt fields excluded)."""

    task: str
    prompt_style: str
    language_code: str | None
    language_name: str | None
    template_path: Path | None
    examples_path: Path | None
    output_format: str

    @classmethod
    def of(cls, request: PromptRenderRequest) -> _JinjaRenderKey:
        """Return the cache key of one render request."""
        return cls(
            task=request.task,
            prompt_style=str(request.prompt_style),
            language_code=request.language_code,
            language_name=request.language_name,
            template_path=request.template_path,
            examples_path=request.examples_path,
            output_format=request.output_format,
        )


@dataclass(frozen=True)
class JinjaEvaluatorPromptingStrategy(EvaluatorPromptingStrategy):
    """Load normalized examples and render a task-specific strict Jinja template.

    The rendered system prompt depends only on (task, style, language, template,
    examples, output format), not on the request text, so each distinct key is
    rendered once per strategy instance and reused. After the first request of
    a language the request path does no file I/O and builds no Jinja
    ``Environment``. The memo is the only mutable state; the cached
    :class:`RenderedPrompt` values are immutable.
    """

    _rendered: dict[_JinjaRenderKey, RenderedPrompt] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def name(self) -> str:
        """Return the stable strategy identifier."""
        return "jinja"

    @property
    def requires_current_prompt(self) -> bool:
        """Return that Jinja rendering is independent of legacy prompts."""
        return False

    def render(self, request: PromptRenderRequest) -> RenderedPrompt:
        """Return the memoized render of one request, rendering it on first use."""
        key = _JinjaRenderKey.of(request)
        if key not in self._rendered:
            self._rendered[key] = self._render_uncached(request)
        return self._rendered[key]

    def _render_uncached(self, request: PromptRenderRequest) -> RenderedPrompt:
        """Render all examples into the system prompt with strict undefined values."""
        style = str(request.prompt_style)
        assert style in JINJA_PROMPT_STYLES, (
            f"jinja prompting strategy does not support prompt style {style!r}"
        )
        assert request.template_path is not None, "Jinja template path is required"
        assert request.examples_path is not None, "Jinja examples path is required"
        assert request.output_format in {"json", "yaml", "dst"}, (
            f"unsupported Jinja prompt output format: {request.output_format}"
        )
        assert request.template_path.is_file(), (
            f"Jinja template does not exist: {request.template_path}"
        )
        assert request.examples_path.is_file(), (
            f"Jinja examples do not exist: {request.examples_path}"
        )
        assert request.template_path.parent.name == request.output_format, (
            "Jinja template directory must match the selected output format: "
            f"{request.template_path.parent.name!r} != {request.output_format!r}"
        )
        examples = _format_examples(
            self._load_examples(request),
            task=request.task,
            output_format=request.output_format,
        )
        environment = Environment(undefined=StrictUndefined, autoescape=False)
        environment.policies["json.dumps_kwargs"] = {
            **environment.policies["json.dumps_kwargs"],
            "ensure_ascii": False,
            "sort_keys": True,
        }
        template = environment.from_string(request.template_path.read_text(encoding="utf-8"))
        render_values: dict[str, Any] = {"examples": examples}
        if request.task.startswith("ner_"):
            assert request.language_name, "NER Jinja prompts require a resolved language name"
            render_values["language"] = request.language_name
        system = template.render(**render_values)
        assert system.strip(), f"Jinja template rendered an empty prompt: {request.template_path}"
        return RenderedPrompt(system=system, examples=())

    def _load_examples(self, request: PromptRenderRequest) -> tuple[PromptExample, ...]:
        """Load and normalize examples for the requested task and language."""
        assert request.examples_path is not None
        raw = json.loads(request.examples_path.read_text(encoding="utf-8"))
        if request.task in {"ee", "re"}:
            assert isinstance(raw, list), f"{request.task} examples must be a JSON array"
            return _normalize_object_examples(raw)
        assert isinstance(raw, dict), f"{request.task} examples must map language codes to turns"
        assert request.language_code, f"{request.task} examples require a language code"
        language_code = request.language_code
        assert language_code in raw, (
            f"No {request.task} Jinja examples for language {request.language_code!r}"
        )
        turns = raw[language_code]
        assert isinstance(turns, list), f"examples for {language_code} must be an array"
        return _normalize_alternating_turns(turns)


def _normalize_object_examples(raw_examples: list[object]) -> tuple[PromptExample, ...]:
    """Normalize EE/RE top-level example objects."""
    normalized: list[PromptExample] = []
    for index, raw_example in enumerate(raw_examples):
        assert isinstance(raw_example, dict), f"example {index} must be an object"
        assert isinstance(raw_example.get("user"), str), f"example {index} user must be text"
        assert "assistant" in raw_example, f"example {index} is missing assistant"
        normalized.append(
            PromptExample(user=raw_example["user"], assistant=raw_example["assistant"])
        )
    assert normalized, "examples must not be empty"
    return tuple(normalized)


def _normalize_alternating_turns(raw_turns: list[object]) -> tuple[PromptExample, ...]:
    """Normalize alternating language-specific user/assistant messages."""
    assert raw_turns and len(raw_turns) % 2 == 0, (
        "language-specific examples must contain complete user/assistant pairs"
    )
    normalized: list[PromptExample] = []
    for index in range(0, len(raw_turns), 2):
        user_turn = raw_turns[index]
        assistant_turn = raw_turns[index + 1]
        assert isinstance(user_turn, dict) and user_turn.get("role") == "user", (
            f"turn {index} must be a user message"
        )
        assert isinstance(assistant_turn, dict) and assistant_turn.get("role") == "assistant", (
            f"turn {index + 1} must be an assistant message"
        )
        assert isinstance(user_turn.get("content"), str), f"turn {index} content must be text"
        assert "content" in assistant_turn, f"turn {index + 1} is missing content"
        normalized.append(
            PromptExample(user=user_turn["content"], assistant=assistant_turn["content"])
        )
    return tuple(normalized)


def _format_examples(
    examples: tuple[PromptExample, ...],
    *,
    task: str,
    output_format: str,
) -> tuple[PromptExample, ...]:
    """Convert canonical JSON examples to the selected rendered output format."""
    if output_format == "json":
        return examples
    return tuple(
        PromptExample(
            user=_format_example_user(example.user, task, output_format),
            assistant=_format_example_assistant(example.assistant, task, output_format),
        )
        for example in examples
    )


def _format_example_user(user: str, task: str, output_format: str) -> str:
    """Replace the JSON instruction with the selected EE/RE output instruction."""
    json_instructions = {
        "ee": "Extract the event arguments as a JSON object.",
        "re": "Extract all relation triples as a JSON array.",
    }
    suffixes = {
        ("ee", "yaml"): "\nExtract the event arguments as a YAML mapping.",
        ("ee", "dst"): "\nExtract the event arguments one per line as: argument_span|role",
        ("re", "yaml"): "\nExtract all relation triples as a YAML list.",
        ("re", "dst"): "\nExtract all relation triples, one per line as: head|relation|tail",
    }
    json_instruction = json_instructions.get(task)
    without_json_instruction = (
        user.replace(json_instruction, "").rstrip() if json_instruction is not None else user
    )
    return without_json_instruction + suffixes.get((task, output_format), "")


def _format_example_assistant(assistant: object, task: str, output_format: str) -> str:
    """Serialize one structured assistant example as YAML or DST text."""
    if output_format == "yaml":
        return yaml.dump(
            assistant,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=True,
        ).strip()
    assert output_format == "dst", f"unsupported example output format: {output_format}"
    if task in {"ner_xtreme", "ner_masakha"}:
        assert isinstance(assistant, dict), f"{task} DST example must be an object"
        return DST_LINE_PROTOCOL.render_lines(
            [
                f"{entity}|{entity_type}"
                for entity_type in ("PER", "ORG", "LOC")
                for entity in assistant.get(entity_type, [])
                if entity
            ]
        )
    if task == "ee":
        assert isinstance(assistant, dict), "EE DST example must be an object"
        return DST_LINE_PROTOCOL.render_lines([f"{value}|{role}" for role, value in assistant.items() if value])
    assert task == "re" and isinstance(assistant, list), "RE DST example must be an array"
    lines: list[str] = []
    for triple in assistant:
        assert isinstance(triple, dict), "RE DST triples must be objects"
        head = triple.get("head")
        relation = triple.get("relation")
        tail = triple.get("tail")
        assert head and relation and tail, "RE DST triples require head, relation, and tail"
        lines.append(f"{head}|{relation}|{tail}")
    return DST_LINE_PROTOCOL.render_lines(lines)


def evaluator_prompting_strategy(name: str) -> EvaluatorPromptingStrategy:
    """Construct an evaluator prompting strategy by stable CLI name."""
    if name == "current":
        return CurrentEvaluatorPromptingStrategy()
    if name == "jinja":
        return JinjaEvaluatorPromptingStrategy()
    raise AssertionError(f"unsupported prompting strategy: {name}")


def current_prompt_config(prompt_style: int | str) -> EvaluatorPromptConfig:
    """Return a current-strategy config for backward-compatible direct calls."""
    return EvaluatorPromptConfig(
        strategy=CurrentEvaluatorPromptingStrategy(),
        prompt_style=str(prompt_style),
    )


def _examples_from_messages(messages: list[dict[str, object]]) -> tuple[PromptExample, ...]:
    """Convert an existing alternating message prefix into typed examples."""
    if not messages:
        return ()
    assert len(messages) % 2 == 0, "few-shot messages must contain complete pairs"
    examples: list[PromptExample] = []
    for index in range(0, len(messages), 2):
        user = messages[index]
        assistant = messages[index + 1]
        assert user.get("role") == "user" and isinstance(user.get("content"), str), (
            f"few-shot message {index} must be a textual user turn"
        )
        assert assistant.get("role") == "assistant" and "content" in assistant, (
            f"few-shot message {index + 1} must be an assistant turn"
        )
        examples.append(
            PromptExample(user=user["content"], assistant=assistant["content"])
        )
    return tuple(examples)


def add_prompting_args(parser: argparse.ArgumentParser) -> None:
    """Add backward-compatible prompting selection arguments to an evaluator parser."""
    parser.add_argument("--prompting-strategy", choices=("current", "jinja"), default="current")
    parser.add_argument("--prompt-style", default=None)
    parser.add_argument("--prompt-template-path", type=Path, default=None)
    parser.add_argument("--prompt-examples-path", type=Path, default=None)
    add_generation_args(parser)
    add_request_timeout_args(parser)


def prompt_style_from_args(args: argparse.Namespace) -> str:
    """Resolve and validate the effective style from evaluator CLI arguments."""
    if args.prompting_strategy == "current":
        assert args.prompt_style is None, "current strategy uses --system-prompt-choice"
        style = str(args.system_prompt_choice)
        assert style in CURRENT_PROMPT_STYLES, f"invalid current prompt style: {style}"
        return style
    assert args.prompt_style is not None, "Jinja strategy requires --prompt-style"
    assert getattr(args, "dspy_program_path", None) is None, (
        "Jinja prompting and DSPy program prompts are mutually exclusive"
    )
    assert getattr(args, "system_prompt_choice", 1) not in (9, 10), (
        "Jinja prompting and DSPy system prompt choices are mutually exclusive"
    )
    style = str(args.prompt_style)
    assert style in JINJA_PROMPT_STYLES, f"invalid Jinja prompt style: {style}"
    assert args.prompt_template_path is not None, "Jinja strategy requires --prompt-template-path"
    assert args.prompt_examples_path is not None, "Jinja strategy requires --prompt-examples-path"
    return style


def client_timeout_for(prompt_config: EvaluatorPromptConfig | None) -> ClientTimeout:
    """Return the aiohttp timeout of an evaluator run's client session.

    Args:
        prompt_config: Resolved prompt configuration, or ``None`` for legacy direct
            calls, which keep the default read timeout.

    Returns:
        Timeout with the run's request read timeout.
    """
    timeout = prompt_config.request_timeout if prompt_config is not None else RequestTimeout()
    return timeout.client_timeout()


def request_dispatch_for(prompt_config: EvaluatorPromptConfig | None) -> RequestGroupDispatchStrategy:
    """Return how an evaluator builds request groups for its prompt configuration.

    Args:
        prompt_config: Resolved prompt configuration, or ``None`` for legacy
            direct calls, which use the ``current`` strategy.

    Returns:
        Prebuilt dispatch for Jinja prompting, per-request dispatch otherwise,
        wrapped so each payload gets the run's generation policy.
    """
    # Every payload passes the run's generation policy (sampling, stop strings) here;
    # legacy direct calls get the default policy, which still asserts greedy payloads.
    strategy_name = prompt_config.strategy_name if prompt_config is not None else "current"
    policy = prompt_config.generation if prompt_config is not None else GenerationPolicy()
    return TransformedPayloadDispatch(
        inner=request_dispatch_for_prompting_strategy(strategy_name),
        transform=policy.apply,
    )


def prompt_config_from_args(args: argparse.Namespace) -> EvaluatorPromptConfig:
    """Build and validate an immutable evaluator prompt config."""
    decoding = getattr(args, "decoding", None)
    output_format = str(getattr(decoding, "file_type", "json"))
    return EvaluatorPromptConfig(
        strategy=evaluator_prompting_strategy(args.prompting_strategy),
        prompt_style=prompt_style_from_args(args),
        template_path=args.prompt_template_path,
        examples_path=args.prompt_examples_path,
        output_format=output_format,
        generation=generation_policy_from_args(args),
        request_timeout=request_timeout_from_args(args),
    )
