"""Prompting strategies used by materialized inference sweep tasks."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

CURRENT_PROMPT_STYLES = frozenset(str(value) for value in range(1, 11))
JINJA_PROMPT_STYLES = frozenset({"p6_v1", "p6_v2", "p6_v3"})
JINJA_PROMPT_OUTPUT_FORMATS = frozenset({"json", "yaml", "dst", "pycall", "fc"})

# Prompt asset directories are named per evaluator task, not per sweep task key.
JINJA_TASK_DIRECTORIES = {
    "ner": "ner_xtreme",
    "masakha": "ner_masakha",
    "ee": "ee",
    "re": "re",
    "bfcl": "bfcl",
}


@dataclass(frozen=True)
class JinjaPromptAssets:
    """Resolved on-disk assets backing one Jinja prompt selection."""

    task_directory: str
    template_path: Path
    examples_path: Path


def jinja_prompt_assets(task: str, prompt_style: str, output_format: str) -> JinjaPromptAssets:
    """Resolve the template and examples backing one Jinja prompt selection.

    Args:
        task: Sweep task key (``ner``, ``masakha``, ``ee``, or ``re``).
        prompt_style: Jinja prompt style identifier, e.g. ``p6_v1``.
        output_format: Rendered output format selecting the template directory.

    Returns:
        Existing template and examples paths for the selection.
    """
    style = str(prompt_style)
    assert style in JINJA_PROMPT_STYLES, (
        f"jinja prompting strategy does not support prompt style {style!r}"
    )
    assert output_format in JINJA_PROMPT_OUTPUT_FORMATS, (
        f"unsupported Jinja prompt output format: {output_format!r}"
    )
    task_directory = JINJA_TASK_DIRECTORIES.get(task)
    assert task_directory is not None, f"unsupported task: {task}"
    prompt_dir = _asset_root() / task_directory
    template_path = prompt_dir / output_format / f"{style}.j2"
    examples_path = prompt_dir / "examples.json"
    assert template_path.is_file(), f"missing prompt template: {template_path}"
    assert examples_path.is_file(), f"missing prompt examples: {examples_path}"
    return JinjaPromptAssets(
        task_directory=task_directory,
        template_path=template_path,
        examples_path=examples_path,
    )


class PromptingStrategy(ABC):
    """Build evaluator CLI arguments for one prompt style."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable strategy identifier recorded in artifacts."""

    @abstractmethod
    def selection_cli_args(
        self, task: str, prompt_style: str, output_format: str = "json"
    ) -> tuple[str, ...]:
        """Validate and return arguments at the legacy prompt-selection position."""

    def trailing_cli_args(
        self, task: str, prompt_style: str, output_format: str = "json"
    ) -> tuple[str, ...]:
        """Return prompt arguments historically appended after decoding arguments."""
        return ()

    def cli_args(
        self, task: str, prompt_style: str, output_format: str = "json"
    ) -> tuple[str, ...]:
        """Return all prompt arguments for validation and direct inspection."""
        return self.selection_cli_args(task, prompt_style, output_format) + self.trailing_cli_args(
            task, prompt_style, output_format
        )

    def validate(
        self,
        task: str,
        prompt_styles: tuple[str, ...],
        languages: tuple[str, ...] = (),
        output_format: str = "json",
    ) -> None:
        """Validate a complete runtime prompting selection before evaluation."""
        for prompt_style in prompt_styles:
            self.cli_args(task, prompt_style, output_format)


@dataclass(frozen=True)
class CurrentPromptingStrategy(PromptingStrategy):
    """Preserve the numeric prompt behavior used by existing studies."""

    @property
    def name(self) -> str:
        """Return the evaluator strategy name."""
        return "current"

    def selection_cli_args(
        self, task: str, prompt_style: str, output_format: str = "json"
    ) -> tuple[str, ...]:
        """Return the numeric choice at its original command position."""
        assert task in {"ner", "masakha", "ee", "re"}, f"unsupported task: {task}"
        style = str(prompt_style)
        supported_styles = CURRENT_PROMPT_STYLES if task == "ner" else frozenset(
            str(value) for value in range(1, 9)
        )
        assert style in supported_styles, (
            f"current prompting strategy does not support prompt style {style!r}"
        )
        return ("--system-prompt-choice", style)

    def trailing_cli_args(
        self, task: str, prompt_style: str, output_format: str = "json"
    ) -> tuple[str, ...]:
        """Return the NER flags at their original trailing command position."""
        self.selection_cli_args(task, prompt_style, output_format)
        style = str(prompt_style)
        args: list[str] = []
        if task == "ner":
            if style == "9":
                args.extend(["--dspy-program-path", str(_asset_root() / "optimized_ner_en.json")])
            elif style == "10":
                args.extend(
                    ["--dspy-program-path", str(_asset_root() / "optimized_ner_en_matched.json")]
                )
            else:
                args.append("--use-generic-template")
        return tuple(args)


@dataclass(frozen=True)
class JinjaPromptingStrategy(PromptingStrategy):
    """Select strict task-specific Jinja templates and examples."""

    @property
    def name(self) -> str:
        """Return the evaluator strategy name."""
        return "jinja"

    def selection_cli_args(
        self, task: str, prompt_style: str, output_format: str = "json"
    ) -> tuple[str, ...]:
        """Return explicit task-specific Jinja evaluator arguments."""
        assets = jinja_prompt_assets(task, prompt_style, output_format)
        return (
            "--prompting-strategy",
            self.name,
            "--prompt-style",
            str(prompt_style),
            "--prompt-template-path",
            str(assets.template_path),
            "--prompt-examples-path",
            str(assets.examples_path),
        )

    def validate(
        self,
        task: str,
        prompt_styles: tuple[str, ...],
        languages: tuple[str, ...] = (),
        output_format: str = "json",
    ) -> None:
        """Validate styles, assets, and language-specific example coverage."""
        super().validate(task, prompt_styles, languages, output_format)
        if task not in {"ner", "masakha"}:
            return
        task_directory = JINJA_TASK_DIRECTORIES[task]
        examples_path = _asset_root() / task_directory / "examples.json"
        raw_examples = json.loads(examples_path.read_text(encoding="utf-8"))
        assert isinstance(raw_examples, dict), f"{task} examples must map language codes to turns"
        missing_languages = tuple(sorted(set(languages) - set(raw_examples)))
        assert not missing_languages, (
            f"No {task_directory} Jinja examples for selected languages: "
            f"{', '.join(missing_languages)}"
        )


def _asset_root() -> Path:
    """Return the packaged prompt-asset directory."""
    return Path(__file__).parents[1] / "assets" / "prompts_in_all_languages"
