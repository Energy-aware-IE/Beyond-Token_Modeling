"""Prefix-cache share known before a run: the shared prompt prefix from the prompt template and the chat template.

Every request of one window (LLM × task × format × prompt style × language) starts with the same system prompt (the
task instructions and few-shot examples, rendered by the evaluators' Jinja strategy) wrapped in the LLM's chat
template; only the user turn differs. vLLM's prefix cache reuses that prefix in whole KV blocks: ``block_size`` 16 in
every run, but for hybrid attention / Gated-DeltaNet models vLLM raises the attention block at server start ("Setting
attention block size to 1056 tokens" for Qwen3.5-35B-A3B), read here from the server log. The cacheable prefix of a
window is the token prefix shared by two renders of the same messages with different user texts, floored to whole
blocks of the served size. No measured quantity enters: prompts, tokenizer and block size are known before the first
request. The A5 predictive version uses it as ``TemplateCachedShare`` (``predictive.py``).

Inputs: the windows of an energy-model run (which keys to render), the served checkpoints' tokenizers under
``--models-root`` (``<root>/<model>``, tokenizer and chat template only, no weights), the runs' server logs. Output:
one row per key with the raw shared-prefix length, the block size and the block-floored prefix.

    uv run energy-model-template-share --windows-from data/energy_model/2026-11-14_ladder2/windows.csv \\
        --models-root $MAIN_DATA_ROOT/models --runs-root $MAIN_DATA_ROOT/outputs/runs \\
        --output data/energy_model/2026-11-28_template_share/template_prefix.csv
"""

from __future__ import annotations

import argparse
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path

import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import (
    CELL,
    FILE_TYPE,
    GROUP,
    MODEL,
    PROMPT,
    STUDY,
    TASK,
)
from energy_ie_llm.evaluation.prompting import JinjaEvaluatorPromptingStrategy, PromptRenderRequest
from energy_ie_llm.inference_sweep.prompting import jinja_prompt_assets

CONFIGURED_BLOCK_TOKENS = 16
BLOCK_LINE = re.compile(r"Setting attention block size to (\d+) tokens")
RUNS_CHECKED = 3
PREFIX_KEY = (MODEL, TASK, FILE_TYPE, PROMPT, GROUP)
# Sweep task key -> evaluator prompting task.
PROMPT_TASKS = {"ner": "ner_xtreme", "masakha": "ner_masakha", "ee": "ee", "re": "re"}
# Two user texts that share no first character: their renders diverge where the user text starts.
PROBE_USERS = ("Alpha probe sentence.", "Zulu other text.")


@dataclass(frozen=True)
class PrefixKey:
    """One window key whose requests share a prompt prefix."""

    model: str
    task: str
    file_type: str
    prompt: str
    group: str

    @property
    def style(self) -> str:
        """Jinja prompt style (``p6_v1``) from the window's prompt label (``promptp6_v1_dst``)."""
        match = re.fullmatch(r"prompt(p6_v[123])(?:_[a-z]+)?", self.prompt)
        assert match, f"unexpected prompt label {self.prompt!r}"
        return match.group(1)


class LanguageNames(ABC):
    """Interface: the language name a NER template is rendered with."""

    @abstractmethod
    def name(self, task: str, code: str) -> str | None:
        """Return the language name for NER tasks, ``None`` for tasks without one."""


class EvaluatorLanguageNames(LanguageNames):
    """The evaluators' own language-name maps (XTREME ``full_lang_name``, MasakhaNER 2.0 ``MASAKHANER2_LANGS``)."""

    def name(self, task: str, code: str) -> str | None:
        """Return the evaluator's name for ``code`` (evaluator modules imported lazily: heavy imports)."""
        if task == "ner":
            from energy_ie_llm.evaluation.xtreme.utils import full_lang_name

            return full_lang_name(code)
        if task == "masakha":
            from energy_ie_llm.evaluation.masakha.lang_eval_masakha_sweep_guided import (
                MASAKHANER2_LANGS,
            )

            assert code in MASAKHANER2_LANGS, f"no MasakhaNER name for {code}"
            return MASAKHANER2_LANGS[code]
        return None


class SystemPrompts(ABC):
    """Interface: the system prompt every request of a key starts with."""

    @abstractmethod
    def system(self, key: PrefixKey) -> str:
        """Return the rendered system prompt."""


@dataclass(frozen=True)
class JinjaSystemPrompts(SystemPrompts):
    """Render with the evaluators' Jinja strategy and the sweep's asset resolution (as the runs did)."""

    names: LanguageNames
    # One strategy instance: it memoizes each rendered key (templates are read once).
    strategy: JinjaEvaluatorPromptingStrategy = field(default_factory=JinjaEvaluatorPromptingStrategy)

    def system(self, key: PrefixKey) -> str:
        """Return the system prompt of ``key``."""
        assets = jinja_prompt_assets(key.task, key.style, key.file_type)
        ner = key.task in ("ner", "masakha")
        request = PromptRenderRequest(task=PROMPT_TASKS[key.task], prompt_style=key.style,
                                      language_code=key.group if ner else None,
                                      language_name=self.names.name(key.task, key.group),
                                      template_path=assets.template_path, examples_path=assets.examples_path,
                                      output_format=key.file_type)
        rendered = self.strategy.render(request)
        assert not rendered.examples, "Jinja prompts carry the examples inside the system prompt"
        return rendered.system


class BlockSizes(ABC):
    """Interface: the prefix-cache block size (tokens) the server used for an LLM."""

    @abstractmethod
    def tokens(self, model: str) -> int:
        """Return the block size of ``model``."""


@dataclass(frozen=True)
class ServerLogBlockSizes(BlockSizes):
    """The configured block size, or vLLM's start-up override in one served run's log (known before any request)."""

    runs_root: Path
    runs: pd.DataFrame  # one study and cell per model

    def tokens(self, model: str) -> int:
        """Return the override logged by the runs of ``model`` (up to three, asserted to agree), else 16."""
        rows = self.runs[self.runs[MODEL] == model].head(RUNS_CHECKED)
        assert len(rows), f"no run of {model}"
        sizes = {self._logged(study, cell) for study, cell in zip(rows[STUDY], rows[CELL], strict=True)}
        assert len(sizes) == 1, f"{model}: runs disagree on the block size {sizes}"
        return sizes.pop()

    def _logged(self, study: str, cell: str) -> int:
        """Return the block size one run's first server log states (configured 16 without an override line)."""
        logs = sorted((self.runs_root / study / cell).glob("rep*/logs/services/vllm_*.log"))
        assert logs, f"{study}/{cell}: no vLLM server log"
        found = set(BLOCK_LINE.findall(logs[0].read_text(errors="replace")))
        assert len(found) <= 1, f"{study}/{cell}: several block sizes logged"
        return int(found.pop()) if found else CONFIGURED_BLOCK_TOKENS


class ChatTokenizer(ABC):
    """Interface: token ids of chat messages as the server sees them."""

    @abstractmethod
    def ids(self, model: str, messages: list[dict[str, str]]) -> list[int]:
        """Return the prompt token ids of ``messages`` for ``model``."""


@dataclass(frozen=True)
class CheckpointChatTokenizer(ChatTokenizer):
    """The checkpoint's own tokenizer and chat template (vLLM's default for the IE tasks)."""

    models_root: Path

    def ids(self, model: str, messages: list[dict[str, str]]) -> list[int]:
        """Render with ``add_generation_prompt`` and thinking off, as the requests were sent."""
        tokenizer = _tokenizer(self.models_root / model)
        rendered = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False)
        ids = rendered["input_ids"] if isinstance(rendered, dict) or hasattr(rendered, "keys") else rendered
        assert len(ids) > 0, f"{model}: empty render"
        return list(ids)


@cache
def _tokenizer(path: Path):  # noqa: ANN202 - transformers tokenizer
    """Load one checkpoint tokenizer once (tokenizer files only)."""
    from transformers import AutoTokenizer

    assert path.is_dir(), f"missing checkpoint directory {path}"
    return AutoTokenizer.from_pretrained(path)


def shared_prefix(first: list[int], second: list[int]) -> int:
    """Return the length of the common token prefix of two renders."""
    length = 0
    for a, b in zip(first, second, strict=False):
        if a != b:
            break
        length += 1
    return length


@dataclass(frozen=True)
class TemplatePrefix:
    """Shared prefix of one key: raw tokens and whole cache blocks."""

    model: str
    task: str
    file_type: str
    prompt: str
    group: str
    prefix_tokens: int
    block_tokens: int
    prefix_block_tokens: int


def template_prefix(key: PrefixKey, prompts: SystemPrompts, tokenizer: ChatTokenizer, block: int) -> TemplatePrefix:
    """Render two requests of ``key`` that differ only in the user text and measure their shared prefix."""
    system = prompts.system(key)
    renders = [tokenizer.ids(key.model, [{"role": "system", "content": system}, {"role": "user", "content": user}])
               for user in PROBE_USERS]
    length = shared_prefix(*renders)
    assert 0 < length < min(map(len, renders)), f"{key}: the renders share no prefix or are identical"
    return TemplatePrefix(**asdict(key), prefix_tokens=length, block_tokens=block,
                          prefix_block_tokens=(length // block) * block)


def window_keys(windows: pd.DataFrame) -> list[PrefixKey]:
    """Return the distinct prefix keys of the windows (IE tasks only)."""
    keys = windows[list(PREFIX_KEY)].drop_duplicates()
    assert set(keys[TASK]) <= set(PROMPT_TASKS), f"unexpected tasks {set(keys[TASK]) - set(PROMPT_TASKS)}"
    return [PrefixKey(*row) for row in keys.itertuples(index=False)]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows-from", type=Path, required=True, help="windows.csv of an energy-model run")
    parser.add_argument("--models-root", type=Path, required=True, help="directory with <model>/ tokenizer files")
    parser.add_argument("--runs-root", type=Path, required=True, help="runs of the windows (vLLM server logs)")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the template prefix of every window key."""
    args = parse_args(argv)
    windows = pd.read_csv(args.windows_from, usecols=[*PREFIX_KEY, STUDY, CELL], low_memory=False)
    prompts, tokenizer = JinjaSystemPrompts(EvaluatorLanguageNames()), CheckpointChatTokenizer(args.models_root)
    blocks = ServerLogBlockSizes(args.runs_root, windows.drop_duplicates([MODEL, STUDY, CELL]))
    sizes = {model: blocks.tokens(model) for model in windows[MODEL].unique()}
    print("block size per model:", sizes)
    table = pd.DataFrame([asdict(template_prefix(key, prompts, tokenizer, sizes[key.model]))
                          for key in window_keys(windows)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values(list(PREFIX_KEY)).to_csv(args.output, index=False)
    print(table.groupby([MODEL, TASK])["prefix_block_tokens"].agg(["min", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
