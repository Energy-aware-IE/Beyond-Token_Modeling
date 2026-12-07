"""Line-oriented DST output contract shared by prompts, parsers, and grammars.

DST answers are one ``field|field`` line per extraction. An empty extraction is
not the empty string (indistinguishable from a truncated or failed generation, and
an empty-accepting start state for constrained decoding) but a single sentinel line.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from energy_ie_llm.evaluation.grammar_terminator import NO_GRAMMAR_TERMINATOR, GrammarTerminator

_CODE_FENCE_PATTERN = re.compile(r"```[a-zA-Z]*\n?")


@dataclass(frozen=True)
class DstLineProtocol:
    """Single source of truth for the DST sentinel, rendering, and line filtering.

    Attributes:
        empty_sentinel: The one line a model emits when there is nothing to extract.
    """

    empty_sentinel: str = "none"

    def __post_init__(self) -> None:
        """Reject sentinels that could collide with data lines or line splitting."""
        assert self.empty_sentinel, "DST empty sentinel must be non-empty"
        assert self.empty_sentinel == self.empty_sentinel.lower(), (
            "DST empty sentinel must be lowercase"
        )
        assert self.empty_sentinel.isalpha(), "DST empty sentinel must be a single alphabetic word"

    def render_lines(self, lines: Sequence[str]) -> str:
        """Join DST data lines, emitting the sentinel when there are none."""
        assert all("\n" not in line for line in lines), "DST lines must not contain newlines"
        return "\n".join(lines) if lines else self.empty_sentinel

    def is_empty_response(self, text: str) -> bool:
        """Return whether ``text`` is exactly the sentinel (ignoring fences, whitespace, case)."""
        return self._strip_fences(text).casefold() == self.empty_sentinel

    def content_lines(self, text: str) -> list[str]:
        """Return stripped data lines with code fences, blank lines, and sentinel lines removed."""
        lines = [line.strip() for line in self._strip_fences(text).splitlines()]
        return [line for line in lines if line and line.casefold() != self.empty_sentinel]

    def is_sentinel_field(self, *values: str) -> bool:
        """Return whether any extracted field is itself the sentinel word (a mixed-convention answer)."""
        return any(value.strip().casefold() == self.empty_sentinel for value in values)

    def ner_grammar(self, terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
        """EBNF (xgrammar) grammar for NER DST; same language as :meth:`ner_regex`.

        Accepts the sentinel line or one or more ``entity|TYPE`` lines, each newline-terminated
        except that the final newline before EOS is optional.

        Args:
            terminator: Model end-of-turn literals admitted after the answer.
        """
        return (
            terminator.root("none_line | entity_line* final_entity_line")
            + f'none_line ::= "{self.empty_sentinel}" "\\n"?\n'
            'entity_line ::= entity "\\n"\n'
            'final_entity_line ::= entity "\\n"?\n'
            'entity ::= entity_text "|" entity_type\n'
            "entity_text ::= [^|\\n]+\n"
            'entity_type ::= "PER" | "ORG" | "LOC"\n'
        )

    def ee_grammar(self, terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
        """EBNF (xgrammar) grammar for EE DST: the sentinel or ``argument_span|role`` lines.

        Structure-only, like the EE JSON schema: the role is free text because valid
        roles depend on the event type of each request.

        Args:
            terminator: Model end-of-turn literals admitted after the answer.
        """
        return self._line_grammar('field "|" field', terminator)

    def re_grammar(self, terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
        """EBNF (xgrammar) grammar for RE DST: the sentinel or ``head|relation|tail`` lines.

        Structure-only, like the RE JSON schema: relation names are free text.

        Args:
            terminator: Model end-of-turn literals admitted after the answer.
        """
        return self._line_grammar('field "|" field "|" field', terminator)

    def _line_grammar(self, record: str, terminator: GrammarTerminator) -> str:
        """Return the shared sentinel-or-records grammar for one ``record`` rule body.

        Args:
            record: EBNF body of one data line, built from the ``field`` rule.
            terminator: Model end-of-turn literals admitted after the answer.

        Returns:
            Grammar accepting the sentinel line or newline-separated records, with
            an optional final newline (same shape as :meth:`ner_grammar`).
        """
        return (
            terminator.root("none_line | record_line* final_record_line")
            + f'none_line ::= "{self.empty_sentinel}" "\\n"?\n'
            'record_line ::= record "\\n"\n'
            'final_record_line ::= record "\\n"?\n'
            f"record ::= {record}\n"
            "field ::= [^|\\n]+\n"
        )

    def ner_regex(self) -> str:
        """Regex (outlines) for NER DST; same language as :meth:`ner_grammar`."""
        entity = r"[^|\n]+\|(PER|ORG|LOC)"
        return rf"({re.escape(self.empty_sentinel)}|({entity}\n)*{entity})\n?"

    @staticmethod
    def _strip_fences(text: str) -> str:
        """Remove accidental markdown code fences a model may wrap its answer in."""
        return _CODE_FENCE_PATTERN.sub("", text).replace("```", "").strip()


DST_LINE_PROTOCOL = DstLineProtocol()
NER_DST_GRAMMAR = DST_LINE_PROTOCOL.ner_grammar()
NER_DST_REGEX = DST_LINE_PROTOCOL.ner_regex()
EE_DST_GRAMMAR = DST_LINE_PROTOCOL.ee_grammar()
RE_DST_GRAMMAR = DST_LINE_PROTOCOL.re_grammar()
