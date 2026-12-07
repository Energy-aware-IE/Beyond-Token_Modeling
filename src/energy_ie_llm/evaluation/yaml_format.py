"""Block-YAML output grammars for constrained (``yaml__ebnf__xgrammar``) decoding.

The grammars admit exactly the block style the Jinja few-shots render with
``yaml.dump(default_flow_style=False, sort_keys=True)``: one value per line, ``-``
list items at column zero, ``[]``/``{}`` for empty collections, and single-line
scalars. They are structure-only, like the JSON schemas of the ``json_schema``
arms: NER fixes its three type keys, EE role names and RE relation names stay
free text. Every accepted answer loads with ``yaml.safe_load`` into the intended
structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

from energy_ie_llm.evaluation.grammar_terminator import NO_GRAMMAR_TERMINATOR, GrammarTerminator

# Escapes stay within the set both backends parse: llguidance's GBNF converter
# knows only \" \\ \[ \] \n \r \t \x \u \U, so a hyphen is written \x2d.
# Characters no scalar may contain: PyYAML reads ``\n``, ``\r``, U+0085, U+2028 and
# U+2029 as line breaks and rejects the remaining C0 controls and DEL outright.
_UNSAFE = "\\x00-\\x08\\n\\x0b-\\x1f\\x7f\\x85\\u2028\\u2029"

# Scalar rules shared by every task grammar. A plain scalar cannot start with a
# YAML indicator or ``=`` (``-?:`` only when followed by a non-space), cannot
# contain ``": "`` or ``" #"``, and never ends in a space or colon; anything else
# must be single- or double-quoted. Runs of two or more spaces or colons are
# quoted too: a ``" "+``/``":"+`` run inside ``plain_unit*`` defeats xgrammar's
# token-mask cache (measured 25-90 ms per token on Gemma 4, stalling a 900-request
# batch), while single separators keep it at ~0 ms. YAML 1.1 implicit typing still applies to
# plain scalars (``10:30`` loads as 630, ``yes`` as True, ``null`` as None); the
# few-shots quote such strings, and the parsers shared with the unconstrained
# YAML arm read them identically.
_SCALAR_RULES = (
    "scalar ::= plain | single_quoted | double_quoted\n"
    "plain ::= plain_start plain_unit*\n"
    f"plain_start ::= [^\\x2d?:,\\[\\]{{}}#&*!|>'\"%@`= \\t{_UNSAFE}] | [\\x2d?:] [^: \\t{_UNSAFE}]\n"
    f'plain_unit ::= [^: \\t{_UNSAFE}] | " " [^: #\\t{_UNSAFE}] | ":" [^: \\t{_UNSAFE}]\n'
    f"single_quoted ::= \"'\" ([^'{_UNSAFE}] | \"''\")+ \"'\"\n"
    f'double_quoted ::= "\\"" ([^"\\\\{_UNSAFE}] | "\\\\" dq_escape)+ "\\""\n'
    'dq_escape ::= ["\\\\/bfnrt] | "u" hex hex hex hex\n'
    "hex ::= [0-9a-fA-F]\n"
)


@dataclass(frozen=True)
class YamlGrammarBuilder:
    """Build the per-task block-YAML grammars from one shared scalar definition.

    Attributes:
        ner_types: NER mapping keys; the grammar requires each exactly once, in any order.
    """

    ner_types: tuple[str, ...] = ("LOC", "ORG", "PER")

    def __post_init__(self) -> None:
        """Reject entity-type keys that are not plain uppercase identifiers."""
        assert self.ner_types, "NER YAML grammar needs at least one entity type"
        # The root enumerates every key order: n! alternatives.
        assert len(self.ner_types) <= 4, "NER YAML grammar enumerates at most 4! key orders"
        assert len(set(self.ner_types)) == len(self.ner_types), "NER types must be unique"
        assert all(key.isalpha() and key.isupper() for key in self.ner_types), (
            f"NER types must be uppercase words: {self.ner_types}"
        )

    def ner_grammar(self, terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
        """Return the NER grammar: one ``TYPE:`` key per type, each a block list or ``[]``.

        The key and list structure is spelled out inside ``root``: llguidance turns
        every other terminal-only rule into one greedy lexeme, which would swallow
        the newline before the next key as the start of another ``- `` item.

        Args:
            terminator: Model end-of-turn literals admitted after the answer.

        Returns:
            EBNF accepting e.g. ``"LOC:\\n- Berlin\\nORG: []\\nPER:\\n- John Smith"``.
        """
        blocks = {key: f'"{key}:" (" []" | ("\\n- " scalar)+)' for key in self.ner_types}
        orders = " | ".join(
            ' "\\n" '.join(blocks[key] for key in order) for order in permutations(self.ner_types)
        )
        return terminator.root(f'({orders}) "\\n"?') + _SCALAR_RULES

    def ee_grammar(self, terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
        """Return the EE grammar: a ``role: argument_span`` mapping, or ``{}`` when empty.

        Args:
            terminator: Model end-of-turn literals admitted after the answer.

        Returns:
            EBNF accepting e.g. ``"attacker: the rebels\\nplace: Aleppo"``.
        """
        return (
            terminator.root('("{}" | role_pair ("\\n" role_pair)*) "\\n"?')
            + 'role_pair ::= role_key ": " scalar\n'
            "role_key ::= [A-Za-z_] [A-Za-z0-9_]*\n"
            f"{_SCALAR_RULES}"
        )

    def re_grammar(self, terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
        """Return the RE grammar: a list of ``head``/``relation``/``tail`` mappings, or ``[]``.

        Args:
            terminator: Model end-of-turn literals admitted after the answer.

        Returns:
            EBNF accepting e.g. ``"- head: Paris\\n  relation: country\\n  tail: France"``.
        """
        return (
            terminator.root('("[]" | triple ("\\n" triple)*) "\\n"?')
            + 'triple ::= "- head: " scalar "\\n  relation: " scalar "\\n  tail: " scalar\n'
            f"{_SCALAR_RULES}"
        )


YAML_GRAMMARS = YamlGrammarBuilder()
NER_YAML_GRAMMAR = YAML_GRAMMARS.ner_grammar()
EE_YAML_GRAMMAR = YAML_GRAMMARS.ee_grammar()
RE_YAML_GRAMMAR = YAML_GRAMMARS.re_grammar()
