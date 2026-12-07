"""Model end-of-turn literals for EBNF structured-output grammars.

vLLM's xgrammar backend registers only ``tokenizer.eos_token`` as a stop token
(``vllm/v1/structured_output/backend_xgrammar.py``), while the engine stops on every
``generation_config.eos_token_id``. Gemma's tokenizer eos is ``<eos>`` but its
end of turn is ``<turn|>``/``<end_of_turn>`` (id 106): a grammar that closes after
a complete answer masks 106 and leaves only ``<eos>``, which Gemma 4 12B almost
never picks, so DST answers run to the decode cap. xgrammar matches special tokens
by text, so a trailing optional literal per generation-config stop token re-admits
the model's native end of turn without changing the answer language.

Only xgrammar is known to match the literal to the special token; llguidance
masks special tokens other than ``eos_token``, so under it the literal can only
be produced as plain text (no study runs EBNF grammars under llguidance).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_EBNF_FORBIDDEN = ('"', "\\", "\n", "\r")


@dataclass(frozen=True)
class GrammarTerminator:
    """Optional end-of-turn literals appended to a grammar's root rule.

    Attributes:
        literals: Text of every stop token the served model ends a turn with. Empty
            keeps the grammar unchanged (the pre-fix behaviour).
    """

    literals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject literals that cannot be written as a plain EBNF string."""
        assert len(set(self.literals)) == len(self.literals), f"duplicate end literals: {self.literals}"
        for literal in self.literals:
            assert literal and literal == literal.strip(), f"end literal must be non-blank: {literal!r}"
            assert not any(char in literal for char in _EBNF_FORBIDDEN), (
                f"end literal needs EBNF escaping, which is unsupported: {literal!r}"
            )

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> GrammarTerminator:
        """Read the stop-token texts of a Hugging Face model snapshot.

        Args:
            model_dir: Directory holding ``generation_config.json`` and ``tokenizer.json``.

        Returns:
            Terminator with one literal per ``generation_config.eos_token_id``, in
            config order.
        """
        generation_config = json.loads((model_dir / "generation_config.json").read_text())
        eos_ids = generation_config.get("eos_token_id")
        eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        assert eos_ids and all(isinstance(token_id, int) for token_id in eos_ids), (
            f"{model_dir}: generation_config.eos_token_id must be an int or int list: {eos_ids}"
        )
        special_tokens = _added_special_tokens(model_dir / "tokenizer.json")
        missing = [token_id for token_id in eos_ids if token_id not in special_tokens]
        # A non-special stop token would be matched as ordinary text, not as one token.
        assert not missing, f"{model_dir}: stop ids are not special added tokens: {missing}"
        return cls(literals=tuple(special_tokens[token_id] for token_id in eos_ids))

    @classmethod
    def from_cli(cls, literals: list[str] | None) -> GrammarTerminator:
        """Build a terminator from repeated ``--grammar-end-literal`` values.

        Args:
            literals: Parsed CLI values, ``None`` when the flag was absent.

        Returns:
            Terminator with the given literals.
        """
        return cls(literals=tuple(literals or ()))

    def cli_args(self) -> tuple[str, ...]:
        """Return the evaluator CLI arguments that reproduce this terminator."""
        return tuple(arg for literal in self.literals for arg in ("--grammar-end-literal", literal))

    def root(self, body: str) -> str:
        """Return the grammar's root rule and, when needed, its end rule.

        Args:
            body: Right-hand side of the original ``root`` rule.

        Returns:
            ``root ::= body`` unchanged without literals; otherwise the body followed
            by an optional ``turn_end`` alternative over the literals.
        """
        if not self.literals:
            return f"root ::= {body}\n"
        alternatives = " | ".join(f'"{literal}"' for literal in self.literals)
        return f"root ::= ({body}) turn_end?\nturn_end ::= {alternatives}\n"

    def strip_end_literal(self, text: str) -> str:
        """Remove one end literal the model spelled out as text at the end of an answer.

        vLLM drops a stop token from the output, so this only matters when the
        literal was produced through ordinary tokens.

        Args:
            text: Generated answer text.

        Returns:
            Text without a trailing end literal.
        """
        stripped = text.rstrip()
        for literal in self.literals:
            if stripped.endswith(literal):
                return stripped[: -len(literal)]
        return text


def _added_special_tokens(tokenizer_path: Path) -> dict[int, str]:
    """Return id → text for every special added token of a ``tokenizer.json``.

    Args:
        tokenizer_path: Hugging Face fast-tokenizer file.

    Returns:
        Mapping of special added token ids to their text.
    """
    added = json.loads(tokenizer_path.read_text()).get("added_tokens", [])
    return {int(token["id"]): str(token["content"]) for token in added if token.get("special")}


NO_GRAMMAR_TERMINATOR = GrammarTerminator()
