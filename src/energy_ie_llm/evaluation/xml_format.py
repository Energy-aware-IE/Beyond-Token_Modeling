"""NER XML output grammar for constrained (``xml__ebnf__xgrammar``) decoding."""

from __future__ import annotations

from energy_ie_llm.evaluation.grammar_terminator import NO_GRAMMAR_TERMINATOR, GrammarTerminator


def ner_xml_grammar(terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR) -> str:
    """Return the NER XML grammar: one ``<TYPE>entity_mention</TYPE>\\n`` element per entity.

    An empty answer means no entities. ``<`` is forbidden inside entity text to
    prevent malformed tags.

    Args:
        terminator: Model end-of-turn literals admitted after the answer.

    Returns:
        EBNF accepting e.g. ``"<PER>John Smith</PER>\\n<LOC>Berlin</LOC>\\n"``.
    """
    return (
        terminator.root("entity_elem*")
        + "entity_elem ::= per_elem | org_elem | loc_elem\n"
        'per_elem ::= "<PER>" entity_text "</PER>\\n"\n'
        'org_elem ::= "<ORG>" entity_text "</ORG>\\n"\n'
        'loc_elem ::= "<LOC>" entity_text "</LOC>\\n"\n'
        "entity_text ::= [^<\\n]+\n"
    )


NER_XML_GRAMMAR = ner_xml_grammar()
