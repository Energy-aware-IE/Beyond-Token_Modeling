"""Sanitization of parsed model responses against code points that break UTF-8 output.

A JSON-schema ``{"type": "string"}`` compiles to the full JSON string grammar, whose
escape branch accepts ``\\u`` followed by *any* four hex digits. Nothing in the grammar
requires surrogate pairing, so a response can carry an escape such as ``\\ud800``.
``json.loads`` decodes that leniently into an unpaired ``U+D800``, which is not encodable
in UTF-8 and aborts ``json.dump`` part-way through, leaving a truncated artifact.

The unencodable code point is created by *our* escape decoding, not by the transport: the
response text itself is ordinary UTF-8. Sanitizing therefore belongs directly after
parsing, before the value reaches scoring or serialization.

What sanitization does and does not do:

- It drops unpaired surrogates only. Valid escapes, including correctly spelled
  non-Latin-1 ones and correct surrogate *pairs*, pass through untouched.
- It never rewrites a mention into a guess. Deciding what a wrong-but-valid escape was
  meant to be would invent output the model did not produce.
- A mention that is emptied by sanitization is *dropped*, not kept as an empty string.
  An empty mention matches vacuously in
  :func:`~energy_ie_llm.evaluation.xtreme.utils.get_bio_tags_language_aware` and would
  inject a spurious entity at token 0, turning a broken response into a false positive.
  "Emptied" includes whitespace-only: ``"\\ud83e "`` becomes ``" "``, which tokenizes
  to nothing and matches vacuously too. The same rule applies per task: an RE triple
  with an emptied component and an EE argument emptied by sanitization are dropped.
  Altered values are stripped (parsers strip theirs too); values sanitization did not
  alter pass through byte-identical, except that NER keeps its long-standing rule of
  dropping any empty mention.
- A corrupted closed-vocabulary *label* (NER entity type, RE relation, EE role) drops
  its whole entry instead of being rewritten into the nearest clean label.

The task-specific entry points are :meth:`ResponseSanitizer.sanitize_entities` (NER),
:meth:`ResponseSanitizer.sanitize_triples` (RE) and
:meth:`ResponseSanitizer.sanitize_role_arguments` (EE).

Removing a code point is still a mutation of the parsed value, so the resulting mention
may fail to match the source sentence, or may coincidentally match it. The rate is
therefore recorded per record and aggregated per language rather than being treated as
negligible, in the spirit of the reporting recommendation in
the earlier IE energy benchmark §6. Dropping is mildly
precision-favourable (a dropped entry no longer counts as a prediction), which is why the
rate must be reported per configuration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Final

# Unicode surrogate range. A surrogate that survives ``json.loads`` is unpaired by
# definition: the decoder merges valid high/low pairs into a single astral code point.
_SURROGATE_FIRST: Final[int] = 0xD800
_SURROGATE_LAST: Final[int] = 0xDFFF

# Per-record field holding how many code points sanitization removed from that response.
SANITIZED_CODE_POINTS_FIELD: Final[str] = "sanitized_code_points"

# How many affected raw outputs per artifact are printed as evidence of the model output.
SANITIZED_EXAMPLE_LOG_LIMIT: Final[int] = 3

# Raw-output prefix length printed per logged example; enough to show the broken escape.
_SANITIZED_EXAMPLE_PREVIEW_CHARS: Final[int] = 300

# Leaf types that carry no code points and are therefore safe to pass through untouched.
_SCALAR_LEAF_TYPES: Final[tuple[type, ...]] = (bool, int, float)


def _recombine_surrogate_pairs(text: str) -> str:
    """Merge adjacent high/low surrogate pairs into the astral code point they encode.

    ``json.loads`` already merges valid pairs, but ``ast.literal_eval`` — the fallback
    loader in :func:`~energy_ie_llm.evaluation.xtreme.utils.parse_response_json_like` —
    does not, leaving a correctly escaped emoji as two lone surrogates. Recombining first
    means "still a surrogate" reliably implies "unpaired", whichever loader ran.

    Args:
        text: A decoded string that may contain split pairs.

    Returns:
        The string with valid pairs merged; genuinely unpaired surrogates are untouched.
    """
    # UTF-16 is the encoding surrogate pairs exist for, so a surrogatepass round-trip
    # performs exactly this merge and leaves unpaired code units alone.
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass")


def is_lone_surrogate(character: str) -> bool:
    """Return whether a single character is a surrogate, hence unpaired after decoding.

    Args:
        character: A one-character string.

    Returns:
        True when the character cannot be encoded to UTF-8.
    """
    assert len(character) == 1, f"expected a single character, got {len(character)}"
    return _SURROGATE_FIRST <= ord(character) <= _SURROGATE_LAST


@dataclass(frozen=True)
class SanitizationReport:
    """Counts of what a sanitizer removed from one parsed response.

    Attributes:
        removed_code_points: Total code points dropped across all strings.
        affected_values: Number of individual strings that lost at least one code point.
    """

    removed_code_points: int
    affected_values: int

    def __post_init__(self) -> None:
        """Validate that the counts are consistent and non-negative."""
        assert self.removed_code_points >= 0, "removed_code_points must be non-negative"
        assert self.affected_values >= 0, "affected_values must be non-negative"
        assert self.affected_values <= self.removed_code_points, (
            f"affected_values ({self.affected_values}) cannot exceed "
            f"removed_code_points ({self.removed_code_points})"
        )

    @property
    def is_clean(self) -> bool:
        """Return whether the response needed no sanitization."""
        return self.removed_code_points == 0

    def merged_with(self, other: SanitizationReport) -> SanitizationReport:
        """Return the elementwise sum of this report and ``other``."""
        return SanitizationReport(
            removed_code_points=self.removed_code_points + other.removed_code_points,
            affected_values=self.affected_values + other.affected_values,
        )


CLEAN_REPORT: Final[SanitizationReport] = SanitizationReport(
    removed_code_points=0, affected_values=0
)


@dataclass(frozen=True)
class SanitizationOutcome:
    """A sanitized payload paired with the report describing what was removed.

    Attributes:
        payload: The parsed response with unsafe code points removed. Container
            structure (dict/list nesting, key order) is preserved.
        report: What the sanitizer dropped.
    """

    payload: Any
    report: SanitizationReport


@dataclass(frozen=True)
class SanitizedEntities:
    """Sanitized NER entity mentions and the record of what changed.

    Attributes:
        entities: Mention lists keyed by entity type, with unsafe code points removed
            and mentions that sanitization emptied dropped entirely.
        report: Code points removed from this response.
        dropped_mentions: Mentions discarded because sanitization left them empty.
    """

    entities: dict[str, list[str]]
    report: SanitizationReport
    dropped_mentions: int

    def __post_init__(self) -> None:
        """Validate that no surviving mention is empty."""
        assert self.dropped_mentions >= 0, "dropped_mentions must be non-negative"
        assert all(
            mention for mentions in self.entities.values() for mention in mentions
        ), "sanitized entities must not contain empty mentions"


@dataclass(frozen=True)
class SanitizedTriples:
    """Sanitized RE ``(head, relation, tail)`` triples and the record of what changed.

    Attributes:
        triples: Triples with unsafe code points removed and re-normalized; triples with
            a component that sanitization emptied are dropped entirely.
        report: Code points removed from this response.
        dropped_triples: Triples discarded because sanitization emptied a component or
            altered the closed-vocabulary relation label.
    """

    triples: list[tuple[str, str, str]]
    report: SanitizationReport
    dropped_triples: int

    def __post_init__(self) -> None:
        """Validate that every surviving triple has three non-empty components."""
        assert self.dropped_triples >= 0, "dropped_triples must be non-negative"
        assert all(
            len(triple) == 3 and all(triple) for triple in self.triples
        ), "sanitized triples must have three non-empty components"


@dataclass(frozen=True)
class SanitizedArguments:
    """Sanitized EE ``{role: argument}`` predictions and the record of what changed.

    Attributes:
        arguments: Role-to-argument mapping with unsafe code points removed; entries whose
            role label was corrupted or whose argument sanitization emptied are dropped.
        report: Code points removed from this response.
        dropped_arguments: Entries discarded by sanitization.
    """

    arguments: dict[str, str]
    report: SanitizationReport
    dropped_arguments: int

    def __post_init__(self) -> None:
        """Validate the drop count and that roles and arguments are strings."""
        assert self.dropped_arguments >= 0, "dropped_arguments must be non-negative"
        assert all(
            isinstance(role, str) and isinstance(argument, str)
            for role, argument in self.arguments.items()
        ), "sanitized arguments must map string roles to string arguments"


class ResponseSanitizer(ABC):
    """Removes code points that must not reach scoring or JSON serialization.

    Subclasses define *which* code points are unsafe; the recursive walk over parsed
    payloads is shared.
    """

    @abstractmethod
    def is_unsafe(self, character: str) -> bool:
        """Return whether a single character must be dropped."""

    def sanitize_text(self, text: str) -> tuple[str, int]:
        """Return ``text`` without unsafe code points, plus the number removed.

        Valid surrogate pairs are recombined before anything is dropped, so a correctly
        escaped astral character survives no matter which decoder produced the string.

        Args:
            text: A string decoded from a model response.

        Returns:
            The cleaned string and the count of dropped code points.
        """
        # Fast path: ASCII text can hold no surrogate, and covers most responses.
        if text.isascii():
            return text, 0
        paired = _recombine_surrogate_pairs(text)
        unsafe_count = sum(1 for character in paired if self.is_unsafe(character))
        if unsafe_count == 0:
            return paired, 0
        cleaned = "".join(character for character in paired if not self.is_unsafe(character))
        return cleaned, unsafe_count

    def sanitize(self, payload: Any) -> SanitizationOutcome:
        """Recursively sanitize every string inside a parsed response payload.

        Handles the shapes the task parsers return: NER ``dict[str, list[str]]``,
        RE ``list[dict]``, EE ``dict``, and any nesting of those.

        Args:
            payload: A parsed response, or any nested fragment of one.

        Returns:
            The sanitized payload together with a report of what was removed.
        """
        if isinstance(payload, str):
            cleaned, removed = self.sanitize_text(payload)
            report = SanitizationReport(
                removed_code_points=removed, affected_values=1 if removed else 0
            )
            return SanitizationOutcome(payload=cleaned, report=report)
        if isinstance(payload, Mapping):
            return self._sanitize_mapping(payload)
        # str and bytes are Sequences, so both are handled before this branch.
        if isinstance(payload, (list, tuple)):
            return self._sanitize_sequence(payload)
        # Anything else must be a scalar leaf that cannot carry code points. Fail loudly
        # rather than reporting an uninspected value as clean.
        assert payload is None or isinstance(payload, _SCALAR_LEAF_TYPES), (
            f"cannot sanitize payload of type {type(payload).__name__}"
        )
        return SanitizationOutcome(payload=payload, report=CLEAN_REPORT)

    def _sanitize_mapping(self, payload: Mapping[Any, Any]) -> SanitizationOutcome:
        """Sanitize a mapping's keys and values, preserving insertion order."""
        sanitized: dict[Any, Any] = {}
        report = CLEAN_REPORT
        for key, value in payload.items():
            key_outcome = self.sanitize(key)
            value_outcome = self.sanitize(value)
            # Sanitizing keys can collide two distinct keys into one; losing a value
            # silently would corrupt the response.
            assert key_outcome.payload not in sanitized, (
                f"sanitized key {key_outcome.payload!r} collides with an existing key"
            )
            sanitized[key_outcome.payload] = value_outcome.payload
            report = report.merged_with(key_outcome.report).merged_with(value_outcome.report)
        return SanitizationOutcome(payload=sanitized, report=report)

    def _sanitize_sequence(self, payload: list[Any] | tuple[Any, ...]) -> SanitizationOutcome:
        """Sanitize a list/tuple elementwise, preserving order and length."""
        sanitized: list[Any] = []
        report = CLEAN_REPORT
        for item in payload:
            item_outcome = self.sanitize(item)
            sanitized.append(item_outcome.payload)
            report = report.merged_with(item_outcome.report)
        # Tuples round-trip as tuples so callers keep the type they passed in.
        rebuilt = tuple(sanitized) if isinstance(payload, tuple) else sanitized
        return SanitizationOutcome(payload=rebuilt, report=report)

    def _label_report(self, label: str) -> SanitizationReport:
        """Return what sanitization would remove from a closed-vocabulary label.

        Entity types, relations and event roles come from a fixed label set, so a label
        that holds an unsafe code point (non-clean report) is not a prediction for any
        valid label. Rewriting it into the nearest clean label would be a guess, and
        could collide with a clean duplicate key, so callers drop the whole entry.

        Args:
            label: An entity type, relation or role name from a parsed response.

        Returns:
            The report of code points the label holds that must be removed.
        """
        assert isinstance(label, str), f"labels must be strings, got {type(label).__name__}"
        return self.sanitize(label).report

    def _sanitize_value(self, value: str) -> tuple[str | None, SanitizationReport]:
        """Sanitize one free-text value, returning ``None`` when sanitization emptied it.

        "Emptied" means altered *and* left blank or whitespace-only: such a value
        tokenizes to nothing and would match vacuously. An altered value is stripped,
        as every parser strips its values, so ``"fan \\ud83e"`` becomes ``"fan"`` rather
        than ``"fan "`` (which would miss in the char-level zh/ar matcher). Unaltered
        values are returned byte-identical, even if blank.

        Args:
            value: A mention or argument string from a parsed response.

        Returns:
            The sanitized value (or ``None`` if it must be dropped) and its report.
        """
        assert isinstance(value, str), f"values must be strings, got {type(value).__name__}"
        outcome = self.sanitize(value)
        if outcome.report.is_clean:
            return outcome.payload, outcome.report
        stripped = outcome.payload.strip()
        return (stripped or None), outcome.report

    def sanitize_entities(self, entities: Mapping[str, Sequence[str]]) -> SanitizedEntities:
        """Sanitize NER mention lists, dropping mentions that sanitization empties.

        An entity type whose *label* holds an unsafe code point is dropped with all of
        its mentions (see :meth:`_label_report`); the lenient JSON parser keeps
        arbitrary keys, so such a label would otherwise reach serialization unsanitized.

        Args:
            entities: Mention lists keyed by entity type, as returned by a response
                parser.

        Returns:
            The sanitized mention lists, what was removed, and how many mentions were
            discarded for becoming empty or belonging to a corrupted label.
        """
        sanitized: dict[str, list[str]] = {}
        report = CLEAN_REPORT
        dropped = 0
        for entity_type, mentions in entities.items():
            assert not isinstance(mentions, str), (
                f"mentions for {entity_type!r} must be a sequence, not a bare string"
            )
            label_report = self._label_report(entity_type)
            report = report.merged_with(label_report)
            kept: list[str] = []
            for mention in mentions:
                value, mention_report = self._sanitize_value(mention)
                report = report.merged_with(mention_report)
                # An emptied mention matches vacuously during BIO tagging and would be
                # scored as a spurious entity on the first token.
                if value:
                    kept.append(value)
            dropped += len(mentions) - (len(kept) if label_report.is_clean else 0)
            if label_report.is_clean:
                sanitized[entity_type] = kept
        return SanitizedEntities(entities=sanitized, report=report, dropped_mentions=dropped)

    def sanitize_triples(
        self,
        triples: Sequence[Sequence[str]],
        normalize: Callable[[str], str],
    ) -> SanitizedTriples:
        """Sanitize RE triples, dropping triples sanitization would otherwise corrupt.

        RE parsers emit already-normalized components and reject empty ones. Removing a
        code point can leave a stray space (``"fan \\ud83e"`` becomes ``"fan "``), so an
        altered head/tail is re-normalized with the parser's own ``normalize``, and the
        triple is dropped if it ends up empty. The relation is a closed vocabulary (the
        DocRED relation set), so a triple whose relation was altered is dropped too.

        Args:
            triples: Parsed ``(head, relation, tail)`` triples.
            normalize: The task's component normalizer (whitespace collapse, casing).

        Returns:
            The sanitized triples, what was removed, and how many triples were dropped.
        """
        kept: list[tuple[str, str, str]] = []
        report = CLEAN_REPORT
        for triple in triples:
            assert len(triple) == 3, f"expected a (head, relation, tail) triple, got {triple!r}"
            head, relation, tail = triple
            relation_report = self._label_report(relation)
            head_value, head_report = self._sanitize_value(head)
            tail_value, tail_report = self._sanitize_value(tail)
            report = report.merged_with(relation_report).merged_with(head_report)
            report = report.merged_with(tail_report)
            if not relation_report.is_clean or head_value is None or tail_value is None:
                continue
            # Clean components pass through byte-identical, so scoring is unchanged.
            head_value = head_value if head_report.is_clean else normalize(head_value)
            tail_value = tail_value if tail_report.is_clean else normalize(tail_value)
            kept.append((head_value, relation, tail_value))
        return SanitizedTriples(
            triples=kept, report=report, dropped_triples=len(triples) - len(kept)
        )

    def sanitize_role_arguments(self, arguments: Mapping[str, str]) -> SanitizedArguments:
        """Sanitize EE role-to-argument predictions.

        A corrupted role label drops its entry (see :meth:`_label_report`). An argument
        emptied by sanitization is dropped too; parser-emitted values, including blank
        ones, are passed through untouched. Altered arguments are not re-normalized here
        because EE scoring normalizes both sides itself (``compute_eae_metrics``).

        Args:
            arguments: Parsed ``{role: argument_text}`` predictions.

        Returns:
            The sanitized predictions, what was removed, and how many entries were dropped.
        """
        kept: dict[str, str] = {}
        report = CLEAN_REPORT
        for role, argument in arguments.items():
            label_report = self._label_report(role)
            value, argument_report = self._sanitize_value(argument)
            report = report.merged_with(label_report).merged_with(argument_report)
            if label_report.is_clean and value is not None:
                kept[role] = value
        return SanitizedArguments(
            arguments=kept, report=report, dropped_arguments=len(arguments) - len(kept)
        )


class LoneSurrogateSanitizer(ResponseSanitizer):
    """Drops unpaired surrogates, the only code points that cannot be encoded to UTF-8.

    This is deliberately the narrowest filter that fixes the crash. Broader filters
    (control characters, script-plausibility checks) would alter mentions that currently
    score correctly, changing measured F1 and confounding cross-model comparison.
    """

    def is_unsafe(self, character: str) -> bool:
        """Return whether the character is a surrogate, hence unpaired after decoding."""
        return is_lone_surrogate(character)


DEFAULT_RESPONSE_SANITIZER: Final[ResponseSanitizer] = LoneSurrogateSanitizer()


def sanitization_metric_fields(records: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize per-record sanitization counts into metric fields for one language.

    Reads :data:`SANITIZED_CODE_POINTS_FIELD` off generated-result records, so the
    aggregation happens wherever the records are grouped and needs no separate
    accumulator threaded through the evaluation loop.

    Args:
        records: Generated-result records for one language.

    Returns:
        ``sanitized_code_point_count`` and ``sanitized_response_count`` as summed audit
        totals, and ``sanitized_response_rate`` as the fraction of responses touched.
    """
    counts = [int(record.get(SANITIZED_CODE_POINTS_FIELD, 0)) for record in records]
    assert all(count >= 0 for count in counts), "sanitized code-point counts must be non-negative"
    sanitized_responses = sum(1 for count in counts if count > 0)
    return {
        "sanitized_code_point_count": float(sum(counts)),
        "sanitized_response_count": float(sanitized_responses),
        "sanitized_response_rate": sanitized_responses / len(counts) if counts else 0.0,
    }


def log_sanitized_response(
    raw_text: str,
    report: SanitizationReport,
    prior_records: Iterable[Mapping[str, Any]],
    context: str,
) -> None:
    """Print an affected raw output as evidence, for the first few affected responses.

    The count alone shows *how often* sanitization fired; the raw text shows *why* (e.g.
    a model writing a lone ``\\ud83e`` escape). Output is capped at
    :data:`SANITIZED_EXAMPLE_LOG_LIMIT` per artifact so a collapsed model cannot flood the
    job log. The cap is derived from the records already stored, so no counter state is
    threaded through the evaluation loop.

    Args:
        raw_text: The unsanitized model output the report was computed from.
        report: What sanitization removed from that output's parsed value.
        prior_records: Records already stored for this artifact, each carrying
            :data:`SANITIZED_CODE_POINTS_FIELD`.
        context: Short label identifying the evaluator/arm in the log line.
    """
    if report.is_clean:
        return
    affected = (
        record for record in prior_records if int(record.get(SANITIZED_CODE_POINTS_FIELD, 0)) > 0
    )
    # Stop scanning at the limit, so a collapsed model costs O(limit) per call past it,
    # not a full pass over every stored record.
    limit_reached = next(islice(affected, SANITIZED_EXAMPLE_LOG_LIMIT - 1, None), None)
    if limit_reached is not None:
        return
    # ascii() keeps the raw escape text printable whatever the job log encoding is.
    preview = ascii(raw_text[:_SANITIZED_EXAMPLE_PREVIEW_CHARS])
    print(
        f"[WARN] {context}: sanitization removed {report.removed_code_points} unpaired "
        f"surrogate(s) from {report.affected_values} value(s); raw output: {preview}",
        flush=True,
    )


def assert_utf8_encodable(payload: Any, context: str) -> None:
    """Fail fast if ``payload`` still holds a code point that cannot be serialized.

    Used as a postcondition before writing artifacts so an unsanitized path surfaces as a
    named assertion rather than a ``UnicodeEncodeError`` raised part-way through
    ``json.dump``, which leaves a truncated file behind.

    The check is deliberately independent of any :class:`ResponseSanitizer`: a
    postcondition that asked the sanitizer whether it would remove anything would be
    vacuously true for a sanitizer that removes nothing.

    Args:
        payload: The structure about to be serialized.
        context: Human-readable description of the artifact, used in the message.

    Raises:
        AssertionError: If any string in ``payload`` is not UTF-8 encodable.
    """
    offender = _first_unencodable_string(payload)
    assert offender is None, (
        f"{context} contains a string that cannot be encoded to UTF-8: {offender!r}; "
        "a response parser is missing sanitization"
    )


def _first_unencodable_string(payload: Any) -> str | None:
    """Return the first string in ``payload`` that cannot be encoded to UTF-8, if any."""
    if isinstance(payload, str):
        return payload if any(is_lone_surrogate(character) for character in payload) else None
    if isinstance(payload, Mapping):
        candidates: Iterable[Any] = (item for pair in payload.items() for item in pair)
    elif isinstance(payload, (list, tuple)):
        candidates = payload
    else:
        return None
    # Short-circuit on the first offender so a clean payload costs one pass and no copies.
    for item in candidates:
        offender = _first_unencodable_string(item)
        if offender is not None:
            return offender
    return None
