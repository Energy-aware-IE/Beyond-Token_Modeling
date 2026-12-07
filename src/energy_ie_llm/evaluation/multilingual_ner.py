"""Shared helpers for multilingual NER evaluation datasets."""

from __future__ import annotations

import datetime
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from seqeval.metrics import classification_report
from seqeval.metrics.sequence_labeling import precision_recall_fscore_support

from energy_ie_llm.evaluation.efficiency_metrics import (
    ENTITY_CORRECTED_METRICS,
    LanguageMeanEnergyNormalizationStrategy,
)
from energy_ie_llm.evaluation.response_sanitization import sanitization_metric_fields
from energy_ie_llm.telemetry.request_group import (
    REQUEST_GROUP_TELEMETRY_COUNT_FIELDS,
    cap_hit_summary,
)
from energy_ie_llm.telemetry.validation import TelemetryValidationError

LANGUAGE_FIELD = "language"
CHAR_ALIGNED_NER_LANGUAGES = frozenset({"ar", "ja", "zh"})


@dataclass(frozen=True)
class MultilingualSequenceDataset:
    """Small immutable dataset wrapper with the subset of HF Dataset API we use.

    Attributes:
        rows: Examples annotated with their source language.
        features: Feature metadata from the source datasets.
    """

    rows: tuple[dict[str, Any], ...]
    features: Any

    def __len__(self) -> int:
        """Return the number of rows in the concatenated dataset."""
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over annotated rows."""
        return iter(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one annotated row by index."""
        return self.rows[index]

    def select(self, indices: Iterable[int]) -> MultilingualSequenceDataset:
        """Return a selected view matching Hugging Face Dataset.select usage."""
        return MultilingualSequenceDataset(
            rows=tuple(self.rows[index] for index in indices),
            features=self.features,
        )


class LanguageMetricReducer(ABC):
    """Interface for reducing per-language metric payloads into one report."""

    @abstractmethod
    def reduce(
        self,
        *,
        languages: Sequence[str],
        payloads: Mapping[str, Mapping[str, Any]],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return one multilingual metric payload.

        Args:
            languages: Configured language order.
            payloads: Per-language metric payloads keyed by language code.
            metadata: Non-metric fields to copy into the macro payload.

        Returns:
            JSON-ready payload with numeric metrics macro-averaged across languages.
        """


@dataclass(frozen=True)
class UnweightedLanguageMeanReducer(LanguageMetricReducer):
    """Average numeric per-language metrics while preserving explicit totals."""

    total_suffixes: tuple[str, ...] = ("_total",)
    mandatory_full_coverage_fields: frozenset[str] = frozenset(
        {
            "energy_corrected",
            "energy_corrected_total",
            "latency_corrected",
        }
    )
    passthrough_fields: frozenset[str] = frozenset(
        {
            "energy_language_count",
            "job_id",
            "system_prompt_choice",
        }
    )
    total_fields: frozenset[str] = frozenset(
        {
            "n_sentences",
            "n_predicted_entities",
            "n_true_entities",
            "total_pred_entities",
            "total_true_entities",
            "request_failure_count",
            "request_success_count",
            "generation_tokens_sum",
            "prompt_tokens_sum",
            "latency_s_sum",
            "cap_hit_count_sum",
            "n_requests_sum",
            "sanitized_code_point_count",
            "sanitized_response_count",
        }
    )

    def reduce(
        self,
        *,
        languages: Sequence[str],
        payloads: Mapping[str, Mapping[str, Any]],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return unweighted macro means plus summed audit totals."""
        assert languages, "languages must contain at least one language code"
        assert set(languages) == set(payloads), "metric payloads must cover every configured language"
        rows = [payloads[language] for language in languages]
        result: dict[str, Any] = dict(metadata)
        result["languages"] = ",".join(languages)
        result["language_label"] = language_label(languages)
        result["energy_language_count"] = float(len(languages))
        partial_coverage: dict[str, list[str]] = {}
        for key in sorted({metric for row in rows for metric in row}):
            if key in self.passthrough_fields:
                continue
            language_values = {
                language: values[0]
                for language, row in zip(languages, rows, strict=True)
                if (values := finite_numeric_values((row.get(key),)))
            }
            values = list(language_values.values())
            if not values:
                continue
            if len(values) != len(rows):
                partial_coverage[key] = sorted(language_values)
                if key in self.mandatory_full_coverage_fields:
                    missing = sorted(set(languages) - set(language_values))
                    raise AssertionError(f"{key} is missing for languages: {missing}")
                if self._requires_complete_coverage(key):
                    continue
            if self._is_total_field(key):
                total_value = float(sum(values))
                result[key] = total_value
                if not key.endswith(self.total_suffixes):
                    result[f"{key}_total"] = total_value
                continue
            result[key] = float(sum(values) / len(values))
        if partial_coverage:
            result["partial_metric_language_coverage"] = partial_coverage
        return result

    def _is_total_field(self, key: str) -> bool:
        """Return whether a metric should be summed as an audit total."""
        return key in self.total_fields or key.endswith(self.total_suffixes)

    def _requires_complete_coverage(self, key: str) -> bool:
        """Return whether a metric should only publish with all languages present."""
        return key in self.mandatory_full_coverage_fields or key.endswith("_corrected")


def finite_numeric_values(values: Iterable[Any]) -> list[float]:
    """Return finite numeric scalar values, excluding booleans."""
    numeric_values: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            numeric_values.append(numeric)
    return numeric_values


def language_block_indices(dataset: Any) -> Iterator[tuple[str, tuple[int, ...]]]:
    """Yield one contiguous dataset index block per source language.

    Args:
        dataset: Dataset-like object whose rows carry ``language``.

    Yields:
        Pairs of language code and row indices.
    """
    current_language = ""
    current_indices: list[int] = []
    completed_languages: set[str] = set()
    for index in range(len(dataset)):
        language = source_language(dataset[index])
        if current_indices and language != current_language:
            yield current_language, tuple(current_indices)
            current_indices = []
        if current_language and language != current_language:
            completed_languages.add(current_language)
            assert language not in completed_languages, (
                f"language {language!r} appears in multiple non-contiguous blocks"
            )
        current_language = language
        current_indices.append(index)
    if current_indices:
        yield current_language, tuple(current_indices)


def assert_single_language_request_group(sentence_languages: Sequence[str]) -> str:
    """Return the request-group language after verifying it is monolingual."""
    assert sentence_languages, "request group must contain at least one sentence"
    languages = {str(language) for language in sentence_languages}
    assert len(languages) == 1, f"request group mixes languages: {sorted(languages)}"
    return str(sentence_languages[0])


def group_records_by_language(records: Iterable[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Return records grouped by their required language field."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        language = str(record.get(LANGUAGE_FIELD, ""))
        assert language, f"record is missing {LANGUAGE_FIELD!r}"
        grouped.setdefault(language, []).append(record)
    return grouped


def ner_metrics_from_generated_results(
    generated_results: Sequence[Mapping[str, Any]],
    *,
    report_as_dict: bool,
    include_report: bool = True,
) -> dict[str, Any]:
    """Compute seqeval NER metrics from generated result records.

    Args:
        generated_results: Records with ``gold_tags`` and ``pred_tags``.
        report_as_dict: Return the classification report as a dict instead of text.
        include_report: Compute the classification report; it costs several
            entity extractions, and per-language payloads do not store it.

    Returns:
        Micro precision/recall/F1, entity counts, and the report (empty when not computed).
    """
    gold = [list(record["gold_tags"]) for record in generated_results]
    pred = [list(record["pred_tags"]) for record in generated_results]
    if not gold or not pred:
        report: dict[str, Any] | str = {} if report_as_dict else ""
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "classification_report": report,
            "n_predicted_entities": 0,
            "n_true_entities": 0,
            "total_pred_entities": 0,
            "total_true_entities": 0,
        }
    predicted_entities = sum(1 for sequence in pred for tag in sequence if tag.startswith("B-"))
    true_entities = sum(1 for sequence in gold for tag in sequence if tag.startswith("B-"))
    # precision_score, recall_score and f1_score each call this with average="micro";
    # one call returns the same three values with a single entity extraction.
    precision, recall, f1, _ = precision_recall_fscore_support(gold, pred, average="micro", zero_division=0)
    empty_report: dict[str, Any] | str = {} if report_as_dict else ""
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "classification_report": (
            classification_report(gold, pred, output_dict=report_as_dict, zero_division=0)
            if include_report
            else empty_report
        ),
        "n_predicted_entities": predicted_entities,
        "n_true_entities": true_entities,
        "total_pred_entities": predicted_entities,
        "total_true_entities": true_entities,
    }


def telemetry_for_language(
    request_group_telemetry: Sequence[Mapping[str, Any]],
    language: str,
) -> list[Mapping[str, Any]]:
    """Return request-group telemetry records for one language."""
    return [record for record in request_group_telemetry if str(record.get(LANGUAGE_FIELD, "")) == language]


def sum_telemetry_value(request_group_telemetry: Sequence[Mapping[str, Any]], key: str) -> float:
    """Return the finite numeric sum for one telemetry field."""
    return float(sum(finite_numeric_values(record.get(key) for record in request_group_telemetry)))


def mean_telemetry_values(request_group_telemetry: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Return numeric means for telemetry fields observed across request groups."""
    keys = {key for record in request_group_telemetry for key in record}
    means: dict[str, float] = {}
    for key in sorted(keys - REQUEST_GROUP_TELEMETRY_COUNT_FIELDS):
        values = finite_numeric_values(record.get(key) for record in request_group_telemetry)
        if values:
            means[key] = float(sum(values) / len(values))
    return means


def telemetry_time_window(request_group_telemetry: Sequence[Mapping[str, Any]]) -> tuple[str | None, str | None]:
    """Return ISO timestamp bounds from request-group telemetry."""
    starts = [
        (parsed, raw)
        for record in request_group_telemetry
        if isinstance((raw := record.get("t_start")), str)
        for parsed in [datetime.datetime.fromisoformat(raw)]
    ]
    ends = [
        (parsed, raw)
        for record in request_group_telemetry
        if isinstance((raw := record.get("t_end")), str)
        for parsed in [datetime.datetime.fromisoformat(raw)]
    ]
    if not starts or not ends:
        return None, None
    return min(starts, key=lambda item: item[0])[1], max(ends, key=lambda item: item[0])[1]


def language_ner_energy_ratios(
    *,
    f1: float,
    pred_entities: int,
    true_positive_entities: float,
    energy_j_sum: float,
    total_seconds: float,
) -> dict[str, float]:
    """Return the uncorrected energy/time-per-quality ratios of one language payload.

    Args:
        f1: Language micro F1.
        pred_entities: Predicted entity count.
        true_positive_entities: True-positive count (precision x predicted).
        energy_j_sum: Language request-window energy in Joules.
        total_seconds: Summed request latency in seconds.

    Returns:
        Ratio fields; a ratio is omitted when its denominator or energy is not positive.
    """
    ratios: dict[str, float] = {}
    if f1 > 0.0 and energy_j_sum > 0.0:
        ratios["J_per_F1"] = energy_j_sum / f1
        ratios["F1_per_J"] = f1 / energy_j_sum
    if pred_entities > 0 and energy_j_sum > 0.0:
        ratios["J_per_entity"] = energy_j_sum / float(pred_entities)
        ratios["entities_per_J"] = float(pred_entities) / energy_j_sum
    if true_positive_entities > 0.0 and energy_j_sum > 0.0:
        ratios["J_per_TP"] = energy_j_sum / true_positive_entities
        ratios["TP_per_J"] = true_positive_entities / energy_j_sum
        ratios["s_per_TP"] = total_seconds / true_positive_entities if total_seconds > 0 else 0.0
        ratios["TP_per_s"] = true_positive_entities / total_seconds if total_seconds > 0 else 0.0
    return ratios


def build_language_ner_metric_payload(
    *,
    language: str,
    generated_results: list[dict[str, Any]],
    request_group_telemetry: list[dict[str, Any]],
    model_name: str,
    split: str,
    system_prompt_choice: int,
    metadata: Mapping[str, Any],
    metrics_csv: str | None,
    compute_energy_corrected: Callable[..., dict[str, Any]],
    report_as_dict: bool,
) -> dict[str, Any]:
    """Return scalar NER, energy, and efficiency metrics for one language."""
    ner_metrics = ner_metrics_from_generated_results(generated_results, report_as_dict=report_as_dict)
    telemetry_means = mean_telemetry_values(request_group_telemetry)
    telemetry_means.pop("t_start", None)
    telemetry_means.pop("t_end", None)
    raw_energy_j_sum = sum_telemetry_value(request_group_telemetry, "energy_j")
    csv_prefill_energy_sum = sum_telemetry_value(request_group_telemetry, "csv_prefill_energy_j")
    csv_generation_energy_sum = sum_telemetry_value(request_group_telemetry, "csv_generation_energy_j")
    csv_total_energy_sum = csv_prefill_energy_sum + csv_generation_energy_sum
    energy_metrics = LanguageMeanEnergyNormalizationStrategy().normalize(
        energy_values={
            "energy_j_sum": raw_energy_j_sum,
            "csv_prefill_energy_j_sum": csv_prefill_energy_sum,
            "csv_generation_energy_j_sum": csv_generation_energy_sum,
            "csv_total_energy_j_sum": csv_total_energy_sum,
        },
        language_count=1,
    )

    f1 = float(ner_metrics["f1"])
    precision = float(ner_metrics["precision"])
    pred_entities = int(ner_metrics["n_predicted_entities"])
    true_entities = int(ner_metrics["n_true_entities"])
    true_positive_entities = precision * float(pred_entities)
    total_seconds = sum_telemetry_value(request_group_telemetry, "latency_s")
    generation_tokens = sum_telemetry_value(request_group_telemetry, "generation_tokens")
    prompt_tokens = sum_telemetry_value(request_group_telemetry, "prompt_tokens")
    n_sentences = len(generated_results)

    payload: dict[str, Any] = {
        **dict(metadata),
        "language": language,
        "languages": language,
        "language_label": language,
        "split": split,
        "model": model_name,
        "system_prompt_choice": system_prompt_choice,
        "ner_f1": f1,
        "ner_precision": precision,
        "ner_recall": float(ner_metrics["recall"]),
        "n_predicted_entities": pred_entities,
        "n_true_entities": true_entities,
        "total_pred_entities": pred_entities,
        "total_true_entities": true_entities,
        "pred_entities_per_language": float(pred_entities),
        "true_positive_entities_per_language": true_positive_entities,
        "n_sentences": n_sentences,
        "avg_gen_tokens_per_sentence": generation_tokens / max(n_sentences, 1),
        "latency_s_sum": total_seconds,
        "generation_tokens_sum": generation_tokens,
        "prompt_tokens_sum": prompt_tokens,
        **cap_hit_summary(request_group_telemetry).to_fields(),
        **sanitization_metric_fields(generated_results),
        **telemetry_means,
        **energy_metrics,
    }

    energy_j_sum = float(payload["energy_j_sum"])
    if csv_total_energy_sum > 0.0:
        payload["csv_prefill_energy_ratio"] = csv_prefill_energy_sum / csv_total_energy_sum
        payload["csv_generation_energy_ratio"] = csv_generation_energy_sum / csv_total_energy_sum
    payload.update(
        language_ner_energy_ratios(
            f1=f1,
            pred_entities=pred_entities,
            true_positive_entities=true_positive_entities,
            energy_j_sum=energy_j_sum,
            total_seconds=total_seconds,
        )
    )

    start_timestamp, end_timestamp = telemetry_time_window(request_group_telemetry)
    if start_timestamp and end_timestamp and metrics_csv:
        corrected = compute_energy_corrected(
            metrics_csv,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )
        if not corrected.get("ok"):
            reason = corrected.get("reason", "unknown corrected-energy failure")
            raise TelemetryValidationError(
                f"corrected energy unavailable for language {language}: {reason}"
            )
        if corrected.get("ok"):
            corrected_energy_metrics = LanguageMeanEnergyNormalizationStrategy().normalize(
                energy_values={"energy_corrected": float(corrected["energy_corrected"])},
                language_count=1,
            )
            energy_corrected = float(corrected_energy_metrics["energy_corrected"])
            latency_corrected = float(corrected["latency_corrected"])
            payload.update(corrected_energy_metrics)
            payload["latency_corrected"] = latency_corrected
            payload.update(
                ENTITY_CORRECTED_METRICS.compose(
                    f1=f1,
                    predicted_count=float(pred_entities),
                    true_positive_count=true_positive_entities,
                    energy_corrected=energy_corrected,
                    latency_corrected=latency_corrected,
                    throughput_true_positive_count=true_positive_entities,
                )
            )
    return payload


def parse_languages_csv(value: str | Sequence[str]) -> tuple[str, ...]:
    """Parse a comma-separated language list.

    Args:
        value: Comma-separated language string or sequence of language codes.

    Returns:
        Ordered non-empty language tuple.
    """
    if isinstance(value, str):
        languages = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        languages = tuple(str(item) for item in value)
    assert languages, "languages must contain at least one language code"
    return languages


def language_label(languages: Sequence[str]) -> str:
    """Return a stable artifact label for a language list."""
    return languages[0] if len(languages) == 1 else "multilang"


def sentence_from_tokens(tokens: Sequence[str], language: str) -> str:
    """Reconstruct an input sentence using task language conventions."""
    if language in CHAR_ALIGNED_NER_LANGUAGES:
        return "".join(tokens)
    return " ".join(tokens)


def source_language(example: dict[str, Any]) -> str:
    """Return the required row source language."""
    language = example.get(LANGUAGE_FIELD)
    assert language, f"multilingual NER row is missing {LANGUAGE_FIELD!r}"
    return str(language)


def concatenate_language_splits(
    *,
    languages: Sequence[str],
    split_loader: Callable[[str], Any],
    sample_limit: int | None,
) -> MultilingualSequenceDataset:
    """Load, limit, annotate, and concatenate language-specific NER splits.

    Args:
        languages: Language codes in desired concatenation order.
        split_loader: Callable returning one split for a language.
        sample_limit: Per-language row cap, or ``None`` for all rows.

    Returns:
        A single dataset-like wrapper containing all language rows.
    """
    assert languages, "languages must contain at least one language code"
    rows: list[dict[str, Any]] = []
    features = None
    label_names: tuple[str, ...] | None = None
    for language in languages:
        split = split_loader(language)
        if features is None:
            features = split.features
            label_names = _label_names(split)
        else:
            assert _label_names(split) == label_names, "all language splits must use the same NER labels"
        limit = len(split) if sample_limit is None else min(sample_limit, len(split))
        for example in split.select(range(limit)):
            row = dict(example)
            row[LANGUAGE_FIELD] = language
            rows.append(row)
    assert features is not None, "at least one language split must be loaded"
    return MultilingualSequenceDataset(rows=tuple(rows), features=features)


def _label_names(split: Any) -> tuple[str, ...]:
    """Return NER label names from a HF-style split."""
    return tuple(str(item) for item in split.features["ner_tags"].feature.names)
