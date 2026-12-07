#!/usr/bin/env python3
"""
MasakhaNER2 NER evaluation with constrained (guided) decoding.

Mirrors lang_eval_artifact_masakha_sweep.py but adds constrained decoding
formats such as json/json_schema/xgrammar, dst/ebnf/xgrammar,
dst/regex/outlines, xml/ebnf/xgrammar, and yaml/ebnf/xgrammar (Jinja only).

Shares the same local data loader, constants, and artifact structure as the base
script. Only process_request_group_chat() and the parsing step in evaluate_ner_pipeline_masakha()
differ from the base script.

Called by the Masakha sweep inference runner for constrained format modes.
"""

import argparse
import asyncio
import datetime
import glob
import json
import os
import re
import sys
import time
from functools import partial
from typing import Any

import aiohttp
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from tqdm import tqdm

from energy_ie_llm.evaluation.artifact_logging import local_artifacts as artifact_logger
from energy_ie_llm.evaluation.artifact_names import stable_artifact_names
from energy_ie_llm.evaluation.decoding_cli import (
    NER_GUIDED_TRIPLES,
    add_decoding_format_args,
    add_grammar_terminator_args,
    format_mode_from_env,
    format_short_label,
    grammar_terminator_from_args,
    parse_decoding_spec_from_args,
)
from energy_ie_llm.evaluation.dst_format import DST_LINE_PROTOCOL, NER_DST_REGEX
from energy_ie_llm.evaluation.efficiency_metrics import (
    ENTITY_CORRECTED_METRICS,
    LanguageMeanEnergyNormalizationStrategy,
)
from energy_ie_llm.evaluation.execution import (
    ResponseOutcome,
    cap_hit_count,
    completion_text,
    discard_warmup_responses,
    validate_warmup_dataset_size,
)
from energy_ie_llm.evaluation.grammar_terminator import NO_GRAMMAR_TERMINATOR, GrammarTerminator
from energy_ie_llm.evaluation.masakha.artifact_paths import build_masakha_artifact_paths
from energy_ie_llm.evaluation.masakha.dataset import load_masakhaner2
from energy_ie_llm.evaluation.masakha.lang_eval_masakha_sweep_other_formats import (
    extract_entities as extract_other_format_entities,
)
from energy_ie_llm.evaluation.masakha.telemetry import (
    CsvAnalysisWindow,
    collect_csv_telemetry_metrics,
)
from energy_ie_llm.evaluation.model_registry import valid_evaluation_model_name
from energy_ie_llm.evaluation.multilingual_ner import (
    UnweightedLanguageMeanReducer,
    assert_single_language_request_group,
    build_language_ner_metric_payload,
    concatenate_language_splits,
    group_records_by_language,
    language_block_indices,
    language_label,
    parse_languages_csv,
    sentence_from_tokens,
    source_language,
    telemetry_for_language,
)
from energy_ie_llm.evaluation.prompting import (
    EvaluatorPromptConfig,
    add_prompting_args,
    assert_jinja_prompt_for_format,
    client_timeout_for,
    current_prompt_config,
    prompt_config_from_args,
    request_dispatch_for,
)
from energy_ie_llm.evaluation.quality_checks import QualityCheckConfig, run_quality_checks
from energy_ie_llm.evaluation.request_dispatch import (
    PreparedRequest,
    PreparedRequestGroup,
    send_request_group,
)
from energy_ie_llm.evaluation.response_sanitization import (
    DEFAULT_RESPONSE_SANITIZER,
    SANITIZED_CODE_POINTS_FIELD,
    assert_utf8_encodable,
    log_sanitized_response,
)
from energy_ie_llm.evaluation.xml_format import ner_xml_grammar
from energy_ie_llm.evaluation.yaml_format import YAML_GRAMMARS
from energy_ie_llm.telemetry.request_group import (
    RequestGroupTelemetryRunMetadata,
    RequestGroupTelemetryWindow,
    attach_corrected_energy_to_request_group_telemetry,
    attach_vllm_metrics_to_request_group_telemetry,
    enrich_request_group_telemetry_metadata,
)
from energy_ie_llm.telemetry.validation import TelemetryValidationError

# ── Import shared utilities from the XTREME eval directory ────────────────────
_xtreme_dir = os.path.join(os.path.dirname(__file__), "../xtreme")
sys.path.insert(0, os.path.abspath(_xtreme_dir))

from utils import (  # noqa: E402
    CHAT_URL,
    analyze_metrics_csv,
    build_vllm_tcp_connector,
    compute_energy_corrected,
    fail_fast_enabled,
    get_bio_tags_language_aware,
    job_id,
    metrics_csv_path,
    numpy_serializer,
    parse_response_json_like,
    raise_corrected_energy_unavailable,
    read_energy_joules,
    read_vllm_metrics,
    robust_gemma_entity_extraction,
)

print(CHAT_URL)
print(job_id)

# =============================================================================
# MasakhaNER2 constants
# =============================================================================

MASAKHANER2_LANGS = {
    "bam": "Bambara",
    "bbj": "Ghomala",
    "ewe": "Ewe",
    "fon": "Fon",
    "hau": "Hausa",
    "ibo": "Igbo",
    "kin": "Kinyarwanda",
    "lug": "Luganda",
    "luo": "Luo",
    "mos": "Mossi",
    "nya": "Chichewa",
    "pcm": "Nigerian Pidgin",
    "sna": "Shona",
    "swa": "Swahili",
    "tsn": "Setswana",
    "twi": "Twi",
    "wol": "Wolof",
    "xho": "Xhosa",
    "yor": "Yoruba",
    "zul": "Zulu",
}

TARGET_TYPES = {"PER", "ORG", "LOC"}

_script_dir = os.path.dirname(__file__)
_serve_vllm_dir = os.path.abspath(os.path.join(_script_dir, "../../"))
MASAKHA_FEW_SHOTS_PATH = os.path.join(
    _serve_vllm_dir, "assets/prompts_in_all_languages/ner_few_shots_masakha.json"
)
TEMPLATE_PROMPT_PATH = os.path.join(
    _serve_vllm_dir, "assets/prompts_in_all_languages/Template_system_prompt.json"
)

SUPPORTED_LANGUAGES = sorted(MASAKHANER2_LANGS.keys())
RECOMMENDED_LANGUAGES = [
    "ewe", "hau", "ibo", "kin", "pcm", "sna", "swa",
    "wol", "xho", "yor", "zul", "nya", "tsn", "lug", "twi",
]
RISKY_LANGUAGES = ["bam", "fon", "luo", "mos", "bbj"]

# =============================================================================
# Guided decoding schemas / grammars / regexes
# =============================================================================

# JSON schema for json_schema constraint.
NER_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "PER": {"type": "array", "items": {"type": "string"}},
        "ORG": {"type": "array", "items": {"type": "string"}},
        "LOC": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["PER", "ORG", "LOC"],
    "additionalProperties": False,
}

# =============================================================================
# Format-specific system prompt templates
# =============================================================================

DST_SYSTEM_TEMPLATE = (
    "You are a Named Entity Recognition (NER) annotator for the {language} language.\n"
    "- Input: a single {language} sentence (do not translate).\n"
    "- Output: one entity per line in the format: entity_mention|TYPE\n"
    "  where TYPE is exactly one of: PER (person), ORG (organization), LOC (location).\n"
    f"- If no named entities are present, output exactly one line containing only the word {DST_LINE_PROTOCOL.empty_sentinel}.\n"
    "- Do not output any extra text, explanations, headers, or blank lines.\n"
    "- Extract only entities that appear verbatim in the input sentence (no hallucinations).\n"
    "- Keep entity surface forms exactly as they appear; do not normalize or translate.\n"
    "Example output:\n"
    "John Smith|PER\nMicrosoft|ORG\nBerlin|LOC"
)

XML_SYSTEM_TEMPLATE = (
    "You are a Named Entity Recognition (NER) annotator for the {language} language.\n"
    "- Input: a single {language} sentence (do not translate).\n"
    "- Output: one XML element per named entity in the format: <TYPE>entity_mention</TYPE>\n"
    "  where TYPE is exactly one of: PER (person), ORG (organization), LOC (location).\n"
    "- If no named entities are present, output nothing (empty response).\n"
    "- Do not output any extra text, explanations, headers, or surrounding XML tags.\n"
    "- Extract only entities that appear verbatim in the input sentence (no hallucinations).\n"
    "- Keep entity surface forms exactly as they appear; do not normalize or translate.\n"
    "Example output:\n"
    "<PER>John Smith</PER>\n<ORG>Microsoft</ORG>\n<LOC>Berlin</LOC>"
)

# =============================================================================
# Format-specific parsers
# =============================================================================

_XML_TAG_RE = re.compile(r"<(PER|ORG|LOC)>(.*?)</\1>", re.DOTALL)


def parse_response_dst(text: str) -> dict:
    """Parse DST-format NER output (entity|TYPE per line) into a dict."""
    result = {"PER": [], "ORG": [], "LOC": []}
    valid_types = {"PER", "ORG", "LOC"}
    for line in DST_LINE_PROTOCOL.content_lines(text):
        if "|" not in line:
            continue
        parts = line.rsplit("|", 1)
        if len(parts) != 2:
            continue
        entity, etype = parts[0].strip(), parts[1].strip().upper()
        if etype in valid_types and entity and not DST_LINE_PROTOCOL.is_sentinel_field(entity):
            result[etype].append(entity)
    return result


def parse_response_xml(text: str) -> dict:
    """Parse XML-format NER output (<TYPE>entity</TYPE> per line) into a dict."""
    result = {"PER": [], "ORG": [], "LOC": []}
    for match in _XML_TAG_RE.finditer(text):
        etype, entity = match.group(1), match.group(2).strip()
        if entity:
            result[etype].append(entity)
    return result


# =============================================================================
# Few-shot format converters
# =============================================================================

def convert_few_shots_to_dst(few_shots: list) -> list:
    """Convert JSON-format assistant messages in few-shots to DST format."""
    converted = []
    for msg in few_shots:
        if msg.get("role") == "assistant":
            try:
                data = json.loads(msg["content"])
                lines = []
                for etype in ("PER", "ORG", "LOC"):
                    for entity in data.get(etype, []):
                        if entity:
                            lines.append(f"{entity}|{etype}")
                converted.append({"role": "assistant", "content": DST_LINE_PROTOCOL.render_lines(lines)})
            except Exception:
                converted.append(msg)
        else:
            converted.append(msg)
    return converted


def convert_few_shots_to_xml(few_shots: list) -> list:
    """Convert JSON-format assistant messages in few-shots to XML format."""
    converted = []
    for msg in few_shots:
        if msg.get("role") == "assistant":
            try:
                data = json.loads(msg["content"])
                lines = []
                for etype in ("PER", "ORG", "LOC"):
                    for entity in data.get(etype, []):
                        if entity:
                            lines.append(f"<{etype}>{entity}</{etype}>")
                converted.append({"role": "assistant", "content": "\n".join(lines)})
            except Exception:
                converted.append(msg)
        else:
            converted.append(msg)
    return converted


# =============================================================================
# Masakha-specific prompt helpers
# =============================================================================

def masakha_lang_name(language: str) -> str:
    return MASAKHANER2_LANGS.get(language, language)


def load_masakha_few_shots(language: str) -> list:
    with open(MASAKHA_FEW_SHOTS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if language not in data:
        fallback = "swa" if "swa" in data else next(iter(data))
        print(f"[WARN] No few-shots for {language}, using '{fallback}' as fallback")
        return data[fallback]
    return data[language]


def load_masakha_system_template(language: str, system_prompt_choice: int) -> str:
    """Load Template_system_prompt.json (prompts 1-8) with {language} substituted."""
    with open(TEMPLATE_PROMPT_PATH, encoding="utf-8") as f:
        data = json.load(f)
    key = str(system_prompt_choice)
    if key not in data:
        raise ValueError(f"No system prompt for choice: {system_prompt_choice}")
    prompt = data[key]
    if isinstance(prompt, list):
        prompt = "\n".join(prompt)
    return prompt.replace("{language}", masakha_lang_name(language))


def build_masakha_gemma_messages(
    sentence: str,
    language: str,
    system_prompt_choice: int,
    examples_for_lang: list,
    prompt_config: EvaluatorPromptConfig | None = None,
) -> list:
    """Build JSON-format chat messages using MasakhaNER2 system prompts."""
    config = prompt_config or current_prompt_config(system_prompt_choice)
    if not config.requires_current_prompt:
        # Independent strategies (Jinja) ignore the legacy prefix: skip its file I/O.
        return config.build_messages(
            task="ner_masakha",
            current_messages=None,
            user_message=sentence,
            language_code=language,
            language_name=masakha_lang_name(language),
        )
    sys_msg = load_masakha_system_template(language, system_prompt_choice)
    messages = [{"role": "system", "content": sys_msg}]

    pairs_for_choice = {1: 0, 2: 1, 3: 0, 4: 1, 5: 2, 6: 3, 7: 0, 8: 0}
    n_pairs = pairs_for_choice.get(system_prompt_choice, 0)
    if n_pairs > 0:
        for i in range(min(n_pairs * 2, len(examples_for_lang))):
            messages.append(examples_for_lang[i])

    return config.build_messages(
        task="ner_masakha",
        current_messages=messages,
        user_message=sentence,
        language_code=language,
        language_name=masakha_lang_name(language),
    )


def project_to_targets(tags: list, target_types: set = TARGET_TYPES) -> list:
    """Project non-PER/ORG/LOC tags (e.g. B-DATE, I-DATE) to O."""
    result = []
    for tag in tags:
        if tag == "O":
            result.append("O")
        else:
            parts = tag.split("-", 1)
            if len(parts) == 2 and parts[1] in target_types:
                result.append(tag)
            else:
                result.append("O")
    return result


def apply_structured_decoding_payload(
    payload: dict[str, Any],
    file_type: str,
    constraint: str,
    grammar_terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR,
) -> None:
    """Apply maintained vLLM structured-output options to a request payload.

    Args:
        payload: OpenAI-compatible chat completion request payload.
        file_type: Output serialization family requested by the evaluator.
        constraint: Structured-output payload constraint.
        grammar_terminator: Model end-of-turn literals admitted after EBNF answers.
    """
    if file_type == "json" and constraint == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "ner_output",
                "strict": True,
                "schema": NER_JSON_SCHEMA,
            },
        }
    elif file_type == "dst" and constraint == "ebnf":
        payload["structured_outputs"] = {"grammar": DST_LINE_PROTOCOL.ner_grammar(grammar_terminator)}
    elif file_type == "dst" and constraint == "regex":
        payload["structured_outputs"] = {"regex": NER_DST_REGEX}
    elif file_type == "xml" and constraint == "ebnf":
        payload["structured_outputs"] = {"grammar": ner_xml_grammar(grammar_terminator)}
    elif file_type == "yaml" and constraint == "ebnf":
        payload["structured_outputs"] = {"grammar": YAML_GRAMMARS.ner_grammar(grammar_terminator)}
    else:
        raise AssertionError(f"unsupported structured Masakha payload: {file_type=} {constraint=}")


# =============================================================================
# Request Group inference with structured-output constraint support
# =============================================================================

def prepare_request_group_chat(
    sentences,
    max_tokens,
    model_name,
    language,
    system_prompt_choice=None,
    examples_for_lang=None,
    decoding_file_type="json",
    decoding_constraint="json_schema",
    grammar_terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR,
    sentence_languages=None,
    prompt_config: EvaluatorPromptConfig | None = None,
) -> PreparedRequestGroup:
    """Prepare one request group of chat payloads with structured-output constraints.

    Called before the energy window opens. Jinja prompting renders and
    serializes every payload here; the legacy strategy defers rendering to send
    time (see ``energy_ie_llm.evaluation.request_dispatch``).
    """

    assert sentence_languages is not None, "sentence_languages must be provided"
    # Legacy prompts have no YAML variant; the YAML grammar needs the Jinja YAML template.
    if decoding_file_type == "yaml":
        assert_jinja_prompt_for_format(prompt_config, decoding_file_type, "Masakha guided")
    language_values = sentence_languages
    examples_cache: dict[str, list] = {}
    if examples_for_lang is not None and not sentence_languages:
        examples_cache[language] = examples_for_lang

    def examples_for(sentence_language: str) -> list:
        """Return cached few-shot examples for a source language."""
        if sentence_language not in examples_cache:
            examples_cache[sentence_language] = load_masakha_few_shots(sentence_language)
        return examples_cache[sentence_language]

    def build_payload(sentence, sentence_language) -> dict[str, Any]:
        """Build one chat payload for a sentence."""
        lang_full = masakha_lang_name(sentence_language)

        # Build messages based on decoding mode
        if prompt_config is not None and prompt_config.strategy_name == "jinja":
            messages = build_masakha_gemma_messages(
                sentence,
                sentence_language,
                system_prompt_choice or 1,
                [],
                prompt_config,
            )
        elif decoding_file_type == "dst":
            # DST: pipe-separated system prompt + few-shots converted to DST format
            dst_shots = convert_few_shots_to_dst(examples_for(sentence_language))
            dst_system = DST_SYSTEM_TEMPLATE.format(language=lang_full)
            messages = (
                [{"role": "system", "content": dst_system}]
                + dst_shots
                + [{"role": "user", "content": f"Sentence: {sentence}"}]
            )
        elif decoding_file_type == "xml":
            # XML: XML system prompt + few-shots converted to XML format
            xml_shots = convert_few_shots_to_xml(examples_for(sentence_language))
            xml_system = XML_SYSTEM_TEMPLATE.format(language=lang_full)
            messages = (
                [{"role": "system", "content": xml_system}]
                + xml_shots
                + [{"role": "user", "content": f"Sentence: {sentence}"}]
            )
        else:
            # JSON schema: use the standard masakha JSON system prompt
            messages = build_masakha_gemma_messages(
                sentence,
                sentence_language,
                system_prompt_choice or 1,
                examples_for(sentence_language),
                prompt_config,
            )

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }

        apply_structured_decoding_payload(
            payload, decoding_file_type, decoding_constraint, grammar_terminator
        )
        return payload

    return request_dispatch_for(prompt_config).prepare(
        [
            partial(build_payload, sentence, sentence_language)
            for sentence, sentence_language in zip(sentences, language_values, strict=True)
        ]
    )


async def send_request_group_chat(
    session: aiohttp.ClientSession,
    group: PreparedRequestGroup,
    semaphore: asyncio.Semaphore,
) -> list[Any]:
    """Send a prepared chat request group; failures are returned unless fail-fast is on."""

    async def send(request: PreparedRequest) -> Any:
        """Post one prepared request to the chat endpoint."""
        try:
            async with semaphore, session.post(
                CHAT_URL, data=request.body, headers=request.headers
            ) as resp:
                if resp.status != 200:
                    resp.raise_for_status()
                return await resp.json()
        except Exception as exc:
            if fail_fast_enabled():
                raise
            return exc

    return await send_request_group(group, send)


async def process_request_group_chat(
    session,
    sentences,
    max_tokens,
    model_name,
    language,
    system_prompt_choice=None,
    examples_for_lang=None,
    semaphore=None,
    decoding_file_type="json",
    decoding_constraint="json_schema",
    grammar_terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR,
    sentence_languages=None,
    prompt_config: EvaluatorPromptConfig | None = None,
):
    """Send request group of sentences to a chat model with structured-output constraints."""
    group = prepare_request_group_chat(
        sentences,
        max_tokens,
        model_name,
        language,
        system_prompt_choice=system_prompt_choice,
        examples_for_lang=examples_for_lang,
        decoding_file_type=decoding_file_type,
        decoding_constraint=decoding_constraint,
        grammar_terminator=grammar_terminator,
        sentence_languages=sentence_languages,
        prompt_config=prompt_config,
    )
    return await send_request_group_chat(session, group, semaphore)


# =============================================================================
# Telemetry-wrapped request-group processing
# =============================================================================

async def process_and_measure(
    session,
    prompts,
    max_tokens,
    model_name,
    language,
    system_prompt_choice=None,
    examples_for_lang=None,
    semaphore=None,
    decoding_file_type="json",
    decoding_constraint="json_schema",
    grammar_terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR,
    sentence_languages=None,
    prompt_config: EvaluatorPromptConfig | None = None,
):
    # Build the request group before the energy window opens.
    group = prepare_request_group_chat(
        prompts,
        max_tokens,
        model_name,
        language,
        system_prompt_choice=system_prompt_choice,
        examples_for_lang=examples_for_lang,
        decoding_file_type=decoding_file_type,
        decoding_constraint=decoding_constraint,
        grammar_terminator=grammar_terminator,
        sentence_languages=sentence_languages,
        prompt_config=prompt_config,
    )

    e0 = read_energy_joules()
    v0 = read_vllm_metrics()
    t0 = time.perf_counter()
    t0_epoch = time.time()
    print("Before request group: ", datetime.datetime.now())

    responses = await send_request_group_chat(session, group, semaphore)

    t1 = time.perf_counter()
    t1_epoch = time.time()
    print("After request group: ", datetime.datetime.now())
    e1 = read_energy_joules()
    v1 = read_vllm_metrics()

    joules = max(e1 - e0, 0.0)
    latency = t1 - t0

    prompt_t = max(v1["prompt_tokens_total"] - v0["prompt_tokens_total"], 0)
    gen_t = max(v1["generation_tokens_total"] - v0["generation_tokens_total"], 0)
    total_t = prompt_t + gen_t

    e2e_count_diff = max(v1["e2e_latency_count"] - v0["e2e_latency_count"], 0)
    e2e_latency_mean = max(
        (v1["e2e_latency_sum"] - v0["e2e_latency_sum"]) / max(e2e_count_diff, 1), 0.0
    )

    ttft_count_diff = v1["time_to_first_count"] - v0["time_to_first_count"]
    ttft_mean = (v1["time_to_first_sum"] - v0["time_to_first_sum"]) / max(ttft_count_diff, 1)

    request_tpot_count_diff = v1["request_time_per_output_token_count"] - v0["request_time_per_output_token_count"]
    request_tpot_sum = v1["request_time_per_output_token_sum"] - v0["request_time_per_output_token_sum"]
    request_output_token_tps_from_tpot = (request_tpot_count_diff / request_tpot_sum) if request_tpot_sum > 0 else 0.0
    request_time_per_output_token_s = request_tpot_sum / max(request_tpot_count_diff, 1)

    prefill_total = v1["request_prefill_time_sum"] - v0["request_prefill_time_sum"]
    inference_total = v1["request_inference_time_sum"] - v0["request_inference_time_sum"]
    decode_total = v1["request_decode_time_sum"] - v0["request_decode_time_sum"]

    prefill_count_diff = v1["request_prefill_time_count"] - v0["request_prefill_time_count"]
    inference_count_diff = v1["request_inference_time_count"] - v0["request_inference_time_count"]
    decode_count_diff = v1["request_decode_time_count"] - v0["request_decode_time_count"]

    denom_prefill = prefill_count_diff if prefill_count_diff > 0 else max(len(prompts), 1)
    denom_inference = inference_count_diff if inference_count_diff > 0 else max(len(prompts), 1)
    denom_decode = decode_count_diff if decode_count_diff > 0 else max(len(prompts), 1)

    prefill_avg_req = prefill_total / denom_prefill
    inference_avg_req = inference_total / denom_inference
    decode_avg_req = decode_total / denom_decode

    request_group_elapsed = max(t1_epoch - t0_epoch, 1e-6)
    prefill_wall_candidate = (
        ttft_mean if (isinstance(ttft_mean, (int, float)) and ttft_mean > 0) else prefill_avg_req
    )
    prefill_wall_s = min(max(prefill_wall_candidate, 0.0), request_group_elapsed)

    prompt_tps_prefill = (prompt_t / prefill_total) if prefill_total > 0 else 0.0
    decode_sum = v1["request_decode_time_sum"] - v0["request_decode_time_sum"]
    gen_tps_decode_time = (gen_t / decode_sum) if decode_sum > 0 else 0.0

    total_processing_time = max(e2e_latency_mean * len(prompts), 1e-9)
    joules_prefill = (
        joules * (prefill_total / total_processing_time) if total_processing_time > 0 else 0.0
    )
    joules_inference = (
        joules * (inference_total / total_processing_time) if total_processing_time > 0 else 0.0
    )
    joules_decode = (
        joules * (decode_total / total_processing_time) if total_processing_time > 0 else 0.0
    )

    request_group_language = assert_single_language_request_group(sentence_languages or [language] * len(prompts))
    telemetry = {
        "language": request_group_language,
        "n_requests": len(prompts),
        "cap_hit_count": cap_hit_count(responses),
        **RequestGroupTelemetryWindow.from_epoch(t0_epoch, t1_epoch).to_telemetry_fields(),
        "latency_s": latency,
        "energy_j": joules,
        "prompt_tokens": prompt_t,
        "generation_tokens": gen_t,
        "total_tokens": total_t,
        "e2e_latency_mean": e2e_latency_mean,
        "ttft_mean": ttft_mean,
        "request_time_per_output_token_s": request_time_per_output_token_s,
        "request_output_token_tps_from_tpot": request_output_token_tps_from_tpot,
        "diff": latency - e2e_latency_mean,
        "prefill_avg_s": prefill_avg_req,
        "inference_avg_s": inference_avg_req,
        "decode_avg_s": decode_avg_req,
        "prefill_wall_s": prefill_wall_s,
        "prompt_tps_prefill": prompt_tps_prefill,
        "gen_tps_decode_time": gen_tps_decode_time,
        "J_total_per_token": joules / max(total_t, 1),
        "J_gen_per_token": joules / max(gen_t, 1),
        "prefill_total_s": prefill_total,
        "inference_total_s": inference_total,
        "decode_total_s": decode_total,
        "joules_prefill": joules_prefill,
        "joules_inference": joules_inference,
        "joules_decode": joules_decode,
        "J_prefill_per_prompt_token": joules_prefill / max(prompt_t, 1),
        "J_inf_per_gen_token": joules_inference / max(gen_t, 1),
        "J_total_per_prompt_token": joules / max(prompt_t, 1),
        "J_total_per_gen_token": joules / max(gen_t, 1),
        "avg_power_draw": joules / max(e2e_latency_mean, 1e-6),
    }

    if prompts:
        telemetry.update(
            collect_csv_telemetry_metrics(
                window=CsvAnalysisWindow(
                    t0_epoch=t0_epoch,
                    t1_epoch=t1_epoch,
                    prefill_wall_s=prefill_wall_s,
                    prompt_t=prompt_t,
                    gen_t=gen_t,
                ),
                analyze_metrics_csv=analyze_metrics_csv,
                fail_fast_enabled=fail_fast_enabled,
            )
        )

    return responses, telemetry


# =============================================================================
# NER evaluation pipeline with structured-output constraints
# =============================================================================

async def evaluate_ner_pipeline_masakha(
    test_dataset,
    label_list,
    model_name,
    max_new_tokens=150,
    language="hau",
    system_prompt_choice=None,
    max_concurrency=1024,
    decoding_file_type="json",
    decoding_constraint="json_schema",
    grammar_terminator: GrammarTerminator = NO_GRAMMAR_TERMINATOR,
    execution_mode: str = "benchmark",
    prompt_config: EvaluatorPromptConfig | None = None,
):
    """Run end-to-end NER evaluation on MasakhaNER2 with structured constraints."""
    all_gold, all_pred = [], []
    generated_results = []
    request_group_telemetry = []

    timeout = client_timeout_for(prompt_config)
    connector = build_vllm_tcp_connector(limit=4096)
    assert max_concurrency > 0, "max_concurrency must be > 0"
    semaphore = asyncio.Semaphore(max_concurrency)
    print(f"[INFO] Semaphore: max {max_concurrency} concurrent HTTP requests")
    print(f"[INFO] Decoding format: {decoding_file_type} / {decoding_constraint}")

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for _, indices in tqdm(list(language_block_indices(test_dataset))):
            request_group_start = indices[0]
            request_group = test_dataset.select(indices)

            sentences = []
            sentence_languages = []
            gold_tags_batch = []
            for ex in request_group:
                sentence_language = source_language(ex)
                sentences.append(sentence_from_tokens(ex["tokens"], sentence_language))
                sentence_languages.append(sentence_language)
                raw_tags = [label_list[t] for t in ex["ner_tags"]]
                projected = project_to_targets(raw_tags)
                gold_tags_batch.append(projected)

            if execution_mode == "warmup":
                responses = await process_request_group_chat(
                    session, sentences, max_new_tokens, model_name, language,
                    system_prompt_choice=system_prompt_choice,
                    semaphore=semaphore,
                    decoding_file_type=decoding_file_type,
                    decoding_constraint=decoding_constraint,
                    grammar_terminator=grammar_terminator,
                    sentence_languages=sentence_languages,
                    prompt_config=prompt_config,
                )
                telemetry = None
            else:
                responses, telemetry = await process_and_measure(
                    session, sentences, max_new_tokens, model_name, language,
                    system_prompt_choice=system_prompt_choice,
                    semaphore=semaphore,
                    decoding_file_type=decoding_file_type,
                    decoding_constraint=decoding_constraint,
                    grammar_terminator=grammar_terminator,
                    sentence_languages=sentence_languages,
                    prompt_config=prompt_config,
                )
            if discard_warmup_responses(execution_mode, responses):
                continue
            assert telemetry is not None, "benchmark execution requires telemetry"
            request_group_telemetry.append(telemetry)

            for i, (sentence, sentence_language, gold_tags, response) in enumerate(
                zip(sentences, sentence_languages, gold_tags_batch, responses, strict=True)
            ):
                if isinstance(response, Exception):
                    if fail_fast_enabled():
                        raise response
                    entities = {"PER": [], "ORG": [], "LOC": []}
                    raw_text = str(response)
                else:
                    raw_text = grammar_terminator.strip_end_literal(completion_text(response))

                    # Parse entities using format-appropriate parser
                    if decoding_file_type == "dst":
                        if request_group_start == 0 and i < 3:
                            print(f"\nDEBUG DST[{i}] raw: {raw_text[:120]}")
                        entities = parse_response_dst(raw_text)
                        if request_group_start == 0 and i < 3:
                            print(f"DEBUG DST[{i}] entities: {entities}")
                    elif decoding_file_type == "xml":
                        if request_group_start == 0 and i < 3:
                            print(f"\nDEBUG XML[{i}] raw: {raw_text[:120]}")
                        entities = parse_response_xml(raw_text)
                        if request_group_start == 0 and i < 3:
                            print(f"DEBUG XML[{i}] entities: {entities}")
                    elif decoding_file_type == "yaml":
                        # YAML: same parser (and JSON fallback) as the unconstrained YAML arm
                        if request_group_start == 0 and i < 3:
                            print(f"\nDEBUG YAML[{i}] raw: {raw_text[:120]}")
                        entities = extract_other_format_entities(raw_text, sentence, "yaml")
                        if request_group_start == 0 and i < 3:
                            print(f"DEBUG YAML[{i}] entities: {entities}")
                    else:
                        # JSON schema: same robust JSON extraction as base script
                        if request_group_start == 0 and i < 3:
                            print(f"\nDEBUG JSON[{i}] raw: {raw_text[:120]}")
                        entities = robust_gemma_entity_extraction(raw_text)
                        if not any(entities.values()):
                            entities = parse_response_json_like(raw_text)
                        if request_group_start == 0 and i < 3:
                            print(f"DEBUG JSON[{i}] entities: {entities}")

                # Structured-output grammars admit unpaired \uXXXX escapes, which decode
                # to code points that cannot be serialized. Drop them before the parsed
                # entities reach scoring; the count is recorded on the response record so
                # it aggregates per language alongside every other metric.
                sanitized = DEFAULT_RESPONSE_SANITIZER.sanitize_entities(entities)
                log_sanitized_response(
                    raw_text, sanitized.report, generated_results, context="MasakhaNER"
                )
                entities = sanitized.entities

                # Keep only PER/ORG/LOC keys
                entities = {k: v for k, v in entities.items() if k in TARGET_TYPES}
                for k in TARGET_TYPES:
                    entities.setdefault(k, [])

                tokens = request_group[i]["tokens"]
                token_sentence = sentence_from_tokens(tokens, sentence_language)
                pred_tokens, pred_tags = get_bio_tags_language_aware(
                    token_sentence, entities, sentence_language
                )

                n_gold = len(gold_tags)
                pred_tags = pred_tags[:n_gold] + ["O"] * max(0, n_gold - len(pred_tags))

                all_gold.append(gold_tags)
                all_pred.append(pred_tags)
                generated_results.append(
                    {
                        "sentence": sentence,
                        "tokens": tokens,
                        "raw_output": raw_text,
                        SANITIZED_CODE_POINTS_FIELD: sanitized.report.removed_code_points,
                        **ResponseOutcome.from_response(response).record_fields(),
                        "entities": entities,
                        "language": sentence_language,
                        "gold_tags": gold_tags,
                        "pred_tags": pred_tags,
                    }
                )

    if all_gold and all_pred:
        ner_metrics = {
            "f1": f1_score(all_gold, all_pred, zero_division=0),
            "precision": precision_score(all_gold, all_pred, zero_division=0),
            "recall": recall_score(all_gold, all_pred, zero_division=0),
            "classification_report": classification_report(all_gold, all_pred, zero_division=0),
            "n_predicted_entities": sum(
                1 for seq in all_pred for tag in seq if tag.startswith("B-")
            ),
            "n_true_entities": sum(1 for seq in all_gold for tag in seq if tag.startswith("B-")),
        }
    else:
        ner_metrics = {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "classification_report": "",
            "n_predicted_entities": 0,
            "n_true_entities": 0,
        }

    return ner_metrics, generated_results, request_group_telemetry


# =============================================================================
# Main orchestration: dataset load → eval → artifact logging
# =============================================================================

async def run(args):
    prompt_config = prompt_config_from_args(args)
    languages = parse_languages_csv(args.languages)
    language = languages[0]
    languages_csv = ",".join(languages)
    lang_label = language_label(languages)
    energy_normalizer = LanguageMeanEnergyNormalizationStrategy()
    model_name = args.model
    max_new_tokens = args.max_new_tokens
    system_prompt_choice = args.system_prompt_choice
    max_concurrency = args.max_concurrency
    limit = args.limit
    run_start_timestamp = args.run_start_timestamp
    decoding = args.decoding
    format_mode = format_mode_from_env(os.environ, decoding)
    format_short = format_short_label(decoding)
    output_format = decoding.file_type

    lang_full = ", ".join(masakha_lang_name(item) for item in languages)
    prompt_label = f"prompt{prompt_config.prompt_style}"
    artifact_names = stable_artifact_names()

    print(f"[INFO] MasakhaNER2 languages: {languages_csv} ({lang_full})")
    print(f"[INFO] Decoding format: {format_mode} (output format: {output_format})")

    # ── Load dataset ───────────────────────────────────────────────────────────
    def load_split(source_language: str):
        print(f"[INFO] Loading masakhane/masakhaner2 config={source_language} split={args.split} ...")
        try:
            return load_masakhaner2(source_language, args.masakhaner2_dir)[args.split]
        except Exception as exc:
            print(f"[ERROR] Failed to load MasakhaNER2 for {source_language}: {exc}")
            raise

    test_data = concatenate_language_splits(
        languages=languages,
        split_loader=load_split,
        sample_limit=limit if limit and limit > 0 else None,
    )
    label_list = test_data.features["ner_tags"].feature.names
    print(f"[INFO] {args.split} split: {len(test_data)} examples | Labels: {label_list}")
    if limit and limit > 0:
        print(f"[INFO] Limiting to first {limit} examples per language")

    if args.execution_mode == "warmup":
        validate_warmup_dataset_size(
            args.execution_mode, len(test_data), (args.limit or 0) * len(languages)
        )
        await evaluate_ner_pipeline_masakha(
            test_data, label_list, model_name=model_name,
            max_new_tokens=max_new_tokens, language=language,
            system_prompt_choice=system_prompt_choice,
            max_concurrency=max_concurrency,
            decoding_file_type=args.decoding.file_type,
            decoding_constraint=args.decoding.constraint, execution_mode="warmup",
            grammar_terminator=args.grammar_terminator,
            prompt_config=prompt_config,
        )
        print(f"[INFO] Warmup completed for {len(test_data)} MasakhaNER2 requests")
        return

    # ── Output directories ─────────────────────────────────────────────────────
    artifacts_dir = os.environ.get("ARTIFACTS_DIR", ".")
    artifact_paths = build_masakha_artifact_paths(artifacts_dir)
    artifact_paths.ensure_directories()

    # ── artifact setup ───────────────────────────────────────────────────────────
    artifact_exp = os.environ.get(
        "ARTIFACT_EXPERIMENT_NAME",
        f"masakha_{lang_label}_{model_name.replace('/', '')}",
    )
    artifact_logger.set_artifact_dir(artifact_paths.root)
    artifact_logger.set_experiment(artifact_exp)

    sweep_param_changed = os.environ.get("SWEEP_PARAM_CHANGED", "BASELINE")
    sweep_param_value = os.environ.get("SWEEP_PARAM_VALUE", "BASELINE")
    ts = datetime.datetime.now().strftime("%H%M%S")
    run_name = (
        f"masakha_ner_{args.split}_{lang_label}_prompt{system_prompt_choice}"
        f"_{format_short}_T{ts}_{job_id}"
    )
    if sweep_param_changed and sweep_param_changed != "BASELINE":
        run_name = f"{sweep_param_changed}_{run_name}"

    print(f"[INFO] artifact experiment : {artifact_exp}")
    print(f"[INFO] artifact run name   : {run_name}")
    print(f"[INFO] Sweep param       : {sweep_param_changed}={sweep_param_value}")

    # ── Run NER evaluation ─────────────────────────────────────────────────────
    print(f"[INFO] Starting NER evaluation (prompt style {system_prompt_choice}, format={format_mode}) ...")
    ner_metrics, generated_results, request_group_telemetry = await evaluate_ner_pipeline_masakha(
        test_data,
        label_list,
        model_name=model_name,
        max_new_tokens=max_new_tokens,
        language=language,
        system_prompt_choice=system_prompt_choice,
        max_concurrency=max_concurrency,
        decoding_file_type=decoding.file_type,
        decoding_constraint=decoding.constraint,
        grammar_terminator=args.grammar_terminator,
        prompt_config=prompt_config,
    )

    print(
        f"[INFO] F1={ner_metrics['f1']:.4f}  P={ner_metrics['precision']:.4f}  R={ner_metrics['recall']:.4f}"
    )

    # ── Save generated results JSON ────────────────────────────────────────────
    results_path = (
        artifact_paths.generated_results_dir
        / artifact_names.generated_results_json(lang_label, prompt_label, format_short)
    )
    assert_utf8_encodable(generated_results, context=str(results_path))
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(generated_results, f, ensure_ascii=False, indent=2, default=numpy_serializer)

    # ── Compute energy-corrected metrics ──────────────────────────────────────
    _corrected_res = {}
    enrich_request_group_telemetry_metadata(
        request_group_telemetry,
        metadata=RequestGroupTelemetryRunMetadata(
            prompt_label=prompt_label,
            system_prompt_choice=system_prompt_choice,
            default_language=str(language),
                variant_label=format_mode,
        ),
    )
    if metrics_csv_path and os.path.exists(metrics_csv_path or ""):
        time.sleep(10)  # Wait for CSV telemetry to flush before corrected-energy slicing.
        attach_corrected_energy_to_request_group_telemetry(
            request_group_telemetry,
            metrics_csv=metrics_csv_path,
            compute_energy_corrected=compute_energy_corrected,
        )
        attach_vllm_metrics_to_request_group_telemetry(request_group_telemetry)
    if run_start_timestamp and metrics_csv_path and os.path.exists(metrics_csv_path or ""):
        try:
            _corrected_res = compute_energy_corrected(metrics_csv_path, start_timestamp=run_start_timestamp)
        except TelemetryValidationError:
            raise
        except Exception as exc:
            print(f"[WARN] compute_energy_corrected failed: {exc}")
            _corrected_res = {"ok": False, "reason": f"compute_energy_corrected failed: {exc}"}

    # ── Aggregate telemetry ────────────────────────────────────────────────────
    def _agg(key):
        vals = [t[key] for t in request_group_telemetry if key in t and isinstance(t[key], (int, float))]
        return sum(vals) if vals else 0.0

    total_gen_tokens = _agg("generation_tokens")
    n_sentences = len(test_data)
    avg_gen_tokens = total_gen_tokens / max(n_sentences, 1)

    # ── Energy-efficiency metrics ──────────────────────────────────────────────
    energy_values = {"energy_j_sum": _agg("energy_j")}
    csv_energy_keys = ("csv_prefill_energy_j", "csv_generation_energy_j")
    if any(any(key in telemetry for key in csv_energy_keys) for telemetry in request_group_telemetry):
        energy_values.update(
            {
                "csv_prefill_energy_j_sum": _agg("csv_prefill_energy_j"),
                "csv_generation_energy_j_sum": _agg("csv_generation_energy_j"),
                "csv_total_energy_j_sum": _agg("csv_prefill_energy_j") + _agg("csv_generation_energy_j"),
            }
        )
    energy_normalization_metrics = energy_normalizer.normalize(
        energy_values=energy_values,
        language_count=len(languages),
    )
    energy_j_sum = float(energy_normalization_metrics["energy_j_sum"])
    total_seconds = _agg("latency_s")
    f1 = float(ner_metrics.get("f1", 0.0))
    pred_entities = int(ner_metrics.get("n_predicted_entities", 0))
    tp = float(ner_metrics.get("precision", 0.0)) * float(pred_entities)
    predicted_entities_per_language = float(pred_entities) / float(len(languages))
    true_positive_entities_per_language = tp / float(len(languages))

    efficiency_metrics: dict = {}
    if f1 > 0 and energy_j_sum > 0:
        efficiency_metrics["J_per_F1"] = energy_j_sum / f1
        efficiency_metrics["F1_per_J"] = f1 / energy_j_sum
    if predicted_entities_per_language > 0 and energy_j_sum > 0:
        efficiency_metrics["J_per_entity"] = energy_j_sum / predicted_entities_per_language
        efficiency_metrics["entities_per_J"] = predicted_entities_per_language / energy_j_sum
    if true_positive_entities_per_language > 0 and energy_j_sum > 0:
        efficiency_metrics["J_per_TP"] = energy_j_sum / true_positive_entities_per_language
        efficiency_metrics["TP_per_J"] = true_positive_entities_per_language / energy_j_sum
        efficiency_metrics["s_per_TP"] = total_seconds / tp if total_seconds > 0 else 0.0
        efficiency_metrics["TP_per_s"] = tp / total_seconds if total_seconds > 0 else 0.0

    corrected_metrics: dict = {}
    if _corrected_res and not _corrected_res.get("ok"):
        raise_corrected_energy_unavailable(_corrected_res, context="the run window")
    if _corrected_res.get("ok"):
        corrected_energy_metrics = energy_normalizer.normalize(
            energy_values={"energy_corrected": float(_corrected_res["energy_corrected"])},
            language_count=len(languages),
        )
        energy_corrected = float(corrected_energy_metrics["energy_corrected"])
        latency_corrected = float(_corrected_res["latency_corrected"])
        corrected_metrics.update(corrected_energy_metrics)
        corrected_metrics["latency_corrected"] = latency_corrected
        corrected_metrics.update(
            ENTITY_CORRECTED_METRICS.compose(
                f1=float(f1),
                predicted_count=predicted_entities_per_language,
                true_positive_count=true_positive_entities_per_language,
                energy_corrected=energy_corrected,
                latency_corrected=latency_corrected,
                throughput_true_positive_count=float(tp),
            )
        )

    mean_metrics = {
        "languages": languages_csv,
        "language_label": lang_label,
        "split": args.split,
        "model": model_name,
        "system_prompt_choice": system_prompt_choice,
        "format_mode": format_mode,
        "decoding_file_type": decoding.file_type,
        "decoding_constraint": decoding.constraint,
        "structured_outputs_backend": decoding.backend,
        "output_format": output_format,
        "ner_f1": ner_metrics["f1"],
        "ner_precision": ner_metrics["precision"],
        "ner_recall": ner_metrics["recall"],
        "n_predicted_entities": ner_metrics["n_predicted_entities"],
        "n_true_entities": ner_metrics["n_true_entities"],
        "pred_entities_per_language": predicted_entities_per_language,
        "true_positive_entities_per_language": true_positive_entities_per_language,
        "n_sentences": n_sentences,
        "avg_gen_tokens_per_sentence": avg_gen_tokens,
        "latency_s_sum": total_seconds,
        "generation_tokens_sum": total_gen_tokens,
        "prompt_tokens_sum": _agg("prompt_tokens"),
        "job_id": job_id,
        "sweep_param_changed": sweep_param_changed,
        "sweep_param_value": sweep_param_value,
        **energy_normalization_metrics,
        **efficiency_metrics,
        **corrected_metrics,
    }
    grouped_results = group_records_by_language(generated_results)
    per_language_metrics: dict[str, dict[str, object]] = {}
    for language_code in languages:
        language_results = [dict(record) for record in grouped_results.get(language_code, [])]
        assert language_results, f"no generated MasakhaNER2 results for language: {language_code}"
        language_telemetry = [
            dict(record) for record in telemetry_for_language(request_group_telemetry, language_code)
        ]
        assert language_telemetry, f"no MasakhaNER2 telemetry for language: {language_code}"
        language_payload = build_language_ner_metric_payload(
            language=language_code,
            generated_results=language_results,
            request_group_telemetry=language_telemetry,
            model_name=model_name,
            split=args.split,
            system_prompt_choice=system_prompt_choice,
            metadata={
                "job_id": job_id,
                "sweep_param_changed": sweep_param_changed,
                "sweep_param_value": sweep_param_value,
                "format_mode": format_mode,
                "decoding_file_type": decoding.file_type,
                "decoding_constraint": decoding.constraint,
                "structured_outputs_backend": decoding.backend,
                "output_format": output_format,
            },
            metrics_csv=metrics_csv_path if metrics_csv_path and os.path.exists(metrics_csv_path) else None,
            compute_energy_corrected=compute_energy_corrected,
            report_as_dict=False,
        )
        per_language_metrics[language_code] = language_payload
        language_dir = artifact_paths.root / "languages" / language_code
        language_dir.mkdir(parents=True, exist_ok=True)
        with open(language_dir / artifact_names.generated_results_json(language_code, prompt_label, format_short), "w", encoding="utf-8") as f:
            json.dump(language_results, f, ensure_ascii=False, indent=2, default=numpy_serializer)
        with open(language_dir / artifact_names.task_metrics_json("ner", prompt_label, format_short), "w", encoding="utf-8") as f:
            json.dump(language_payload, f, indent=2, default=numpy_serializer, ensure_ascii=False)
        with open(language_dir / artifact_names.telemetry_json(prompt_label, format_short), "w", encoding="utf-8") as f:
            json.dump(language_telemetry, f, indent=2, default=numpy_serializer)
    mean_metrics = UnweightedLanguageMeanReducer().reduce(
        languages=languages,
        payloads=per_language_metrics,
        metadata={
            "split": args.split,
            "model": model_name,
            "system_prompt_choice": system_prompt_choice,
            "job_id": job_id,
            "sweep_param_changed": sweep_param_changed,
            "sweep_param_value": sweep_param_value,
            "format_mode": format_mode,
            "decoding_file_type": decoding.file_type,
            "decoding_constraint": decoding.constraint,
            "structured_outputs_backend": decoding.backend,
            "output_format": output_format,
        },
    )
    mean_metrics["per_language_metrics"] = per_language_metrics
    mean_metrics_path = os.path.join(
        artifacts_dir,
        artifact_names.mean_metrics_json(prompt_label, format_short),
    )
    with open(mean_metrics_path, "w", encoding="utf-8") as f:
        json.dump(mean_metrics, f, indent=2, default=numpy_serializer)
    print(f"[INFO] Saved mean_metrics: {mean_metrics_path}")

    # ── Log to artifact ──────────────────────────────────────────────────────────
    with artifact_logger.start_run(run_name=run_name):
        artifact_logger.set_tag("languages", languages_csv)
        artifact_logger.set_tag("language_label", lang_label)
        artifact_logger.set_tag("split", args.split)
        artifact_logger.set_tag("task", "masakha_ner")
        artifact_logger.set_tag("model", model_name)
        artifact_logger.set_tag("sweep_param_changed", sweep_param_changed)
        artifact_logger.set_tag("sweep_param_value", sweep_param_value)
        artifact_logger.set_tag("system_prompt_choice", str(system_prompt_choice))
        artifact_logger.set_tag("format_mode", format_mode)
        artifact_logger.set_tag("decoding_file_type", decoding.file_type)
        artifact_logger.set_tag("decoding_constraint", decoding.constraint)
        artifact_logger.set_tag("structured_outputs_backend", decoding.backend)
        artifact_logger.set_tag("output_format", output_format)
        artifact_logger.set_tag("job_id", str(job_id))

        artifact_logger.log_param("languages", languages_csv)
        artifact_logger.log_param("language_label", lang_label)
        artifact_logger.log_param("split", args.split)
        artifact_logger.log_param("language_full", lang_full)
        artifact_logger.log_param("model", model_name)
        artifact_logger.log_param("max_new_tokens", max_new_tokens)
        artifact_logger.log_param("system_prompt_choice", system_prompt_choice)
        artifact_logger.log_param("prompting_strategy", prompt_config.strategy_name)
        artifact_logger.log_param("prompt_style", prompt_config.prompt_style)
        artifact_logger.log_param("max_concurrency", max_concurrency)
        artifact_logger.log_param("request_grouping", "one_request_group_per_language")
        artifact_logger.log_param("n_requests", int(mean_metrics.get("n_sentences", 0)))
        artifact_logger.log_param("sweep_param_changed", sweep_param_changed)
        artifact_logger.log_param("sweep_param_value", sweep_param_value)
        artifact_logger.log_param("format_mode", format_mode)
        artifact_logger.log_param("decoding_file_type", decoding.file_type)
        artifact_logger.log_param("decoding_constraint", decoding.constraint)
        artifact_logger.log_param("structured_outputs_backend", decoding.backend)
        artifact_logger.log_param("output_format", output_format)

        artifact_logger.log_metric("f1", float(mean_metrics.get("ner_f1", 0.0)))
        artifact_logger.log_metric("precision", float(mean_metrics.get("ner_precision", 0.0)))
        artifact_logger.log_metric("recall", float(mean_metrics.get("ner_recall", 0.0)))
        artifact_logger.log_metric("n_predicted_entities", float(mean_metrics.get("n_predicted_entities", 0.0)))
        artifact_logger.log_metric("n_true_entities", float(mean_metrics.get("n_true_entities", 0.0)))

        artifact_logger.log_metric("energy_j_sum", float(mean_metrics.get("energy_j_sum", 0.0)))
        artifact_logger.log_metric("latency_s_sum", float(mean_metrics.get("latency_s_sum", 0.0)))
        artifact_logger.log_metric("generation_tokens_sum", float(mean_metrics.get("generation_tokens_sum", 0.0)))
        artifact_logger.log_metric("prompt_tokens_sum", float(mean_metrics.get("prompt_tokens_sum", 0.0)))
        artifact_logger.log_metric("avg_gen_tokens_per_sentence", float(mean_metrics.get("avg_gen_tokens_per_sentence", 0.0)))

        for k, v in mean_metrics.items():
            if isinstance(v, (int, float)) and not (v != v):
                try:
                    artifact_logger.log_metric(k, v)
                except Exception:
                    pass

        # Sample prompt artifact
        try:
            sample_ex = test_data[0]
            sample_language = source_language(sample_ex)
            sample_sentence = sentence_from_tokens(sample_ex["tokens"], sample_language)
            if prompt_config.strategy_name == "jinja":
                sample_messages = build_masakha_gemma_messages(
                    sample_sentence,
                    sample_language,
                    system_prompt_choice,
                    [],
                    prompt_config,
                )
                sample_sys = sample_messages[0]["content"]
                sample_shots = []
            elif decoding.file_type == "dst":
                sample_sys = DST_SYSTEM_TEMPLATE.format(language=masakha_lang_name(sample_language))
                sample_shots = convert_few_shots_to_dst(load_masakha_few_shots(sample_language))
            elif decoding.file_type == "xml":
                sample_sys = XML_SYSTEM_TEMPLATE.format(language=masakha_lang_name(sample_language))
                sample_shots = convert_few_shots_to_xml(load_masakha_few_shots(sample_language))
            else:
                sample_msgs = build_masakha_gemma_messages(sample_sentence, sample_language, system_prompt_choice, [])
                sample_sys = sample_msgs[0]["content"] if sample_msgs else ""
                sample_shots = []

            sample_prompt = {
                "prompt_type": f"masakha_ner_{format_mode}",
                "format_mode": format_mode,
                "decoding_file_type": decoding.file_type,
                "decoding_constraint": decoding.constraint,
                "structured_outputs_backend": decoding.backend,
                "output_format": output_format,
                "prompting_strategy": prompt_config.strategy_name,
                "prompt_style": prompt_config.prompt_style,
                "system_prompt_choice": system_prompt_choice,
                "language": sample_language,
                "languages": languages_csv,
                "language_full": masakha_lang_name(sample_language),
                "system": sample_sys,
                "few_shots_count": len([m for m in sample_shots if m.get("role") == "assistant"]),
                "user": f"Sentence: {sample_sentence}",
            }
            sample_prompt_path = (
                artifact_paths.root / f"sample_prompt_{prompt_label}_{format_short}.json"
            )
            with open(sample_prompt_path, "w", encoding="utf-8") as f:
                json.dump(sample_prompt, f, indent=2, ensure_ascii=False)
            artifact_logger.log_artifact(sample_prompt_path)
        except Exception as _e:
            print(f"[WARN] Could not write sample_prompt: {_e}")

        artifact_logger.log_artifact(mean_metrics_path)
        artifact_logger.log_artifact(results_path)

        telemetry_path = (
            artifact_paths.telemetry_dir
            / artifact_names.telemetry_json(prompt_label, format_short)
        )
        with open(telemetry_path, "w", encoding="utf-8") as f:
            json.dump(request_group_telemetry, f, indent=2, default=numpy_serializer)
        artifact_logger.log_artifact(telemetry_path)

        # Telemetry CSVs are run-level node-local files; the inference task
        # publishes them to artifacts/ after the scrapers stop (issue #7).

        if os.path.exists(artifacts_dir):
            try:
                srv_config_path = os.path.join(artifacts_dir, artifact_names.server_config_json())
                artifact_logger.log_artifact(srv_config_path)
                try:
                    with open(srv_config_path) as cf:
                        srv_cfg = json.load(cf)
                    cfg_params = {
                        k: srv_cfg[k]
                        for k in [
                            "max_model_len",
                            "max_num_seqs",
                            "max_num_batched_tokens",
                            "tensor_parallel_size",
                            "dtype",
                            "kv_cache_dtype",
                            "block_size",
                            "gpu_memory_utilization",
                            "enable_prefix_caching",
                            "enable_chunked_prefill",
                            "node_name",
                            "number_of_allocated_gpus",
                            "metrics_interval_ms",
                            "model_path",
                        ]
                        if k in srv_cfg
                    }
                    if cfg_params:
                        artifact_logger.log_params(cfg_params)
                except Exception as _e:
                    print(f"Warning: could not parse server config: {_e}")
            except Exception:
                pass
        for inf_cfg in glob.glob(os.path.join(artifacts_dir, "*out_inference.json")):
            try:
                artifact_logger.log_artifact(inf_cfg)
            except Exception:
                pass

        cls_report_path = (
            artifact_paths.metrics_dir
            / artifact_names.classification_report_txt(lang_label, prompt_label, format_short)
        )
        with open(cls_report_path, "w") as f:
            f.write(ner_metrics.get("classification_report", ""))
        artifact_logger.log_artifact(cls_report_path)

    print(f"[INFO] artifact run logged: {run_name}")

    run_quality_checks(
        mean_metrics=mean_metrics,
        task="masakha",
        config=QualityCheckConfig.from_env(),
    )


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MasakhaNER2 NER evaluation with constrained (guided) decoding"
    )
    parser.add_argument(
        "--languages",
        type=str,
        required=True,
        help=f"Comma-separated MasakhaNER2 language codes. Recommended: {', '.join(RECOMMENDED_LANGUAGES)}. "
        f"Risky (low-resource): {', '.join(RISKY_LANGUAGES)}",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="MasakhaNER2 dataset split to evaluate.",
    )
    parser.add_argument(
        "--model",
        type=valid_evaluation_model_name,
        required=True,
        help="Model identifier",
    )
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument(
        "--system-prompt-choice",
        type=int,
        choices=range(1, 9),
        default=1,
        help="System prompt variant 1-8 (used for JSON schema; ignored for DST/XML)",
    )
    parser.add_argument("--max-concurrency", type=int, default=256)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap number of test examples (default: use full test split)",
    )
    parser.add_argument(
        "--run-start-timestamp",
        type=str,
        default=None,
        help="ISO timestamp for energy CSV alignment (YYYY-MM-DDTHH:MM:SS.ffffff)",
    )
    parser.add_argument(
        "--masakhaner2-dir",
        type=str,
        required=True,
        help="Path to the local MasakhaNER2 root directory.",
    )
    add_decoding_format_args(
        parser,
        default_file_type="json",
        default_constraint="json_schema",
        default_backend="xgrammar",
    )
    add_grammar_terminator_args(parser)
    add_prompting_args(parser)

    args = parser.parse_args()
    args.decoding = parse_decoding_spec_from_args(
        parser,
        args,
        allowed_triples=NER_GUIDED_TRIPLES,
        context="Masakha guided NER",
    )
    args.grammar_terminator = grammar_terminator_from_args(parser, args, args.decoding)

    languages = parse_languages_csv(args.languages)
    unknown = set(languages) - set(SUPPORTED_LANGUAGES)
    assert not unknown, f"unsupported MasakhaNER2 languages: {sorted(unknown)}"
    risky = [language for language in languages if language in RISKY_LANGUAGES]
    if risky:
        risky_names = ", ".join(f"{language} ({masakha_lang_name(language)})" for language in risky)
        print(f"[WARN] Low-resource MasakhaNER2 languages may produce poor NER results: {risky_names}")

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
