#!/usr/bin/env python3
"""
RAMS EAE evaluation with vLLM + energy measurement + artifact tracking.
Supports alternative output formats: YAML and DST (pipe-separated tuples).

Usage:
    python ee_lang_eval_artifact_mi_gol_all9_semaphore_other_formats.py \
        --rams-dir /path/to/RAMS_1.0c \
        --model /gemma-3-4b-it \
        --decoding-file-type yaml \
        --decoding-constraint none \
        --structured-outputs-backend none
        --system-prompt-choice 1

Mirrors the NER other_formats script pattern but adapted for EAE:
  - YAML format: mapping of role→argument_span
  - DST format:  one "argument_span|role" per line

Base script: ee_lang_eval_artifact_mi_gol_all9_semaphore.py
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
import pandas as pd
import yaml

from energy_ie_llm.evaluation.artifact_logging import local_artifacts as artifact_logger
from energy_ie_llm.evaluation.artifact_names import stable_artifact_names
from energy_ie_llm.evaluation.decoding_cli import (
    RE_EE_OTHER_FORMAT_TRIPLES,
    add_decoding_format_args,
    format_mode_from_env,
    parse_decoding_spec_from_args,
)
from energy_ie_llm.evaluation.dst_format import DST_LINE_PROTOCOL
from energy_ie_llm.evaluation.efficiency_metrics import ENTITY_CORRECTED_METRICS
from energy_ie_llm.evaluation.execution import (
    ResponseOutcome,
    cap_hit_count,
    completion_text,
    discard_warmup_responses,
    validate_warmup_dataset_size,
)
from energy_ie_llm.evaluation.model_registry import valid_evaluation_model_name
from energy_ie_llm.evaluation.prompting import (
    EvaluatorPromptConfig,
    add_prompting_args,
    client_timeout_for,
    prompt_config_from_args,
    request_dispatch_for,
)
from energy_ie_llm.evaluation.quality_checks import (
    QualityCheckConfig,
    QualityCheckError,
    run_quality_checks,
)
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
    sanitization_metric_fields,
)
from energy_ie_llm.telemetry.request_group import (
    RequestGroupTelemetryRunMetadata,
    RequestGroupTelemetryWindow,
    attach_corrected_energy_to_request_group_telemetry,
    attach_vllm_metrics_to_request_group_telemetry,
    cap_hit_summary,
    enrich_request_group_telemetry_metadata,
    mean_numeric_request_group_telemetry,
)
from energy_ie_llm.telemetry.validation import TelemetryValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "xtreme"))
from utils import (
    CHAT_URL,
    analyze_metrics_csv,
    build_vllm_tcp_connector,
    compute_energy_corrected,
    fail_fast_enabled,
    job_id,
    metrics_csv_path,
    numpy_serializer,
    raise_corrected_energy_unavailable,
    read_energy_joules,
    read_vllm_metrics,
    server_config_candidates,
)

print(CHAT_URL)
print(job_id)


async def raise_for_vllm_status(resp: aiohttp.ClientResponse, payload: dict) -> None:
    """Raise an HTTP error that preserves vLLM's response body.

    Args:
        resp: vLLM OpenAI-compatible HTTP response.
        payload: Request payload used to add compact debugging context.
    """
    if resp.status < 400:
        return
    body = await resp.text()
    messages = payload.get("messages", [])
    prompt_chars = sum(len(str(message.get("content", ""))) for message in messages if isinstance(message, dict))
    message = (
        f"{body[:1000]} | model={payload.get('model')!r} "
        f"messages={len(messages)} prompt_chars={prompt_chars} max_tokens={payload.get('max_tokens')!r}"
    )
    raise aiohttp.ClientResponseError(
        request_info=resp.request_info,
        history=resp.history,
        status=resp.status,
        message=message,
        headers=resp.headers,
    )

# =====================================================================
# RAMS Dataset Loading  (identical to base script)
# =====================================================================

RAMS_SPLIT_FILES = {
    "train": "train.jsonlines",
    "dev": "dev.jsonlines",
    "test": "test.jsonlines",
}


def load_rams_split(data_dir: str, split: str = "dev") -> list:
    fname = RAMS_SPLIT_FILES[split]
    path = os.path.join(data_dir, fname)
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


# =====================================================================
# RAMS Example Utilities  (identical to base script)
# =====================================================================

_ROLE_PREFIX_RE = re.compile(r"^evt\d+arg\d+")


def clean_role(raw_role: str) -> str:
    return _ROLE_PREFIX_RE.sub("", raw_role)


def flatten_tokens(example: dict) -> list:
    return [tok for sent in example["sentences"] for tok in sent]


def build_document_text(example: dict) -> str:
    return "\n".join(" ".join(sent) for sent in example["sentences"])


def get_trigger_info(example: dict) -> tuple:
    trig = example["evt_triggers"][0]
    flat = flatten_tokens(example)
    trigger_word = " ".join(flat[trig[0] : trig[1] + 1])
    event_type = trig[2][0][0]
    return trigger_word, event_type


def get_gold_args(example: dict) -> list:
    flat = flatten_tokens(example)
    result = []
    for link in example["gold_evt_links"]:
        arg_span = link[1]
        arg_text = " ".join(flat[arg_span[0] : arg_span[1] + 1])
        role = clean_role(link[2])
        result.append((role, arg_text))
    return result


# =====================================================================
# Prompt Configuration  (identical to base script)
# =====================================================================

_EE_PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "prompts_in_all_languages")
_EE_SYSTEM_PROMPTS_FILE = os.path.join(_EE_PROMPTS_DIR, "ee_system_prompts.json")
_EE_FEW_SHOTS_FILE = os.path.join(_EE_PROMPTS_DIR, "ee_few_shots.json")

EE_SHOTS_MAP = {1: 0, 2: 1, 3: 0, 4: 1, 5: 2, 6: 2, 7: 0, 8: 0}


def load_ee_system_prompt(choice: int) -> str:
    with open(_EE_SYSTEM_PROMPTS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    key = str(choice)
    if key not in data:
        raise ValueError(f"No EE system prompt found for choice: {choice}")
    val = data[key]
    return val if isinstance(val, str) else "".join(val)


def load_ee_few_shots() -> dict:
    with open(_EE_FEW_SHOTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def build_roles_by_event_type(train_jsonlines_path: str) -> dict:
    roles_by_type: dict = {}
    with open(train_jsonlines_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            etype = ex["evt_triggers"][0][2][0][0]
            if etype not in roles_by_type:
                roles_by_type[etype] = set()
            for link in ex["gold_evt_links"]:
                roles_by_type[etype].add(clean_role(link[2]))
    return {k: sorted(v) for k, v in roles_by_type.items()}


def build_ee_user_message(
    document_text: str,
    trigger_word: str,
    event_type: str,
    valid_roles_str: str = "",
) -> str:
    roles_line = f"Valid roles: {valid_roles_str}\n" if valid_roles_str else ""
    return (
        f"Document:\n{document_text}\n\n"
        f'Event trigger: "{trigger_word}"\n'
        f"Event type: {event_type}\n"
        f"{roles_line}"
    )


# =====================================================================
# YAML format support for EAE
# =====================================================================

EE_YAML_SYSTEM_TEMPLATE = (
    "You are an Event Argument Extraction (EAE) system.\n"
    "Given a document, event trigger word, event type, and valid roles, extract the event arguments.\n"
    "Output a YAML mapping where each key is a role name and the value is the argument text "
    "exactly as it appears in the document.\n"
    "Only include roles that have arguments present in the text.\n"
    "If no arguments are found, output an empty mapping: {}\n"
    "Do not output any extra text, explanations, or markdown code fences.\n"
    "Example output:\n"
    "killer: Officer Caesar Goodson Jr.\n"
    "victim: Freddie Gray\n"
    "place: Baltimore"
)


def parse_ee_response_yaml(text: str) -> dict:
    """Parse YAML-format EAE output into a {role: arg_text} dict."""
    if not text:
        return {}
    # Strip markdown fences
    text = re.sub(r"```ya?ml\s*\n?", "", text)
    text = re.sub(r"```", "", text)
    text = text.strip()
    if not text or text in ("{}", "null"):
        return {}
    try:
        obj = yaml.safe_load(text)
        if isinstance(obj, dict):
            return {str(k): str(v) for k, v in obj.items() if v is not None and str(v).strip()}
    except yaml.YAMLError:
        pass
    # Regex fallback: key: value per line
    result = {}
    for line in text.splitlines():
        m = re.match(r"^(\w[\w\s]*?)\s*:\s*(.+)$", line.strip())
        if m:
            result[m.group(1).strip()] = m.group(2).strip()
    return result


def convert_ee_few_shots_to_yaml(few_shots: dict) -> dict:
    """Convert assistant content in few-shot dict from JSON to YAML format."""
    converted = {}
    for key, shot in few_shots.items():
        new_shot = dict(shot)
        try:
            data = json.loads(shot["assistant"])
            new_shot["assistant"] = yaml.dump(
                data, default_flow_style=False, allow_unicode=True, sort_keys=True
            ).strip()
        except Exception:
            pass
        converted[key] = new_shot
    return converted


# =====================================================================
# DST (Delimiter-Separated Tuples) format support for EAE
# Format: one argument per line as "argument_span|role"
# =====================================================================

EE_DST_SYSTEM_TEMPLATE = (
    "You are an Event Argument Extraction (EAE) system.\n"
    "Given a document, event trigger word, event type, and valid roles, extract the event arguments.\n"
    "Output one argument per line in the format: argument_span|role\n"
    "where 'role' is one of the valid roles provided.\n"
    "Only include roles with arguments present in the text.\n"
    f"If no arguments are found, output exactly one line containing only the word {DST_LINE_PROTOCOL.empty_sentinel}.\n"
    "Do not output any extra text, explanations, headers, or blank lines.\n"
    "Example output:\n"
    "Officer Caesar Goodson Jr.|killer\n"
    "Freddie Gray|victim\n"
    "Baltimore|place"
)


def parse_ee_response_dst(text: str) -> dict:
    """Parse DST-format EAE output (arg_span|role per line) into a {role: arg_text} dict.

    Note: if multiple arguments share the same role (unusual in RAMS), the last one wins.
    """
    if not text:
        return {}
    result = {}
    for line in DST_LINE_PROTOCOL.content_lines(text):
        if "|" not in line:
            continue
        parts = line.rsplit("|", 1)
        if len(parts) != 2:
            continue
        arg_text, role = parts[0].strip(), parts[1].strip()
        if arg_text and role and not DST_LINE_PROTOCOL.is_sentinel_field(arg_text, role):
            result[role] = arg_text
    return result


def convert_ee_few_shots_to_dst(few_shots: dict) -> dict:
    """Convert assistant content in few-shot dict from JSON to DST format."""
    converted = {}
    for key, shot in few_shots.items():
        new_shot = dict(shot)
        try:
            data = json.loads(shot["assistant"])
            lines = [f"{v}|{k}" for k, v in data.items() if v]
            new_shot["assistant"] = DST_LINE_PROTOCOL.render_lines(lines)
        except Exception:
            pass
        converted[key] = new_shot
    return converted


# =====================================================================
# JSON response parser  (identical to base script)
# =====================================================================

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_ee_response(text: str) -> dict:
    if not text:
        return {}
    cleaned = re.sub(r"```(?:json)?", "", text).strip().strip("`").strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return {str(k): str(v) for k, v in obj.items() if isinstance(v, (str, int, float))}
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJ_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict):
                return {str(k): str(v) for k, v in obj.items() if isinstance(v, (str, int, float))}
        except json.JSONDecodeError:
            pass
    return {}


def select_parser(output_format: str):
    """Return the appropriate response parser for the given output format."""
    if output_format == "yaml":
        return parse_ee_response_yaml
    elif output_format == "dst":
        return parse_ee_response_dst
    else:
        return parse_ee_response


# =====================================================================
# EAE Evaluation Metrics  (identical to base script)
# =====================================================================


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def compute_eae_metrics(gold_list: list, pred_list: list) -> dict:
    tp_i = tp_c = 0
    total_gold = total_pred = 0

    for gold_pairs, pred_dict in zip(gold_list, pred_list, strict=True):
        gold_texts = [_normalise(t) for _, t in gold_pairs]
        pred_pairs_norm = [(r, _normalise(t)) for r, t in pred_dict.items()]

        total_gold += len(gold_pairs)
        total_pred += len(pred_pairs_norm)

        for _, pt in pred_pairs_norm:
            if pt in gold_texts:
                tp_i += 1

        gold_set = {(t, r) for r, t in [(r, _normalise(t)) for r, t in gold_pairs]}
        for pr, pt in pred_pairs_norm:
            if (pt, pr) in gold_set:
                tp_c += 1

    prec_i = tp_i / total_pred if total_pred > 0 else 0.0
    rec_i = tp_i / total_gold if total_gold > 0 else 0.0
    f1_i = (2 * prec_i * rec_i / (prec_i + rec_i)) if (prec_i + rec_i) > 0 else 0.0

    prec_c = tp_c / total_pred if total_pred > 0 else 0.0
    rec_c = tp_c / total_gold if total_gold > 0 else 0.0
    f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0

    return {
        "arg_i_precision": prec_i,
        "arg_i_recall": rec_i,
        "arg_i_f1": f1_i,
        "arg_c_precision": prec_c,
        "arg_c_recall": rec_c,
        "arg_c_f1": f1_c,
        "total_gold": total_gold,
        "total_pred": total_pred,
        "tp_arg_i": tp_i,
        "tp_arg_c": tp_c,
    }


# =====================================================================
# Request Group Inference
# =====================================================================


def prepare_request_group_chat(
    examples: list,
    max_tokens: int,
    model_name: str,
    system_prompt_choice: int = 1,
    roles_by_event_type: dict = None,
    output_format: str = "yaml",
    prompt_config: EvaluatorPromptConfig | None = None,
) -> PreparedRequestGroup:
    """Prepare a request group of RAMS examples for a chat-style model, using the requested output format.

    Called before the energy window opens. Jinja prompting renders and
    serializes every payload here; the legacy strategy defers rendering to
    send time (see ``energy_ie_llm.evaluation.request_dispatch``).
    """

    jinja = prompt_config is not None and prompt_config.strategy_name == "jinja"
    if output_format == "yaml":
        convert_few_shots = convert_ee_few_shots_to_yaml
        system_override = EE_YAML_SYSTEM_TEMPLATE
        format_instruction = "\nExtract the event arguments as a YAML mapping."
    elif output_format == "dst":
        convert_few_shots = convert_ee_few_shots_to_dst
        system_override = EE_DST_SYSTEM_TEMPLATE
        format_instruction = "\nExtract the event arguments one per line as: argument_span|role"
    else:
        convert_few_shots = dict
        system_override = None
        format_instruction = "\nExtract the event arguments as a JSON object."

    # Legacy few-shots are loaded on the first legacy build, i.e. inside the energy
    # window as in the original per-request client; Jinja never loads them.
    legacy_cache: dict[str, dict] = {}

    def legacy_few_shots() -> tuple[dict, dict]:
        """Return the raw and format-converted legacy few-shots, loading them once."""
        if not legacy_cache:
            legacy_cache["raw"] = load_ee_few_shots()
            legacy_cache["converted"] = convert_few_shots(legacy_cache["raw"])
        return legacy_cache["raw"], legacy_cache["converted"]

    def build_payload(example: dict) -> dict[str, Any]:
        """Build one chat payload."""
        doc_text = build_document_text(example)
        trigger_word, event_type = get_trigger_info(example)
        valid_roles = sorted(roles_by_event_type.get(event_type, [])) if roles_by_event_type else []
        valid_roles_str = ", ".join(valid_roles)

        user_content = build_ee_user_message(doc_text, trigger_word, event_type, valid_roles_str)
        user_content += format_instruction

        if jinja:
            messages = prompt_config.build_messages(
                task="ee",
                current_messages=None,
                user_message=build_ee_user_message(doc_text, trigger_word, event_type, valid_roles_str),
            )
        else:
            raw_few_shots, few_shots = legacy_few_shots()
            if system_override:
                # Format-specific system prompt; inject few-shot examples with converted assistant turns
                n_shots = EE_SHOTS_MAP.get(system_prompt_choice, 0)
                messages = [{"role": "system", "content": system_override}]
                for i in range(1, n_shots + 1):
                    shot = few_shots.get(f"shot{i}", {})
                    if shot:
                        messages.append({"role": "user", "content": shot["user"] + format_instruction})
                        messages.append({"role": "assistant", "content": shot["assistant"]})
            else:
                # JSON mode: use the standard system prompt
                system_content = load_ee_system_prompt(system_prompt_choice)
                n_shots = EE_SHOTS_MAP.get(system_prompt_choice, 0)
                messages = [{"role": "system", "content": system_content}]
                for i in range(1, n_shots + 1):
                    shot = raw_few_shots.get(f"shot{i}", {})
                    if shot:
                        messages.append({"role": "user", "content": shot["user"] + format_instruction})
                        messages.append({"role": "assistant", "content": shot["assistant"]})
            messages.append({"role": "user", "content": user_content})

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        return payload

    return request_dispatch_for(prompt_config).prepare(
        [partial(build_payload, example) for example in examples]
    )


async def send_request_group_chat(
    session: aiohttp.ClientSession,
    group: PreparedRequestGroup,
    semaphore: asyncio.Semaphore,
) -> list[Any]:
    """Send a prepared chat request group; failures are returned per request."""

    async def send(request: PreparedRequest) -> Any:
        """Post one prepared request to the chat endpoint."""
        async with semaphore, session.post(
            CHAT_URL, data=request.body, headers=request.headers
        ) as resp:
            await raise_for_vllm_status(resp, dict(request.payload))
            return await resp.json()

    return await send_request_group(group, send)


async def process_request_group_chat(
    session,
    examples: list,
    max_tokens: int,
    model_name: str,
    system_prompt_choice: int = 1,
    semaphore=None,
    roles_by_event_type: dict = None,
    output_format: str = "yaml",
    prompt_config: EvaluatorPromptConfig | None = None,
):
    """Send a request group of RAMS examples to a chat-style model, using the requested output format.

    Unmeasured entry point (warmup): prepares and sends in one step. See
    ``prepare_request_group_chat`` for the arguments.
    """
    group = prepare_request_group_chat(
        examples,
        max_tokens,
        model_name,
        system_prompt_choice,
        roles_by_event_type=roles_by_event_type,
        output_format=output_format,
        prompt_config=prompt_config,
    )
    return await send_request_group_chat(session, group, semaphore)


# =====================================================================
# Telemetry-Wrapped Request Group Processing  (identical to base script)
# =====================================================================


async def process_and_measure(
    session,
    examples: list,
    max_tokens: int,
    model_name: str,
    system_prompt_choice: int = 1,
    semaphore=None,
    roles_by_event_type: dict = None,
    output_format: str = "yaml",
    prompt_config: EvaluatorPromptConfig | None = None,
):
    # Build the request group before the energy window opens.
    group = prepare_request_group_chat(
        examples,
        max_tokens,
        model_name,
        system_prompt_choice,
        roles_by_event_type=roles_by_event_type,
        output_format=output_format,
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

    prompt_t = v1["prompt_tokens_total"] - v0["prompt_tokens_total"]
    gen_t = v1["generation_tokens_total"] - v0["generation_tokens_total"]
    total_t = prompt_t + gen_t

    e2e_count_diff = v1["e2e_latency_count"] - v0["e2e_latency_count"]
    e2e_latency_mean = (v1["e2e_latency_sum"] - v0["e2e_latency_sum"]) / max(e2e_count_diff, 1)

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

    denom_prefill = prefill_count_diff if prefill_count_diff > 0 else max(len(examples), 1)
    denom_inference = inference_count_diff if inference_count_diff > 0 else max(len(examples), 1)
    denom_decode = decode_count_diff if decode_count_diff > 0 else max(len(examples), 1)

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

    total_processing_time = max(e2e_latency_mean * len(examples), 1e-9)
    joules_prefill = (
        joules * (prefill_total / total_processing_time) if total_processing_time > 0 else 0.0
    )
    joules_inference = (
        joules * (inference_total / total_processing_time) if total_processing_time > 0 else 0.0
    )
    joules_decode = (
        joules * (decode_total / total_processing_time) if total_processing_time > 0 else 0.0
    )

    telemetry = {
        "n_requests": len(examples),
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

    if len(examples) >= 32:
        try:
            csv_metrics = analyze_metrics_csv(t0_epoch, t1_epoch, prefill_wall_s, prompt_t, gen_t)
            if csv_metrics:
                telemetry.update(csv_metrics)
                csv_total = csv_metrics.get("csv_total_energy_j", 0.0)
                csv_pref = csv_metrics.get("csv_prefill_energy_j", 0.0)
                if csv_total > 0:
                    telemetry["csv_prefill_energy_ratio"] = csv_pref / csv_total
        except TelemetryValidationError:
            raise
        except Exception as e:
            print(f"Error during CSV metrics analysis: {e}")
            if fail_fast_enabled():
                raise

    return responses, telemetry


# =====================================================================
# EAE Evaluation Pipeline: Core Loop
# =====================================================================


async def evaluate_ee_pipeline_rams(
    dataset: list,
    model_name: str,
    max_new_tokens: int = 200,
    system_prompt_choice: int = 1,
    max_concurrency: int = 256,
    roles_by_event_type: dict = None,
    output_format: str = "yaml",
    execution_mode: str = "benchmark",
    prompt_config: EvaluatorPromptConfig | None = None,
):
    parse_response = select_parser(output_format)
    all_gold = []
    all_pred = []
    generated_results = []
    request_group_telemetry = []

    timeout = client_timeout_for(prompt_config)
    connector = build_vllm_tcp_connector(limit=4096)
    assert max_concurrency > 0, "max_concurrency must be > 0"
    semaphore = asyncio.Semaphore(max_concurrency)
    print(f"[INFO] Semaphore: max {max_concurrency} concurrent HTTP requests")
    print(f"[INFO] Output format: {output_format}")

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        request_group = list(dataset)
        if request_group:
            try:
                if execution_mode == "warmup":
                    responses = await process_request_group_chat(
                        session, request_group, max_new_tokens, model_name,
                        system_prompt_choice, semaphore=semaphore,
                        roles_by_event_type=roles_by_event_type,
                        output_format=output_format,
                        prompt_config=prompt_config,
                    )
                    telemetry = None
                else:
                    responses, telemetry = await process_and_measure(
                        session, request_group, max_new_tokens, model_name,
                        system_prompt_choice, semaphore=semaphore,
                        roles_by_event_type=roles_by_event_type,
                        output_format=output_format,
                        prompt_config=prompt_config,
                    )
                if discard_warmup_responses(execution_mode, responses):
                    return {}, [], []
                assert telemetry is not None, "benchmark execution requires telemetry"
                request_group_telemetry.append(telemetry)

                for example, response in zip(request_group, responses, strict=True):
                    trigger_word, event_type = get_trigger_info(example)
                    gold_pairs = get_gold_args(example)

                    if isinstance(response, Exception):
                        print(f"[WARN] Request failed: {type(response).__name__}: {response}")
                        if fail_fast_enabled():
                            raise response
                        text = ""
                    elif (
                        isinstance(response, dict) and "choices" in response and response["choices"]
                    ):
                        text = completion_text(response)
                    else:
                        if fail_fast_enabled():
                            raise RuntimeError(f"Malformed model response: {response!r}")
                        text = str(response)

                    pred_dict = parse_response(text)

                    # Structured-output grammars admit unpaired \uXXXX escapes, which decode
                    # to code points that cannot be serialized. Drop them before the parsed
                    # prediction reaches scoring; the count is recorded on the response record.
                    sanitized = DEFAULT_RESPONSE_SANITIZER.sanitize_role_arguments(pred_dict)
                    log_sanitized_response(text, sanitized.report, generated_results, context="RAMS EE")
                    pred_dict = sanitized.arguments

                    if len(generated_results) < 3:
                        print(f"\nDEBUG example {len(generated_results)}:")
                        print(f"  trigger: {trigger_word!r} | type: {event_type}")
                        print(f"  gold: {gold_pairs}")
                        print(f"  raw output[:200]: {text[:200]}")
                        print(f"  parsed pred: {pred_dict}")

                    generated_results.append(
                        {
                            "doc_key": example.get("doc_key", ""),
                            "trigger_word": trigger_word,
                            "event_type": event_type,
                            "gold_args": gold_pairs,
                            "raw_output": text,
                            SANITIZED_CODE_POINTS_FIELD: sanitized.report.removed_code_points,
                            **ResponseOutcome.from_response(response).record_fields(),
                            "pred_args": pred_dict,
                            "output_format": output_format,
                        }
                    )
                    all_gold.append(gold_pairs)
                    all_pred.append(pred_dict)

            except Exception as e:
                print(f"Inference request group failed: {e}")
                if execution_mode == "warmup" or fail_fast_enabled():
                    raise
                for example in request_group:
                    all_gold.append(get_gold_args(example))
                    all_pred.append({})

    if all_gold:
        eae_metrics = compute_eae_metrics(all_gold, all_pred)
    else:
        eae_metrics = {
            k: 0.0
            for k in [
                "arg_i_precision",
                "arg_i_recall",
                "arg_i_f1",
                "arg_c_precision",
                "arg_c_recall",
                "arg_c_f1",
                "total_gold",
                "total_pred",
                "tp_arg_i",
                "tp_arg_c",
            ]
        }

    return eae_metrics, generated_results, request_group_telemetry


# =====================================================================
# artifact Orchestration: Main Experiment Runner  (mirrors base script)
# =====================================================================


async def run(args):
    prompt_config = prompt_config_from_args(args)
    decoding = args.decoding
    format_mode = format_mode_from_env(os.environ, decoding)

    rams_data_dir = os.path.join(args.rams_dir, "data")
    print(f"Loading RAMS split '{args.split}' from {rams_data_dir}")
    dataset = load_rams_split(rams_data_dir, split=args.split)

    if args.limit:
        dataset = dataset[: args.limit]
    print(f"Loaded {len(dataset)} RAMS examples (split={args.split})")

    train_jsonlines = os.path.join(args.rams_dir, "data", "train.jsonlines")
    roles_by_event_type = build_roles_by_event_type(train_jsonlines)
    print(f"[INFO] Role ontology: {len(roles_by_event_type)} event types loaded from train split")
    print(f"[INFO] Output format: {args.output_format}")

    if args.execution_mode == "warmup":
        validate_warmup_dataset_size(args.execution_mode, len(dataset), args.limit or 0)
        await evaluate_ee_pipeline_rams(
            dataset, model_name=args.model, max_new_tokens=args.max_new_tokens,
            system_prompt_choice=args.system_prompt_choice,
            max_concurrency=args.max_concurrency, roles_by_event_type=roles_by_event_type,
            output_format=args.output_format, execution_mode="warmup",
            prompt_config=prompt_config,
        )
        print(f"[INFO] Warmup completed for {len(dataset)} RAMS requests")
        return

    out_dir = os.environ.get("ARTIFACTS_DIR")
    if not out_dir:
        model_clean = args.model.lstrip("/").replace("/", "_")
        out_dir = (
            f"./inference_eval_artifacts/rams/"
            f"rams_{args.split}_{model_clean}_prompt{args.system_prompt_choice}"
            f"_{args.output_format}_{job_id or 'local'}"
        )

    os.makedirs(os.path.join(out_dir, "generated_responses"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "ee_metrics"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "telemetry"), exist_ok=True)

    artifact_logger.set_artifact_dir(out_dir)
    artifact_logger.set_experiment(
        os.environ.get("ARTIFACT_EXPERIMENT_NAME", f"ee_{args.output_format}_{args.model}")
    )

    timestamp_suffix = ""
    if getattr(args, "run_start_timestamp", None):
        try:
            dt = pd.to_datetime(args.run_start_timestamp)
            timestamp_suffix = f"_T{dt.strftime('%H%M%S')}"
        except Exception:
            pass

    prompt_label = f"prompt{prompt_config.prompt_style}"
    artifact_names = stable_artifact_names()

    with artifact_logger.start_run(
        run_name=f"rams_ee_{args.output_format}_{args.split}_{prompt_label}{timestamp_suffix}_{job_id}"
    ):
        tags = {
            "split": args.split,
            "model": args.model,
            "dataset": "rams",
            "n_samples": str(len(dataset)),
            "max_concurrency": str(args.max_concurrency),
            "request_grouping": "single_dataset_request_group",
            "system_prompt_choice": str(args.system_prompt_choice),
            "prompting_strategy": prompt_config.strategy_name,
            "prompt_style": prompt_config.prompt_style,
            "format_mode": format_mode,
            "decoding_file_type": decoding.file_type,
            "decoding_constraint": decoding.constraint,
            "structured_outputs_backend": decoding.backend,
            "output_format": args.output_format,
        }
        params = {
            "split": args.split,
            "model": args.model,
            "max_new_tokens": args.max_new_tokens,
            "max_concurrency": args.max_concurrency,
            "request_grouping": "single_dataset_request_group",
            "dataset": "rams",
            "n_samples": str(len(dataset)),
            "system_prompt_choice": args.system_prompt_choice,
            "prompting_strategy": prompt_config.strategy_name,
            "prompt_style": prompt_config.prompt_style,
            "format_mode": format_mode,
            "decoding_file_type": decoding.file_type,
            "decoding_constraint": decoding.constraint,
            "structured_outputs_backend": decoding.backend,
            "output_format": args.output_format,
        }
        artifact_logger.set_tags(tags)
        artifact_logger.log_params(params)

        # Log server config if available.
        srv_matches = server_config_candidates(job_id)
        if srv_matches:
                srv_config_path = srv_matches[0]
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

        # Log sample prompt
        sample_ex = dataset[0]
        sample_doc_text = build_document_text(sample_ex)
        sample_trigger, sample_type = get_trigger_info(sample_ex)
        sample_valid_roles = sorted(roles_by_event_type.get(sample_type, []))
        sample_roles_str = ", ".join(sample_valid_roles)
        sample_user = build_ee_user_message(
            sample_doc_text, sample_trigger, sample_type, sample_roles_str
        )
        sample_prompt = {
            "prompt_type": f"ee_chat_{args.output_format}",
            "prompting_strategy": prompt_config.strategy_name,
            "prompt_style": prompt_config.prompt_style,
            "system_prompt_choice": args.system_prompt_choice,
            "output_format": args.output_format,
            "user": sample_user,
        }
        if args.output_format == "yaml":
            sample_prompt["system"] = EE_YAML_SYSTEM_TEMPLATE
        elif args.output_format == "dst":
            sample_prompt["system"] = EE_DST_SYSTEM_TEMPLATE
        else:
            sample_prompt["system"] = load_ee_system_prompt(args.system_prompt_choice)
        if prompt_config.strategy_name == "jinja":
            sample_prompt["system"] = prompt_config.build_messages(
                task="ee",
                current_messages=[{"role": "system", "content": sample_prompt["system"]}],
                user_message=sample_user,
            )[0]["content"]

        sample_prompt_path = os.path.join(out_dir, f"sample_prompt_{prompt_label}.json")
        with open(sample_prompt_path, "w") as f:
            json.dump(sample_prompt, f, indent=2, ensure_ascii=False)
        artifact_logger.log_artifact(sample_prompt_path)

        # ===== Run EAE Evaluation =====
        eae_metrics, gen_responses, request_group_telemetry = await evaluate_ee_pipeline_rams(
            dataset,
            model_name=args.model,
            max_new_tokens=args.max_new_tokens,
            system_prompt_choice=args.system_prompt_choice,
            max_concurrency=args.max_concurrency,
            roles_by_event_type=roles_by_event_type,
            output_format=args.output_format,
            prompt_config=prompt_config,
        )

        # ===== Save Results =====
        responses_path = os.path.join(
            out_dir,
            "generated_responses",
            artifact_names.responses_json(prompt_label, args.output_format),
        )
        ee_metrics_path = os.path.join(
            out_dir,
            "ee_metrics",
            artifact_names.task_metrics_json("ee", prompt_label, args.output_format),
        )
        telemetry_path = os.path.join(
            out_dir,
            "telemetry",
            artifact_names.telemetry_json(prompt_label, args.output_format),
        )

        assert_utf8_encodable(gen_responses, context=responses_path)
        with open(responses_path, "w") as f:
            json.dump(gen_responses, f, indent=2, default=numpy_serializer, ensure_ascii=False)
        with open(ee_metrics_path, "w") as f:
            json.dump(eae_metrics, f, indent=2, default=numpy_serializer, ensure_ascii=False)
        time.sleep(10)
        enrich_request_group_telemetry_metadata(
            request_group_telemetry,
            metadata=RequestGroupTelemetryRunMetadata(
                prompt_label=prompt_label,
                system_prompt_choice=args.system_prompt_choice,
                default_language="en",
                variant_label=format_mode,
            ),
        )
        attach_corrected_energy_to_request_group_telemetry(
            request_group_telemetry,
            metrics_csv=metrics_csv_path,
            compute_energy_corrected=compute_energy_corrected,
        )
        attach_vllm_metrics_to_request_group_telemetry(request_group_telemetry)
        with open(telemetry_path, "w") as f:
            json.dump(request_group_telemetry, f, indent=2, default=numpy_serializer, ensure_ascii=False)

        artifact_logger.log_artifact(responses_path)
        artifact_logger.log_artifact(ee_metrics_path)
        artifact_logger.log_artifact(telemetry_path)

        artifact_logger.log_metric("arg_i_precision", float(eae_metrics.get("arg_i_precision", 0.0)))
        artifact_logger.log_metric("arg_i_recall", float(eae_metrics.get("arg_i_recall", 0.0)))
        artifact_logger.log_metric("arg_i_f1", float(eae_metrics.get("arg_i_f1", 0.0)))
        artifact_logger.log_metric("arg_c_precision", float(eae_metrics.get("arg_c_precision", 0.0)))
        artifact_logger.log_metric("arg_c_recall", float(eae_metrics.get("arg_c_recall", 0.0)))
        artifact_logger.log_metric("arg_c_f1", float(eae_metrics.get("arg_c_f1", 0.0)))

        # ===== Aggregate Telemetry =====
        mean_metrics = {}
        if request_group_telemetry:
            mean_metrics.update(
                {
                    "format_mode": format_mode,
                    "decoding_file_type": decoding.file_type,
                    "decoding_constraint": decoding.constraint,
                    "structured_outputs_backend": decoding.backend,
                    "output_format": args.output_format,
                }
            )
            mean_metrics.update(mean_numeric_request_group_telemetry(request_group_telemetry))

            energy_j_sum = float(
                sum(
                    t.get("energy_j", 0.0)
                    for t in request_group_telemetry
                    if isinstance(t.get("energy_j"), (int, float))
                )
            )
            mean_metrics["energy_j_sum"] = energy_j_sum

            csv_prefill_energy_sum = float(
                sum(
                    t.get("csv_prefill_energy_j", 0.0)
                    for t in request_group_telemetry
                    if isinstance(t.get("csv_prefill_energy_j"), (int, float))
                )
            )
            csv_generation_energy_sum = float(
                sum(
                    t.get("csv_generation_energy_j", 0.0)
                    for t in request_group_telemetry
                    if isinstance(t.get("csv_generation_energy_j"), (int, float))
                )
            )
            csv_total_energy_sum = csv_prefill_energy_sum + csv_generation_energy_sum
            mean_metrics["csv_prefill_energy_j_sum"] = csv_prefill_energy_sum
            mean_metrics["csv_generation_energy_j_sum"] = csv_generation_energy_sum
            mean_metrics["csv_total_energy_j_sum"] = csv_total_energy_sum
            if csv_total_energy_sum > 0:
                mean_metrics["csv_prefill_energy_ratio"] = (
                    csv_prefill_energy_sum / csv_total_energy_sum
                )
                mean_metrics["csv_generation_energy_ratio"] = (
                    csv_generation_energy_sum / csv_total_energy_sum
                )

            total_gen_tokens = float(
                sum(
                    t.get("generation_tokens", 0)
                    for t in request_group_telemetry
                    if isinstance(t.get("generation_tokens"), (int, float))
                )
            )
            total_examples = sum(
                t.get("n_requests", 0)
                for t in request_group_telemetry
                if isinstance(t.get("n_requests"), (int, float))
            )
            mean_metrics["avg_gen_tokens_per_example"] = total_gen_tokens / max(total_examples, 1)
            mean_metrics.update(cap_hit_summary(request_group_telemetry).to_fields())
            mean_metrics.update(sanitization_metric_fields(gen_responses))

            arg_c_f1 = float(eae_metrics.get("arg_c_f1", 0.0))
            total_pred = int(eae_metrics.get("total_pred", 0))
            tp_c = int(eae_metrics.get("tp_arg_c", 0))
            total_seconds = float(sum(t.get("latency_s", 0.0) for t in request_group_telemetry))

            mean_metrics.update(
                {
                    "ee_arg_i_f1": float(eae_metrics.get("arg_i_f1", 0.0)),
                    "ee_arg_c_f1": arg_c_f1,
                    "ee_arg_i_precision": float(eae_metrics.get("arg_i_precision", 0.0)),
                    "ee_arg_i_recall": float(eae_metrics.get("arg_i_recall", 0.0)),
                    "ee_arg_c_precision": float(eae_metrics.get("arg_c_precision", 0.0)),
                    "ee_arg_c_recall": float(eae_metrics.get("arg_c_recall", 0.0)),
                    "whole_energy": energy_j_sum,
                    "total_seconds": total_seconds,
                    "total_pred_args": total_pred,
                    "total_gold_args": int(eae_metrics.get("total_gold", 0)),
                }
            )

            if arg_c_f1 > 0 and energy_j_sum > 0:
                mean_metrics["J_per_F1"] = energy_j_sum / arg_c_f1
                mean_metrics["F1_per_J"] = arg_c_f1 / energy_j_sum
            if total_pred > 0 and energy_j_sum > 0:
                mean_metrics["J_per_entity"] = energy_j_sum / total_pred
                mean_metrics["entities_per_J"] = total_pred / energy_j_sum
            if tp_c > 0 and energy_j_sum > 0:
                mean_metrics["J_per_TP"] = energy_j_sum / tp_c
                mean_metrics["TP_per_J"] = tp_c / energy_j_sum
                mean_metrics["TP_per_s"] = tp_c / total_seconds if total_seconds > 0 else 0.0
                mean_metrics["s_per_TP"] = total_seconds / tp_c if total_seconds > 0 else 0.0

            loggable = {
                k: float(v)
                for k, v in mean_metrics.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            artifact_logger.log_metrics(loggable)

            for cfg in glob.glob(os.path.join(out_dir, "*out_inference.json")):
                artifact_logger.log_artifact(cfg)

        # ===== Corrected Energy from CSV =====
        run_start_timestamp = getattr(args, "run_start_timestamp", None)
        mean_metrics_path = os.path.join(
            out_dir, artifact_names.mean_metrics_json(prompt_label, args.output_format)
        )
        res = compute_energy_corrected(metrics_csv_path, start_timestamp=run_start_timestamp)
        if res.get("ok"):
            energy_corrected = float(res["energy_corrected"])
            latency_corrected = float(res["latency_corrected"])
            mean_metrics.update(
                {
                    "energy_corrected": energy_corrected,
                    "latency_corrected": latency_corrected,
                }
            )
            mean_metrics.update(
                ENTITY_CORRECTED_METRICS.compose(
                    f1=float(eae_metrics.get("arg_c_f1", 0.0)),
                    predicted_count=int(eae_metrics.get("total_pred", 0)),
                    true_positive_count=float(eae_metrics.get("tp_arg_c", 0)),
                    energy_corrected=energy_corrected,
                    latency_corrected=latency_corrected,
                )
            )
            artifact_logger.log_metrics(
                {
                    k: float(v)
                    for k, v in mean_metrics.items()
                    if k.endswith("_corrected") and isinstance(v, (int, float)) and not isinstance(v, bool)
                }
            )
            artifact_logger.log_params(
                {
                    "energy_window_start": res["t_start"],
                    "energy_window_end": res["t_end"],
                    "energy_start_util": res["start_util"],
                    "energy_end_util": res["end_util"],
                    "run_start_timestamp": run_start_timestamp,
                }
            )
        else:
            artifact_logger.set_tag("energy_window_note", f"skipped: {res.get('reason')}")
            raise_corrected_energy_unavailable(res, context="the run window")

        # Telemetry CSVs are run-level node-local files; the inference task
        # publishes them to artifacts/ after the scrapers stop (issue #7).

        if mean_metrics:
            with open(mean_metrics_path, "w") as f:
                json.dump(mean_metrics, f, indent=2, default=numpy_serializer)
            artifact_logger.log_artifact(mean_metrics_path)
            run_quality_checks(
                mean_metrics=mean_metrics,
                task="ee",
                config=QualityCheckConfig.from_env(),
            )
        else:
            raise QualityCheckError(
                "task='ee': mean_metrics is empty; no request-group telemetry "
                "was collected for this repetition"
            )

        print(
            f"Completed [{format_mode}]: Arg-C F1={eae_metrics.get('arg_c_f1', 0.0):.4f}, "
            f"Arg-I F1={eae_metrics.get('arg_i_f1', 0.0):.4f}, "
            f"Energy Sum={mean_metrics.get('energy_j_sum', 0.0):.4f} J"
        )


# =====================================================================
# Command-Line Interface
# =====================================================================


def main():
    parser = argparse.ArgumentParser(
        description="RAMS EAE evaluation with vLLM + energy measurement + artifact (YAML/DST formats)"
    )
    parser.add_argument(
        "--rams-dir", type=str, required=True, help="Path to the RAMS_1.0c root directory."
    )
    parser.add_argument("--split", type=str, default="dev", choices=["train", "dev", "test"])
    parser.add_argument(
        "--model",
        type=valid_evaluation_model_name,
        required=True,
    )
    add_decoding_format_args(
        parser,
        default_file_type="yaml",
        default_constraint="none",
        default_backend="none",
    )
    add_prompting_args(parser)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--max-concurrency", type=int, default=256)
    parser.add_argument("--system-prompt-choice", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--run-start-timestamp",
        type=str,
        default=None,
        help="ISO timestamp for energy window start. Format: YYYY-MM-DDTHH:MM:SS.ssssss",
    )

    args = parser.parse_args()
    args.decoding = parse_decoding_spec_from_args(
        parser,
        args,
        allowed_triples=RE_EE_OTHER_FORMAT_TRIPLES,
        context="EE unconstrained format",
    )
    args.output_format = args.decoding.file_type
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
