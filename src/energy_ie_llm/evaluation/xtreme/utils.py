"""
Utility functions for XTREME NER evaluation.

Contains: language mappings, prompt builders, response parsers, BIO tagging,
telemetry scraping, CSV analysis, and other helpers.
"""

import ast
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import requests
from aiohttp import TCPConnector
from dotenv import load_dotenv

from energy_ie_llm.assets.prompts_in_all_languages.gollie_prompts import ENGLISH_HEADER
from energy_ie_llm.evaluation.artifact_names import stable_artifact_names
from energy_ie_llm.evaluation.model_registry import uses_system_prompt_template
from energy_ie_llm.evaluation.multilingual_ner import CHAR_ALIGNED_NER_LANGUAGES
from energy_ie_llm.evaluation.prompting import EvaluatorPromptConfig, current_prompt_config
from energy_ie_llm.telemetry.dcgm import (
    aggregate_gpu_metrics_by_timestamp,
    read_gpu_metrics_long_csv,
    read_selected_energy_joules,
)
from energy_ie_llm.telemetry.validation import (
    ActiveWindowSampling,
    GpuTelemetrySample,
    TelemetryCollectionError,
    TelemetryValidationConfig,
    TelemetryValidationError,
    validate_active_window_sampling,
    validate_corrected_energy_positive,
    validate_energy_window,
    validate_request_group_energy_consistency,
)

# ---------------------------
# Path setup & env
# ---------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
serve_vllm_dir = os.path.join(script_dir, "../../")
sys.path.insert(0, os.path.abspath(serve_vllm_dir))

load_dotenv()

CHAT_URL = os.getenv("CHAT_URL")
COMPLETIONS_URL = os.getenv("COMPLETIONS_URL")
ENERGY_URL = os.getenv("ENERGY_URL")
METRICS_VLLM_URL = os.getenv("METRICS_VLLM_URL")
ENERGY_METRIC_NAME = "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION"
FEW_SHOTS_PATH = os.path.join(
    serve_vllm_dir, "assets/prompts_in_all_languages/ner_few_shots_full_panx.json"
)
metrics_csv_path = os.environ.get("METRICS_CSV")
job_id = os.getenv("JOB_ID")


def fail_fast_enabled() -> bool:
    """Return whether runtime failures should abort evaluation."""
    return os.getenv("ENERGY_IE_FAIL_FAST", "0").strip().lower() in {"1", "true", "yes", "on"}


def vllm_client_keepalive_timeout() -> float:
    """Return the configured aiohttp keep-alive timeout for vLLM clients."""
    raw_value = os.getenv("ENERGY_IE_VLLM_CLIENT_KEEPALIVE_TIMEOUT", "15")
    keepalive_timeout = float(raw_value)
    assert keepalive_timeout > 0.0, "ENERGY_IE_VLLM_CLIENT_KEEPALIVE_TIMEOUT must be positive"
    return keepalive_timeout


def build_vllm_tcp_connector(limit: int) -> TCPConnector:
    """Build the shared aiohttp connector used for vLLM inference requests.

    Args:
        limit: Maximum number of concurrent HTTP connections.

    Returns:
        TCP connector with explicit keep-alive behavior.
    """
    assert limit > 0, "TCP connector limit must be positive"
    return TCPConnector(
        limit=limit,
        enable_cleanup_closed=True,
        force_close=False,
        keepalive_timeout=vllm_client_keepalive_timeout(),
    )


def server_config_candidates(job_id_value: str | None = None) -> list[str]:
    """Return explicit server-config artifact paths for this run."""
    _ = job_id_value
    artifact_names = stable_artifact_names()
    candidates: list[Path] = []
    artifacts_dir = os.getenv("ARTIFACTS_DIR")
    if artifacts_dir:
        candidates.append(Path(artifacts_dir) / artifact_names.server_config_json())
    run_dir = os.getenv("RUN_DIR")
    if run_dir:
        candidates.append(Path(run_dir) / "artifacts" / artifact_names.server_config_json())
    return [str(path) for path in candidates if path.exists()]

LANG2HEADER = {
    "de": ENGLISH_HEADER,
    "en": ENGLISH_HEADER,
    "zh": ENGLISH_HEADER,
    "bg": ENGLISH_HEADER,
    "it": ENGLISH_HEADER,
    "es": ENGLISH_HEADER,
    "fr": ENGLISH_HEADER,
    "et": ENGLISH_HEADER,
}


# =====================================================================
# Language mappings
# =====================================================================


def resolve_xtreme_subset(language: str) -> str:
    mapping = {
        "ar": "PAN-X.ar",
        "bg": "PAN-X.bg",
        "de": "PAN-X.de",
        "en": "PAN-X.en",
        "pl": "PAN-X.pl",
        "es": "PAN-X.es",
        "fr": "PAN-X.fr",
        "el": "PAN-X.el",
        "hi": "PAN-X.hi",
        "id": "PAN-X.id",
        "it": "PAN-X.it",
        "ja": "PAN-X.ja",
        "ko": "PAN-X.ko",
        "nl": "PAN-X.nl",
        "pt": "PAN-X.pt",
        "ru": "PAN-X.ru",
        "th": "PAN-X.th",
        "tr": "PAN-X.tr",
        "ur": "PAN-X.ur",
        "vi": "PAN-X.vi",
        "zh": "PAN-X.zh",
        "yo": "PAN-X.yo",
    }
    if language not in mapping:
        raise ValueError(
            f"Unsupported language: {language}. Available: {', '.join(sorted(mapping.keys()))}"
        )
    return mapping[language]


def full_lang_name(language: str) -> str:
    return {
        "af": "Afrikaans",
        "de": "German",
        "en": "English",
        "nl": "Dutch",
        "es": "Spanish",
        "fr": "French",
        "it": "Italian",
        "pt": "Portuguese",
        "bg": "Bulgarian",
        "ru": "Russian",
        "bn": "Bengali",
        "hi": "Hindi",
        "mr": "Marathi",
        "ur": "Urdu",
        "fa": "Persian",
        "el": "Greek",
        "zh": "Chinese",
        "my": "Burmese",
        "ar": "Arabic",
        "he": "Hebrew",
        "ja": "Japanese",
        "ko": "Korean",
        "kk": "Kazakh",
        "tr": "Turkish",
        "et": "Estonian",
        "fi": "Finnish",
        "hu": "Hungarian",
        "id": "Indonesian",
        "jv": "Javanese",
        "ms": "Malay",
        "tl": "Tagalog",
        "ml": "Malayalam",
        "ta": "Tamil",
        "te": "Telugu",
        "sw": "Swahili",
        "yo": "Yoruba",
        "ka": "Georgian",
        "th": "Thai",
        "vi": "Vietnamese",
        "eu": "Basque",
    }.get(language, language)


def build_artifacts_dir(language: str, model_name: str) -> str:
    """Return a standalone XTREME artifact directory name."""
    safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_name)
    return f"xtreme_{language}_{safe_model}_{job_id}"


# =====================================================================
# Prompt building
# =====================================================================

SYSTEM_TEMPLATE = (
    "You are a Named Entity Recognition (NER) annotator for the {language} language.\n"
    "- Input: a single {language} sentence (do not translate).\n"
    "- Output: only a single, valid JSON object with only three arrays: `PER`, `ORG`, `LOC`.\n"
    "- Do not output any extra text, explanations, or markdown."
    "- Find entities of mentioned categories only (PER- person, ORG- organization, LOC- location).\n"
    "- JSON must be parseable by json.loads.\n"
    "- Extract only entities that appear verbatim in the input sentence (no hallucinations).\n"
    "- Keep entity surface forms exactly as they appear; do not normalize or translate."
)


def load_gemma_system_template(
    language: str, system_prompt_choice: int, use_generic_template=False
) -> str:
    if use_generic_template:
        template_path = os.path.join(
            serve_vllm_dir, "assets/prompts_in_all_languages/Template_system_prompt.json"
        )
    else:
        template_path = os.path.join(
            serve_vllm_dir,
            f"assets/prompts_in_all_languages/{full_lang_name(language)}_system_prompt.json",
        )

    with open(template_path, encoding="utf-8") as f:
        data = json.load(f)

    if str(system_prompt_choice) not in data:
        raise ValueError(f"No system prompt found for choice: {system_prompt_choice}")
    else:
        prompt = (
            data[str(system_prompt_choice)]
            if isinstance(data[str(system_prompt_choice)], str)
            else "\n".join(data[str(system_prompt_choice)])
        )

    if use_generic_template:
        prompt = prompt.replace("{language}", full_lang_name(language))

    return prompt


def build_system_msg(language: str) -> dict:
    return {"role": "system", "content": SYSTEM_TEMPLATE.format(language=full_lang_name(language))}


def load_few_shots(language: str):
    with open(FEW_SHOTS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if language not in data:
        raise ValueError(f"No few-shot examples found for language: {language}")
    return data[language]


def make_messages_for(sentence: str, language: str, examples_for_lang: list):
    system_msg = build_system_msg(language)
    return [system_msg] + examples_for_lang + [{"role": "user", "content": f"Sentence: {sentence}"}]


def build_gollie_prompt(sentence: str, language: str, use_generic_template=False) -> str:
    if language in LANG2HEADER and not use_generic_template:
        header = LANG2HEADER[language]
    else:
        template_header = ENGLISH_HEADER
        header = template_header.replace("English language", f"{full_lang_name(language)} language")

    text_literal = json.dumps(sentence, ensure_ascii=False)
    return (
        header
        + f"\ntext = {text_literal}\n# Annotate entities in the {full_lang_name(language)} language.\nresult = [\n"
    )


def build_gemma_messages(
    sentence: str,
    language: str,
    system_prompt_choice: int,
    examples_for_lang: list,
    use_generic_template=False,
    prompt_config: EvaluatorPromptConfig | None = None,
) -> list:
    sys_msg = load_gemma_system_template(
        language=language,
        system_prompt_choice=system_prompt_choice,
        use_generic_template=use_generic_template,
    )

    messages = [{"role": "system", "content": sys_msg}]

    pairs_for_choice = {
        1: 0,
        2: 1,
        3: 0,
        4: 1,
        5: 2,
        6: 3,
        7: 0,
        8: 0,
    }
    n_pairs = pairs_for_choice.get(system_prompt_choice, 0)

    if n_pairs > 0:
        for i in range(min(n_pairs * 2, len(examples_for_lang))):
            messages.append(examples_for_lang[i])

    config = prompt_config or current_prompt_config(system_prompt_choice)
    return config.build_messages(
        task="ner_xtreme",
        current_messages=messages,
        user_message=sentence,
        language_code=language,
        language_name=full_lang_name(language),
    )


def build_independent_prompt_messages(
    sentence: str,
    language: str,
    prompt_config: EvaluatorPromptConfig,
) -> list[dict[str, object]]:
    """Render an independent XTREME prompt without loading legacy assets.

    Args:
        sentence: Current NER input sentence.
        language: XTREME language code.
        prompt_config: Independent evaluator prompting configuration.

    Returns:
        OpenAI-compatible messages rendered from configured strategy assets.
    """
    assert not prompt_config.requires_current_prompt, (
        f"{prompt_config.strategy_name} prompting requires current messages"
    )
    return prompt_config.build_messages(
        task="ner_xtreme",
        current_messages=None,
        user_message=sentence,
        language_code=language,
        language_name=full_lang_name(language),
    )


def save_messages_to_file(messages_list, out_dir, model_name, language):
    """Persist sample messages for debugging a standalone XTREME run."""
    messages_dir = os.path.join(out_dir, "messages")
    os.makedirs(messages_dir, exist_ok=True)
    messages_path = os.path.join(
        messages_dir, f"{model_name.replace('/', '')}_messages_{language}.json"
    )
    with open(messages_path, "w", encoding="utf-8") as f:
        json.dump(messages_list, f, indent=2, ensure_ascii=False)
    return messages_path


def create_sample_prompt(
    model_name: str,
    language: str,
    system_prompt_choice: int | None = None,
    use_generic_template: bool = False,
    prompt_config: EvaluatorPromptConfig | None = None,
) -> dict[str, Any]:
    """Build the persisted sample prompt for one XTREME evaluator run.

    Args:
        model_name: Served model identifier.
        language: XTREME language code.
        system_prompt_choice: Optional legacy numeric prompt selection.
        use_generic_template: Whether legacy prompting uses the generic template.
        prompt_config: Optional evaluator prompting strategy configuration.

    Returns:
        Serializable prompt metadata and rendered messages or completion text.
    """
    sample_sentence = "John Smith from Microsoft visited Berlin last week."
    is_independent_prompt = (
        prompt_config is not None and not prompt_config.requires_current_prompt
    )

    if is_independent_prompt:
        assert prompt_config is not None
        messages = build_independent_prompt_messages(sample_sentence, language, prompt_config)
    elif uses_system_prompt_template(model_name) and system_prompt_choice is not None:
        few_shots = load_few_shots(language)
        messages = build_gemma_messages(
            sample_sentence,
            language,
            system_prompt_choice,
            few_shots,
            use_generic_template=use_generic_template,
            prompt_config=prompt_config,
        )

    if is_independent_prompt or (
        uses_system_prompt_template(model_name) and system_prompt_choice is not None
    ):
        return {
            "prompt_type": "gemma_chat",
            "messages": messages,
            "system_prompt_choice": system_prompt_choice,
            "use_generic_template": use_generic_template,
            "prompting_strategy": (
                prompt_config.strategy_name if prompt_config else "current"
            ),
            "prompt_style": (
                prompt_config.prompt_style if prompt_config else str(system_prompt_choice)
            ),
        }
    else:
        prompt = build_gollie_prompt(
            sample_sentence, language, use_generic_template=use_generic_template
        )
        return {
            "prompt_type": "gollie_completion",
            "prompt": prompt,
            "use_generic_template": use_generic_template,
        }


# =====================================================================
# Response parsing
# =====================================================================


def parse_response_json_like(response_text: str) -> dict:
    cleaned = re.sub(r"^\s*\d+\s*=\s*", "", response_text, flags=re.MULTILINE)
    cleaned = cleaned.strip().strip("'\"")

    start = cleaned.find("{")
    if start < 0:
        return {}
    depth = 0
    end_idx = None
    for i, ch in enumerate(cleaned[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break

    if end_idx is not None:
        block = cleaned[start : end_idx + 1]
    else:
        block = cleaned[start:] + "}" * depth

    block = re.sub(r",\s*}", "}", block)
    block = block.replace("'", '"')

    parsed = {}
    for loader in (json.loads, lambda s: ast.literal_eval(s)):
        try:
            parsed = loader(block)
            if isinstance(parsed, dict):
                break
        except Exception:
            continue

    result = {}
    if isinstance(parsed, dict):
        for k, v in parsed.items():
            key = k.strip().upper()
            if isinstance(v, str):
                items = [v.strip()] if v.strip() else []
            elif isinstance(v, (list, tuple)):
                items = [str(x).strip() for x in v if str(x).strip()]
            else:
                items = []
            result[key] = items
    return result


CLASS_PATTERNS = {
    "PER": re.compile(r'PER\s*\(\s*mention\s*=\s*(?P<q>["\'])(?P<val>.+?)\1\s*\)'),
    "ORG": re.compile(r'ORG\s*\(\s*mention\s*=\s*(?P<q>["\'])(?P<val>.+?)\1\s*\)'),
    "LOC": re.compile(r'LOC\s*\(\s*mention\s*=\s*(?P<q>["\'])(?P<val>.+?)\1\s*\)'),
}


def parse_gollie_output_to_entities(text: str) -> dict:
    if "]" in text:
        text = text.split("]", 1)[0]
    out = {"PER": [], "ORG": [], "LOC": []}
    for k, pat in CLASS_PATTERNS.items():
        vals = [m.group("val").strip() for m in pat.finditer(text)]
        seen = set()
        dedup = []
        for v in vals:
            if v not in seen:
                seen.add(v)
                dedup.append(v)
        out[k] = dedup
    return out


def robust_gemma_entity_extraction(text: str) -> dict:
    if "```json" in text:
        json_match = re.search(r"```json\s*\n(.*?)```", text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        else:
            text = re.sub(r"```json\s*\n", "", text, count=1)

    result = parse_response_json_like(text)
    if any(result.get(key, []) for key in ["PER", "ORG", "LOC"]):
        return result

    out = {"PER": [], "ORG": [], "LOC": []}
    for key in ["PER", "ORG", "LOC"]:
        pattern = rf'"{key}"\s*:\s*\[([^\]]*)'
        m = re.search(pattern, text)
        if m:
            items = re.findall(r'"([^"]+)"', m.group(1))
            out[key] = items
    return out


# =====================================================================
# BIO tagging
# =====================================================================


def get_bio_tags_language_aware(sentence, entities, language="en"):
    if language in CHAR_ALIGNED_NER_LANGUAGES:
        chars = list(sentence.replace(" ", ""))
        tags = ["O"] * len(chars)
        for ent_type, mentions in entities.items():
            for mention in mentions:
                mention_clean = mention.replace(" ", "")
                mention_chars = list(mention_clean)
                for i in range(len(chars) - len(mention_chars) + 1):
                    if chars[i : i + len(mention_chars)] == mention_chars:
                        if all(tags[i + j] == "O" for j in range(len(mention_chars))):
                            tags[i] = "B-" + ent_type
                            for j in range(1, len(mention_chars)):
                                tags[i + j] = "I-" + ent_type
                        break
        return chars, tags
    else:
        tokens = sentence.split()
        tags = ["O"] * len(tokens)
        for ent_type, mentions in entities.items():
            for mention in mentions:
                mention_tokens = mention.split()
                for i in range(len(tokens) - len(mention_tokens) + 1):
                    if tokens[i : i + len(mention_tokens)] == mention_tokens:
                        if all(tags[i + j] == "O" for j in range(len(mention_tokens))):
                            tags[i] = "B-" + ent_type
                            for j in range(1, len(mention_tokens)):
                                tags[i + j] = "I-" + ent_type
                        break
        return tokens, tags


def get_bio_tags(sentence, entities):
    return get_bio_tags_language_aware(sentence, entities, "en")


# =====================================================================
# Serialization helper
# =====================================================================


def numpy_serializer(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Type {obj.__class__.__name__} not serializable")


def parse_metrics_timestamps(values: pd.Series) -> pd.Series:
    """Parse scraper timestamps with mixed ISO second and microsecond precision."""
    return pd.to_datetime(values, format="ISO8601", errors="coerce")


# =====================================================================
# Telemetry: energy & vLLM metrics scraping
# =====================================================================


def read_energy_joules() -> float:
    """Read DCGM energy metric; returns joules (DCGM exposes millijoules)."""
    try:
        return read_selected_energy_joules(
            energy_url=ENERGY_URL,
            request_get=requests.get,
            timeout=1.0,
        )
    except TelemetryCollectionError:
        raise
    except Exception:
        if fail_fast_enabled():
            raise
        return 0.0


def read_vllm_metrics() -> dict:
    _keys = [
        "prompt_tokens_total",
        "generation_tokens_total",
        "e2e_latency_sum",
        "e2e_latency_count",
        "time_to_first_sum",
        "time_to_first_count",
        "request_time_per_output_token_sum",
        "request_time_per_output_token_count",
        "request_prefill_time_sum",
        "request_prefill_time_count",
        "request_inference_time_sum",
        "request_inference_time_count",
        "request_decode_time_sum",
        "request_decode_time_count",
    ]
    try:
        response = requests.get(METRICS_VLLM_URL)
        response.raise_for_status()
        text = response.text
        m = {k: None for k in _keys}

        _name_map = {
            "vllm:prompt_tokens_total": "prompt_tokens_total",
            "vllm:generation_tokens_total": "generation_tokens_total",
            "vllm:e2e_request_latency_seconds_count": "e2e_latency_count",
            "vllm:time_to_first_token_seconds_sum": "time_to_first_sum",
            "vllm:time_to_first_token_seconds_count": "time_to_first_count",
            "vllm:request_time_per_output_token_seconds_sum": (
                "request_time_per_output_token_sum"
            ),
            "vllm:request_time_per_output_token_seconds_count": (
                "request_time_per_output_token_count"
            ),
            "vllm:request_prefill_time_seconds_sum": "request_prefill_time_sum",
            "vllm:request_prefill_time_seconds_count": "request_prefill_time_count",
            "vllm:request_inference_time_seconds_sum": "request_inference_time_sum",
            "vllm:request_inference_time_seconds_count": "request_inference_time_count",
            "vllm:request_decode_time_seconds_sum": "request_decode_time_sum",
            "vllm:request_decode_time_seconds_count": "request_decode_time_count",
        }

        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            raw_name, raw_val = parts[0], parts[1]
            name = raw_name.split("{", 1)[0]
            try:
                val = float(raw_val)
            except ValueError:
                continue

            # e2e_latency_sum uses startswith (handles bucket labels)
            if name.startswith("vllm:e2e_request_latency_seconds_sum"):
                m["e2e_latency_sum"] = val
            elif name in _name_map:
                m[_name_map[name]] = val

        missing = tuple(k for k, v in m.items() if v is None)
        if missing:
            raise TelemetryCollectionError(
                "required vLLM metrics missing from scrape: " + ", ".join(missing)
            )
        return m
    except TelemetryCollectionError:
        raise
    except Exception as exc:
        raise TelemetryCollectionError(f"failed to read vLLM metrics: {exc}") from exc


def analyze_metrics_csv(t0_epoch, t1_epoch, prefill_wall_s, prompt_t, gen_t):
    """Analyze metrics CSV file using wall-clock epoch timestamps."""
    csv_path = os.environ.get("METRICS_CSV")
    if not csv_path or not os.path.exists(csv_path):
        print(f"Metrics CSV file not found: {csv_path}")
        return None

    try:
        df = aggregate_gpu_metrics_by_timestamp(read_gpu_metrics_long_csv(csv_path))
        if df.empty:
            raise RuntimeError(f"metrics CSV has no samples: {csv_path}")
        df["datetime"] = parse_metrics_timestamps(df["timestamp"]).dt.tz_localize(
            "Europe/Berlin", ambiguous="infer", nonexistent="shift_forward"
        )
        df = df.dropna(subset=["datetime"]).reset_index(drop=True)
        if df.empty:
            raise RuntimeError(f"metrics CSV has no parseable timestamps: {csv_path}")

        print("CSV range:", df["datetime"].min(), "→", df["datetime"].max())

        t0_dt = pd.to_datetime(t0_epoch, unit="s", utc=True).tz_convert("Europe/Berlin")
        t1_dt = pd.to_datetime(t1_epoch, unit="s", utc=True).tz_convert("Europe/Berlin")
        print("t1_epoch:", t1_dt)
        print("t0_epoch:", t0_dt)
        print("prefill_wall_s:", prefill_wall_s)

        prefill_end_epoch = t0_epoch + max(prefill_wall_s, 0.0)
        prefill_end_dt = pd.to_datetime(prefill_end_epoch, unit="s", utc=True).tz_convert(
            "Europe/Berlin"
        )
        print("prefill_end_epoch", prefill_end_dt)

        print(len(df), "rows in CSV")
        t0_idx = (df["datetime"] - t0_dt).abs().idxmin()
        print("t0 idx ", t0_idx)
        pref_nearest_idx = (df["datetime"] - prefill_end_dt).abs().idxmin()
        print("nearest prefill end idx ", pref_nearest_idx)
        t1_idx = (df["datetime"] - t1_dt).abs().idxmin()
        print("t1 idx ", t1_idx)

        t0_energy = float(df.at[t0_idx, "energy_consumption"])
        print("energy t0", t0_energy)
        prefill_end_energy = float(df.at[pref_nearest_idx, "energy_consumption"])
        print("energy prefill end", prefill_end_energy)
        t1_energy = float(df.at[t1_idx, "energy_consumption"])
        print("energy t1", t1_energy)

        prefill_energy_joules = (prefill_end_energy - t0_energy) / 1000.0
        generation_energy_joules = (t1_energy - prefill_end_energy) / 1000.0
        prefill_energy_per_token = prefill_energy_joules / max(prompt_t, 1)
        generation_energy_per_token = generation_energy_joules / max(gen_t, 1)

        result = {
            "csv_prefill_energy_j": prefill_energy_joules,
            "csv_generation_energy_j": generation_energy_joules,
            "csv_prefill_energy_per_token_j": prefill_energy_per_token,
            "csv_generation_energy_per_token_j": generation_energy_per_token,
            "csv_total_energy_j": prefill_energy_joules + generation_energy_joules,
        }

        if "gpu_util" in df.columns or "power_usage" in df.columns:
            mask_prefill = (df["datetime"] >= t0_dt) & (df["datetime"] <= prefill_end_dt)
            mask_gen = (df["datetime"] >= prefill_end_dt) & (df["datetime"] <= t1_dt)
            prefill_df = df.loc[mask_prefill]
            gen_df = df.loc[mask_gen]

            if "gpu_util" in df.columns:
                mean_val = prefill_df["gpu_util"].mean()
                if pd.notna(mean_val):
                    result["csv_prefill_avg_gpu_util"] = float(mean_val)
                result["csv_generation_avg_gpu_util"] = float(gen_df["gpu_util"].mean())
                result["gpu_util_avg_overall"] = float(
                    df.loc[(df["datetime"] >= t0_dt) & (df["datetime"] <= t1_dt)]["gpu_util"].mean()
                )
            if "power_usage" in df.columns:
                mean_val_pw = prefill_df["power_usage"].mean()
                if pd.notna(mean_val_pw):
                    result["csv_prefill_avg_power_w"] = float(mean_val_pw)
                result["csv_generation_avg_power_w"] = float(gen_df["power_usage"].mean())
                result["power_draw_avg_overall"] = float(
                    df.loc[(df["datetime"] >= t0_dt) & (df["datetime"] <= t1_dt)][
                        "power_usage"
                    ].mean()
                )

        validate_request_group_energy_consistency(
            prompt_tokens=float(prompt_t),
            generation_tokens=float(gen_t),
            latency_s=max(float(t1_epoch) - float(t0_epoch), 0.0),
            csv_total_energy_j=float(result["csv_total_energy_j"]),
            gpu_util_avg_overall=result.get("gpu_util_avg_overall"),
            config=TelemetryValidationConfig.from_env(),
        )
        return result
    except TelemetryValidationError:
        raise
    except Exception as e:
        print(f"Error analyzing metrics CSV: {e}")
        if fail_fast_enabled():
            raise
        return None


def compute_energy_corrected(
    csv_path: str,
    util_col: str = "gpu_util",
    energy_col: str = "energy_consumption",
    timestamp_col: str = "timestamp",
    util_threshold: float = 0.0,
    energy_in_mJ: bool = True,
    start_timestamp: str | None = None,
    end_timestamp: str | None = None,
    config: TelemetryValidationConfig | None = None,
) -> dict[str, Any]:
    """
    Compute energy between the FIRST and LAST non-zero GPU-util samples.
    Optionally filters rows to those between start_timestamp and end_timestamp.

    Returns ``{"ok": False, "reason": ...}`` for a missing/unreadable CSV or an
    empty/idle window. On success the result also carries the edge-sampling
    audit fields ``active_span_s``, ``missed_start_s``, ``missed_end_s`` and
    ``edge_uncertainty`` (see ``ActiveWindowSampling``).

    ``config`` overrides the validation thresholds, which otherwise come from the
    environment (``TelemetryValidationConfig.from_env``); the anomaly analysis uses it
    to recompute the edge audit of legacy runs without the edge gate.

    Raises:
        TelemetryValidationError: The cumulative counter decreased or froze, the
            window has a single active sample or zero energy, or its unsampled
            edges exceed ``max_edge_uncertainty_fraction``
            (``docs/corrected_energy_edge_sampling.md``).
    """
    if not csv_path or not os.path.isfile(csv_path):
        return {"ok": False, "reason": f"CSV missing: {csv_path}"}

    try:
        long_df = read_gpu_metrics_long_csv(csv_path)
        df = aggregate_gpu_metrics_by_timestamp(long_df)
    except Exception as e:
        return {"ok": False, "reason": f"Failed to read CSV: {e}"}

    if timestamp_col not in df or util_col not in df or energy_col not in df:
        return {
            "ok": False,
            "reason": f"CSV lacks required columns: {timestamp_col}, {util_col}, {energy_col}",
        }

    df[timestamp_col] = parse_metrics_timestamps(df[timestamp_col])
    long_df = long_df.copy()
    long_df[timestamp_col] = parse_metrics_timestamps(long_df[timestamp_col])
    df = (
        df.dropna(subset=[timestamp_col, util_col, energy_col])
        .sort_values(timestamp_col, kind="mergesort")
        .reset_index(drop=True)
    )
    long_df = (
        long_df.dropna(subset=[timestamp_col, util_col, energy_col])
        .sort_values([timestamp_col, "uuid"], kind="mergesort")
        .reset_index(drop=True)
    )
    telemetry_config = config or TelemetryValidationConfig.from_env()

    # Requested window bounds; None means the CSV itself bounds that side.
    start_dt: pd.Timestamp | None = None
    end_dt: pd.Timestamp | None = None
    if start_timestamp:
        try:
            start_dt = pd.to_datetime(start_timestamp, format="ISO8601")
            df = df[df[timestamp_col] >= start_dt].reset_index(drop=True)
            long_df = long_df[long_df[timestamp_col] >= start_dt].reset_index(drop=True)
        except Exception as e:
            return {"ok": False, "reason": f"Invalid start_timestamp format: {e}"}
    if end_timestamp:
        try:
            end_dt = pd.to_datetime(end_timestamp, format="ISO8601")
            df = df[df[timestamp_col] <= end_dt].reset_index(drop=True)
            long_df = long_df[long_df[timestamp_col] <= end_dt].reset_index(drop=True)
        except Exception as e:
            return {"ok": False, "reason": f"Invalid end_timestamp format: {e}"}

    if df.empty:
        return {"ok": False, "reason": "No valid rows after filtering."}

    util = df[util_col].to_numpy()
    active_idx = np.nonzero(util > util_threshold)[0]

    if active_idx.size == 0:
        return {"ok": False, "reason": "GPU util never > 0."}

    start_idx = int(active_idx[0])
    end_idx = int(active_idx[-1])

    _validate_corrected_energy_window(
        df=df.loc[start_idx:].reset_index(drop=True),
        timestamp_col=timestamp_col,
        energy_col=energy_col,
        power_col="power_usage",
        config=telemetry_config,
    )

    e0 = float(df.at[start_idx, energy_col])
    e1 = float(df.at[end_idx, energy_col])

    if energy_in_mJ:
        e0 /= 1000.0
        e1 /= 1000.0

    energy_corrected = max(e1 - e0, 0.0)

    # Reject windows whose samples do not resolve the active period's edges,
    # then windows whose counter did not advance.
    sampling = ActiveWindowSampling.from_timestamps(
        timestamps=df[timestamp_col].tolist(),
        start_idx=start_idx,
        end_idx=end_idx,
        n_active=int(active_idx.size),
        window_start=start_dt,
        window_end=end_dt,
    )
    validate_active_window_sampling(sampling=sampling, config=telemetry_config)
    validate_corrected_energy_positive(
        energy_j=energy_corrected,
        sampling=sampling,
        config=telemetry_config,
    )

    t_start = pd.to_datetime(df.at[start_idx, timestamp_col])
    t_end = pd.to_datetime(df.at[end_idx, timestamp_col])
    latency_s = max((t_end - t_start).total_seconds(), 0.0)
    per_gpu_metrics = per_gpu_corrected_metrics(
        df=long_df,
        start_timestamp=t_start,
        end_timestamp=t_end,
        timestamp_col=timestamp_col,
        util_col=util_col,
        energy_col=energy_col,
        util_threshold=util_threshold,
        energy_in_mj=energy_in_mJ,
        config=telemetry_config,
    )
    per_gpu_energy = sum(metric["energy_corrected_j"] for metric in per_gpu_metrics)
    assert math.isclose(per_gpu_energy, energy_corrected, rel_tol=1e-9, abs_tol=1e-9), (
        "per-GPU corrected energy sum does not match aggregate corrected energy: "
        f"{per_gpu_energy} != {energy_corrected}"
    )

    return {
        "ok": True,
        "energy_corrected": energy_corrected,
        "latency_corrected": latency_s,
        "t_start": t_start.isoformat(),
        "t_end": t_end.isoformat(),
        "start_util": float(df.at[start_idx, util_col]),
        "end_util": float(df.at[end_idx, util_col]),
        "n_rows": int(len(df)),
        "n_active": int(active_idx.size),
        **sampling.to_json(),
        "per_gpu_metrics": per_gpu_metrics,
    }


def raise_corrected_energy_unavailable(result: Mapping[str, Any], *, context: str) -> NoReturn:
    """Fail the repetition with the reason corrected energy could not be computed.

    Without this, a ``{"ok": False, "reason": ...}`` result only surfaced later
    as a generic missing-``energy_corrected`` quality-check failure, hiding
    whether the CSV was missing, empty, or never showed GPU activity.

    Args:
        result: Non-ok ``compute_energy_corrected`` result.
        context: Which window was being measured, for the error message.

    Raises:
        TelemetryValidationError: Always.
    """
    assert not result.get("ok"), "raise_corrected_energy_unavailable needs a non-ok result"
    reason = result.get("reason", "unknown corrected-energy failure")
    raise TelemetryValidationError(f"corrected energy unavailable for {context}: {reason}")


def per_gpu_corrected_metrics(
    *,
    df: pd.DataFrame,
    start_timestamp: pd.Timestamp,
    end_timestamp: pd.Timestamp,
    timestamp_col: str,
    util_col: str,
    energy_col: str,
    util_threshold: float,
    energy_in_mj: bool,
    config: TelemetryValidationConfig,
) -> list[dict[str, Any]]:
    """Return per-GPU telemetry summaries over the corrected-energy window.

    Args:
        df: Long per-GPU telemetry frame after global time filtering.
        start_timestamp: Aggregate active-window start timestamp.
        end_timestamp: Aggregate active-window end timestamp.
        timestamp_col: Timestamp column name.
        util_col: GPU utilization column name.
        energy_col: Cumulative energy column name.
        util_threshold: Activity threshold used by the aggregate window.
        energy_in_mj: Whether the cumulative energy counter is stored in mJ.
        config: Telemetry validation thresholds.

    Returns:
        Per-GPU JSON-ready telemetry breakdowns.
    """
    if df.empty:
        return []
    numeric_columns = (
        util_col,
        "fb_used",
        "fb_free",
        "temperature",
        "power_usage",
        energy_col,
    )
    df = df.copy()
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    window_df = df[(df[timestamp_col] >= start_timestamp) & (df[timestamp_col] <= end_timestamp)]
    if window_df.empty:
        return []
    raw_breakdowns = tuple(
        per_gpu_corrected_metric(
            gpu_frame=gpu_frame,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            timestamp_col=timestamp_col,
            util_col=util_col,
            energy_col=energy_col,
            util_threshold=util_threshold,
            energy_in_mj=energy_in_mj,
            config=config,
        )
        for _, gpu_frame in window_df.groupby("uuid", sort=False, dropna=False)
    )
    total_energy = sum(metric["energy_corrected_j"] for metric in raw_breakdowns)
    return [
        {
            **metric,
            "energy_corrected_share": (
                metric["energy_corrected_j"] / total_energy if total_energy > 0.0 else 0.0
            ),
        }
        for metric in raw_breakdowns
    ]


def per_gpu_corrected_metric(
    *,
    gpu_frame: pd.DataFrame,
    start_timestamp: pd.Timestamp,
    end_timestamp: pd.Timestamp,
    timestamp_col: str,
    util_col: str,
    energy_col: str,
    util_threshold: float,
    energy_in_mj: bool,
    config: TelemetryValidationConfig,
) -> dict[str, Any]:
    """Return one GPU's telemetry summary over the corrected-energy window."""
    assert not gpu_frame.empty, "gpu_frame must not be empty"
    _validate_corrected_energy_window(
        df=gpu_frame.reset_index(drop=True),
        timestamp_col=timestamp_col,
        energy_col=energy_col,
        power_col="power_usage",
        config=config,
    )
    start_rows = gpu_frame[gpu_frame[timestamp_col] == start_timestamp]
    end_rows = gpu_frame[gpu_frame[timestamp_col] == end_timestamp]
    assert not start_rows.empty, "per-GPU window lacks start energy sample"
    assert not end_rows.empty, "per-GPU window lacks end energy sample"
    first = gpu_frame.iloc[0]
    e0 = float(start_rows.iloc[0][energy_col])
    e1 = float(end_rows.iloc[-1][energy_col])
    if energy_in_mj:
        e0 /= 1000.0
        e1 /= 1000.0
    energy_corrected = e1 - e0
    active_rows = gpu_frame[gpu_frame[util_col] > util_threshold]
    return {
        "gpu": str(first.get("gpu", "")),
        "uuid": str(first.get("uuid", "")),
        "pci_bus_id": str(first.get("pci_bus_id", "")),
        "device": str(first.get("device", "")),
        "energy_corrected_j": energy_corrected,
        "avg_power_w": float(gpu_frame["power_usage"].mean()),
        "avg_gpu_util": float(gpu_frame[util_col].mean()),
        "max_temperature_c": float(gpu_frame["temperature"].max()),
        "avg_fb_used_mb": float(gpu_frame["fb_used"].mean()),
        "avg_fb_free_mb": float(gpu_frame["fb_free"].mean()),
        "n_rows": int(len(gpu_frame)),
        "n_active": int(len(active_rows)),
        "t_start": start_timestamp.isoformat(),
        "t_end": end_timestamp.isoformat(),
    }


def _validate_corrected_energy_window(
    *,
    df: pd.DataFrame,
    timestamp_col: str,
    energy_col: str,
    power_col: str,
    config: TelemetryValidationConfig,
) -> None:
    """Reject a corrected-energy window with invalid cumulative telemetry."""
    if power_col not in df.columns:
        return

    samples = tuple(
        GpuTelemetrySample(
            timestamp=pd.to_datetime(row[timestamp_col]).to_pydatetime(),
            gpu_util=float(row["gpu_util"]) if "gpu_util" in df.columns else None,
            power_usage=float(row[power_col]) if pd.notna(row[power_col]) else None,
            energy_consumption=float(row[energy_col]) if pd.notna(row[energy_col]) else None,
        )
        for _, row in df.iterrows()
    )
    try:
        validate_energy_window(samples=samples, config=config)
    except TelemetryValidationError as exc:
        raise TelemetryValidationError(
            f"invalid corrected-energy window: {exc}"
        ) from exc
