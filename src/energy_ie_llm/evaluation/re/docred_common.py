"""DocRED loading, gold triples and RE scoring shared by the RE evaluators and ``rescore-redocred``.

These helpers were copy-pasted across the three ``re_lang_eval_*`` evaluators;
they live here once so that the evaluators and the offline Re-DocRED transfer
score with exactly the same code. Behaviour is unchanged: every function is the
evaluators' own, moved verbatim (the shared ``compute_re_metrics`` keeps the
base evaluator's ``zip(strict=True)``; the guided copy used ``strict=False``
with lists that are always appended in pairs).

Scoring is string level: a triple is ``(head, relation, tail)`` with the
canonical (first-mention) entity names and the ``rel_info`` relation text,
lower-cased and whitespace-collapsed by :func:`normalise_text`.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable

from huggingface_hub import hf_hub_download

# Map CLI split name → HuggingFace DocRED file name
DOCRED_SPLIT_FILES = {
    "train": "data/train_annotated.json.gz",
    "train_annotated": "data/train_annotated.json.gz",
    "validation": "data/dev.json.gz",
    "dev": "data/dev.json.gz",  # alias
    "test": "data/test.json.gz",
}

DOCRED_REPO_ID = "thunlp/docred"
REL_INFO_FILE = "data/rel_info.json.gz"

# Maximum document word count before truncation.
# DocRED averages ~200 words; truncating to 220 keeps 90 %+ of documents intact
# while protecting the 1024-token context budget.
MAX_DOC_WORDS = 220

Triple = tuple[str, str, str]


# =====================================================================
# DocRED Dataset Loading
# =====================================================================


def build_valid_relations_str(rel_info: dict) -> str:
    """Return a comma-separated string of all DocRED relation names.

    Relations are sorted alphabetically so the injected list is deterministic
    regardless of dict insertion order.
    """
    return ", ".join(sorted(rel_info.values()))


def hf_download(filename: str) -> str:
    """Download a DocRED file from HuggingFace (uses local cache if present)."""
    return hf_hub_download(repo_id=DOCRED_REPO_ID, filename=filename, repo_type="dataset")


def load_rel_info() -> dict:
    """Return {Wikidata_PID: relation_text} mapping (96 entries)."""
    path = hf_download(REL_INFO_FILE)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_docred_split(split: str) -> list:
    """Load a DocRED split.  Returns list of document dicts.

    Each document has:
      - 'sents': list of sentences, each a list of word strings
      - 'vertexSet': list of entity clusters (each cluster is a list of mention dicts)
      - 'labels': list of {h, t, r} dicts (h/t = entity indices, r = Wikidata PID)
                  NB: 'labels' may be absent or empty for the test split.
      - 'title': string
    """
    fname = DOCRED_SPLIT_FILES.get(split)
    if fname is None:
        raise ValueError(f"Unknown split '{split}'. Choose from: {list(DOCRED_SPLIT_FILES)}")
    path = hf_download(fname)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


# =====================================================================
# DocRED Example Utilities
# =====================================================================


def build_doc_text(doc: dict, max_words: int = MAX_DOC_WORDS) -> str:
    """Concatenate all sentences into a single space-separated string.

    Truncates to *max_words* words to stay within the context budget.
    Truncation happens at the sentence boundary just before the limit.
    """
    words_so_far = 0
    kept_sentences = []
    for sent in doc["sents"]:
        if words_so_far + len(sent) > max_words:
            break
        kept_sentences.append(sent)
        words_so_far += len(sent)
    if not kept_sentences:
        # Fall back: include at least the first sentence (avoids empty prompts)
        kept_sentences = doc["sents"][:1]
    return " ".join(" ".join(s) for s in kept_sentences)


def get_entity_canonical_names(doc: dict) -> list:
    """Return the canonical (first-mention) name for each entity cluster."""
    return [cluster[0]["name"] for cluster in doc["vertexSet"]]


def normalise_text(text: str) -> str:
    """Lower-case and collapse whitespace for lenient matching."""
    return " ".join(text.lower().split())


def get_doc_gold_triples(doc: dict, rel_info: dict) -> set:
    """Return gold (head_name, relation_text, tail_name) triples for this document.

    Uses the first mention (index 0) of each entity cluster as the canonical name.
    Returns empty set if the document has no 'labels' key (e.g. test split).
    """
    triples = set()
    for lbl in doc.get("labels", []):
        h_name = doc["vertexSet"][lbl["h"]][0]["name"]
        t_name = doc["vertexSet"][lbl["t"]][0]["name"]
        rel_text = rel_info[lbl["r"]]
        triples.add((normalise_text(h_name), normalise_text(rel_text), normalise_text(t_name)))
    return triples


def training_triples_from_docs(docs: Iterable[dict], rel_info: dict) -> set:
    """Return the union of the gold triples of ``docs`` (the Ign-F1 exclusion set).

    Args:
        docs: Training documents in DocRED format (DocRED ``train_annotated`` or
            Re-DocRED ``train_revised``).
        rel_info: Wikidata PID → relation text mapping.

    Returns:
        Every normalised ``(head, relation, tail)`` triple labelled in ``docs``.
    """
    triples: set = set()
    for doc in docs:
        triples |= get_doc_gold_triples(doc, rel_info)
    return triples


def build_training_triples_set(rel_info: dict) -> set:
    """Build the set of all (head, relation, tail) triples from DocRED train_annotated.

    Used to compute Ign F1: triples in this set are excluded when evaluating
    the validation/test split, following the standard DocRED evaluation protocol.
    """
    return training_triples_from_docs(load_docred_split("train_annotated"), rel_info)


# =====================================================================
# RE Evaluation Metrics
# =====================================================================


def compute_re_metrics(gold_list: list, pred_list: list, training_triples: set = None) -> dict:
    """Compute micro-F1 and Ign F1 over DocRED RE triples.

    Args:
        gold_list: per-document set of (head_norm, relation_norm, tail_norm) gold triples
        pred_list: per-document list of (head_norm, relation_norm, tail_norm) predicted triples
        training_triples: set of all triples from train_annotated (for Ign F1 computation)

    Standard F1:   TP / (TP+FP) and TP / (TP+FN) over all triples
    Ign F1:        same, but triples in training_triples are excluded from
                   both gold and predicted sets before counting (DocRED convention)
    """
    tp = fp = fn = 0
    tp_ign = fp_ign = fn_ign = 0

    for gold_set, pred_items in zip(gold_list, pred_list, strict=True):
        pred_set = set(pred_items)

        # Standard micro-F1
        for p in pred_set:
            if p in gold_set:
                tp += 1
            else:
                fp += 1
        for g in gold_set:
            if g not in pred_set:
                fn += 1

        # Ign F1 (exclude training-set triples)
        if training_triples is not None:
            gold_ign = gold_set - training_triples
            pred_ign = pred_set - training_triples
            for p in pred_ign:
                if p in gold_ign:
                    tp_ign += 1
                else:
                    fp_ign += 1
            for g in gold_ign:
                if g not in pred_ign:
                    fn_ign += 1

    def _f1(tp_val, fp_val, fn_val):
        prec = tp_val / (tp_val + fp_val) if (tp_val + fp_val) > 0 else 0.0
        rec = tp_val / (tp_val + fn_val) if (tp_val + fn_val) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    prec, rec, f1 = _f1(tp, fp, fn)
    prec_ign, rec_ign, f1_ign = _f1(tp_ign, fp_ign, fn_ign)

    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "ign_precision": prec_ign,
        "ign_recall": rec_ign,
        "ign_f1": f1_ign,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_gold": tp + fn,
        "total_pred": tp + fp,
        "tp_ign": tp_ign,
        "total_gold_ign": tp_ign + fn_ign,
        "total_pred_ign": tp_ign + fp_ign,
    }
