"""Task layouts: where a task's responses and stored metrics live, and how one test unit is scored."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from energy_ie_llm.analysis.bootstrap.schema import PromptFile, StoredStratum, UnitCounts

PROMPT_FILE_PATTERN = r"prompt(?P<style>[^_]+_v\d+)(?P<suffix>_[a-z]+)?\.json"


class TaskLayout(ABC):
    """Interface describing one task's artifact layout and per-unit scoring."""

    @abstractmethod
    def strata(self, artifacts_dir: Path) -> tuple[str, ...]:
        """Return the strata (languages) of a run, sorted."""

    @abstractmethod
    def stratum_dir(self, artifacts_dir: Path, stratum: str) -> Path:
        """Return the directory holding the stratum's response files."""

    @abstractmethod
    def response_prefix(self, stratum: str) -> str:
        """Return the response file name prefix before ``prompt<style>``."""

    @abstractmethod
    def stored_stratum(self, artifacts_dir: Path, stratum: str, prompt: PromptFile) -> StoredStratum:
        """Return the pipeline-stored F1 and corrected energy of one stratum and prompt file."""

    @abstractmethod
    def unit_counts(self, rows: list[dict[str, Any]]) -> UnitCounts:
        """Return per-unit (TP, PRED, GOLD) counts in a canonical unit order."""

    def stratum_rows(self, rows: list[dict[str, Any]], stratum: str) -> list[dict[str, Any]]:
        """Return the rows of one stratum from a loaded response file.

        Layouts whose strata live in separate files keep every row; a layout
        that stores several strata in one file selects its stratum here.
        """
        return rows

    def source_files(self, artifacts_dir: Path) -> list[Path]:
        """Return every file the loaded counts depend on (responses, per-stratum and root metrics)."""
        files = [p.path for stratum in self.strata(artifacts_dir) for p in self.prompt_files(artifacts_dir, stratum)]
        files += self.metric_files(artifacts_dir)
        return sorted(files)

    @abstractmethod
    def metric_files(self, artifacts_dir: Path) -> list[Path]:
        """Return the stored metric files read for validation and energy."""

    def prompt_files(self, artifacts_dir: Path, stratum: str) -> tuple[PromptFile, ...]:
        """Discover the response files of one stratum, sorted by prompt style."""
        prefix = self.response_prefix(stratum)
        pattern = re.compile(rf"^{re.escape(prefix)}{PROMPT_FILE_PATTERN}$")
        directory = self.stratum_dir(artifacts_dir, stratum)
        files = [
            PromptFile(prompt_style=m["style"], suffix=m["suffix"] or "", path=path)
            for path in sorted(directory.glob(f"{prefix}prompt*.json"))
            if (m := pattern.match(path.name))
        ]
        assert files, f"no response files matching {prefix}prompt* in {directory}"
        assert len({f.prompt_style for f in files}) == len(files), f"duplicate prompt style in {directory}"
        return tuple(sorted(files, key=lambda f: f.prompt_style))


class SingleStratumDocumentLayout(TaskLayout):
    """Document-level task with one stratum (``all``), responses in ``generated_responses/``.

    Units are documents sorted by a unique key; the task's metrics live in
    ``<task>_metrics/<task>_metrics_prompt<style>[_suffix].json`` and the
    corrected energy in the root ``mean_metrics_prompt<style>[_suffix].json``.
    """

    # Task prefix of the metrics directory and file names (``ee`` / ``re``).
    metrics_prefix: str
    # Key of the stored per-prompt F1 in the task metrics file.
    f1_key: str
    # Response-row field that identifies a document uniquely.
    unit_key: str

    @abstractmethod
    def document_counts(self, row: dict[str, Any]) -> tuple[int, int, int]:
        """Return (TP, n_pred, n_gold) of one document with the pipeline's scorer."""

    @abstractmethod
    def unit_identity(self, row: dict[str, Any]) -> str:
        """Return the fingerprinted identity of one document."""

    def strata(self, artifacts_dir: Path) -> tuple[str, ...]:
        """A single stratum."""
        return ("all",)

    def stratum_dir(self, artifacts_dir: Path, stratum: str) -> Path:
        """Responses live in ``generated_responses/``."""
        return artifacts_dir / "generated_responses"

    def response_prefix(self, stratum: str) -> str:
        """``responses_prompt<style>[_suffix].json``."""
        return "responses_"

    def metric_files(self, artifacts_dir: Path) -> list[Path]:
        """``<task>_metrics/*.json`` and the root ``mean_metrics_prompt*.json``."""
        prefix = self.metrics_prefix
        return [*artifacts_dir.glob(f"{prefix}_metrics/{prefix}_metrics_prompt*.json"), *artifacts_dir.glob("mean_metrics_prompt*.json")]

    def stored_stratum(self, artifacts_dir: Path, stratum: str, prompt: PromptFile) -> StoredStratum:
        """Task F1 from ``<task>_metrics/``, corrected energy from the prompt's mean metrics."""
        tag = f"prompt{prompt.prompt_style}{prompt.suffix}.json"
        prefix = self.metrics_prefix
        metrics = json.loads((artifacts_dir / f"{prefix}_metrics" / f"{prefix}_metrics_{tag}").read_text())
        mean_metrics = json.loads((artifacts_dir / f"mean_metrics_{tag}").read_text())
        return StoredStratum(f1=float(metrics[self.f1_key]), energy_corrected=float(mean_metrics["energy_corrected"]))

    def unit_counts(self, rows: list[dict[str, Any]]) -> UnitCounts:
        """Score each document, sorted by its unique key."""
        rows = sorted(rows, key=lambda r: r[self.unit_key])
        keys = [r[self.unit_key] for r in rows]
        assert all(keys), f"empty {self.unit_key} in responses"
        assert len(set(keys)) == len(keys), f"duplicate {self.unit_key}: documents cannot be keyed by it"
        counts = np.array([self._checked_counts(r) for r in rows], dtype=np.int32)
        return UnitCounts(fingerprint=fingerprint([self.unit_identity(r) for r in rows]), counts=counts)

    def _checked_counts(self, row: dict[str, Any]) -> tuple[int, int, int]:
        """Document counts with the TP bound asserted."""
        tp, pred, gold = self.document_counts(row)
        assert tp <= min(pred, gold), f"TP exceeds predictions or gold: {row[self.unit_key]}"
        return tp, pred, gold


class EeLayout(SingleStratumDocumentLayout):
    """RAMS event argument extraction: documents keyed by ``doc_key``, Arg-C F1."""

    metrics_prefix = "ee"
    f1_key = "arg_c_f1"
    unit_key = "doc_key"

    def document_counts(self, row: dict[str, Any]) -> tuple[int, int, int]:
        """(Arg-C TP, n_pred, n_gold) of one document via the pipeline's ``compute_eae_metrics``."""
        from energy_ie_llm.evaluation.ee.ee_lang_eval_mi_gol_all9_semaphore_other_formats import (
            compute_eae_metrics,
        )

        assert isinstance(row["pred_args"], dict), f"pred_args is not a dict: {row['doc_key']}"
        metrics = compute_eae_metrics([row["gold_args"]], [row["pred_args"]])
        return int(metrics["tp_arg_c"]), int(metrics["total_pred"]), int(metrics["total_gold"])

    def unit_identity(self, row: dict[str, Any]) -> str:
        """The ``doc_key``."""
        return row["doc_key"]


class ReLayout(SingleStratumDocumentLayout):
    """DocRED relation extraction: documents keyed by ``title``, plain micro F1 over triples.

    The fingerprint also covers each document's gold triples, so the unit set
    is checked to be the same evaluation split across prompts, repetitions and
    configurations.
    """

    metrics_prefix = "re"
    f1_key = "f1"
    unit_key = "title"

    def document_counts(self, row: dict[str, Any]) -> tuple[int, int, int]:
        """(triple TP, n_pred, n_gold) via the pipeline's ``compute_re_metrics``; triples deduplicated as there."""
        from energy_ie_llm.evaluation.re.docred_common import compute_re_metrics

        gold = {tuple(t) for t in row["gold_triples"]}
        pred = [tuple(t) for t in row["pred_triples"]]
        metrics = compute_re_metrics([gold], [pred])
        return int(metrics["tp"]), int(metrics["total_pred"]), int(metrics["total_gold"])

    def unit_identity(self, row: dict[str, Any]) -> str:
        """Title and sorted gold triples."""
        return f"{row['title']}\x1f{sorted(map(tuple, row['gold_triples']))}"


class BfclLayout(TaskLayout):
    """BFCL function calling: AST categories are the strata of one response file.

    Each item is one unit with TP = correct and PRED = GOLD = 1, so a stratum's
    micro F1 is its accuracy and the macro over strata is ``bfcl_accuracy``
    (the unweighted AST-category mean). Irrelevance is reported apart and is
    not a stratum. Energy is the run's, shared by every stratum.
    """

    metrics_prefix = "bfcl"

    def strata(self, artifacts_dir: Path) -> tuple[str, ...]:
        """AST categories present in the run's stored BFCL metrics, in BFCL order."""
        from energy_ie_llm.evaluation.bfcl.categories import AST_CATEGORY_NAMES

        files = sorted(artifacts_dir.glob("bfcl_metrics/bfcl_metrics_prompt*.json"))
        assert files, f"no bfcl_metrics in {artifacts_dir}"
        present_by_file = {
            tuple(name for name in AST_CATEGORY_NAMES if json.loads(path.read_text()).get(f"bfcl_{name}_total", 0) > 0)
            for path in files
        }
        assert len(present_by_file) == 1, f"BFCL prompt files of {artifacts_dir} cover different categories"
        (present,) = present_by_file
        assert present, f"no AST category in {artifacts_dir}"
        return present

    def stratum_dir(self, artifacts_dir: Path, stratum: str) -> Path:
        """Responses live in ``generated_responses/``."""
        return artifacts_dir / "generated_responses"

    def response_prefix(self, stratum: str) -> str:
        """``responses_prompt<style>[_suffix].json``."""
        return "responses_"

    def metric_files(self, artifacts_dir: Path) -> list[Path]:
        """``bfcl_metrics/*.json`` and the root ``mean_metrics_prompt*.json``."""
        return [*artifacts_dir.glob("bfcl_metrics/bfcl_metrics_prompt*.json"), *artifacts_dir.glob("mean_metrics_prompt*.json")]

    def stored_stratum(self, artifacts_dir: Path, stratum: str, prompt: PromptFile) -> StoredStratum:
        """Category accuracy from ``bfcl_metrics/``, corrected energy from the prompt's mean metrics."""
        tag = f"prompt{prompt.prompt_style}{prompt.suffix}.json"
        metrics = json.loads((artifacts_dir / "bfcl_metrics" / f"bfcl_metrics_{tag}").read_text())
        mean_metrics = json.loads((artifacts_dir / f"mean_metrics_{tag}").read_text())
        return StoredStratum(
            f1=float(metrics[f"bfcl_{stratum}_accuracy"]),
            energy_corrected=float(mean_metrics["energy_corrected"]),
        )

    def stratum_rows(self, rows: list[dict[str, Any]], stratum: str) -> list[dict[str, Any]]:
        """Rows of one BFCL category."""
        own = [row for row in rows if row["category"] == stratum]
        assert own, f"no responses in BFCL category {stratum}"
        return own

    def unit_counts(self, rows: list[dict[str, Any]]) -> UnitCounts:
        """One unit per item, sorted by entry id: (correct, 1, 1)."""
        rows = sorted(rows, key=lambda r: r["id"])
        ids = [r["id"] for r in rows]
        assert len(set(ids)) == len(ids), "duplicate BFCL entry ids in responses"
        counts = np.array([(int(bool(r["correct"])), 1, 1) for r in rows], dtype=np.int32)
        return UnitCounts(fingerprint=fingerprint(ids), counts=counts)


class MultilingualNerLayout(TaskLayout):
    """Per-language NER responses under ``languages/<lang>/``; units are sentences by position.

    Sentences repeat within a language, so units are identified by their file
    position; the fingerprint over (sentence, gold tags) asserts that positions
    align across prompts, repetitions and configurations.
    """

    def strata(self, artifacts_dir: Path) -> tuple[str, ...]:
        """Languages are the subdirectories of ``languages/``."""
        languages = tuple(sorted(p.name for p in (artifacts_dir / "languages").iterdir() if p.is_dir()))
        assert languages, f"no languages in {artifacts_dir}"
        return languages

    def stratum_dir(self, artifacts_dir: Path, stratum: str) -> Path:
        """Per-language directory."""
        return artifacts_dir / "languages" / stratum

    def metric_files(self, artifacts_dir: Path) -> list[Path]:
        """Per-language ``ner_metrics_prompt*.json`` and the root ``mean_metrics_prompt*.json``."""
        return [*artifacts_dir.glob("languages/*/ner_metrics_prompt*.json"), *artifacts_dir.glob("mean_metrics_prompt*.json")]

    def stored_stratum(self, artifacts_dir: Path, stratum: str, prompt: PromptFile) -> StoredStratum:
        """Per-language ``ner_f1`` and ``energy_corrected`` from ``ner_metrics_prompt<style>[_suffix].json``."""
        name = f"ner_metrics_prompt{prompt.prompt_style}{prompt.suffix}.json"
        metrics = json.loads((self.stratum_dir(artifacts_dir, stratum) / name).read_text())
        return StoredStratum(f1=float(metrics["ner_f1"]), energy_corrected=float(metrics["energy_corrected"]))

    def unit_counts(self, rows: list[dict[str, Any]]) -> UnitCounts:
        """Score each sentence with seqeval entity extraction (default, non-strict mode).

        seqeval's corpus micro F1 separates sequences with ``O``, so entities
        never cross sentences and per-sentence counts sum to the corpus counts.
        """
        from seqeval.metrics.sequence_labeling import get_entities

        counts = np.array([self._sentence_counts(get_entities, r) for r in rows], dtype=np.int32)
        identity = [f"{r['sentence']}\x1f{' '.join(r['gold_tags'])}" for r in rows]
        return UnitCounts(fingerprint=fingerprint(identity), counts=counts)

    @staticmethod
    def _sentence_counts(extract: Any, row: dict[str, Any]) -> tuple[int, int, int]:
        """Return (entity TP, n_pred, n_gold) of one sentence."""
        assert len(row["pred_tags"]) == len(row["gold_tags"]), "pred/gold tag length mismatch"
        gold = set(extract(row["gold_tags"]))
        pred = set(extract(row["pred_tags"]))
        return len(gold & pred), len(pred), len(gold)


class XtremeNerLayout(MultilingualNerLayout):
    """XTREME PAN-X (WikiANN): ``languages/<lang>/responses_prompt<style>[_suffix].json``."""

    def response_prefix(self, stratum: str) -> str:
        """Response file prefix."""
        return "responses_"


class MasakhaNerLayout(MultilingualNerLayout):
    """MasakhaNER: ``languages/<lang>/generated_results_<lang>_prompt<style>[_suffix].json``."""

    def response_prefix(self, stratum: str) -> str:
        """Response file prefix includes the language code."""
        return f"generated_results_{stratum}_"


def fingerprint(identities: list[str]) -> str:
    """Stable hash of an ordered list of unit identities."""
    digest = hashlib.sha1()
    for identity in identities:
        digest.update(identity.encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()
