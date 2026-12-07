"""Local MasakhaNER2 dataset loading utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MASAKHANER2_DIR = Path("<DATA_ROOT>/datasets/masakhaner2")

MASAKHANER2_LABEL_NAMES = (
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-DATE",
    "I-DATE",
)

MASAKHANER2_LANGUAGES = frozenset(
    {
        "bam",
        "bbj",
        "ewe",
        "fon",
        "hau",
        "ibo",
        "kin",
        "lug",
        "luo",
        "mos",
        "nya",
        "pcm",
        "sna",
        "swa",
        "tsn",
        "twi",
        "wol",
        "xho",
        "yor",
        "zul",
    }
)

MASAKHANER2_SPLIT_FILES = {
    "train": "train.txt",
    "validation": "dev.txt",
    "dev": "dev.txt",
    "test": "test.txt",
}


class MasakhaNer2DataSource(ABC):
    """Interface for reading local MasakhaNER2 split files."""

    @abstractmethod
    def split_path(self, language: str, split: str) -> Path:
        """Return the local TXT path for one language and split."""


@dataclass(frozen=True)
class LocalMasakhaNer2DataSource(MasakhaNer2DataSource):
    """MasakhaNER2 data source backed by a local directory tree."""

    root: Path

    def split_path(self, language: str, split: str) -> Path:
        """Return the local TXT path for one language and split."""
        assert language in MASAKHANER2_LANGUAGES, f"unsupported MasakhaNER2 language: {language}"
        assert split in MASAKHANER2_SPLIT_FILES, f"unsupported MasakhaNER2 split: {split}"
        path = self.root / language / MASAKHANER2_SPLIT_FILES[split]
        assert path.exists(), (
            f"MasakhaNER2 split is missing: {path}. "
            "Run `download-masakhaner2` before evaluation."
        )
        return path


@dataclass(frozen=True)
class MasakhaNer2Feature:
    """Minimal stand-in for Hugging Face ClassLabel feature metadata."""

    names: tuple[str, ...] = MASAKHANER2_LABEL_NAMES


@dataclass(frozen=True)
class MasakhaNer2Features:
    """Minimal features object matching the evaluator's HF Dataset usage."""

    ner_tags: Any = None

    def __post_init__(self) -> None:
        """Populate immutable feature metadata."""
        if self.ner_tags is None:
            object.__setattr__(self, "ner_tags", type("_Seq", (), {"feature": MasakhaNer2Feature()})())

    def __getitem__(self, key: str) -> Any:
        """Return named feature metadata."""
        return getattr(self, key)


@dataclass(frozen=True)
class MasakhaNer2Split:
    """Small immutable split wrapper with the HF Dataset subset we use."""

    rows: tuple[dict[str, Any], ...]
    features: MasakhaNer2Features = field(default_factory=MasakhaNer2Features)

    def __len__(self) -> int:
        """Return the number of examples in the split."""
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over split examples."""
        return iter(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one example by index."""
        return self.rows[index]

    def select(self, indices: Iterable[int]) -> MasakhaNer2Split:
        """Return a selected split view matching Hugging Face Dataset.select."""
        return MasakhaNer2Split(rows=tuple(self.rows[index] for index in indices))


def load_masakhaner2(language: str, data_dir: str | Path) -> dict[str, MasakhaNer2Split]:
    """Load all local MasakhaNER2 splits for one language.

    Args:
        language: MasakhaNER2 language code.
        data_dir: Root directory containing ``<language>/{train,dev,test}.txt``.

    Returns:
        Mapping with ``train``, ``validation``, and ``test`` split wrappers.
    """
    source = LocalMasakhaNer2DataSource(root=Path(data_dir))
    return {
        "train": load_masakhaner2_split(source, language, "train"),
        "validation": load_masakhaner2_split(source, language, "validation"),
        "test": load_masakhaner2_split(source, language, "test"),
    }


def load_masakhaner2_split(
    source: MasakhaNer2DataSource,
    language: str,
    split: str,
) -> MasakhaNer2Split:
    """Load one local MasakhaNER2 split."""
    return MasakhaNer2Split(rows=tuple(parse_masakhaner2_txt(source.split_path(language, split))))


def parse_masakhaner2_txt(path: Path) -> list[dict[str, Any]]:
    """Parse a CoNLL-style MasakhaNER2 BIO TXT file."""
    label2id = {label: index for index, label in enumerate(MASAKHANER2_LABEL_NAMES)}
    examples: list[dict[str, Any]] = []
    tokens: list[str] = []
    tags: list[int] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("-DOCSTART-"):
                _append_example(examples, tokens, tags)
                tokens = []
                tags = []
                continue
            parts = line.split(" ")
            assert len(parts) >= 2, f"invalid MasakhaNER2 row at {path}:{line_number}: {line!r}"
            label = parts[1]
            assert label in label2id, f"unknown MasakhaNER2 label at {path}:{line_number}: {label}"
            tokens.append(parts[0])
            tags.append(label2id[label])
    _append_example(examples, tokens, tags)
    assert examples, f"MasakhaNER2 split is empty: {path}"
    return examples


def _append_example(
    examples: list[dict[str, Any]],
    tokens: list[str],
    tags: list[int],
) -> None:
    """Append a completed token/tag sequence when it is non-empty."""
    if not tokens:
        return
    assert len(tokens) == len(tags), "MasakhaNER2 tokens and tags must have equal length"
    examples.append({"id": str(len(examples)), "tokens": list(tokens), "ner_tags": list(tags)})
