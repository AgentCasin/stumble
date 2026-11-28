"""Document loading and lightweight text normalization."""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from stumble.decoding import decode_bytes

_TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
_SKIPPED_DIRECTORIES = frozenset(
    {".git", ".venv", ".venvs", "node_modules", "__pycache__", ".idea", ".vscode"}
)
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


@dataclass(frozen=True)
class Document:
    """A document identified by its filename and containing its text."""

    filename: str
    text: str


def load_documents(path: str | Path) -> list[Document]:
    """Load text and Markdown files recursively using relative POSIX identities.

    Relative paths intentionally replace basenames as document identities to
    prevent files with the same name in different subdirectories colliding.
    Empty files are retained as documents with empty text.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Corpus path is not a directory: {root}")

    files: list[Path] = []
    for directory, directories, filenames in os.walk(root):
        directories[:] = [name for name in directories if not _should_skip_entry(name)]
        files.extend(
            Path(directory) / filename
            for filename in filenames
            if not _should_skip_entry(filename)
            and Path(filename).suffix.lower() in {".txt", ".md"}
        )
    files.sort(
        key=lambda file_path: (
            file_path.name,
            file_path.relative_to(root).as_posix(),
        )
    )
    if not files:
        raise ValueError(f"No .txt or .md documents found in corpus directory: {root}")

    documents: list[Document] = []
    skipped = 0
    for file_path in files:
        decoded = decode_bytes(file_path.read_bytes())
        if decoded is None:
            skipped += 1
            continue
        documents.append(
            Document(
                filename=file_path.relative_to(root).as_posix(),
                text=decoded.text,
            )
        )

    if skipped:
        warnings.warn(
            f"{skipped} non-text file(s) skipped during load",
            stacklevel=2,
        )
    if not documents:
        raise ValueError(f"No .txt or .md documents found in corpus directory: {root}")
    return documents


def _should_skip_entry(name: str) -> bool:
    """Return whether a path entry is hidden or a commonly excluded directory."""
    return name.startswith(".") or name.casefold() in _SKIPPED_DIRECTORIES


def tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric and apostrophe-delimited tokens."""
    return _TOKEN_PATTERN.findall(text.lower())


def stem(token: str) -> str:
    """Apply a small suffix-stripping stemmer to a single token."""
    word = token.lower()
    if len(word) > 4 and word.endswith("ying"):
        return word[:-4] + "y"

    if len(word) > 4 and word.endswith("ing"):
        stemmed = word[:-3]
        return _remove_doubled_consonant(stemmed)

    if len(word) > 3 and word.endswith("ed"):
        stemmed = word[:-2]
        return _remove_doubled_consonant(stemmed)

    if len(word) > 4 and word.endswith("es"):
        return word[:-2]

    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def clean(text: str) -> list[str]:
    """Tokenize text, remove stopwords, and stem the remaining tokens."""
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS]


def _remove_doubled_consonant(word: str) -> str:
    """Remove a doubled final consonant after an inflectional suffix."""
    if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "aeiou":
        return word[:-1]
    return word
