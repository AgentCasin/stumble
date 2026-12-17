"""Document corpus loading and stable corpus identity."""

from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

from stumble.decoding import decode_bytes

_SKIPPED_DIRECTORIES = frozenset(
    {".git", ".venv", ".venvs", "node_modules", "__pycache__", ".idea", ".vscode"}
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


def corpus_fingerprint(documents: list[Document] | tuple[Document, ...]) -> str:
    """Return a path-independent SHA-256 over sorted document identities and text."""
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.filename):
        filename = document.filename.encode("utf-8")
        text = document.text.encode("utf-8")
        digest.update(len(filename).to_bytes(8, "big"))
        digest.update(filename)
        digest.update(len(text).to_bytes(8, "big"))
        digest.update(text)
    return digest.hexdigest()


def _should_skip_entry(name: str) -> bool:
    """Return whether a path entry is hidden or a commonly excluded directory."""
    return name.startswith(".") or name.casefold() in _SKIPPED_DIRECTORIES
