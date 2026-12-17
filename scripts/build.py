"""Build the reproducible SQLite data store used by stumble."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.build_embeddings import load_embeddings
from stumble.cleaner import clean
from stumble.corpus import corpus_fingerprint, load_documents
from stumble.store import EMBEDDINGS_SCALE, STORE_FORMAT_VERSION

DEFAULT_EMBEDDINGS = PROJECT_ROOT / "data" / "embeddings.json"
DEFAULT_SYNONYMS = PROJECT_ROOT / "data" / "synonyms.json"
DEFAULT_CORPUS = PROJECT_ROOT / "data" / "raw_data"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "stumble.sqlite"
_MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_store(
    embeddings_path: str | Path = DEFAULT_EMBEDDINGS,
    synonyms_path: str | Path = DEFAULT_SYNONYMS,
    corpus_path: str | Path = DEFAULT_CORPUS,
    output_path: str | Path = DEFAULT_OUTPUT,
    *,
    vector_dtype: str = "float32",
    glove_path: str | Path | None = None,
) -> dict[str, int]:
    """Build every generated table and atomically replace the output database."""
    if vector_dtype not in {"int8", "float32"}:
        raise ValueError("vector dtype must be 'int8' or 'float32'")
    if vector_dtype == "int8" and glove_path is not None:
        raise ValueError("--glove is only used with --vector-dtype float32")

    embeddings_file = Path(embeddings_path)
    synonyms_file = Path(synonyms_path)
    corpus_directory = Path(corpus_path)
    output_file = Path(output_path)
    loaded_embeddings = load_embeddings(embeddings_file)
    payload = json.loads(embeddings_file.read_text(encoding="utf-8"))
    int8_vectors = _normalized_int8_vectors(payload["terms"])
    embedding_dim = loaded_embeddings["dim"]
    float32_source_path: Path | None = None

    if vector_dtype == "float32":
        float32_source_path = (
            Path(glove_path)
            if glove_path is not None
            else embeddings_file.parent / "glove.6B" / f"glove.6B.{embedding_dim}d.txt"
        )
        source_vectors = _load_float32_vectors(
            float32_source_path,
            set(payload["terms"]),
            embedding_dim,
        )
        vectors = _normalize_float32_vectors(payload["terms"], source_vectors)
    else:
        vectors = int8_vectors

    synonyms = _load_synonym_source(synonyms_file)
    documents = load_documents(corpus_directory)
    fingerprint = corpus_fingerprint(documents)
    corpus_sources = [
        _source_name(corpus_directory / document.filename) for document in documents
    ]
    embedding_sources = [_source_name(embeddings_file)]
    if float32_source_path is not None:
        embedding_sources.append(_source_name(float32_source_path))
    synonym_sources = [_source_name(synonyms_file)]
    all_sources = sorted(set(embedding_sources + synonym_sources + corpus_sources))
    built_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    provenance = {
        "meta": (
            all_sources,
            {"provenance_schema": STORE_FORMAT_VERSION},
        ),
        "glove_vectors": (
            sorted(embedding_sources),
            {
                "dtype": vector_dtype,
                "dim": embedding_dim,
                "scale": EMBEDDINGS_SCALE if vector_dtype == "int8" else None,
            },
        ),
        "synonyms": (synonym_sources, {"entries": len(synonyms)}),
        "minilm_doc_cache": (
            sorted(corpus_sources),
            {
                "model": _MINILM_MODEL,
                "corpus_fingerprint": fingerprint,
                "state": "empty",
            },
        ),
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_file.name}.",
        suffix=".tmp",
        dir=output_file.parent,
    )
    os.close(descriptor)
    temporary_file = Path(temporary_name)
    try:
        _write_database(
            temporary_file,
            vectors,
            embedding_dim,
            vector_dtype,
            synonyms,
            provenance,
            fingerprint,
            built_at,
        )
        os.replace(temporary_file, output_file)
    except (OSError, sqlite3.Error, OverflowError) as error:
        raise ValueError(
            f"Could not build SQLite store {output_file}: {error}"
        ) from error
    finally:
        if temporary_file.exists():
            temporary_file.unlink()

    return {
        "vectors": len(vectors),
        "synonyms": len(synonyms),
        "documents": len(documents),
    }


def _normalized_int8_vectors(
    terms: dict[str, list[int]],
) -> dict[str, tuple[int, ...]]:
    vectors: dict[str, tuple[int, ...]] = {}
    for term, vector in terms.items():
        normalized = clean(term)
        if len(normalized) == 1:
            vectors[normalized[0]] = tuple(vector)
    return dict(sorted(vectors.items()))


def _normalize_float32_vectors(
    terms: dict[str, list[int]],
    source_vectors: dict[str, tuple[float, ...]],
) -> dict[str, tuple[float, ...]]:
    vectors: dict[str, tuple[float, ...]] = {}
    for term in terms:
        normalized = clean(term)
        if len(normalized) == 1 and term in source_vectors:
            vectors[normalized[0]] = source_vectors[term]
    return dict(sorted(vectors.items()))


def _load_float32_vectors(
    glove_path: Path,
    source_terms: set[str],
    dimension: int,
) -> dict[str, tuple[float, ...]]:
    if not glove_path.is_file():
        raise FileNotFoundError(f"GloVe file does not exist: {glove_path}")

    vectors: dict[str, tuple[float, ...]] = {}
    try:
        with glove_path.open("r", encoding="utf-8") as glove:
            for line_number, line in enumerate(glove, start=1):
                fields = line.split(maxsplit=1)
                if len(fields) != 2:
                    continue
                normalized = clean(fields[0])
                if len(normalized) != 1 or normalized[0] not in source_terms:
                    continue
                term = normalized[0]
                if term in vectors:
                    continue
                values_text = fields[1].split()
                if len(values_text) != dimension:
                    raise ValueError(
                        f"Invalid GloVe dimension for {term!r} at "
                        f"{glove_path}:{line_number}"
                    )
                try:
                    values = tuple(float(value) for value in values_text)
                except ValueError as error:
                    raise ValueError(
                        f"Invalid GloVe vector for {term!r} at "
                        f"{glove_path}:{line_number}"
                    ) from error
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(
                        f"Non-finite GloVe vector for {term!r} at "
                        f"{glove_path}:{line_number}"
                    )
                vectors[term] = values
    except UnicodeDecodeError as error:
        raise ValueError(
            f"GloVe file is not valid UTF-8: {glove_path}: {error}"
        ) from error

    missing_terms = source_terms.difference(vectors)
    if missing_terms:
        examples = ", ".join(sorted(missing_terms)[:5])
        raise ValueError(
            f"GloVe file {glove_path} is missing {len(missing_terms)} terms "
            f"from embeddings JSON (for example: {examples})"
        )
    return dict(sorted(vectors.items()))


def _load_synonym_source(path: Path) -> dict[str, list[str]]:
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read synonyms file {path}: {error}") from error
    if not isinstance(source, dict):
        raise TypeError(f"Synonyms file must contain a JSON object: {path}")
    synonyms: dict[str, list[str]] = {}
    for term, values in source.items():
        if (
            not isinstance(term, str)
            or not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
        ):
            raise ValueError(
                f"Synonyms file entries must map strings to string lists: {path}"
            )
        synonyms[term] = values
    return dict(sorted(synonyms.items()))


def _write_database(
    path: Path,
    vectors: Mapping[str, Sequence[int | float]],
    dimension: int,
    vector_dtype: str,
    synonyms: dict[str, list[str]],
    provenance: Mapping[str, tuple[Sequence[str], Mapping[str, object]]],
    fingerprint: str,
    built_at: str,
) -> None:
    scale = EMBEDDINGS_SCALE if vector_dtype == "int8" else None
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA journal_mode = DELETE")
        connection.executescript(
            """
            CREATE TABLE meta (
                table_name TEXT PRIMARY KEY,
                source_files TEXT NOT NULL,
                parameters_json TEXT NOT NULL,
                corpus_fingerprint TEXT NOT NULL,
                format_version INTEGER NOT NULL,
                built_at_utc TEXT NOT NULL
            );
            CREATE TABLE glove_vectors (
                term TEXT PRIMARY KEY,
                vector BLOB NOT NULL,
                dim INTEGER NOT NULL,
                dtype TEXT NOT NULL,
                scale INTEGER
            );
            CREATE TABLE synonyms (
                term TEXT PRIMARY KEY,
                synonyms_json TEXT NOT NULL
            );
            CREATE TABLE minilm_doc_cache (
                model_name TEXT NOT NULL,
                corpus_fingerprint TEXT NOT NULL,
                filename TEXT NOT NULL,
                passage_index INTEGER NOT NULL,
                vector BLOB NOT NULL,
                dim INTEGER NOT NULL,
                PRIMARY KEY (
                    model_name,
                    corpus_fingerprint,
                    filename,
                    passage_index
                )
            );
            """
        )
        vector_rows = []
        for term, values in sorted(vectors.items()):
            if vector_dtype == "int8":
                int8_values = []
                for value in values:
                    if not isinstance(value, int):
                        raise TypeError("int8 vectors must contain integer values")
                    int8_values.append(value & 0xFF)
                vector_blob = bytes(int8_values)
            else:
                vector_blob = struct.pack(f"<{dimension}f", *values)
            vector_rows.append((term, vector_blob, dimension, vector_dtype, scale))
        connection.executemany(
            "INSERT INTO glove_vectors (term, vector, dim, dtype, scale) "
            "VALUES (?, ?, ?, ?, ?)",
            vector_rows,
        )
        connection.executemany(
            "INSERT INTO synonyms (term, synonyms_json) VALUES (?, ?)",
            [
                (
                    term,
                    json.dumps(values, ensure_ascii=False, separators=(",", ":")),
                )
                for term, values in sorted(synonyms.items())
            ],
        )
        connection.executemany(
            "INSERT INTO meta (table_name, source_files, parameters_json, "
            "corpus_fingerprint, format_version, built_at_utc) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    table_name,
                    json.dumps(source_files, ensure_ascii=False, separators=(",", ":")),
                    json.dumps(parameters, ensure_ascii=False, sort_keys=True),
                    fingerprint,
                    STORE_FORMAT_VERSION,
                    built_at,
                )
                for table_name, (source_files, parameters) in provenance.items()
            ],
        )
        connection.execute(f"PRAGMA user_version = {STORE_FORMAT_VERSION}")
        connection.commit()


def _source_name(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the SQLite store builder."""
    parser = argparse.ArgumentParser(
        description="Build the local SQLite store from embeddings, synonyms, and corpus."
    )
    parser.add_argument("--embeddings", default=str(DEFAULT_EMBEDDINGS))
    parser.add_argument("--synonyms", default=str(DEFAULT_SYNONYMS))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--vector-dtype",
        choices=("int8", "float32"),
        default="float32",
        help="SQLite vector representation (default: float32)",
    )
    parser.add_argument(
        "--glove",
        help="raw GloVe source (defaults to the data/glove.6B file matching the dimension)",
    )
    args = parser.parse_args(argv)
    try:
        counts = build_store(
            args.embeddings,
            args.synonyms,
            args.corpus,
            args.out,
            vector_dtype=args.vector_dtype,
            glove_path=args.glove,
        )
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        parser.error(str(error))

    print(f"vector dtype: {args.vector_dtype}")
    print(f"vectors: {counts['vectors']}")
    print(f"synonyms: {counts['synonyms']}")
    print(f"corpus documents: {counts['documents']}")
    print(f"wrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
