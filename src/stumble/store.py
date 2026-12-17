"""SQLite persistence for search vectors, synonyms, and cache metadata."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections.abc import Generator, Mapping
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

STORE_FORMAT_VERSION = 1
EMBEDDINGS_SCALE = 127


class StoreError(ValueError):
    """Raised when a generated SQLite store is missing or invalid."""


@contextmanager
def _read_table(
    path: Path,
    table_name: str,
) -> Generator[sqlite3.Connection]:
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        provenance = connection.execute(
            "SELECT format_version FROM meta WHERE table_name = ?",
            (table_name,),
        ).fetchone()
        if provenance is None:
            raise _invalid_store(path, f"missing {table_name!r} provenance")
        if provenance["format_version"] != STORE_FORMAT_VERSION:
            raise _invalid_store(
                path,
                f"unsupported format version {provenance['format_version']!r}",
            )
        yield connection
    except StoreError:
        raise
    except (OSError, sqlite3.Error) as error:
        raise _invalid_store(path, str(error)) from error
    finally:
        if connection is not None:
            connection.close()


def load_glove_vectors(
    path: str | Path,
) -> tuple[dict[str, tuple[float, ...]], int, str]:
    """Load GloVe vectors from packed int8 or float32 SQLite rows."""
    store_path = Path(path)
    with _read_table(store_path, "glove_vectors") as connection:
        rows = connection.execute(
            "SELECT term, vector, dim, dtype, scale FROM glove_vectors ORDER BY term"
        )
        vectors: dict[str, tuple[float, ...]] = {}
        expected_dim: int | None = None
        expected_dtype: str | None = None
        for row in rows:
            dim = row["dim"]
            dtype = row["dtype"]
            scale = row["scale"]
            blob = row["vector"]
            if not isinstance(dim, int) or dim < 1:
                raise _invalid_store(store_path, "invalid vector dimension")
            if expected_dim is not None and dim != expected_dim:
                raise _invalid_store(store_path, "inconsistent vector dimensions")
            if expected_dtype is not None and dtype != expected_dtype:
                raise _invalid_store(store_path, "inconsistent vector dtypes")
            if not isinstance(blob, (bytes, bytearray, memoryview)):
                raise _invalid_store(store_path, "vector payload is not a BLOB")
            if dtype == "int8":
                if scale != EMBEDDINGS_SCALE or len(blob) != dim:
                    raise _invalid_store(store_path, "invalid packed int8 vector")
                vector = tuple(
                    (value if value < 128 else value - 256) / EMBEDDINGS_SCALE
                    for value in bytes(blob)
                )
            elif dtype == "float32":
                if scale is not None or len(blob) != dim * 4:
                    raise _invalid_store(store_path, "invalid packed float32 vector")
                vector = struct.unpack(f"<{dim}f", blob)
                if not all(math.isfinite(value) for value in vector):
                    raise _invalid_store(store_path, "non-finite float32 vector")
            else:
                raise _invalid_store(store_path, f"unsupported vector dtype {dtype!r}")

            term = row["term"]
            if not isinstance(term, str) or not term:
                raise _invalid_store(store_path, "invalid vector term")
            vectors[term] = vector
            expected_dim = dim
            expected_dtype = dtype

        if expected_dim is None:
            raise _invalid_store(store_path, "glove_vectors table is empty")
        if expected_dtype is None:
            raise _invalid_store(store_path, "glove_vectors table has no dtype")
        return vectors, expected_dim, expected_dtype


def load_synonyms(path: str | Path) -> dict[str, list[str]]:
    """Load raw synonym entries from the SQLite synonym table."""
    store_path = Path(path)
    with _read_table(store_path, "synonyms") as connection:
        rows = connection.execute(
            "SELECT term, synonyms_json FROM synonyms ORDER BY term"
        )
        synonyms: dict[str, list[str]] = {}
        for row in rows:
            term = row["term"]
            if not isinstance(term, str):
                raise _invalid_store(store_path, "invalid synonym term")
            try:
                values = json.loads(row["synonyms_json"])
            except (TypeError, json.JSONDecodeError) as error:
                raise _invalid_store(
                    store_path, f"invalid synonyms for {term!r}"
                ) from error
            if not isinstance(values, list) or not all(
                isinstance(value, str) for value in values
            ):
                raise _invalid_store(store_path, f"invalid synonyms for {term!r}")
            synonyms[term] = values
        return synonyms


def load_minilm_document_vectors(
    path: str | Path,
    model_name: str,
    corpus_fingerprint: str,
    expected_filenames: set[str],
) -> tuple[dict[str, tuple[tuple[float, ...], ...]], int] | None:
    """Load a complete document-vector cache matching its model and corpus."""
    store_path = Path(path)
    with _read_table(store_path, "minilm_doc_cache") as connection:
        rows = connection.execute(
            "SELECT filename, passage_index, vector, dim "
            "FROM minilm_doc_cache "
            "WHERE model_name = ? AND corpus_fingerprint = ? "
            "ORDER BY filename, passage_index",
            (model_name, corpus_fingerprint),
        ).fetchall()
        if not rows:
            return None

        grouped: dict[str, list[sqlite3.Row]] = {}
        expected_dim: int | None = None
        for row in rows:
            filename = row["filename"]
            dim = row["dim"]
            if not isinstance(filename, str) or not isinstance(dim, int) or dim < 1:
                raise _invalid_store(store_path, "invalid MiniLM cache row")
            if expected_dim is not None and expected_dim != dim:
                raise _invalid_store(store_path, "inconsistent MiniLM cache dimensions")
            grouped.setdefault(filename, []).append(row)
            expected_dim = dim

        if expected_dim is None:
            return None
        dimension = expected_dim
        if set(grouped) != expected_filenames:
            return None

        document_vectors: dict[str, tuple[tuple[float, ...], ...]] = {}
        for filename, passage_rows in grouped.items():
            passage_indexes = [row["passage_index"] for row in passage_rows]
            if passage_indexes == [-1]:
                if passage_rows[0]["vector"] != b"":
                    raise _invalid_store(store_path, "invalid empty-document cache row")
                document_vectors[filename] = ()
                continue
            if passage_indexes != list(range(len(passage_rows))):
                return None

            decoded: list[tuple[float, ...]] = []
            for row in passage_rows:
                blob = row["vector"]
                if not isinstance(blob, (bytes, bytearray, memoryview)):
                    raise _invalid_store(store_path, "MiniLM vector is not a BLOB")
                if len(blob) != dimension * 4:
                    raise _invalid_store(store_path, "invalid MiniLM float32 vector")
                vector = struct.unpack(f"<{dimension}f", blob)
                if not all(math.isfinite(value) for value in vector):
                    raise _invalid_store(store_path, "non-finite MiniLM vector")
                decoded.append(vector)
            document_vectors[filename] = tuple(decoded)

        return document_vectors, dimension


def save_minilm_document_vectors(
    path: str | Path,
    model_name: str,
    corpus_fingerprint: str,
    document_filenames: set[str],
    document_vectors: Mapping[str, tuple[tuple[float, ...], ...]],
    dimension: int,
) -> None:
    """Persist a complete float32 passage-vector cache transactionally."""
    store_path = Path(path)
    if dimension < 1:
        raise ValueError("MiniLM cache dimension must be positive")

    cache_rows: list[tuple[str, str, str, int, bytes, int]] = []
    for filename in sorted(document_filenames):
        passage_vectors = document_vectors.get(filename, ())
        if not passage_vectors:
            cache_rows.append(
                (model_name, corpus_fingerprint, filename, -1, b"", dimension)
            )
            continue
        for passage_index, vector in enumerate(passage_vectors):
            if len(vector) != dimension or not all(
                math.isfinite(value) for value in vector
            ):
                raise ValueError(f"Invalid MiniLM cache vector for {filename!r}")
            cache_rows.append(
                (
                    model_name,
                    corpus_fingerprint,
                    filename,
                    passage_index,
                    struct.pack(f"<{dimension}f", *vector),
                    dimension,
                )
            )

    try:
        with closing(sqlite3.connect(store_path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            provenance = connection.execute(
                "SELECT source_files, parameters_json FROM meta "
                "WHERE table_name = 'minilm_doc_cache' "
                "AND format_version = ?",
                (STORE_FORMAT_VERSION,),
            ).fetchone()
            if provenance is None:
                raise _invalid_store(
                    store_path, "missing or unsupported MiniLM cache provenance"
                )
            connection.execute(
                "DELETE FROM minilm_doc_cache "
                "WHERE model_name = ? AND corpus_fingerprint = ?",
                (model_name, corpus_fingerprint),
            )
            connection.executemany(
                "INSERT INTO minilm_doc_cache "
                "(model_name, corpus_fingerprint, filename, passage_index, "
                "vector, dim) VALUES (?, ?, ?, ?, ?, ?)",
                cache_rows,
            )
            parameters = json.loads(provenance["parameters_json"])
            if not isinstance(parameters, dict):
                parameters = {}
            parameters.update(
                {
                    "model": model_name,
                    "corpus_fingerprint": corpus_fingerprint,
                    "state": "populated",
                }
            )
            connection.execute(
                "UPDATE meta SET source_files = ?, parameters_json = ?, "
                "corpus_fingerprint = ?, built_at_utc = ? "
                "WHERE table_name = 'minilm_doc_cache'",
                (
                    json.dumps(
                        sorted(document_filenames),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    json.dumps(parameters, ensure_ascii=False, sort_keys=True),
                    corpus_fingerprint,
                    datetime.now(UTC)
                    .isoformat(timespec="seconds")
                    .replace("+00:00", "Z"),
                ),
            )
    except StoreError:
        raise
    except (
        OSError,
        OverflowError,
        sqlite3.Error,
        TypeError,
        json.JSONDecodeError,
    ) as error:
        raise _invalid_store(store_path, str(error)) from error


def _invalid_store(path: Path, reason: str) -> StoreError:
    """Return a rebuild-oriented error for a malformed generated store."""
    return StoreError(
        f"Could not read SQLite store {path}: {reason}; "
        "run scripts/build.py to rebuild it"
    )
