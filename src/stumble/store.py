"""SQLite persistence for search vectors, synonyms, and cache metadata."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections.abc import Generator
from contextlib import contextmanager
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


def load_glove_vectors(path: str | Path) -> tuple[dict[str, tuple[float, ...]], int]:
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
        return vectors, expected_dim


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


def _invalid_store(path: Path, reason: str) -> StoreError:
    """Return a rebuild-oriented error for a malformed generated store."""
    return StoreError(
        f"Could not read SQLite store {path}: {reason}; "
        "run scripts/build.py to rebuild it"
    )
