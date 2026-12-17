import json
import sqlite3
from pathlib import Path

import pytest

from scripts.build import build_store
from stumble.corpus import Document
from stumble.engine import SearchEngine
from stumble.store import load_glove_vectors


def _write_sources(directory: Path) -> tuple[Path, Path, Path]:
    data = directory / "data"
    corpus = directory / "corpus"
    data.mkdir(parents=True)
    corpus.mkdir()
    embeddings = data / "embeddings.json"
    embeddings.write_text(
        json.dumps(
            {
                "format": "embeddings-v1",
                "dim": 2,
                "scale": 127,
                "terms": {
                    "alpha": [127, 0],
                    "beta": [127, 64],
                    "gamma": [0, 127],
                },
                "term_count": 3,
            }
        ),
        encoding="utf-8",
    )
    synonyms = data / "synonyms.json"
    synonyms.write_text(json.dumps({"route": ["path"]}), encoding="utf-8")
    (corpus / "alpha.txt").write_text("alpha beta", encoding="utf-8")
    (corpus / "beta.txt").write_text("beta gamma", encoding="utf-8")
    return embeddings, synonyms, corpus


def test_sqlite_and_legacy_json_rankings_are_identical_with_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embeddings, synonyms, corpus = _write_sources(tmp_path)
    sqlite_root = tmp_path / "sqlite-run"
    json_root = tmp_path / "json-run"
    for root in (sqlite_root, json_root):
        (root / "data").mkdir(parents=True)
    (sqlite_root / "data" / "embeddings.json").write_bytes(embeddings.read_bytes())
    (sqlite_root / "data" / "synonyms.json").write_bytes(synonyms.read_bytes())
    (json_root / "data" / "embeddings.json").write_bytes(embeddings.read_bytes())
    (json_root / "data" / "synonyms.json").write_bytes(synonyms.read_bytes())

    database = sqlite_root / "data" / "stumble.sqlite"
    counts = build_store(
        embeddings,
        synonyms,
        corpus,
        database,
        vector_dtype="int8",
    )
    assert counts == {"vectors": 3, "synonyms": 1, "documents": 2}

    documents = [
        Document("alpha.txt", "alpha beta"),
        Document("beta.txt", "beta gamma"),
    ]
    monkeypatch.chdir(json_root)
    json_results = SearchEngine(documents, strategy="embedding").search("alpha beta")
    monkeypatch.chdir(sqlite_root)
    sqlite_results = SearchEngine(documents, strategy="embedding").search("alpha beta")

    assert [
        (result.filename, result.score, result.coverage) for result in sqlite_results
    ] == [(result.filename, result.score, result.coverage) for result in json_results]
    assert [
        result.filename
        for result in SearchEngine(
            [Document("route.txt", "path")],
            expand_synonyms=True,
        ).search("route")
    ] == ["route.txt"]

    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT table_name, source_files, parameters_json, "
            "corpus_fingerprint, format_version, built_at_utc FROM meta "
            "ORDER BY table_name"
        ).fetchall()
    assert [row[0] for row in rows] == [
        "glove_vectors",
        "meta",
        "minilm_doc_cache",
        "synonyms",
    ]
    assert all(json.loads(row[1]) for row in rows)
    assert all(json.loads(row[2]) for row in rows)
    assert all(len(row[3]) == 64 for row in rows)
    assert all(row[4] == 1 for row in rows)
    assert all(row[5].endswith("Z") for row in rows)


def test_sqlite_sources_take_priority_over_conflicting_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embeddings, synonyms, corpus = _write_sources(tmp_path)
    database = tmp_path / "data" / "stumble.sqlite"
    build_store(embeddings, synonyms, corpus, database, vector_dtype="int8")

    embeddings.write_text(
        json.dumps(
            {
                "format": "embeddings-v1",
                "dim": 2,
                "scale": 127,
                "terms": {
                    "alpha": [0, 127],
                    "beta": [127, 0],
                    "gamma": [127, 0],
                },
                "term_count": 3,
            }
        ),
        encoding="utf-8",
    )
    synonyms.write_text(json.dumps({"route": ["wrong"]}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    documents = [
        Document("alpha.txt", "alpha beta"),
        Document("beta.txt", "beta gamma"),
    ]
    embedding_results = SearchEngine(
        documents,
        strategy="embedding",
    ).search("alpha")
    assert embedding_results[0].filename == "alpha.txt"

    synonym_results = SearchEngine(
        [Document("route.txt", "path")],
        expand_synonyms=True,
    ).search("route")
    assert [result.filename for result in synonym_results] == ["route.txt"]


def test_default_store_dtype_is_float32_and_keeps_raw_glove_values(
    tmp_path: Path,
) -> None:
    embeddings, synonyms, corpus = _write_sources(tmp_path)
    glove = tmp_path / "raw-glove.txt"
    glove.write_text(
        "alpha 2.5 -1.25\nbeta 0.125 0.25\ngamma -0.5 0.75\n",
        encoding="utf-8",
    )
    database = tmp_path / "data" / "float32.sqlite"

    build_store(
        embeddings,
        synonyms,
        corpus,
        database,
        glove_path=glove,
    )

    vectors, dimension, vector_dtype = load_glove_vectors(database)
    assert dimension == 2
    assert vector_dtype == "float32"
    assert vectors["alpha"] == (2.5, -1.25)
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT DISTINCT dtype, scale FROM glove_vectors"
        ).fetchall() == [("float32", None)]


def test_corrupt_sqlite_store_reports_rebuild_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "stumble.sqlite").write_bytes(b"not a sqlite database")
    (data / "embeddings.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match=r"scripts/build\.py"):
        SearchEngine(
            [Document("note.txt", "alpha")],
            strategy="embedding",
        )
