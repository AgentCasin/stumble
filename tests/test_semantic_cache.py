import json
from pathlib import Path

from scripts.build import build_store
from scripts.run_benchmark import main as benchmark_main
from stumble.cli import main
from stumble.corpus import Document, corpus_fingerprint, load_documents
from stumble.engine import SearchEngine
from stumble.store import (
    load_minilm_document_vectors,
    save_minilm_document_vectors,
)

_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _build_store(tmp_path: Path, corpus_text: str) -> list[Document]:
    data = tmp_path / "data"
    corpus = tmp_path / "corpus"
    data.mkdir()
    corpus.mkdir()
    embeddings = data / "embeddings.json"
    embeddings.write_text(
        json.dumps(
            {
                "format": "embeddings-v1",
                "dim": 2,
                "scale": 127,
                "terms": {"vehicle": [127, 0]},
                "term_count": 1,
            }
        ),
        encoding="utf-8",
    )
    synonyms = data / "synonyms.json"
    synonyms.write_text("{}", encoding="utf-8")
    (corpus / "note.md").write_text(corpus_text, encoding="utf-8")
    documents = load_documents(corpus)
    build_store(
        embeddings,
        synonyms,
        corpus,
        data / "stumble.sqlite",
        vector_dtype="int8",
    )
    return documents


class FakeEncoder:
    model_name = _MODEL

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        vectors = {
            "vehicle fast": [1.0, 0.0],
            "vehicle slow": [0.0, 1.0],
            "vehicle quick": [1.0, 0.0],
        }
        return [vectors[text] for text in texts]


def test_cache_hit_skips_document_encoding_and_is_reported(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    documents = _build_store(tmp_path, "vehicle fast")
    database = tmp_path / "data" / "stumble.sqlite"
    save_minilm_document_vectors(
        database,
        _MODEL,
        corpus_fingerprint(documents),
        {"note.md"},
        {"note.md": ((1.0, 0.0),)},
        2,
    )
    encoder = FakeEncoder()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("stumble.cli.get_encoder", lambda: encoder)

    assert (
        main(
            [
                "vehicle quick",
                "--path",
                str(tmp_path / "corpus"),
                "--semantic",
                "minilm",
            ]
        )
        == 0
    )

    assert capsys.readouterr().out.startswith(
        "doc vectors: cache hit\n 1.000  note.md\n"
    )
    assert encoder.calls == [["vehicle quick"]]

    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 1,
                        "query": "vehicle quick",
                        "stratum": "verbatim",
                        "expected_file": "note.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("scripts.run_benchmark.get_encoder", lambda: encoder)
    assert (
        benchmark_main(
            [
                "--questions",
                str(questions),
                "--corpus",
                str(tmp_path / "corpus"),
                "--semantic",
                "minilm",
            ]
        )
        == 0
    )
    assert "doc vectors: cache hit" in capsys.readouterr().out


def test_corpus_fingerprint_mismatch_reencodes_instead_of_serving_stale_vectors(
    tmp_path: Path, monkeypatch
) -> None:
    original_documents = _build_store(tmp_path, "vehicle fast")
    database = tmp_path / "data" / "stumble.sqlite"
    save_minilm_document_vectors(
        database,
        _MODEL,
        corpus_fingerprint(original_documents),
        {"note.md"},
        {"note.md": ((1.0, 0.0),)},
        2,
    )
    changed_documents = [Document("note.md", "vehicle slow")]
    encoder = FakeEncoder()
    monkeypatch.chdir(tmp_path)

    engine = SearchEngine(
        changed_documents,
        strategy="embedding",
        encoder=encoder,
    )

    assert engine.doc_vectors_cache_status == "miss"
    assert encoder.calls == [["vehicle slow"]]
    assert engine.search("vehicle quick") == []
    assert encoder.calls == [["vehicle slow"], ["vehicle quick"]]
    cached_vectors = load_minilm_document_vectors(
        database,
        _MODEL,
        corpus_fingerprint(changed_documents),
        {"note.md"},
    )
    assert cached_vectors == ({"note.md": ((0.0, 1.0),)}, 2)
