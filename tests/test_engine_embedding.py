import json
from pathlib import Path

import pytest

from scripts.run_benchmark import load_questions
from stumble.cleaner import Document, load_documents
from stumble.engine import SearchEngine


def write_embeddings(path: Path, terms: dict[str, list[int]], dim: int = 4) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "format": "embeddings-v1",
                "dim": dim,
                "scale": 127,
                "terms": terms,
                "term_count": len(terms),
            }
        ),
        encoding="utf-8",
    )


def test_embedding_ranks_postgres_document_above_unrelated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "postgres": [127, 0, 0, 0],
            "database": [127, 0, 0, 0],
            "weather": [0, 127, 0, 0],
            "multi phrase": [0, 0, 127, 0],
        },
    )
    documents = [
        Document("postgres.txt", "postgres database"),
        Document("weather.txt", "weather"),
    ]

    results = SearchEngine(documents, strategy="embedding").search("postgres database")

    assert results
    assert results[0].filename == "postgres.txt"
    assert results[0].coverage == "content coverage: 2/2"


def test_embedding_oov_only_query_is_empty_with_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {"known": [127, 0, 0, 0]},
    )

    engine = SearchEngine(
        [Document("known.txt", "known")],
        strategy="embedding",
    )
    results = engine.search("the and ziggurat quasar !!!")

    assert results == []
    assert engine.query_coverage == "content coverage: 0/2"

    assert engine.search("the and !!!") == []
    assert engine.query_coverage == "content coverage: 0/0"


def test_embedding_query_coverage_ignores_stopwords_and_oov_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "postgres": [127, 0, 0, 0],
            "database": [127, 0, 0, 0],
        },
    )
    engine = SearchEngine(
        [Document("database.txt", "the postgres database quasar")],
        strategy="embedding",
    )

    results = engine.search("the postgres and quasar database")

    assert [result.filename for result in results] == ["database.txt"]
    assert results[0].coverage == "content coverage: 2/3"


def test_embedding_document_with_oov_and_stopword_terms_is_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {"postgres": [127, 0, 0, 0]},
    )
    engine = SearchEngine(
        [
            Document("resolvable.txt", "the postgres quasar"),
            Document("no-vector.txt", "the quasar"),
        ],
        strategy="embedding",
    )

    results = engine.search("postgres")

    assert [result.filename for result in results] == ["resolvable.txt"]


def test_embedding_common_function_words_do_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "postgres": [127, 0, 0, 0],
            "database": [127, 0, 0, 0],
        },
    )
    engine = SearchEngine(
        [Document("database.txt", "the postgres is in database and the")],
        strategy="embedding",
    )

    results = engine.search("the postgres is in database and the")

    assert [result.filename for result in results] == ["database.txt"]
    assert results[0].coverage == "content coverage: 2/2"


def test_embedding_excludes_semantically_similar_documents_without_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "alpha": [127, 0, 0, 0],
            "alias": [127, 0, 0, 0],
        },
    )
    engine = SearchEngine(
        [
            Document("matching.txt", "alpha"),
            Document("crowding.txt", "alias"),
        ],
        strategy="embedding",
    )

    results = engine.search("alpha")

    assert [result.filename for result in results] == ["matching.txt"]
    assert results[0].score == 1.0

    no_eligible_documents = SearchEngine(
        [Document("crowding.txt", "alias")],
        strategy="embedding",
    )
    assert no_eligible_documents.search("alpha") == []

    ungated_results = SearchEngine(
        [
            Document("matching.txt", "alpha"),
            Document("crowding.txt", "alias"),
        ],
        strategy="embedding",
        no_gate=True,
    ).search("alpha")
    assert [result.filename for result in ungated_results] == [
        "crowding.txt",
        "matching.txt",
    ]


def test_embedding_scores_the_best_passage_not_document_average(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "alpha": [127, 0, 0, 0],
            "beta": [0, 127, 0, 0],
            "filler": [0, 0, 127, 0],
        },
    )
    filler_paragraph = " ".join(["filler"] * 31)
    blurred_paragraph = " ".join(["alpha"] + ["filler"] * 29)
    engine = SearchEngine(
        [
            Document("fully-about-query.txt", "alpha beta"),
            Document(
                "one-matching-paragraph.txt",
                f"{blurred_paragraph}\n\n{filler_paragraph}",
            ),
        ],
        strategy="embedding",
    )

    results = engine.search("alpha beta")

    assert [result.filename for result in results] == [
        "fully-about-query.txt",
        "one-matching-paragraph.txt",
    ]
    assert results[0].score == 1.0
    assert 0.0 <= results[1].score < results[0].score


def test_embedding_known_term_query_keeps_existing_result_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "postgres": [127, 0, 0, 0],
            "database": [127, 0, 0, 0],
            "weather": [0, 127, 0, 0],
        },
    )
    engine = SearchEngine(
        [
            Document("postgres.txt", "postgres database"),
            Document("weather.txt", "weather"),
        ],
        strategy="embedding",
    )

    results = engine.search("postgres database")

    assert [(result.filename, result.score) for result in results] == [
        ("postgres.txt", 1.0)
    ]


def test_injected_encoder_caches_documents_and_ranks_semantic_matches() -> None:
    class FakeEncoder:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(texts)
            vectors = {
                "vehicle fast": [0.98, 0.2],
                "vehicle slow": [0.2, 0.98],
                "vehicle quick": [1.0, 0.0],
            }
            return [vectors[text] for text in texts]

    encoder = FakeEncoder()
    engine = SearchEngine(
        [
            Document("close.txt", "vehicle fast"),
            Document("distant.txt", "vehicle slow"),
        ],
        strategy="embedding",
        encoder=encoder,
    )

    assert encoder.calls == [["vehicle fast", "vehicle slow"]]
    results = engine.search("vehicle quick")

    assert [result.filename for result in results] == ["close.txt", "distant.txt"]
    assert results[0].score == 1.0
    assert 0.0 < results[1].score < 1.0
    assert results[0].coverage == "coverage: n/a (subword tokenizer)"
    assert encoder.calls[-1] == ["vehicle quick"]


def test_glove_embedding_ranking_is_byte_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "alpha": [127, 0, 0, 0],
            "beta": [0, 127, 0, 0],
        },
    )
    engine = SearchEngine(
        [
            Document("a.txt", "alpha"),
            Document("b.txt", "alpha beta"),
            Document("c.txt", "beta"),
        ],
        strategy="embedding",
    )

    first = json.dumps(
        [
            (result.filename, result.score, result.coverage)
            for result in engine.search("alpha")
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    second = json.dumps(
        [
            (result.filename, result.score, result.coverage)
            for result in engine.search("alpha")
        ],
        separators=(",", ":"),
    ).encode("utf-8")

    assert first == second
    assert first == (
        b'[["a.txt",1.0,"content coverage: 1/1"],'
        b'["b.txt",0.7071067811865475,"content coverage: 1/1"]]'
    )


def test_embedding_missing_file_reports_builder_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match=r"build_embeddings\.py"):
        SearchEngine(
            [Document("note.txt", "postgres")],
            strategy="embedding",
        )


def test_embedding_strategy_is_hidden_when_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError) as error:
        SearchEngine([Document("note.txt", "known")], strategy="unknown")

    assert "embedding" not in str(error.value)


def test_embedding_unknown_format_has_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "data" / "embeddings.json"
    output.parent.mkdir()
    output.write_text(
        json.dumps(
            {
                "format": "embeddings-v2",
                "dim": 4,
                "scale": 127,
                "terms": {},
                "term_count": 0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="format version"):
        SearchEngine(
            [Document("note.txt", "known")],
            strategy="embedding",
        )


def test_embedding_dim_mismatch_has_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {"known": [127, 0]},
    )

    with pytest.raises(ValueError, match="dim-sized"):
        SearchEngine(
            [Document("note.txt", "known")],
            strategy="embedding",
        )


def test_embedding_two_runs_are_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_embeddings(
        tmp_path / "data" / "embeddings.json",
        {
            "postgres": [127, 0, 0, 0],
            "database": [127, 0, 0, 0],
            "weather": [0, 127, 0, 0],
        },
    )
    engine = SearchEngine(
        [
            Document("postgres.txt", "postgres database"),
            Document("weather.txt", "weather"),
        ],
        strategy="embedding",
    )

    first = json.dumps(
        [
            (result.filename, result.score, result.coverage)
            for result in engine.search("postgres database")
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    second = json.dumps(
        [
            (result.filename, result.score, result.coverage)
            for result in engine.search("postgres database")
        ],
        separators=(",", ":"),
    ).encode("utf-8")

    assert first == second


def test_embedding_keeps_four_of_five_sample_queries_at_top_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep at least four of the original five sample queries at top one."""
    repository_root = Path(__file__).parents[1]
    monkeypatch.chdir(repository_root)
    questions = load_questions(
        repository_root / "data" / "sample" / "test_questions.json"
    )[:5]
    engine = SearchEngine(
        load_documents(repository_root / "data" / "sample"),
        strategy="embedding",
    )

    top_one_hits = 0
    for question in questions:
        results = engine.search(question.query, top_k=1)
        if results and results[0].filename == question.expected_file:
            top_one_hits += 1

    assert top_one_hits >= 4
