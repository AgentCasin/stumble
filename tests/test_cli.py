import json
from pathlib import Path

import pytest

from stumble.cli import main


def _write_embeddings(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "format": "embeddings-v1",
                "dim": 4,
                "scale": 127,
                "terms": {
                    "postgres": [127, 0, 0, 0],
                    "databas": [127, 0, 0, 0],
                    "weather": [0, 127, 0, 0],
                },
                "term_count": 3,
            }
        ),
        encoding="utf-8",
    )


def _make_corpus(tmp_path: Path, text: str = "apple") -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "note.md").write_text(text, encoding="utf-8")
    return corpus


def test_default_cli_output_is_pinned_plain_bm25(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path)

    assert main(["apple", "--path", str(corpus)]) == 0

    assert capsys.readouterr().out == " 1.000  note.md\n"


def test_synonyms_file_does_not_expand_by_default_but_flag_enables_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path, "automobile")
    data = tmp_path / "data"
    data.mkdir()
    (data / "synonyms.json").write_text(
        json.dumps({"car": ["automobile"]}),
        encoding="utf-8",
    )

    assert main(["car", "--path", str(corpus)]) == 0
    assert capsys.readouterr().out == ""

    assert main(["car", "--path", str(corpus), "--expand-synonyms"]) == 0
    assert capsys.readouterr().out == " 1.000  note.md\n"


def test_glove_semantic_flag_ranks_by_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "postgres.md").write_text("postgres database", encoding="utf-8")
    (corpus / "weather.md").write_text("weather", encoding="utf-8")
    _write_embeddings(tmp_path / "data" / "embeddings.json")

    assert (
        main(["postgres database", "--path", str(corpus), "--semantic", "glove"]) == 0
    )

    output = capsys.readouterr().out
    assert output.startswith(" 1.000  postgres.md\n")


def test_semantic_scoring_ignores_synonym_expansion_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path, "postgres")
    _write_embeddings(tmp_path / "data" / "embeddings.json")

    assert (
        main(
            [
                "postgres",
                "--path",
                str(corpus),
                "--semantic",
                "glove",
                "--expand-synonyms",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.startswith(" 1.000  note.md\n")


def test_semantic_oov_query_prints_coverage_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path, "postgres")
    _write_embeddings(tmp_path / "data" / "embeddings.json")

    assert main(["quasar", "--path", str(corpus), "--semantic", "glove"]) == 0

    assert capsys.readouterr().out == "content coverage: 0/1\n"


def test_missing_synonyms_file_points_to_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path)

    with pytest.raises(SystemExit) as error:
        main(["apple", "--path", str(corpus), "--expand-synonyms"])

    assert error.value.code == 2
    assert "build_synonyms.py" in capsys.readouterr().err


def test_missing_embeddings_file_points_to_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path)

    with pytest.raises(SystemExit) as error:
        main(["apple", "--path", str(corpus), "--semantic", "glove"])

    assert error.value.code == 2
    assert "build_embeddings.py" in capsys.readouterr().err


def test_strategy_and_semantic_are_mutually_exclusive(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        main(["query", "--strategy", "bm25", "--semantic", "glove"])

    assert error.value.code == 2
    assert "choose either --strategy bm25 or --semantic glove, not both" in (
        capsys.readouterr().err
    )


def test_minilm_is_reserved_with_clear_error(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        main(["query", "--semantic", "minilm"])

    assert error.value.code == 2
    assert (
        "MiniLM backend not implemented yet — use --semantic glove"
        in capsys.readouterr().err
    )
