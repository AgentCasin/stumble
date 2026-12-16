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
                    "alias": [127, 0, 0, 0],
                },
                "term_count": 4,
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


def test_show_snippets_selects_best_line_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(
        tmp_path,
        "apple apple is repeated\n"
        "banana is an alternative\n"
        "apple banana is the best match\n"
        "banana apple ties the best match",
    )
    arguments = ["apple banana", "--path", str(corpus), "--show-snippets"]

    assert main(arguments) == 0
    first_output = capsys.readouterr().out

    assert main(arguments) == 0
    second_output = capsys.readouterr().out

    assert first_output == (" 1.000  note.md\n  > apple banana is the best match\n")
    assert second_output == first_output


def test_show_snippets_truncates_long_lines(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path, f"apple {'x' * 150}")

    assert main(["apple", "--path", str(corpus), "--show-snippets"]) == 0

    snippet_line = capsys.readouterr().out.splitlines()[1]
    assert len(snippet_line.removeprefix("  > ")) == 120
    assert snippet_line.endswith("...")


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
    (corpus / "similar.md").write_text("alias", encoding="utf-8")
    _write_embeddings(tmp_path / "data" / "embeddings.json")

    assert (
        main(["postgres database", "--path", str(corpus), "--semantic", "glove"]) == 0
    )

    output = capsys.readouterr().out
    assert output.startswith(" 1.000  postgres.md\n")

    assert (
        main(
            [
                "postgres database",
                "--path",
                str(corpus),
                "--semantic",
                "glove",
                "--no-gate",
            ]
        )
        == 0
    )
    assert "similar.md\n" in capsys.readouterr().out


def test_no_gate_includes_high_similarity_document_without_query_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    class FakeEncoder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            vectors = {
                "alpha": [1.0, 0.0],
                "beta": [0.99, 0.1],
            }
            return [vectors[text] for text in texts]

    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "alpha.md").write_text("alpha", encoding="utf-8")
    (corpus / "beta.md").write_text("beta", encoding="utf-8")
    monkeypatch.setattr("stumble.cli.get_encoder", FakeEncoder)

    assert main(["alpha", "--path", str(corpus), "--semantic", "minilm"]) == 0
    default_output = capsys.readouterr().out

    assert (
        main(
            [
                "alpha",
                "--path",
                str(corpus),
                "--semantic",
                "minilm",
                "--no-gate",
            ]
        )
        == 0
    )
    ungated_output = capsys.readouterr().out

    assert default_output == " 1.000  alpha.md\n"
    assert ungated_output.startswith(" 1.000  alpha.md\n")
    assert "beta.md\n" in ungated_output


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
    for backend in ("glove", "minilm"):
        with pytest.raises(SystemExit) as error:
            main(["query", "--strategy", "bm25", "--semantic", backend])

        assert error.value.code == 2
        assert (
            f"choose either --strategy bm25 or --semantic {backend}, not both"
            in capsys.readouterr().err
        )


def test_minilm_ranks_semantically_close_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    class FakeEncoder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            vectors = {
                "vehicle fast": [1.0, 0.0],
                "vehicle slow": [0.2, 0.98],
                "vehicle quick": [1.0, 0.0],
            }
            return [vectors[text] for text in texts]

    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "close.md").write_text("vehicle fast", encoding="utf-8")
    (corpus / "far.md").write_text("vehicle slow", encoding="utf-8")
    monkeypatch.setattr("stumble.cli.get_encoder", FakeEncoder)

    assert (
        main(
            [
                "vehicle quick",
                "--path",
                str(corpus),
                "--semantic",
                "minilm",
            ]
        )
        == 0
    )

    assert capsys.readouterr().out.startswith(" 1.000  close.md\n")


def test_minilm_missing_extra_is_reported_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = _make_corpus(tmp_path)
    message = (
        "MiniLM backend requires the optional 'semantic' extra — install with "
        "'uv sync --extra semantic'"
    )

    def missing_encoder():
        raise ImportError(message)

    monkeypatch.setattr("stumble.cli.get_encoder", missing_encoder)
    with pytest.raises(SystemExit) as error:
        main(["apple", "--path", str(corpus), "--semantic", "minilm"])

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert message in stderr
    assert "Traceback" not in stderr


def test_minilm_help_documents_local_setup_and_offline_use(
    capsys,
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--help"])

    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "~90MB" in help_text
    assert "offline afterward" in help_text
    assert "no query data off-device" in help_text
    assert (
        "disable the lexical eligibility gate for the embedding path (ablation switch)"
    ) in help_text


def test_minilm_help_documentation_is_present_in_benchmark(capsys) -> None:
    from scripts.run_benchmark import main as benchmark_main

    with pytest.raises(SystemExit) as error:
        benchmark_main(["--help"])

    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "~90MB" in help_text
    assert "offline afterward" in help_text
    assert "no query data off-device" in help_text
    assert (
        "disable the lexical eligibility gate for the embedding path (ablation switch)"
    ) in help_text


def test_not_implemented_message_is_absent_from_runtime_sources() -> None:
    source_root = Path(__file__).parents[1]
    runtime_directories = (source_root / "src", source_root / "scripts")

    assert all(
        "not implemented yet" not in path.read_text(encoding="utf-8").lower()
        for directory in runtime_directories
        for path in directory.rglob("*.py")
    )
