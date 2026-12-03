import json
from pathlib import Path

from scripts.build_synonyms import (
    build_corpus_vocabulary,
    build_synonyms,
    main,
    write_synonyms,
)


def test_build_synonyms_rejects_each_junk_class(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "notes.txt").write_text(
        "route path highway the and",
        encoding="utf-8",
    )
    vocabulary = build_corpus_vocabulary(corpus)
    wordnet = {
        "route": ["path", "two words", "n", "X", "path", "highway"],
        "the": ["term"],
        "bad-key": ["term"],
        "can't": ["term"],
        "two words": ["term"],
        "missing": ["absent"],
        "Highway": ["road"],
    }

    result, stats = build_synonyms(wordnet, vocabulary, max_synonyms=3)

    assert result == {
        "highway": ["road"],
        "route": ["path", "highway"],
    }
    assert stats.invalid_keys == 3
    assert stats.stopword_keys == 1
    assert stats.invalid_synonym_values == 1
    assert stats.pos_fragment_values == 2
    assert stats.corpus_dropped_entries == 1
    assert stats.capped_synonyms == 0


def test_deterministic_output_and_stable_synonym_cap(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "notes.txt").write_text("alpha beta gamma delta", encoding="utf-8")
    wordnet = {
        "zeta": ["alpha", "beta", "gamma"],
        "alpha": ["delta", "beta", "gamma"],
    }
    vocabulary = build_corpus_vocabulary(corpus)

    first, stats = build_synonyms(wordnet, vocabulary, max_synonyms=2)
    output = tmp_path / "synonyms.json"
    write_synonyms(output, first)
    first_bytes = output.read_bytes()
    second, _ = build_synonyms(wordnet, vocabulary, max_synonyms=2)
    write_synonyms(output, second)

    assert output.read_bytes() == first_bytes
    assert output.read_text(encoding="utf-8").endswith("\n")
    assert list(second) == ["alpha", "zeta"]
    assert stats.capped_synonyms == 2


def test_empty_corpus_keeps_zero_entries_and_prints_clear_warning(
    tmp_path: Path, capsys
) -> None:
    wordnet_path = tmp_path / "wordnet.json"
    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()
    wordnet_path.write_text(
        json.dumps({"route": ["path"]}),
        encoding="utf-8",
    )
    output_path = tmp_path / "out" / "synonyms.json"

    assert (
        main(
            [
                "--wordnet",
                str(wordnet_path),
                "--corpus",
                str(corpus_path),
                "--out",
                str(output_path),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert json.loads(output_path.read_text(encoding="utf-8")) == {}
    assert "corpus vocabulary size: 0" in output
    assert "zero entries were kept" in output
