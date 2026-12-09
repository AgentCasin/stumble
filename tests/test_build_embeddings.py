import json
from pathlib import Path

from scripts.build_embeddings import (
    build_embeddings,
    cosine,
    load_embeddings,
    main,
    write_embeddings,
)


def test_fake_vectors_quantize_reload_and_measure_cosine(tmp_path: Path) -> None:
    glove = tmp_path / "vectors.txt"
    glove.write_text(
        "alpha 1 0 0 0\nbeta 0.99 0.01 0 0\ngamma 0 1 0 0\n",
        encoding="utf-8",
    )
    payload, stats = build_embeddings(glove, dim=4)
    output = tmp_path / "embeddings.json"
    write_embeddings(output, payload)

    loaded = load_embeddings(output)
    terms = loaded["terms"]
    assert isinstance(terms, dict)
    assert stats.terms_kept == 3
    assert cosine(terms["alpha"], terms["beta"]) > 0.99
    assert cosine(terms["alpha"], terms["gamma"]) < 0.1


def test_max_terms_cap_is_file_ordered(tmp_path: Path) -> None:
    glove = tmp_path / "vectors.txt"
    glove.write_text(
        "first 1 0\nsecond 0 1\nthird 1 1\n",
        encoding="utf-8",
    )

    payload, stats = build_embeddings(glove, dim=2, max_terms=2)

    assert stats.terms_kept == 2
    assert stats.capped_terms == 1
    assert payload["term_count"] == 2
    assert set(payload["terms"]) == {"first", "second"}


def test_malformed_and_invalid_token_lines_are_skipped_with_counts(
    tmp_path: Path,
) -> None:
    glove = tmp_path / "vectors.txt"
    glove.write_text(
        "good 1 0 0 0\n"
        "wrong-size 1 0\n"
        "badfloats x 0 0 0\n"
        "bad-token 1 0 0 0\n"
        "another 0 1 0 0\n",
        encoding="utf-8",
    )

    payload, stats = build_embeddings(glove, dim=4)

    assert set(payload["terms"]) == {"another", "good"}
    assert stats.malformed_lines == 2
    assert stats.invalid_token_lines == 1
    assert stats.terms_dropped == 3


def test_output_is_deterministic_and_has_trailing_newline(tmp_path: Path) -> None:
    glove = tmp_path / "vectors.txt"
    glove.write_text("zeta 1 0\nalpha 0 1\n", encoding="utf-8")
    payload, _ = build_embeddings(glove, dim=2)
    output = tmp_path / "embeddings.json"

    write_embeddings(output, payload)
    first = output.read_bytes()
    write_embeddings(output, payload)

    assert output.read_bytes() == first
    assert first.endswith(b"\n")
    assert list(json.loads(first)["terms"]) == ["alpha", "zeta"]


def test_cli_builds_300d_embeddings_and_records_dimension(
    tmp_path: Path,
) -> None:
    glove = tmp_path / "vectors-300d.txt"
    glove.write_text(
        "alpha " + " ".join(["1"] + ["0"] * 299) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "embeddings.json"

    assert (
        main(
            [
                "--glove",
                str(glove),
                "--dim",
                "300",
                "--out",
                str(output),
            ]
        )
        == 0
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["dim"] == 300
    assert len(payload["terms"]["alpha"]) == 300
    assert payload["terms"]["alpha"][0] == 127
