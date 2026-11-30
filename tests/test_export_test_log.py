import csv
import json
from pathlib import Path

import pytest

from scripts.export_test_log import main

_COLUMNS = (
    "check_id",
    "strategy",
    "category",
    "description",
    "input",
    "expected_behavior",
    "observed_behavior",
    "passed",
)


def _write_healthy_inputs(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a_alpha.txt").write_text("alpha", encoding="utf-8")
    (corpus / "b_beta.txt").write_text("beta common", encoding="utf-8")
    (corpus / "c_gamma.txt").write_text("gamma common", encoding="utf-8")
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 1,
                        "stratum": "verbatim",
                        "query": "alpha",
                        "expected_file": "a_alpha.txt",
                    },
                    {
                        "id": 2,
                        "stratum": "paraphrase",
                        "query": "common",
                        "expected_file": "b_beta.txt",
                        "also_acceptable": ["c_gamma.txt"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return corpus, questions


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_healthy_strategy_all_writes_single_csv_with_all_checks(
    tmp_path: Path, capsys
) -> None:
    corpus, questions = _write_healthy_inputs(tmp_path)
    output = tmp_path / "test_log.csv"

    assert (
        main(
            [
                "--corpus",
                str(corpus),
                "--questions",
                str(questions),
                "--strategy-all",
                "--out",
                str(output),
            ]
        )
        == 0
    )

    rows = _read_rows(output)
    assert tuple(rows[0]) == _COLUMNS
    assert len(rows) == 18
    assert {row["check_id"] for row in rows} == {"T1", "T2a", "T2b", "T2c", "T3", "T4"}
    assert {row["strategy"] for row in rows} == {"overlap", "bm25", "tfidf"}
    assert all(row["passed"] == "true" for row in rows)

    stdout = capsys.readouterr().out
    assert "[PASS] T1 normal_case:" in stdout
    assert "SYSTEM CHECKS: passed 18/18" in stdout


def test_wrong_selected_expected_file_logs_t1_failure(tmp_path: Path, capsys) -> None:
    corpus, questions = _write_healthy_inputs(tmp_path)
    questions.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 1,
                        "stratum": "verbatim",
                        "query": "alpha",
                        "expected_file": "wrong.txt",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "wrong.csv"

    assert (
        main(
            [
                "--corpus",
                str(corpus),
                "--questions",
                str(questions),
                "--out",
                str(output),
            ]
        )
        == 0
    )

    rows = _read_rows(output)
    t1 = next(row for row in rows if row["check_id"] == "T1")
    assert t1["passed"] == "false"
    assert "[FAIL] T1 normal_case:" in capsys.readouterr().out


def test_empty_corpus_logs_loader_error_and_exits_zero(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "empty_corpus"
    corpus.mkdir()
    _, questions = _write_healthy_inputs(tmp_path)
    output = tmp_path / "empty.csv"

    assert (
        main(
            [
                "--corpus",
                str(corpus),
                "--questions",
                str(questions),
                "--out",
                str(output),
            ]
        )
        == 0
    )

    t2c = next(row for row in _read_rows(output) if row["check_id"] == "T2c")
    assert t2c["passed"] == "true"
    assert "ValueError" in t2c["observed_behavior"]
    assert "No .txt or .md documents" in t2c["observed_behavior"]


def test_duplicate_rerun_equality_and_uniqueness_are_observed(
    tmp_path: Path,
) -> None:
    corpus, questions = _write_healthy_inputs(tmp_path)
    output = tmp_path / "duplicate.csv"

    main(
        [
            "--corpus",
            str(corpus),
            "--questions",
            str(questions),
            "--out",
            str(output),
        ]
    )

    t3 = next(row for row in _read_rows(output) if row["check_id"] == "T3")
    assert "equal=true" in t3["observed_behavior"]
    assert "unique=true" in t3["observed_behavior"]
    assert t3["passed"] == "true"


def test_csv_and_stdout_contain_no_aggregated_metrics(tmp_path: Path, capsys) -> None:
    corpus, questions = _write_healthy_inputs(tmp_path)
    output = tmp_path / "separation.csv"

    main(
        [
            "--corpus",
            str(corpus),
            "--questions",
            str(questions),
            "--out",
            str(output),
        ]
    )

    csv_text = output.read_text(encoding="utf-8")
    stdout = capsys.readouterr().out
    for forbidden in ("mrr", "correct@", "correct_at_", "accuracy"):
        assert forbidden not in csv_text.lower()
        assert forbidden not in stdout.lower()


def test_two_runs_create_byte_identical_csv(tmp_path: Path) -> None:
    corpus, questions = _write_healthy_inputs(tmp_path)
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    arguments = [
        "--corpus",
        str(corpus),
        "--questions",
        str(questions),
    ]

    main([*arguments, "--out", str(first)])
    main([*arguments, "--out", str(second)])

    assert first.read_bytes() == second.read_bytes()


def test_unknown_strategy_is_rejected(tmp_path: Path, capsys) -> None:
    corpus, questions = _write_healthy_inputs(tmp_path)

    with pytest.raises(SystemExit) as error:
        main(
            [
                "--corpus",
                str(corpus),
                "--questions",
                str(questions),
                "--strategy",
                "unknown",
            ]
        )

    assert error.value.code == 2
    assert "invalid choice: 'unknown'" in capsys.readouterr().err
