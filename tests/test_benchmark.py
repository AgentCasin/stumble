import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.run_benchmark import (
    BenchmarkQuestion,
    MetricSummary,
    calculate_metrics,
    load_questions,
    main,
    render_report,
)
from stumble.engine import Result


class FakeEngine:
    """Return a fixed ranking without loading a document corpus."""

    def __init__(self, filenames: list[str]) -> None:
        """Store the ranked filenames."""
        self._filenames = filenames
        self.last_gate_eligible_count = 0
        self.last_gate_excluded_count = 0

    def search(self, query: str, top_k: int = 3) -> list[Result]:
        """Return the configured filenames in ranking order."""
        return [Result(filename, 1.0) for filename in self._filenames[:top_k]]


def _load_question(
    tmp_path: Path, also_acceptable: list[str] | None = None
) -> list[BenchmarkQuestion]:
    """Write and load one benchmark question in the temporary directory."""
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 1,
                        "query": "find the route",
                        "stratum": "paraphrase",
                        "expected_file": "correct.md",
                        "also_acceptable": also_acceptable or [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return load_questions(questions_path)


def test_all_correct_engine_has_perfect_metrics(tmp_path: Path) -> None:
    """Return exact perfect metrics for a fully correct fake ranking."""
    questions = _load_question(tmp_path)

    summaries = calculate_metrics(
        questions, FakeEngine(["correct.md", "other.md"])
    ).summaries

    assert summaries["All questions"] == MetricSummary(1.0, 1.0, 1.0, 1.0)
    assert summaries["paraphrase"] == MetricSummary(1.0, 1.0, 1.0, 1.0)


def test_second_ranked_correct_file_has_half_mrr(tmp_path: Path) -> None:
    """Score a second-ranked relevant result with reciprocal rank one half."""
    questions = _load_question(tmp_path)

    summaries = calculate_metrics(
        questions, FakeEngine(["wrong.md", "correct.md"])
    ).summaries

    metrics = summaries["All questions"]
    assert metrics.accuracy_at_1 == 0.0
    assert metrics.accuracy_at_3 == 1.0
    assert metrics.mrr == 0.5
    assert metrics.recall_at_3 == 1.0


def test_unretrieved_correct_file_has_zero_mrr(tmp_path: Path) -> None:
    """Return zero MRR when no ranked result is relevant."""
    questions = _load_question(tmp_path)

    summaries = calculate_metrics(questions, FakeEngine(["wrong.md"])).summaries

    assert summaries["All questions"].mrr == 0.0


def test_recall_at_three_counts_distinct_relevant_files(tmp_path: Path) -> None:
    """Average recall@3 across questions with multiple relevant filenames."""
    questions = _load_question(tmp_path, ["acceptable.md"])

    summaries = calculate_metrics(questions, FakeEngine(["acceptable.md"])).summaries

    metrics = summaries["All questions"]
    assert metrics.accuracy_at_1 == 1.0
    assert metrics.mrr == 1.0
    assert metrics.recall_at_3 == 0.5


def test_report_contains_overall_and_each_stratum(tmp_path: Path) -> None:
    """Render the required metric columns for overall and per-stratum results."""
    questions = _load_question(tmp_path)
    summaries = calculate_metrics(questions, FakeEngine(["correct.md"])).summaries

    report = render_report(summaries)

    assert "| Stratum | accuracy@1 | accuracy@3 | MRR | recall@3 |" in report
    assert "| All questions | 1.000 | 1.000 | 1.000 | 1.000 |" in report
    for stratum in ("verbatim", "paraphrase", "colloquial", "impossible"):
        assert f"| {stratum} |" in report


def test_load_questions_accepts_utf8_bom(tmp_path: Path) -> None:
    """Read question JSON saved with a Windows UTF-8 byte-order mark."""
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 1,
                        "query": "find route",
                        "stratum": "verbatim",
                        "expected_file": "route.md",
                        "also_acceptable": [],
                    }
                ]
            }
        ),
        encoding="utf-8-sig",
    )

    assert load_questions(questions_path)[0].expected_file == "route.md"


def test_sample_question_set_loads_with_versioned_strata() -> None:
    """Load the committed, versioned sample question set."""
    question_path = (
        Path(__file__).parents[1] / "data" / "sample" / "test_questions.json"
    )

    questions = load_questions(question_path)

    data = json.loads(question_path.read_text(encoding="utf-8"))
    assert data["version"] == "benchmark-v1-sample"
    assert len(questions) == len(data["questions"])
    assert {question.stratum for question in questions} == {
        "verbatim",
        "paraphrase",
        "colloquial",
        "impossible",
    }


def test_missing_stratum_error_names_file_question_and_field(tmp_path: Path) -> None:
    """Explain which question file and ID has a missing stratum."""
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 29,
                        "query": "find the route",
                        "expected_file": "route.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as error:
        load_questions(questions_path)

    message = str(error.value)
    assert str(questions_path) in message
    assert "29" in message
    assert "missing" in message
    assert "stratum" in message


def test_synonym_expansion_is_opt_in_and_changes_benchmark_ranking(
    tmp_path: Path, monkeypatch
) -> None:
    """Disable a present synonym file through the benchmark CLI."""
    data_directory = tmp_path / "data"
    corpus_directory = tmp_path / "corpus"
    data_directory.mkdir()
    corpus_directory.mkdir()
    (data_directory / "synonyms.json").write_text(
        json.dumps({"route": ["path", "way"]}), encoding="utf-8"
    )
    (corpus_directory / "a_route.md").write_text("route", encoding="utf-8")
    (corpus_directory / "z_path.md").write_text("path", encoding="utf-8")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "query": "path",
                        "stratum": "verbatim",
                        "expected_file": "z_path.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    assert (
        main(["--corpus", str(corpus_directory), "--questions", str(questions_path)])
        == 0
    )
    without_expansion_report = (tmp_path / "results.md").read_text(encoding="utf-8")

    assert (
        main(
            [
                "--corpus",
                str(corpus_directory),
                "--questions",
                str(questions_path),
                "--expand-synonyms",
            ]
        )
        == 0
    )
    with_expansion_report = (tmp_path / "results.md").read_text(encoding="utf-8")

    assert (
        "Configuration: expansion=off semantic=none strategy=overlap gate=on"
        in without_expansion_report
    )
    assert (
        "Configuration: expansion=on semantic=none strategy=overlap gate=on"
        in with_expansion_report
    )
    assert "| answerable | 1 | 1.000 |" in without_expansion_report
    assert "| answerable | 1 | 0.000 |" in with_expansion_report
    assert "| verbatim | 1 |" in without_expansion_report
    for stratum in ("paraphrase", "colloquial", "impossible"):
        assert f"| {stratum} | 0 |" in without_expansion_report


def test_semantic_benchmark_passthrough_records_configuration(
    tmp_path: Path, monkeypatch
) -> None:
    data_directory = tmp_path / "data"
    corpus_directory = tmp_path / "corpus"
    data_directory.mkdir()
    corpus_directory.mkdir()
    (data_directory / "embeddings.json").write_text(
        json.dumps(
            {
                "format": "embeddings-v1",
                "dim": 300,
                "scale": 127,
                "terms": {
                    "route": [127] + [0] * 299,
                    "path": [127] + [0] * 299,
                },
                "term_count": 2,
            }
        ),
        encoding="utf-8",
    )
    (corpus_directory / "route.md").write_text("route", encoding="utf-8")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "query": "path",
                        "stratum": "verbatim",
                        "expected_file": "route.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    assert (
        main(
            [
                "--corpus",
                str(corpus_directory),
                "--questions",
                str(questions_path),
                "--semantic",
                "glove",
                "--expand-synonyms",
            ]
        )
        == 0
    )

    report = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert (
        "Configuration: expansion=ignored semantic=glove-300d "
        "strategy=embedding gate=on vector-dtype=int8" in report
    )
    assert "| Stratum | questions | accuracy@1 |" in report


def test_minilm_benchmark_uses_encoder_and_reports_gate_counts(
    tmp_path: Path, monkeypatch
) -> None:
    class FakeEncoder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            vectors = {
                "vehicle fast": [0.98, 0.2],
                "distant concept": [0.99, 0.1],
                "vehicle quick": [1.0, 0.0],
            }
            return [vectors[text] for text in texts]

    corpus_directory = tmp_path / "corpus"
    corpus_directory.mkdir()
    (corpus_directory / "close.md").write_text("vehicle fast", encoding="utf-8")
    (corpus_directory / "excluded.md").write_text("distant concept", encoding="utf-8")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": 1,
                        "query": "vehicle quick",
                        "stratum": "paraphrase",
                        "expected_file": "close.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("scripts.run_benchmark.get_encoder", FakeEncoder)

    assert (
        main(
            [
                "--corpus",
                str(corpus_directory),
                "--questions",
                str(questions_path),
                "--semantic",
                "minilm",
            ]
        )
        == 0
    )

    report = (tmp_path / "results.md").read_text(encoding="utf-8")
    rows = list(
        csv.DictReader(
            (tmp_path / "results_detail.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert (
        "Configuration: expansion=ignored semantic=minilm "
        "strategy=embedding gate=on" in report
    )
    assert "Lexical gate: 1 eligible document-query pairs; 1 excluded." in report
    assert rows[0]["top1_filename"] == "close.md"

    assert (
        main(
            [
                "--corpus",
                str(corpus_directory),
                "--questions",
                str(questions_path),
                "--semantic",
                "minilm",
                "--no-gate",
            ]
        )
        == 0
    )
    ungated_report = (tmp_path / "results.md").read_text(encoding="utf-8")
    ungated_rows = list(
        csv.DictReader(
            (tmp_path / "results_detail.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert (
        "Configuration: expansion=ignored semantic=minilm strategy=embedding gate=off"
        in ungated_report
    )
    assert (
        "Lexical gate: 2 eligible document-query pairs; 0 excluded." in ungated_report
    )
    assert ungated_rows[0]["top1_filename"] == "excluded.md"


def test_minilm_benchmark_missing_extra_is_reported_without_traceback(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    corpus_directory = tmp_path / "corpus"
    corpus_directory.mkdir()
    (corpus_directory / "note.md").write_text("vehicle fast", encoding="utf-8")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "query": "vehicle quick",
                        "stratum": "paraphrase",
                        "expected_file": "note.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    message = (
        "MiniLM backend requires the optional 'semantic' extra — install with "
        "'uv sync --extra semantic'"
    )

    def missing_encoder():
        raise ImportError(message)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("scripts.run_benchmark.get_encoder", missing_encoder)

    with pytest.raises(SystemExit) as error:
        main(
            [
                "--corpus",
                str(corpus_directory),
                "--questions",
                str(questions_path),
                "--semantic",
                "minilm",
            ]
        )

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert message in stderr
    assert "Traceback" not in stderr


def test_run_writes_input_metadata_and_deterministic_detail_csv(
    tmp_path: Path, monkeypatch
) -> None:
    """Record question-set identity and stable per-query evidence."""
    corpus_directory = tmp_path / "corpus"
    corpus_directory.mkdir()
    (corpus_directory / "route.md").write_text(
        "The route is short and clear.", encoding="utf-8"
    )
    (corpus_directory / "other.md").write_text(
        "A route appears here.", encoding="utf-8"
    )
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "version": "test-v1",
                "questions": [
                    {
                        "id": 1,
                        "query": "the route clear",
                        "stratum": "verbatim",
                        "expected_file": "route.md",
                    },
                    {
                        "id": 2,
                        "query": "find a teleport",
                        "stratum": "impossible",
                        "expected_file": None,
                    },
                    {
                        "id": 3,
                        "query": "route",
                        "stratum": "paraphrase",
                        "expected_file": "missing.md",
                        "also_acceptable": ["route.md"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    arguments = ["--corpus", str(corpus_directory), "--questions", str(questions_path)]

    assert main(arguments) == 0
    first_report = (tmp_path / "results.md").read_bytes()
    first_details = (tmp_path / "results_detail.csv").read_bytes()
    assert main(arguments) == 0
    second_report = (tmp_path / "results.md").read_bytes()
    second_details = (tmp_path / "results_detail.csv").read_bytes()

    report = first_report.decode("utf-8")
    assert (
        "Configuration: expansion=off semantic=none strategy=overlap gate=on" in report
    )
    assert "Question set: questions.json" in report
    assert (
        f"Question set SHA-256: {hashlib.sha256(questions_path.read_bytes()).hexdigest()}"
        in report
    )
    assert "Strategy: overlap" in report
    assert "Corpus documents: 2" in report
    assert "Run date: " in report

    rows = list(csv.DictReader(first_details.decode("utf-8").splitlines()))
    assert len(rows) == 3
    assert all(row["strategy"] == "overlap" for row in rows)
    assert rows[0]["question_id"] == "1"
    assert rows[0]["expected_rank"] == "1"
    assert rows[0]["reciprocal_rank"] == "1.000000"
    assert rows[0]["expected_score"] == "1.000000"
    assert rows[0]["score_margin_to_next"] == "0.500000"
    assert rows[0]["content_term_coverage"] == "2/2"
    assert rows[0]["top1_filename"] == "route.md"
    assert rows[1]["expected_rank"] == "n/a"
    assert rows[1]["reciprocal_rank"] == "0.000000"
    assert rows[1]["expected_score"] == "n/a"
    assert rows[1]["stratum"] == "impossible"
    assert rows[2]["expected_rank"] == "n/a"
    assert rows[2]["reciprocal_rank"] == "0.000000"
    assert all(row["stratum"] != "answerable" for row in rows)
    for row in rows:
        if row["reciprocal_rank"] == "n/a":
            assert row["expected_rank"] == "n/a"
            assert row["stratum"] == "impossible"
        else:
            reciprocal_rank = float(row["reciprocal_rank"])
            if row["expected_rank"] == "n/a":
                assert reciprocal_rank == 0
            else:
                assert row["reciprocal_rank"] == (
                    f"{1 / int(row['expected_rank']):.6f}"
                )
    assert first_report == second_report
    assert first_details == second_details
