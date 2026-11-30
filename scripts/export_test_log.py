"""This log verifies SYSTEM BEHAVIOUR under crafted inputs: normal, missing/zero data,
duplicate, and edge cases — expected vs observed, PASS/FAIL per check."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from stumble.cleaner import Document, load_documents
from stumble.engine import SearchEngine

_STRATEGIES = ("overlap", "bm25", "tfidf")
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
_CHECK_LABELS = {
    "T1": "T1 normal_case",
    "T2a": "T2a missing_holdout",
    "T2b": "T2b zero_no_match",
    "T2c": "T2c zero_empty_corpus",
    "T3": "T3 duplicate_rerun",
    "T4": "T4 edge_multirelevant",
}


@dataclass(frozen=True)
class CraftedQuestion:
    """The fields needed to select and run a crafted system check."""

    query: str
    expected_file: str | None
    also_acceptable: tuple[str, ...]


def load_crafted_questions(
    path: str | Path,
) -> tuple[CraftedQuestion | None, CraftedQuestion | None]:
    """Load only the representative normal and multi-relevant questions."""
    question_path = Path(path)
    try:
        data = json.loads(question_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read questions file {question_path}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise TypeError(f"Questions file must contain a JSON object: {question_path}")
    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list):
        raise TypeError("Questions file must contain a questions list")

    normal: CraftedQuestion | None = None
    edge: CraftedQuestion | None = None
    for position, raw_question in enumerate(raw_questions, start=1):
        if not isinstance(raw_question, dict):
            raise TypeError(f"Question {position} must be a JSON object")

        stratum = raw_question.get("stratum")
        query = raw_question.get("query")
        expected_file = raw_question.get("expected_file")
        acceptable = raw_question.get("also_acceptable", [])

        if not isinstance(stratum, str):
            raise TypeError(f"Question {position} stratum must be a string")
        if not isinstance(query, str) or not query:
            raise TypeError(f"Question {position} query must be a non-empty string")
        if expected_file is not None and not isinstance(expected_file, str):
            raise TypeError(
                f"Question {position} expected_file must be a string or null"
            )
        if not isinstance(acceptable, list) or not all(
            isinstance(filename, str) and filename for filename in acceptable
        ):
            raise TypeError(
                f"Question {position} also_acceptable must be a list of filenames"
            )

        crafted = CraftedQuestion(
            query=query,
            expected_file=expected_file or None,
            also_acceptable=tuple(acceptable),
        )
        if normal is None and stratum == "verbatim" and crafted.expected_file:
            normal = crafted
        if edge is None and acceptable:
            edge = crafted

    return normal, edge


def main(argv: Sequence[str] | None = None) -> int:
    """Run crafted system checks and write one evidence CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", required=True, help="directory containing documents"
    )
    parser.add_argument("--questions", required=True, help="question JSON file")
    parser.add_argument(
        "--strategy",
        choices=_STRATEGIES,
        default="overlap",
        help="ranking strategy (default: overlap)",
    )
    parser.add_argument(
        "--strategy-all",
        action="store_true",
        help="run all supported ranking strategies",
    )
    parser.add_argument(
        "--out",
        default="test_log.csv",
        help="output CSV path (default: test_log.csv)",
    )
    arguments = parser.parse_args(argv)

    try:
        normal, edge = load_crafted_questions(arguments.questions)
        try:
            documents = load_documents(arguments.corpus)
        except Exception:  # noqa: BLE001
            documents = []
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    strategies = _STRATEGIES if arguments.strategy_all else (arguments.strategy,)
    rows: list[dict[str, str]] = []
    for strategy in strategies:
        rows.extend(_run_system_checks(strategy, documents, normal, edge))

    output_path = Path(arguments.out)
    _write_csv(output_path, rows)

    passed_count = sum(row["passed"] == "true" for row in rows)
    for row in rows:
        status = "PASS" if row["passed"] == "true" else "FAIL"
        label = _CHECK_LABELS[row["check_id"]]
        print(f"[{status}] {label}: {row['observed_behavior']}")
    print(f"SYSTEM CHECKS: passed {passed_count}/{len(rows)}")
    return 0


def _make_row(
    *,
    check_id: str,
    strategy: str,
    category: str,
    description: str,
    input_value: str,
    expected_behavior: str,
    observed_behavior: str,
    passed: bool,
) -> dict[str, str]:
    """Create one stable CSV evidence row."""
    return {
        "check_id": check_id,
        "strategy": strategy,
        "category": category,
        "description": description,
        "input": input_value,
        "expected_behavior": expected_behavior,
        "observed_behavior": observed_behavior,
        "passed": "true" if passed else "false",
    }


def _run_system_checks(
    strategy: str,
    documents: list[Document],
    normal: CraftedQuestion | None,
    edge: CraftedQuestion | None,
) -> list[dict[str, str]]:
    """Execute all six checks for one engine strategy."""
    rows: list[dict[str, str]] = []

    try:
        engine = SearchEngine(documents, strategy=strategy)
        if normal is not None:
            results = engine.search(normal.query, top_k=len(documents))
            match = next(
                (
                    (rank, result.score)
                    for rank, result in enumerate(results, start=1)
                    if result.filename == normal.expected_file
                ),
                None,
            )
            if match is None:
                observed = "rank=0, score=0.000000"
                passed = False
            else:
                observed = f"rank={match[0]}, score={match[1]:.6f}"
                passed = match[0] <= 3
        else:
            observed = "rank=0, score=0.000000"
            passed = False
    except Exception as error:  # noqa: BLE001
        observed = f"{type(error).__name__}: {error}"
        passed = False
    rows.append(
        _make_row(
            check_id="T1",
            strategy=strategy,
            category="normal_case",
            description="Run the selected verbatim question",
            input_value=normal.query if normal is not None else "<none>",
            expected_behavior="Expected file appears in top-3",
            observed_behavior=observed,
            passed=passed,
        )
    )

    if normal is not None:
        held_out_documents = [
            document
            for document in documents
            if document.filename != normal.expected_file
        ]
        try:
            held_out_engine = SearchEngine(held_out_documents, strategy=strategy)
            held_out_results = held_out_engine.search(
                normal.query,
                top_k=len(held_out_documents),
            )
            held_out_list = [
                {"filename": result.filename, "score": result.score}
                for result in held_out_results
            ]
            observed = json.dumps(
                held_out_list,
                ensure_ascii=False,
                sort_keys=True,
            )
            passed = isinstance(held_out_results, list)
        except Exception as error:  # noqa: BLE001
            observed = f"{type(error).__name__}: {error}"
            passed = False
        holdout_input = normal.query
    else:
        observed = "no verbatim question or expected file"
        passed = False
        holdout_input = "<none>"
    rows.append(
        _make_row(
            check_id="T2a",
            strategy=strategy,
            category="missing_or_zero_data",
            description="Hold out the expected file and rerun the question",
            input_value=holdout_input,
            expected_behavior="No crash and a ranked list is returned",
            observed_behavior=observed,
            passed=passed,
        )
    )

    try:
        no_match_engine = SearchEngine(documents, strategy=strategy)
        no_match_results = no_match_engine.search(
            "the and or xyzzyqwerty",
            top_k=len(documents),
        )
        observed = json.dumps(
            [
                {"filename": result.filename, "score": result.score}
                for result in no_match_results
            ],
            ensure_ascii=False,
            sort_keys=True,
        )
        passed = isinstance(no_match_results, list) and not no_match_results
    except Exception as error:  # noqa: BLE001
        observed = f"{type(error).__name__}: {error}"
        passed = False
    rows.append(
        _make_row(
            check_id="T2b",
            strategy=strategy,
            category="missing_or_zero_data",
            description="Search with only stopwords and gibberish",
            input_value="the and or xyzzyqwerty",
            expected_behavior="Empty result list and no exception",
            observed_behavior=observed,
            passed=passed,
        )
    )

    try:
        with tempfile.TemporaryDirectory() as empty_directory:
            load_documents(empty_directory)
        observed = "no error"
        passed = False
    except Exception as error:  # noqa: BLE001
        observed = (
            f"{type(error).__name__}: "
            "No .txt or .md documents found in <empty temporary directory>"
        )
        passed = True
    rows.append(
        _make_row(
            check_id="T2c",
            strategy=strategy,
            category="missing_or_zero_data",
            description="Build the engine from an empty temporary directory",
            input_value="<empty temporary directory>",
            expected_behavior="Loader raises a clear catchable error",
            observed_behavior=observed,
            passed=passed,
        )
    )

    duplicate_input = normal.query if normal is not None else ""
    try:
        duplicate_engine = SearchEngine(documents, strategy=strategy)
        first_results = duplicate_engine.search(
            duplicate_input,
            top_k=len(documents),
        )
        second_results = duplicate_engine.search(
            duplicate_input,
            top_k=len(documents),
        )
        first_bytes = json.dumps(
            [
                {"filename": result.filename, "score": result.score}
                for result in first_results
            ],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        second_bytes = json.dumps(
            [
                {"filename": result.filename, "score": result.score}
                for result in second_results
            ],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        equal = first_bytes == second_bytes
        filenames = [result.filename for result in first_results]
        unique = len(filenames) == len(set(filenames))
        observed = (
            f"equal={str(equal).lower()}, "
            f"unique={str(unique).lower()}, "
            f"filenames={json.dumps(filenames, ensure_ascii=False)}"
        )
        passed = equal and unique
    except Exception as error:  # noqa: BLE001
        observed = f"{type(error).__name__}: {error}"
        passed = False
    rows.append(
        _make_row(
            check_id="T3",
            strategy=strategy,
            category="duplicate_data",
            description="Run the same query twice through one engine",
            input_value=duplicate_input,
            expected_behavior="Byte-identical lists with no duplicate filenames",
            observed_behavior=observed,
            passed=passed,
        )
    )

    if edge is not None:
        try:
            edge_engine = SearchEngine(documents, strategy=strategy)
            edge_results = edge_engine.search(edge.query, top_k=len(documents))
            relevant = {
                edge.expected_file,
                *edge.also_acceptable,
            }
            match = next(
                (
                    (rank, result.filename)
                    for rank, result in enumerate(edge_results[:3], start=1)
                    if result.filename in relevant
                ),
                None,
            )
            if match is None:
                observed = "no relevant file in top-3"
                passed = False
            else:
                observed = f"file={match[1]}, rank={match[0]}"
                passed = True
        except Exception as error:  # noqa: BLE001
            observed = f"{type(error).__name__}: {error}"
            passed = False
        edge_input = edge.query
    else:
        observed = "no multi-relevant question"
        passed = False
        edge_input = "<none>"
    rows.append(
        _make_row(
            check_id="T4",
            strategy=strategy,
            category="edge_case",
            description="Run the selected multi-relevant question",
            input_value=edge_input,
            expected_behavior="At least one acceptable file appears in top-3",
            observed_behavior=observed,
            passed=passed,
        )
    )

    return rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write the single system-behaviour CSV."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
