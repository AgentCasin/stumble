"""Build a curated synonym data file from a raw WordNet JSON export."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stumble.cleaner import STOPWORDS, clean, tokenize
from stumble.corpus import load_documents

POS_FRAGMENTS = frozenset({"n", "v", "adj", "s", "r"})


@dataclass(frozen=True)
class BuildStats:
    """Counts and coverage collected while building synonym data."""

    input_entries: int
    invalid_keys: int = 0
    stopword_keys: int = 0
    invalid_synonym_values: int = 0
    pos_fragment_values: int = 0
    corpus_dropped_entries: int = 0
    capped_synonyms: int = 0
    corpus_vocabulary_size: int = 0
    final_count: int = 0


def normalize_single_token(value: str) -> str | None:
    """Normalize a value to one cleaner-produced term, or reject it."""
    if not isinstance(value, str):
        return None
    if any(character.isspace() for character in value):
        return None
    if "-" in value or "'" in value:
        return None

    tokens = clean(value)
    if len(tokens) != 1:
        return None
    if not tokens[0]:
        return None
    return tokens[0]


def is_stopword_key(value: str) -> bool:
    """Return whether a key is one of the cleaner's stopwords."""
    tokens = tokenize(value.lower())
    return bool(tokens) and all(token in STOPWORDS for token in tokens)


def build_corpus_vocabulary(corpus_path: str | Path) -> set[str]:
    """Build the cleaner-normalized vocabulary for a corpus directory."""
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Corpus path is not a directory: {path}")

    try:
        documents = load_documents(path)
    except ValueError as error:
        if "No .txt or .md documents found" in str(error):
            return set()
        raise

    vocabulary: set[str] = set()
    for document in documents:
        vocabulary.update(clean(document.text))
    return vocabulary


def build_synonyms(
    wordnet: Mapping[str, object],
    corpus_vocabulary: set[str],
    max_synonyms: int = 3,
) -> tuple[dict[str, list[str]], BuildStats]:
    """Curate a raw WordNet mapping against a corpus vocabulary."""
    if max_synonyms < 0:
        raise ValueError("max-synonyms must be zero or greater")
    if not isinstance(wordnet, dict):
        raise TypeError("WordNet export must contain a JSON object")

    result: dict[str, list[str]] = {}
    input_entries = len(wordnet)
    invalid_keys = 0
    stopword_keys = 0
    invalid_synonym_values = 0
    pos_fragment_values = 0
    corpus_dropped_entries = 0
    capped_synonyms = 0

    for raw_key, raw_values in wordnet.items():
        if not isinstance(raw_key, str):
            invalid_keys += 1
            continue

        if is_stopword_key(raw_key):
            stopword_keys += 1
            continue

        key = normalize_single_token(raw_key)
        if key is None:
            invalid_keys += 1
            continue

        if not isinstance(raw_values, list):
            invalid_synonym_values += 1
            continue

        synonyms: list[str] = []
        seen: set[str] = set()
        for raw_value in raw_values:
            if not isinstance(raw_value, str):
                invalid_synonym_values += 1
                continue

            synonym = normalize_single_token(raw_value)
            if synonym is None:
                invalid_synonym_values += 1
                continue
            if synonym in POS_FRAGMENTS or len(synonym) == 1:
                pos_fragment_values += 1
                continue
            if synonym in seen:
                continue
            seen.add(synonym)
            synonyms.append(synonym)

        if len(synonyms) > max_synonyms:
            capped_synonyms += len(synonyms) - max_synonyms
            synonyms = synonyms[:max_synonyms]

        if key not in corpus_vocabulary and not any(
            synonym in corpus_vocabulary for synonym in synonyms
        ):
            corpus_dropped_entries += 1
            continue

        result[key] = synonyms

    stats = BuildStats(
        input_entries=input_entries,
        invalid_keys=invalid_keys,
        stopword_keys=stopword_keys,
        invalid_synonym_values=invalid_synonym_values,
        pos_fragment_values=pos_fragment_values,
        corpus_dropped_entries=corpus_dropped_entries,
        capped_synonyms=capped_synonyms,
        corpus_vocabulary_size=len(corpus_vocabulary),
        final_count=len(result),
    )
    return {key: result[key] for key in sorted(result)}, stats


def load_wordnet(path: str | Path) -> dict[str, object]:
    """Load and validate the root of a raw WordNet JSON export."""
    wordnet_path = Path(path)
    try:
        data = json.loads(wordnet_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read WordNet file {wordnet_path}: {error}"
        ) from error
    if not isinstance(data, dict):
        raise TypeError(f"WordNet export must contain a JSON object: {wordnet_path}")
    return data


def write_synonyms(path: str | Path, synonyms: dict[str, list[str]]) -> None:
    """Write stable, sorted JSON with a trailing newline."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        synonyms,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    )
    output_path.write_text(rendered + "\n", encoding="utf-8")


def render_summary(stats: BuildStats) -> str:
    """Render the CLI summary for one build."""
    coverage = (
        stats.final_count / stats.input_entries * 100 if stats.input_entries else 0.0
    )
    return "\n".join(
        (
            f"input entries: {stats.input_entries}",
            f"rejected keys (rule 1 - invalid key): {stats.invalid_keys}",
            f"rejected stopword keys (rule 2): {stats.stopword_keys}",
            f"dropped synonym values (rule 3 - invalid value): {stats.invalid_synonym_values}",
            f"dropped POS-fragment values (rule 4): {stats.pos_fragment_values}",
            f"dropped entries for zero corpus-relevant terms (rule 5): {stats.corpus_dropped_entries}",
            f"synonyms capped (rule 6): {stats.capped_synonyms}",
            f"final count: {stats.final_count}",
            f"corpus vocabulary size: {stats.corpus_vocabulary_size}",
            f"coverage estimate: {coverage:.2f}% ({stats.final_count}/{stats.input_entries} entries)",
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the synonym builder CLI."""
    parser = argparse.ArgumentParser(
        description="Curate a WordNet JSON export for the stumble engine."
    )
    parser.add_argument("--wordnet", required=True, help="Raw WordNet JSON export")
    parser.add_argument("--corpus", required=True, help="Corpus directory")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "synonyms.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--max-synonyms",
        type=int,
        default=3,
        help="Maximum surviving synonyms per key",
    )
    args = parser.parse_args(argv)

    try:
        if args.max_synonyms < 0:
            parser.error("--max-synonyms must be zero or greater")
        wordnet = load_wordnet(args.wordnet)
        corpus_vocabulary = build_corpus_vocabulary(args.corpus)
        synonyms, stats = build_synonyms(
            wordnet,
            corpus_vocabulary,
            args.max_synonyms,
        )
        write_synonyms(args.out, synonyms)
    except (OSError, ValueError, TypeError, NotADirectoryError) as error:
        parser.error(str(error))

    print(render_summary(stats))
    print(f"wrote: {args.out}")
    if stats.corpus_vocabulary_size == 0:
        print("warning: corpus is empty; zero entries were kept")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
