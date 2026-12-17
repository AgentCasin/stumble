"""Inverted-index retrieval, lexical scoring, and synonym expansion."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from stumble.cleaner import clean
from stumble.corpus import Document
from stumble.store import load_synonyms

LEXICAL_STRATEGIES = frozenset({"overlap", "bm25", "tfidf"})
_BM25_K1 = 1.5
_BM25_B = 0.75


class LexicalSearch:
    """Build and query the lexical inverted index for a document collection."""

    def __init__(
        self,
        documents: tuple[Document, ...],
        strategy: str,
        expand_synonyms: bool = False,
    ) -> None:
        self._strategy = strategy
        self._expand_synonyms_enabled = expand_synonyms
        self._synonyms: dict[str, frozenset[str]] = {}
        if expand_synonyms:
            store_path = Path.cwd() / "data" / "stumble.sqlite"
            synonym_path = Path.cwd() / "data" / "synonyms.json"
            if store_path.is_file():
                raw_synonyms = load_synonyms(store_path)
                self._synonyms = self._normalize_synonyms(raw_synonyms, store_path)
            else:
                self._synonyms = self._load_synonyms(synonym_path)
        self._index: dict[str, dict[str, int]] = defaultdict(dict)
        self._doc_lengths: dict[str, int] = {}

        for document in documents:
            terms = clean(document.text)
            if self._expand_synonyms_enabled:
                terms = self._expand_terms(terms)
            frequencies = Counter(terms)
            self._doc_lengths[document.filename] = len(terms)
            for term, frequency in frequencies.items():
                self._index[term][document.filename] = frequency

        self._document_count = len(documents)
        self._average_length = sum(self._doc_lengths.values()) / self._document_count

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Return normalized lexical scores ordered by score then filename."""
        normalized_query = clean(query)
        if self._expand_synonyms_enabled:
            normalized_query = self._expand_terms(normalized_query)
        query_terms = set(normalized_query)
        if not query_terms:
            return []

        candidate_names = self.eligible_document_names(query_terms)
        if not candidate_names:
            return []

        raw_scores = {
            filename: self._score(filename, query_terms) for filename in candidate_names
        }
        maximum = max(raw_scores.values())
        if maximum <= 0.0:
            return []

        results = [
            (filename, score / maximum) for filename, score in raw_scores.items()
        ]
        results.sort(key=lambda result: (-result[1], result[0]))
        return results[:top_k]

    @staticmethod
    def clean_query(query: str) -> set[str]:
        """Return the distinct cleaned terms used by lexical eligibility."""
        return set(clean(query))

    def eligible_document_names(self, query_terms: set[str]) -> set[str]:
        """Return documents sharing at least one cleaned query term."""
        eligible: set[str] = set()
        for term in query_terms:
            eligible.update(self._index.get(term, {}))
        return eligible

    def _score(self, filename: str, query_terms: set[str]) -> float:
        """Calculate a document's raw score for a set of query terms."""
        if self._strategy == "overlap":
            matches = sum(filename in self._index.get(term, {}) for term in query_terms)
            return matches / len(query_terms)

        score = 0.0
        document_length = self._doc_lengths[filename]
        for term in query_terms:
            term_frequencies = self._index.get(term)
            if term_frequencies is None or filename not in term_frequencies:
                continue

            frequency = term_frequencies[filename]
            document_frequency = len(term_frequencies)
            if self._strategy == "tfidf":
                inverse_document_frequency = 1.0 + math.log(
                    self._document_count / document_frequency
                )
                score += frequency * inverse_document_frequency
            else:
                inverse_document_frequency = math.log(
                    1.0
                    + (self._document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                normalization = _BM25_K1 * (
                    1.0 - _BM25_B + _BM25_B * document_length / self._average_length
                )
                score += inverse_document_frequency * (
                    frequency * (_BM25_K1 + 1.0) / (frequency + normalization)
                )
        return score

    def _expand_terms(self, terms: Iterable[str]) -> list[str]:
        """Expand terms through the configured synonym relation."""
        expanded: list[str] = []
        for term in terms:
            expanded.append(term)
            expanded.extend(sorted(self._synonyms.get(term, ())))
        return expanded

    @staticmethod
    def _load_synonyms(path: Path) -> dict[str, frozenset[str]]:
        """Read and validate an optional JSON synonym mapping."""
        if not path.exists():
            raise ValueError(
                f"Synonym expansion requested, but synonyms file is missing "
                f"({path}); run scripts/build_synonyms.py to create it"
            )

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read synonyms file {path}: {error}") from error

        if not isinstance(data, dict):
            raise TypeError(f"Synonyms file must contain a JSON object: {path}")

        return LexicalSearch._normalize_synonyms(data, path)

    @staticmethod
    def _normalize_synonyms(
        data: Mapping[str, object],
        source_path: Path,
    ) -> dict[str, frozenset[str]]:
        synonyms: dict[str, frozenset[str]] = {}
        for term, values in data.items():
            if (
                not isinstance(term, str)
                or not isinstance(values, list)
                or not all(isinstance(value, str) for value in values)
            ):
                raise ValueError(
                    "Synonyms file entries must map strings to string lists: "
                    f"{source_path}"
                )

            normalized_term = clean(term)
            if len(normalized_term) != 1:
                raise ValueError(
                    f"Synonym keys must normalize to exactly one term: {term!r}"
                )
            normalized_values = {
                normalized for value in values for normalized in clean(value)
            }
            synonyms[normalized_term[0]] = frozenset(normalized_values)
        return synonyms
