"""In-memory ranked search over a collection of documents."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from stumble.cleaner import Document, clean
from stumble.semantic import Encoder

_STRATEGIES = frozenset({"overlap", "bm25", "tfidf"})
_EMBEDDINGS_FORMAT = "embeddings-v1"
_EMBEDDINGS_SCALE = 127
_BM25_K1 = 1.5
_BM25_B = 0.75


@dataclass(frozen=True)
class Result:
    """A search result containing a filename and normalized relevance score."""

    filename: str
    score: float
    coverage: str | None = None


class SearchEngine:
    """Build an inverted index and rank documents for text queries."""

    def __init__(
        self,
        corpus: Iterable[Document],
        strategy: str = "overlap",
        expand_synonyms: bool = False,
        encoder: Encoder | None = None,
        no_gate: bool = False,
    ) -> None:
        """Initialize the index for a non-empty corpus and ranking strategy."""
        embeddings_path = Path.cwd() / "data" / "embeddings.json"
        embedding_available = embeddings_path.is_file() or encoder is not None
        available_strategies = _STRATEGIES | (
            frozenset({"embedding"}) if embedding_available else frozenset()
        )
        if strategy not in available_strategies:
            if strategy == "embedding" and not embedding_available:
                raise ValueError(
                    "Unknown search strategy 'embedding': embeddings file is missing "
                    "(data/embeddings.json); run scripts/build_embeddings.py "
                    "to create it"
                )
            choices = ", ".join(sorted(available_strategies))
            raise ValueError(f"Unknown search strategy {strategy!r}; choose {choices}")

        documents = tuple(corpus)
        if not documents:
            raise ValueError("Search corpus must contain at least one document")

        for document in documents:
            if not isinstance(document, Document):
                raise TypeError("Search corpus entries must be Document instances")

        self._strategy = strategy
        self._no_gate = no_gate
        if encoder is not None and strategy != "embedding":
            raise ValueError("An encoder can only be used with the embedding strategy")
        self._encoder = encoder
        self.query_coverage: str | None = None
        self.last_gate_eligible_count = 0
        self.last_gate_excluded_count = len(documents)
        self._expand_synonyms_enabled = expand_synonyms and strategy != "embedding"
        self._synonyms = (
            self._load_synonyms(Path.cwd() / "data" / "synonyms.json")
            if self._expand_synonyms_enabled
            else {}
        )
        self._embeddings: dict[str, tuple[float, ...]] = {}
        self._embedding_dim: int | None = None
        self._document_vectors: dict[str, tuple[tuple[float, ...], ...]] = {}
        if strategy == "embedding":
            if encoder is None:
                self._embeddings, self._embedding_dim = self._load_embeddings(
                    embeddings_path
                )
                self._document_vectors = self._build_document_vectors(documents)
            else:
                self._document_vectors = self._build_encoded_document_vectors(documents)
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

    def search(self, query: str, top_k: int = 3) -> list[Result]:
        """Return up to top_k matching documents ranked by relevance."""
        if top_k < 0:
            raise ValueError("top_k must be zero or greater")
        if top_k == 0:
            return []

        if self._strategy == "embedding":
            query_content_terms = set(clean(query))
            eligible_filenames = (
                set(self._document_vectors)
                if self._no_gate
                else self._eligible_document_names(query_content_terms)
            )
            self.last_gate_eligible_count = len(eligible_filenames)
            self.last_gate_excluded_count = self._document_count - len(
                eligible_filenames
            )
            if self._encoder is not None:
                self.query_coverage = "coverage: n/a (subword tokenizer)"
            elif not query_content_terms:
                self.query_coverage = "content coverage: 0/0"
                return []

            if self._encoder is not None:
                if not eligible_filenames or (
                    not query_content_terms and not self._no_gate
                ):
                    return []
                query_vector = self._embed_texts([query])[0]
                if len(query_vector) != self._embedding_dim:
                    raise ValueError(
                        "MiniLM query embedding dimension does not match document "
                        f"embeddings ({len(query_vector)} != {self._embedding_dim})"
                    )
                return self._rank_embedding_documents(
                    query_vector,
                    eligible_filenames,
                )[:top_k]

            known_terms, oov_count = self._resolve_embedding_terms(query)
            known_count = len(known_terms)
            term_count = known_count + oov_count
            self.query_coverage = f"content coverage: {known_count}/{term_count}"
            if known_count == 0:
                return []

            query_vector = self._average_vector(
                known_terms,
                idf=False,
                document_count=self._document_count,
                document_frequency=None,
            )
            if query_vector is None:
                return []

            return self._rank_embedding_documents(
                query_vector,
                eligible_filenames,
            )[:top_k]

        normalized_query = clean(query)
        if self._expand_synonyms_enabled:
            normalized_query = self._expand_terms(normalized_query)
        query_terms = set(normalized_query)
        if not query_terms:
            return []

        candidate_names: set[str] = set()
        for term in query_terms:
            candidate_names.update(self._index.get(term, {}))
        if not candidate_names:
            return []

        raw_scores = {
            filename: self._score(filename, query_terms) for filename in candidate_names
        }
        maximum = max(raw_scores.values())
        if maximum <= 0.0:
            return []

        results = [
            Result(filename, score / maximum) for filename, score in raw_scores.items()
        ]
        results.sort(key=lambda result: (-result.score, result.filename))
        return results[:top_k]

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
    def _cosine(
        left: tuple[float, ...],
        right: tuple[float, ...],
    ) -> float:
        """Calculate cosine similarity between two equal-dimensional vectors."""
        if not left or len(left) != len(right):
            return 0.0
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        return dot / (left_norm * right_norm)

    def _average_vector(
        self,
        terms: Iterable[str],
        *,
        idf: bool,
        document_count: int,
        document_frequency: dict[str, int] | None,
    ) -> tuple[float, ...] | None:
        """Average known term vectors, optionally weighting them by IDF."""
        if self._embedding_dim is None:
            return None
        weighted_sum = [0.0] * self._embedding_dim
        weight_sum = 0.0
        for term in terms:
            vector = self._embeddings.get(term)
            if vector is None:
                continue
            weight = 1.0
            if idf and document_frequency is not None:
                frequency = document_frequency.get(term, 0)
                weight = 1.0 + math.log((document_count + 1.0) / (frequency + 1.0))
            for index, value in enumerate(vector):
                weighted_sum[index] += weight * value
            weight_sum += weight
        if weight_sum == 0.0:
            return None
        return tuple(value / weight_sum for value in weighted_sum)

    def _eligible_document_names(self, query_terms: set[str]) -> set[str]:
        """Return documents sharing at least one cleaned query term."""
        eligible: set[str] = set()
        for term in query_terms:
            eligible.update(self._index.get(term, {}))
        return eligible

    def _rank_embedding_documents(
        self,
        query_vector: tuple[float, ...],
        eligible_filenames: set[str],
    ) -> list[Result]:
        """Rank eligible documents by their best passage cosine."""
        raw_scores: dict[str, float] = {}
        for filename in eligible_filenames:
            passage_vectors = self._document_vectors.get(filename)
            if not passage_vectors:
                continue
            similarity = max(
                self._cosine(query_vector, passage_vector)
                for passage_vector in passage_vectors
            )
            if similarity > 0:
                raw_scores[filename] = similarity
        if not raw_scores:
            return []

        maximum = max(raw_scores.values())
        if maximum <= 0:
            return []
        results = [
            Result(
                filename,
                max(0.0, min(1.0, score / maximum)),
                self.query_coverage,
            )
            for filename, score in raw_scores.items()
        ]
        results.sort(key=lambda result: (-result.score, result.filename))
        return results

    def _resolve_embedding_terms(self, text: str) -> tuple[list[str], int]:
        """Resolve cleaned content terms and count only unresolved content terms."""
        resolved: list[str] = []
        oov_count = 0
        for term in clean(text):
            if term not in self._embeddings:
                oov_count += 1
                continue
            resolved.append(term)
        return resolved, oov_count

    def _embed_texts(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Encode texts and validate returned vector counts and dimensions."""
        if self._encoder is None:
            raise RuntimeError("No semantic encoder is configured")
        vectors = self._encoder.embed(texts)
        if len(vectors) != len(texts):
            raise ValueError(
                "Semantic encoder returned an unexpected number of embeddings"
            )
        normalized = [tuple(float(value) for value in vector) for vector in vectors]
        if self._embedding_dim is None and normalized:
            self._embedding_dim = len(normalized[0])
        if self._embedding_dim is None or any(
            len(vector) != self._embedding_dim for vector in normalized
        ):
            raise ValueError("Semantic encoder returned inconsistent dimensions")
        return normalized

    def _build_document_vectors(
        self,
        documents: tuple[Document, ...],
    ) -> dict[str, tuple[tuple[float, ...], ...]]:
        """Build IDF-weighted vectors for each passage in every document."""
        document_frequency: dict[str, int] = Counter()
        document_passage_terms: dict[str, list[list[str]]] = {}
        for document in documents:
            passage_terms: list[list[str]] = []
            all_terms: list[str] = []
            for passage in self._split_passages(document.text):
                terms, _ = self._resolve_embedding_terms(passage)
                passage_terms.append(terms)
                all_terms.extend(terms)
            unique_known = sorted(set(all_terms))
            document_passage_terms[document.filename] = passage_terms
            for term in unique_known:
                document_frequency[term] += 1

        vectors: dict[str, tuple[tuple[float, ...], ...]] = {}
        for document in documents:
            passage_vectors: list[tuple[float, ...]] = []
            for terms in document_passage_terms[document.filename]:
                vector = self._average_vector(
                    terms,
                    idf=True,
                    document_count=len(documents),
                    document_frequency=document_frequency,
                )
                if vector is not None:
                    passage_vectors.append(vector)
            if passage_vectors:
                vectors[document.filename] = tuple(passage_vectors)
        return vectors

    def _build_encoded_document_vectors(
        self,
        documents: tuple[Document, ...],
    ) -> dict[str, tuple[tuple[float, ...], ...]]:
        """Encode and cache each document passage with the injected encoder."""
        passage_texts: list[str] = []
        document_passage_ranges: dict[str, tuple[int, int]] = {}
        for document in documents:
            passages = self._split_passages(document.text)
            start = len(passage_texts)
            passage_texts.extend(passages)
            document_passage_ranges[document.filename] = (
                start,
                len(passage_texts),
            )

        vectors = self._embed_texts(passage_texts) if passage_texts else []
        document_vectors: dict[str, tuple[tuple[float, ...], ...]] = {}
        for document in documents:
            start, end = document_passage_ranges[document.filename]
            if start < end:
                document_vectors[document.filename] = tuple(vectors[start:end])
        return document_vectors

    @staticmethod
    def _split_passages(text: str) -> list[str]:
        """Split on blank lines and merge short fragments deterministically."""
        fragments = [
            fragment.strip()
            for fragment in re.split(r"\n[ \t\r]*\n", text)
            if fragment.strip()
        ]
        passages: list[str] = []
        leading_fragments: list[str] = []
        for fragment in fragments:
            if len(fragment.split()) < 30:
                if passages:
                    passages[-1] = f"{passages[-1]}\n\n{fragment}"
                else:
                    leading_fragments.append(fragment)
                continue

            if leading_fragments:
                fragment = "\n\n".join((*leading_fragments, fragment))
                leading_fragments.clear()
            passages.append(fragment)

        if leading_fragments:
            passages.append("\n\n".join(leading_fragments))
        return passages

    @staticmethod
    def _load_embeddings(
        path: Path,
    ) -> tuple[dict[str, tuple[float, ...]], int]:
        """Load and validate embeddings-v1 data."""
        if not path.is_file():
            raise ValueError(
                "Unknown search strategy 'embedding': embeddings file is missing "
                "(data/embeddings.json); run scripts/build_embeddings.py "
                "to create it"
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Could not read embeddings file {path}: {error}"
            ) from error
        if not isinstance(data, dict):
            raise TypeError("Embeddings file must contain a JSON object")
        if data.get("format") != _EMBEDDINGS_FORMAT:
            raise ValueError(
                f"Unknown embeddings format version: {data.get('format')!r}"
            )
        dim = data.get("dim")
        scale = data.get("scale")
        terms = data.get("terms")
        term_count = data.get("term_count")
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("Embeddings dim must be a positive integer")
        if scale != _EMBEDDINGS_SCALE:
            raise ValueError(f"Embeddings scale must be {_EMBEDDINGS_SCALE}")
        if not isinstance(terms, dict):
            raise TypeError("Embeddings terms must be a JSON object")
        if term_count != len(terms):
            raise ValueError("Embeddings term_count does not match terms")

        embeddings: dict[str, tuple[float, ...]] = {}
        for term, vector in terms.items():
            if (
                not isinstance(term, str)
                or not isinstance(vector, list)
                or len(vector) != dim
            ):
                raise ValueError(
                    "Embeddings entries must map terms to dim-sized integer lists"
                )
            if not all(
                isinstance(byte, int)
                and not isinstance(byte, bool)
                and -127 <= byte <= 127
                for byte in vector
            ):
                raise ValueError(
                    f"Embedding vector for {term!r} has invalid int8 values"
                )
            normalized = clean(term)
            if len(normalized) != 1:
                continue
            embeddings[normalized[0]] = tuple(
                byte / _EMBEDDINGS_SCALE for byte in vector
            )
        return embeddings, dim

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

        synonyms: dict[str, frozenset[str]] = {}
        for term, values in data.items():
            if (
                not isinstance(term, str)
                or not isinstance(values, list)
                or not all(isinstance(value, str) for value in values)
            ):
                raise ValueError(
                    f"Synonyms file entries must map strings to string lists: {path}"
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
