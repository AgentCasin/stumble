"""Semantic encoding and passage-level search."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from stumble.cleaner import clean
from stumble.corpus import Document, corpus_fingerprint
from stumble.store import (
    load_glove_vectors,
    load_minilm_document_vectors,
    save_minilm_document_vectors,
)

_EMBEDDINGS_FORMAT = "embeddings-v1"
_EMBEDDINGS_SCALE = 127
_MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder(Protocol):
    """The text-embedding interface used by semantic search."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one plain float vector for each input text."""
        ...


class _FastEmbedModel(Protocol):
    def embed(self, texts: list[str], /) -> Iterable[Iterable[float]]:
        """Return model vectors for the requested texts."""
        ...


class FastEmbedEncoder:
    """Load FastEmbed on first use and expose its configured model identity."""

    model_name = _MINILM_MODEL

    def __init__(self) -> None:
        self._model: _FastEmbedModel | None = None

    def load_model(self) -> _FastEmbedModel:
        model = self._model
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as error:
                raise ImportError(
                    "MiniLM backend requires the optional 'semantic' extra — "
                    "install with 'uv sync --extra semantic'"
                ) from error
            model = TextEmbedding(model_name=self.model_name)
            self._model = model
        return model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self.load_model()
        return [[float(value) for value in vector] for vector in model.embed(texts)]


def get_encoder() -> Encoder:
    """Create a local MiniLM encoder without loading the model yet."""
    return FastEmbedEncoder()


class SemanticSearch:
    """Build passage vectors and rank eligible documents semantically."""

    def __init__(
        self,
        documents: tuple[Document, ...],
        embeddings_path: Path,
        encoder: Encoder | None = None,
        *,
        store_path: Path | None = None,
    ) -> None:
        self._encoder = encoder
        self._embeddings: dict[str, tuple[float, ...]] = {}
        self.embedding_dim: int | None = None
        self.embedding_dtype: str | None = None
        self.query_coverage: str | None = None
        self._document_vectors: dict[str, tuple[tuple[float, ...], ...]] = {}
        self.doc_vectors_cache_status: str | None = None

        if encoder is None:
            if store_path is not None and store_path.is_file():
                (
                    self._embeddings,
                    self.embedding_dim,
                    self.embedding_dtype,
                ) = load_glove_vectors(store_path)
            else:
                self._embeddings, self.embedding_dim = self._load_embeddings(
                    embeddings_path
                )
                self.embedding_dtype = "int8"
            self._document_vectors = self._build_document_vectors(documents)
        else:
            model_name = getattr(encoder, "model_name", None)
            cache_enabled = (
                store_path is not None
                and store_path.is_file()
                and model_name == _MINILM_MODEL
            )
            cached_vectors = (
                load_minilm_document_vectors(
                    store_path,
                    _MINILM_MODEL,
                    corpus_fingerprint(documents),
                    {document.filename for document in documents},
                )
                if cache_enabled and store_path is not None
                else None
            )
            if cached_vectors is not None:
                self._document_vectors, self.embedding_dim = cached_vectors
                self.doc_vectors_cache_status = "hit"
            else:
                self._document_vectors = self._build_encoded_document_vectors(documents)
                if cache_enabled and self.embedding_dim is not None:
                    self.doc_vectors_cache_status = "miss"
                    save_minilm_document_vectors(
                        store_path,
                        _MINILM_MODEL,
                        corpus_fingerprint(documents),
                        {document.filename for document in documents},
                        self._document_vectors,
                        self.embedding_dim,
                    )

    @property
    def document_filenames(self) -> frozenset[str]:
        """Return documents with at least one vectorized passage."""
        return frozenset(self._document_vectors)

    def search(
        self,
        query: str,
        eligible_filenames: set[str],
        top_k: int,
        *,
        no_gate: bool = False,
        document_count: int,
    ) -> list[tuple[str, float, str | None]]:
        """Rank eligible documents using GloVe or an injected text encoder."""
        query_content_terms = set(clean(query))
        if self._encoder is not None:
            self.query_coverage = "coverage: n/a (subword tokenizer)"
            if not eligible_filenames or (not query_content_terms and not no_gate):
                return []
            query_vector = self._embed_texts([query])[0]
            if len(query_vector) != self.embedding_dim:
                raise ValueError(
                    "MiniLM query embedding dimension does not match document "
                    f"embeddings ({len(query_vector)} != {self.embedding_dim})"
                )
            return self._rank_embedding_documents(
                query_vector,
                eligible_filenames,
            )[:top_k]

        if not query_content_terms:
            self.query_coverage = "content coverage: 0/0"
            return []

        known_terms, oov_count = self._resolve_embedding_terms(query)
        known_count = len(known_terms)
        term_count = known_count + oov_count
        self.query_coverage = f"content coverage: {known_count}/{term_count}"
        if known_count == 0:
            return []

        query_vector = self._average_vector(
            known_terms,
            idf=False,
            document_count=document_count,
            document_frequency=None,
        )
        if query_vector is None:
            return []

        return self._rank_embedding_documents(
            query_vector,
            eligible_filenames,
        )[:top_k]

    @staticmethod
    def split_passages(text: str) -> list[str]:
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
    def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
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
        if self.embedding_dim is None:
            return None
        weighted_sum = [0.0] * self.embedding_dim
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

    def _rank_embedding_documents(
        self,
        query_vector: tuple[float, ...],
        eligible_filenames: set[str],
    ) -> list[tuple[str, float, str | None]]:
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
            (
                filename,
                max(0.0, min(1.0, score / maximum)),
                self.query_coverage,
            )
            for filename, score in raw_scores.items()
        ]
        results.sort(key=lambda result: (-result[1], result[0]))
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
        if self.embedding_dim is None and normalized:
            self.embedding_dim = len(normalized[0])
        if self.embedding_dim is None or any(
            len(vector) != self.embedding_dim for vector in normalized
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
            for passage in self.split_passages(document.text):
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
            passages = self.split_passages(document.text)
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
