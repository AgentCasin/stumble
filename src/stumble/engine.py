"""Public search API coordinating corpus, lexical, and semantic search."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from stumble.corpus import Document
from stumble.lexical import LexicalSearch
from stumble.semantic import Encoder, SemanticSearch

_LEXICAL_STRATEGIES = frozenset({"overlap", "bm25", "tfidf"})
_EMBEDDING_STRATEGY = "embedding"


@dataclass(frozen=True)
class Result:
    """A ranked search result."""

    filename: str
    score: float
    coverage: str | None = None


class SearchEngine:
    """Coordinate search strategies while preserving the public search API."""

    def __init__(
        self,
        corpus: Iterable[Document],
        strategy: str = "overlap",
        expand_synonyms: bool = False,
        encoder: Encoder | None = None,
        no_gate: bool = False,
    ) -> None:
        embedding_path = Path.cwd() / "data" / "embeddings.json"
        store_path = Path.cwd() / "data" / "stumble.sqlite"
        embedding_available = (
            store_path.is_file() or embedding_path.is_file() or encoder is not None
        )
        available_strategies = _LEXICAL_STRATEGIES | (
            frozenset({_EMBEDDING_STRATEGY}) if embedding_available else frozenset()
        )

        if strategy not in available_strategies:
            if strategy == _EMBEDDING_STRATEGY and not embedding_available:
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
        if encoder is not None and strategy != _EMBEDDING_STRATEGY:
            raise ValueError("An encoder can only be used with the embedding strategy")

        self._strategy = strategy
        self._no_gate = no_gate
        self.last_gate_eligible_count = 0
        self.last_gate_excluded_count = len(documents)
        self.query_coverage: str | None = None
        self._document_count = len(documents)
        self._lexical = LexicalSearch(
            documents,
            strategy if strategy in _LEXICAL_STRATEGIES else "overlap",
            expand_synonyms and strategy != _EMBEDDING_STRATEGY,
        )
        self._semantic: SemanticSearch | None = None
        self._embedding_dim: int | None = None
        self._embedding_dtype: str | None = None

        if strategy == _EMBEDDING_STRATEGY:
            self._semantic = SemanticSearch(
                documents,
                embedding_path,
                encoder,
                store_path=store_path,
            )
            self._embedding_dim = self._semantic.embedding_dim
            self._embedding_dtype = self._semantic.embedding_dtype

    def search(self, query: str, top_k: int = 3) -> list[Result]:
        """Return the highest-ranked results for a query."""
        if top_k < 0:
            raise ValueError("top_k must be zero or greater")
        if top_k == 0:
            return []

        if self._strategy == _EMBEDDING_STRATEGY:
            assert self._semantic is not None
            query_terms = self._lexical.clean_query(query)
            eligible_documents = (
                set(self._semantic.document_filenames)
                if self._no_gate
                else self._lexical.eligible_document_names(query_terms)
            )
            self.last_gate_eligible_count = len(eligible_documents)
            self.last_gate_excluded_count = self._document_count - len(
                eligible_documents
            )
            semantic_results = self._semantic.search(
                query,
                eligible_documents,
                top_k,
                no_gate=self._no_gate,
                document_count=self._document_count,
            )
            self.query_coverage = self._semantic.query_coverage
            return [
                Result(filename, score, coverage)
                for filename, score, coverage in semantic_results
            ]

        lexical_results = self._lexical.search(query, top_k)
        return [Result(filename, score) for filename, score in lexical_results]

    @property
    def doc_vectors_cache_status(self) -> str | None:
        """Return whether MiniLM document vectors came from or entered the cache."""
        return (
            self._semantic.doc_vectors_cache_status
            if self._semantic is not None
            else None
        )
