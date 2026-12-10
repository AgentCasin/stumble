"""Optional local semantic encoders."""

from __future__ import annotations

from typing import Protocol


class Encoder(Protocol):
    """The text-embedding interface used by semantic search."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one plain float vector for each input text."""
        ...


def get_encoder() -> Encoder:
    """Create the local MiniLM encoder, importing its optional package lazily."""
    try:
        from fastembed import TextEmbedding
    except ImportError as error:
        raise ImportError(
            "MiniLM backend requires the optional 'semantic' extra — install with "
            "'uv sync --extra semantic'"
        ) from error

    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    class FastEmbedEncoder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(value) for value in vector] for vector in model.embed(texts)]

    return FastEmbedEncoder()
