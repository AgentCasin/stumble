import sys
from types import ModuleType

import pytest

from stumble.semantic import SemanticSearch, get_encoder


def test_get_encoder_imports_fastembed_lazily_and_converts_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("fastembed")
    constructed = []

    class FakeTextEmbedding:
        def __init__(self, *, model_name: str) -> None:
            assert model_name == "sentence-transformers/all-MiniLM-L6-v2"
            constructed.append(model_name)

        def embed(self, texts: list[str]) -> list[tuple[int, ...]]:
            assert texts == ["hello"]
            return [(1, 2)]

    module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)

    encoder = get_encoder()

    assert constructed == []
    assert encoder.embed(["hello"]) == [[1.0, 2.0]]
    assert constructed == ["sentence-transformers/all-MiniLM-L6-v2"]


def test_get_encoder_missing_extra_has_install_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)

    encoder = get_encoder()
    with pytest.raises(
        ImportError,
        match=r"MiniLM backend requires the optional 'semantic' extra — install with "
        r"'uv sync --extra semantic'",
    ):
        encoder.embed(["hello"])


def test_split_passages_merges_short_fragments_deterministically() -> None:
    assert SemanticSearch.split_passages("Short.\n\nA second short fragment.") == [
        "Short.\n\nA second short fragment."
    ]
