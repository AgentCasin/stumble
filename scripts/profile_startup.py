"""Profile startup and indexing costs for the current 48-document corpus."""

from __future__ import annotations

import hashlib
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stumble.cleaner import Document, load_documents
from stumble.engine import SearchEngine
from stumble.semantic import get_encoder

RUNS = 3
QUERY = "info about how to setup laravel"


def _median_seconds(operation: Callable[[], object]) -> float:
    """Return the median wall time over three independent operation calls."""
    durations = []
    for _ in range(RUNS):
        started = time.perf_counter()
        operation()
        durations.append(time.perf_counter() - started)
    return statistics.median(durations)


def _corpus_fingerprint(documents: Sequence[Document]) -> str:
    """Hash sorted document identities and contents without path-dependent bytes."""
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.filename):
        filename = document.filename.encode("utf-8")
        text = document.text.encode("utf-8")
        digest.update(len(filename).to_bytes(8, "big"))
        digest.update(filename)
        digest.update(len(text).to_bytes(8, "big"))
        digest.update(text)
    return digest.hexdigest()


def _size(path: Path) -> int | None:
    """Return a file's size, or the recursive size of a directory."""
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(
            item.stat().st_size
            for item in path.rglob("*")
            if item.is_file() and not item.is_symlink()
        )
    return None


def _format_size(size: int | None) -> str:
    """Render an artifact size in bytes and MiB."""
    if size is None:
        return "ABSENT"
    return f"{size:,} bytes ({size / (1024 * 1024):.2f} MiB)"


def _run_cli(arguments: Sequence[str]) -> None:
    """Run a CLI path in a fresh process and surface command failures."""
    command = [sys.executable, "-m", "stumble.cli", *arguments]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"CLI profiling command failed ({completed.returncode}): "
            f"{' '.join(command)}\n{completed.stderr.strip()}"
        )


def _fastembed_cache_size() -> int | None:
    """Return the configured FastEmbed model-cache size without importing it."""
    cache_path = Path(
        os.environ.get("FASTEMBED_CACHE_PATH")
        or Path(tempfile.gettempdir()) / "fastembed_cache"
    )
    return _size(cache_path)


def main() -> int:
    """Print median component timings, end-to-end timings, and artifact sizes."""
    corpus_path = PROJECT_ROOT / "data" / "raw_data"
    embeddings_path = PROJECT_ROOT / "data" / "embeddings.json"
    glove_path = PROJECT_ROOT / "data" / "glove.6B" / "glove.6B.50d.txt"
    documents = load_documents(corpus_path)
    passages = [
        passage
        for document in documents
        for passage in SearchEngine._split_passages(document.text)
    ]

    def load_json_embeddings() -> object:
        return SearchEngine._load_embeddings(embeddings_path)

    def load_minilm_model() -> object:
        return get_encoder()

    json_load_seconds = _median_seconds(load_json_embeddings)
    model_load_seconds = _median_seconds(load_minilm_model)
    encoder = get_encoder()
    encode_seconds = _median_seconds(lambda model=encoder: model.embed(passages))
    del encoder
    index_build_seconds = _median_seconds(
        lambda: SearchEngine(documents, strategy="bm25")
    )

    cli_common = ["--path", str(corpus_path)]
    end_to_end = {
        "plain bm25": _median_seconds(
            lambda: _run_cli([QUERY, *cli_common, "--strategy", "bm25"])
        ),
        "--semantic glove": _median_seconds(
            lambda: _run_cli([QUERY, *cli_common, "--semantic", "glove"])
        ),
        "--semantic minilm": _median_seconds(
            lambda: _run_cli([QUERY, *cli_common, "--semantic", "minilm"])
        ),
    }

    print(f"Startup profile: median wall time over {RUNS} runs")
    print(f"Configuration: corpus=data/raw_data query={QUERY!r} model_cache=warm")
    print(f"Corpus: {len(documents)} documents; {len(passages)} passages")
    print(f"Corpus SHA-256: {_corpus_fingerprint(documents)}")
    print("Artifacts:")
    print(f"  data/raw_data: {_format_size(_size(corpus_path))}")
    print(f"  data/embeddings.json: {_format_size(_size(embeddings_path))}")
    print(f"  data/glove.6B/glove.6B.50d.txt: {_format_size(_size(glove_path))}")
    print(f"  FastEmbed model cache: {_format_size(_fastembed_cache_size())}")
    print("Component timings:")
    print(f"  JSON embeddings load: {json_load_seconds:.6f} s")
    print(f"  FastEmbed model load: {model_load_seconds:.6f} s")
    print(
        f"  MiniLM encode: {len(documents)} documents / {len(passages)} passages: "
        f"{encode_seconds:.6f} s"
    )
    print(f"  BM25 index build: {index_build_seconds:.6f} s")
    print("End-to-end CLI timings:")
    for label, seconds in end_to_end.items():
        print(f"  {label}: {seconds:.6f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
