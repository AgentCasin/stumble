"""Build compact embeddings JSON from a downloaded GloVe text file.

This is a one-time dev-time step; the engine itself never touches the network.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stumble.cleaner import clean

FORMAT_VERSION = "embeddings-v1"
SCALE = 127


class EmbeddingsPayload(TypedDict):
    format: str
    dim: int
    scale: int
    terms: dict[str, list[int]]
    term_count: int


class LoadedEmbeddingsPayload(TypedDict):
    format: str
    dim: int
    scale: int
    terms: dict[str, list[float]]
    term_count: int


@dataclass(frozen=True)
class EmbeddingStats:
    input_lines_parsed: int
    terms_kept: int
    terms_dropped: int
    malformed_lines: int
    invalid_token_lines: int
    duplicate_terms: int
    capped_terms: int
    output_size_bytes: int


def normalize_embedding_term(raw_term: str) -> str | None:
    """Normalize one GloVe term with the project's cleaner."""
    if not isinstance(raw_term, str):
        return None
    if any(character.isspace() for character in raw_term):
        return None
    normalized = clean(raw_term)
    if len(normalized) != 1:
        return None
    return normalized[0]


def quantize(value: float) -> int:
    """Clamp and quantize one float as an int8-scaled value."""
    clamped = max(-1.0, min(1.0, value))
    return max(-127, min(127, round(clamped * SCALE)))


def build_embeddings(
    glove_path: str | Path,
    dim: int = 50,
    max_terms: int = 30000,
) -> tuple[EmbeddingsPayload, EmbeddingStats]:
    """Stream and convert a GloVe-format file into the output object."""
    if dim < 1:
        raise ValueError("--dim must be at least 1")
    if max_terms < 0:
        raise ValueError("--max-terms must be zero or greater")

    path = Path(glove_path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"GloVe path is not a file: {path}")

    terms: dict[str, list[int]] = {}
    input_lines_parsed = 0
    malformed_lines = 0
    invalid_token_lines = 0
    duplicate_terms = 0
    capped_terms = 0

    try:
        with path.open("r", encoding="utf-8") as glove:
            for line in glove:
                input_lines_parsed += 1
                fields = line.split()
                if not fields:
                    malformed_lines += 1
                    continue

                raw_term = fields[0]
                values = fields[1:]
                if len(values) != dim:
                    malformed_lines += 1
                    continue

                try:
                    floats = [float(value) for value in values]
                except ValueError:
                    malformed_lines += 1
                    continue
                if not all(math.isfinite(value) for value in floats):
                    malformed_lines += 1
                    continue

                term = normalize_embedding_term(raw_term)
                if term is None:
                    invalid_token_lines += 1
                    continue
                if term in terms:
                    duplicate_terms += 1
                    continue
                if len(terms) >= max_terms:
                    capped_terms += 1
                    continue

                terms[term] = [quantize(value) for value in floats]
    except UnicodeDecodeError as error:
        raise ValueError(f"GloVe file is not valid UTF-8: {path}: {error}") from error

    sorted_terms = {term: terms[term] for term in sorted(terms)}
    payload: EmbeddingsPayload = {
        "format": FORMAT_VERSION,
        "dim": dim,
        "scale": SCALE,
        "terms": sorted_terms,
        "term_count": len(sorted_terms),
    }
    stats = EmbeddingStats(
        input_lines_parsed=input_lines_parsed,
        terms_kept=len(sorted_terms),
        terms_dropped=malformed_lines
        + invalid_token_lines
        + duplicate_terms
        + capped_terms,
        malformed_lines=malformed_lines,
        invalid_token_lines=invalid_token_lines,
        duplicate_terms=duplicate_terms,
        capped_terms=capped_terms,
        output_size_bytes=0,
    )
    return payload, stats


def write_embeddings(path: str | Path, payload: EmbeddingsPayload) -> int:
    """Write sorted, deterministic JSON with a trailing newline."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    output_path.write_text(rendered + "\n", encoding="utf-8")
    return output_path.stat().st_size


def load_embeddings(path: str | Path) -> LoadedEmbeddingsPayload:
    """Load and validate an embeddings-v1 JSON file."""
    embedding_path = Path(path)
    try:
        payload = json.loads(embedding_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Embeddings file does not exist: {embedding_path}"
        ) from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read embeddings file {embedding_path}: {error}"
        ) from error

    if not isinstance(payload, dict):
        raise TypeError("Embeddings file must contain a JSON object")
    if payload.get("format") != FORMAT_VERSION:
        raise ValueError("Unsupported embeddings format")

    dim = payload.get("dim")
    scale = payload.get("scale")
    terms = payload.get("terms")
    term_count = payload.get("term_count")
    if not isinstance(dim, int) or dim < 1:
        raise ValueError("Embeddings dim must be a positive integer")
    if scale != SCALE:
        raise ValueError(f"Embeddings scale must be {SCALE}")
    if not isinstance(terms, dict):
        raise TypeError("Embeddings terms must be a JSON object")
    if term_count != len(terms):
        raise ValueError("Embeddings term_count does not match terms")

    reconstructed: dict[str, list[float]] = {}
    for term, vector in terms.items():
        if not isinstance(term, str) or not isinstance(vector, list):
            raise TypeError("Embeddings entries must map terms to integer lists")
        if len(vector) != dim:
            raise ValueError(f"Embedding vector for {term!r} has wrong dimension")
        if not all(
            isinstance(byte, int) and not isinstance(byte, bool) and -127 <= byte <= 127
            for byte in vector
        ):
            raise ValueError(
                f"Embedding vector for {term!r} contains invalid int8 values"
            )
        reconstructed[term] = [byte / SCALE for byte in vector]
    return {
        "format": FORMAT_VERSION,
        "dim": dim,
        "scale": SCALE,
        "terms": reconstructed,
        "term_count": term_count,
    }


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity for two vectors."""
    if len(left) != len(right):
        raise ValueError("Cosine vectors must have equal dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def render_summary(stats: EmbeddingStats) -> str:
    """Render the requested CLI summary."""
    return "\n".join(
        (
            f"input lines parsed: {stats.input_lines_parsed}",
            f"terms kept: {stats.terms_kept}",
            f"terms dropped by rule: {stats.terms_dropped}",
            f"malformed lines skipped: {stats.malformed_lines}",
            f"invalid-token lines skipped: {stats.invalid_token_lines}",
            f"duplicate terms skipped: {stats.duplicate_terms}",
            f"terms skipped by max cap: {stats.capped_terms}",
            f"output size: {stats.output_size_bytes / (1024 * 1024):.4f} MB",
            f"format version: {FORMAT_VERSION}",
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the GloVe embedding builder CLI."""
    parser = argparse.ArgumentParser(
        description="Convert a GloVe-format text file into quantized JSON."
    )
    parser.add_argument("--glove", required=True, help="GloVe text vector file")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "embeddings.json"),
        help="Output embeddings JSON",
    )
    parser.add_argument(
        "--max-terms",
        type=int,
        default=30000,
        help="Maximum terms to keep",
    )
    parser.add_argument(
        "--dim",
        type=int,
        choices=(50, 100, 300),
        default=50,
        help="Vector dimension",
    )
    args = parser.parse_args(argv)

    try:
        payload, stats = build_embeddings(
            args.glove,
            dim=args.dim,
            max_terms=args.max_terms,
        )
        size = write_embeddings(args.out, payload)
        stats = EmbeddingStats(
            input_lines_parsed=stats.input_lines_parsed,
            terms_kept=stats.terms_kept,
            terms_dropped=stats.terms_dropped,
            malformed_lines=stats.malformed_lines,
            invalid_token_lines=stats.invalid_token_lines,
            duplicate_terms=stats.duplicate_terms,
            capped_terms=stats.capped_terms,
            output_size_bytes=size,
        )
    except (OSError, ValueError, IsADirectoryError) as error:
        parser.error(str(error))

    print(render_summary(stats))
    print(f"wrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
