import argparse
from collections.abc import Sequence

from .cleaner import load_documents
from .engine import SearchEngine


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stumble", description="Local document search"
    )
    parser.add_argument("query")
    parser.add_argument("--path", default=".", help="folder of .txt/.md documents")
    parser.add_argument(
        "--strategy",
        choices=["overlap", "bm25", "tfidf"],
        help="lexical ranking strategy (default: bm25)",
    )
    parser.add_argument(
        "--expand-synonyms",
        action="store_true",
        help="expand synonyms for lexical strategies only",
    )
    parser.add_argument(
        "--semantic",
        choices=["glove", "minilm"],
        default=None,
        help="semantic ranking backend (glove, or reserved minilm backend)",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--show-snippets", action="store_true")
    args = parser.parse_args(argv)
    if args.semantic is not None and args.strategy is not None:
        parser.error(
            f"choose either --strategy {args.strategy} or --semantic "
            f"{args.semantic}, not both"
        )
    if args.semantic == "minilm":
        parser.error("MiniLM backend not implemented yet — use --semantic glove")

    strategy = "embedding" if args.semantic == "glove" else args.strategy or "bm25"
    try:
        engine = SearchEngine(
            load_documents(args.path),
            strategy=strategy,
            expand_synonyms=args.expand_synonyms,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    results = engine.search(args.query, top_k=args.top_k)
    for r in results:
        print(f"{r.score:6.3f}  {r.filename}")
    if args.semantic == "glove" and not results and engine.query_coverage is not None:
        print(engine.query_coverage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
