import argparse
from collections.abc import Sequence

from .cleaner import clean
from .corpus import load_documents
from .engine import SearchEngine
from .semantic import get_encoder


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
        help=(
            "semantic backend: glove, or minilm (downloads ~90MB once during "
            "setup; runs offline afterward and sends no query data off-device)"
        ),
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--show-snippets",
        action="store_true",
        help="show a matching snippet for each result",
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="disable the lexical eligibility gate for the embedding path (ablation switch)",
    )
    args = parser.parse_args(argv)
    if args.semantic is not None and args.strategy is not None:
        parser.error(
            f"choose either --strategy {args.strategy} or --semantic "
            f"{args.semantic}, not both"
        )
    strategy = (
        "embedding" if args.semantic in {"glove", "minilm"} else args.strategy or "bm25"
    )
    try:
        documents = load_documents(args.path)
        encoder = get_encoder() if args.semantic == "minilm" else None
        engine = SearchEngine(
            documents,
            strategy=strategy,
            expand_synonyms=args.expand_synonyms,
            encoder=encoder,
            no_gate=args.no_gate,
        )
    except (ImportError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    try:
        results = engine.search(args.query, top_k=args.top_k)
    except (ImportError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if engine.doc_vectors_cache_status == "hit":
        print("doc vectors: cache hit")
    documents_by_filename = (
        {document.filename: document for document in documents}
        if args.show_snippets
        else {}
    )
    query_terms = set(clean(args.query)) if args.show_snippets else set()
    for r in results:
        print(f"{r.score:6.3f}  {r.filename}")
        if args.show_snippets:
            document = documents_by_filename[r.filename]
            lines = document.text.splitlines()
            snippet = max(
                enumerate(lines),
                key=lambda item: (
                    len(query_terms.intersection(clean(item[1]))),
                    -item[0],
                ),
                default=(0, ""),
            )[1]
            if len(snippet) > 120:
                snippet = f"{snippet[:117]}..."
            print(f"  > {snippet}")
    if args.semantic is not None and not results and engine.query_coverage is not None:
        print(engine.query_coverage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
