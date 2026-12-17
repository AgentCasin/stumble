from stumble.corpus import Document, corpus_fingerprint


def test_corpus_fingerprint_is_order_independent_and_content_sensitive() -> None:
    first = Document("a.txt", "alpha")
    second = Document("b.txt", "beta")

    assert corpus_fingerprint([first, second]) == corpus_fingerprint([second, first])
    assert corpus_fingerprint([first, second]) != corpus_fingerprint(
        [first, Document("b.txt", "changed")]
    )
