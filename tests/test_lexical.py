from stumble.corpus import Document
from stumble.lexical import LexicalSearch


def test_lexical_search_orders_normalized_overlap_scores() -> None:
    search = LexicalSearch(
        (
            Document("zeta.txt", "apple banana"),
            Document("alpha.txt", "apple"),
        ),
        "overlap",
    )

    assert search.search("apple banana") == [
        ("zeta.txt", 1.0),
        ("alpha.txt", 0.5),
    ]
