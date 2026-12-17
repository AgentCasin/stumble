"""Lightweight text normalization."""

from __future__ import annotations

import re

_TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric and apostrophe-delimited tokens."""
    return _TOKEN_PATTERN.findall(text.lower())


def stem(token: str) -> str:
    """Apply a small suffix-stripping stemmer to a single token."""
    word = token.lower()
    if len(word) > 4 and word.endswith("ying"):
        return word[:-4] + "y"

    if len(word) > 4 and word.endswith("ing"):
        stemmed = word[:-3]
        return _remove_doubled_consonant(stemmed)

    if len(word) > 3 and word.endswith("ed"):
        stemmed = word[:-2]
        return _remove_doubled_consonant(stemmed)

    if len(word) > 4 and word.endswith("es"):
        return word[:-2]

    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def clean(text: str) -> list[str]:
    """Tokenize text, remove stopwords, and stem the remaining tokens."""
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS]


def _remove_doubled_consonant(word: str) -> str:
    """Remove a doubled final consonant after an inflectional suffix."""
    if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "aeiou":
        return word[:-1]
    return word
