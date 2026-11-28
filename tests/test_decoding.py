import codecs

import pytest

from stumble.decoding import Decoded, decode_bytes

_CONTENT = "café déjà vu €"


@pytest.mark.parametrize(
    ("raw", "encoding"),
    [
        pytest.param(_CONTENT.encode("utf-8"), "utf-8", id="utf-8"),
        pytest.param(
            codecs.BOM_UTF8 + _CONTENT.encode("utf-8"),
            "utf-8-sig",
            id="utf-8-sig",
        ),
        pytest.param(
            codecs.BOM_UTF16_LE + _CONTENT.encode("utf-16-le"),
            "utf-16-le",
            id="utf-16-le",
        ),
        pytest.param(
            codecs.BOM_UTF16_BE + _CONTENT.encode("utf-16-be"),
            "utf-16-be",
            id="utf-16-be",
        ),
        pytest.param(
            codecs.BOM_UTF32_LE + _CONTENT.encode("utf-32-le"),
            "utf-32-le",
            id="utf-32-le",
        ),
        pytest.param(
            codecs.BOM_UTF32_BE + _CONTENT.encode("utf-32-be"),
            "utf-32-be",
            id="utf-32-be",
        ),
        pytest.param(_CONTENT.encode("cp1252"), "cp1252", id="cp1252"),
    ],
)
def test_decode_bytes_detects_encoding(raw: bytes, encoding: str) -> None:
    decoded = decode_bytes(raw)

    assert decoded == Decoded(_CONTENT, encoding, lossy=False)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"PK\x03\x04", id="zip-header"),
        pytest.param(b"A" * 18 + b"\x00\x00", id="excessive-nul-controls"),
    ],
)
def test_decode_bytes_rejects_binary_content(raw: bytes) -> None:
    assert decode_bytes(raw) is None


def test_decode_bytes_allows_exactly_five_percent_controls() -> None:
    decoded = decode_bytes(b"A" * 19 + b"\x00")

    assert decoded == Decoded("A" * 19 + "\x00", "utf-8", lossy=False)


def test_decode_bytes_uses_lossy_latin1_for_undefined_cp1252_byte() -> None:
    decoded = decode_bytes(b"ordinary text " + b"\x81")

    assert decoded == Decoded("ordinary text \x81", "latin-1", lossy=True)


def test_decode_bytes_rejects_excessive_replacement_characters() -> None:
    assert decode_bytes("\ufffd".encode("utf-8")) is None
