"""Deterministic, dependency-free decoding for text-like document bytes."""

from __future__ import annotations

import codecs
from dataclasses import dataclass

_BOM_ENCODINGS: tuple[tuple[bytes, str, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32-le", "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be", "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8-sig", "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16-le", "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be", "utf-16-be"),
)


@dataclass(frozen=True)
class Decoded:
    """Decoded text, its successful detection step, and whether it is lossy."""

    text: str
    encoding: str
    lossy: bool


def decode_bytes(raw: bytes) -> Decoded | None:
    """Decode document bytes or return ``None`` when the content looks binary."""
    for bom, encoding, codec in _BOM_ENCODINGS:
        if raw.startswith(bom):
            try:
                payload = raw if encoding == "utf-8-sig" else raw[len(bom) :]
                text = payload.decode(codec)
            except UnicodeDecodeError:
                continue
            return _make_result(
                raw,
                text,
                encoding,
                lossy=False,
                wide_characters=encoding != "utf-8-sig",
            )

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        return _make_result(raw, text, "utf-8", lossy=False)

    try:
        text = raw.decode("cp1252")
    except UnicodeDecodeError:
        pass
    else:
        return _make_result(raw, text, "cp1252", lossy=False)

    text = raw.decode("latin-1", errors="replace")
    return _make_result(raw, text, "latin-1", lossy=True)


def _make_result(
    raw: bytes,
    text: str,
    encoding: str,
    lossy: bool,
    wide_characters: bool = False,
) -> Decoded | None:
    """Reject decoded content with excessive controls or replacement characters."""
    if wide_characters:
        control_count = sum(
            ord(character) < 0x20 and ord(character) not in {0x09, 0x0A, 0x0D}
            for character in text
        )
        control_total = len(text)
    else:
        control_count = sum(
            byte < 0x20 and byte not in {0x09, 0x0A, 0x0D} for byte in raw
        )
        control_total = len(raw)
    replacement_count = text.count("\ufffd")
    if control_count * 20 > control_total or replacement_count * 20 > len(text):
        return None
    return Decoded(text=text, encoding=encoding, lossy=lossy)
