"""Generate database/schema evidence.

Run from the repository root with ``python scripts/show_schema.py``. The script
prints a schema and sample rows, then writes the complete output to
``store_schema.json`` in the project root.
"""

from __future__ import annotations

import json
import sys
from dataclasses import MISSING, fields
from pathlib import Path
from typing import TypedDict, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stumble.cleaner import Document, load_documents
from stumble.engine import SearchEngine

FIELD_DESCRIPTIONS = {
    "filename": "Relative path identifying the source document in the corpus.",
    "text": "Original textual content of the document.",
}
# Derived from engine.py: term -> {filename: term_frequency}, built during indexing.
SEARCH_INDEX_SCHEMA = {
    "name": "SearchIndex",
    "description": (
        "In-memory inverted index mapping each normalized term to document "
        "filenames and their term frequencies."
    ),
    "type": "dict[str, dict[str, int]]",
    "key_type": "str (normalized term)",
    "value_type": "dict[str, int] (filename to term frequency)",
}


class FieldSchema(TypedDict):
    name: str
    type: str
    required: bool
    description: str


def _type_name(annotation: object) -> str:
    """Return a readable type name for a dataclass annotation."""
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).strip("'")


def _render_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render plain-text rows as an aligned table."""
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    divider = "-+-".join("-" * width for width in widths)
    lines = [
        " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        divider,
    ]
    lines.extend(
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    )
    return "\n".join(lines)


def _short_text(text: str, limit: int = 72) -> str:
    """Trim long sample text for the screenshot-friendly console report."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def main() -> None:
    """Print schema evidence and write ``store_schema.json``."""
    documents = load_documents(PROJECT_ROOT / "data" / "sample")
    # ADJUST: SearchEngine has no public document-list attribute.
    # Sample rows therefore come from the loader input.
    engine = SearchEngine(documents, use_synonyms=False)
    engine_type = type(engine).__name__

    type_hints = get_type_hints(Document)
    document_fields: list[FieldSchema] = []
    for field in fields(Document):
        document_fields.append(
            {
                "name": field.name,
                "type": _type_name(type_hints.get(field.name, field.type)),
                "required": (
                    field.default is MISSING and field.default_factory is MISSING
                ),
                "description": FIELD_DESCRIPTIONS.get(field.name, "TODO: describe"),
            }
        )

    sample_rows = [
        {"filename": d.filename, "text_preview": _short_text(d.text, limit=200)}
        for d in documents[:5]
    ]
    schema = {
        "store_type": f"in-memory index ({engine_type})",
        "entities": {
            "Document": {"fields": document_fields},
            "SearchIndex": SEARCH_INDEX_SCHEMA,
        },
        "field_descriptions": FIELD_DESCRIPTIONS,
        "sample_rows": sample_rows,
        "total_document_count": len(documents),
    }

    print(f"Store type: {schema['store_type']}")
    print("\nDocument fields:")
    print(
        _render_table(
            ["Field", "Type", "Required", "Description"],
            [
                [
                    item["name"],
                    item["type"],
                    "yes" if item["required"] else "no",
                    item["description"],
                ]
                for item in document_fields
            ],
        )
    )
    print("\nSearch index:")
    print(f"  Mapping: {SEARCH_INDEX_SCHEMA['type']}")
    print(f"  Meaning: {SEARCH_INDEX_SCHEMA['description']}")
    print(f"  Value: {SEARCH_INDEX_SCHEMA['value_type']}")
    print(f"\nSample documents ({len(sample_rows)} of {len(documents)}):")
    print(
        _render_table(
            ["Filename", "Text (preview)"],
            [
                [row["filename"], _short_text(row["text_preview"])]
                for row in sample_rows
            ],
        )
    )
    print(f"\nTotal documents: {len(documents)}")

    output_path = PROJECT_ROOT / "store_schema.json"
    output_path.write_text(
        json.dumps(schema, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {output_path.name}")


if __name__ == "__main__":
    main()
