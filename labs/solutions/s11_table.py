"""Chapter 11, exercise 1: a table component with limits, a schema, and an escaping renderer."""

from __future__ import annotations

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.schema import validate  # noqa: E402

MAX_ROWS, MAX_COLS = 6, 4
STRING = {"type": "string"}
TABLE = {"type": "object", "additionalProperties": False, "required": ["type", "columns", "rows"],
         "properties": {"type": STRING, "columns": {"type": "array", "items": STRING},
                        "rows": {"type": "array", "items": {"type": "array", "items": STRING}}}}


def validate_table(block: dict) -> list[str]:
    errors = validate(block, TABLE, "$")
    if errors:
        return errors
    if not 1 <= len(block["columns"]) <= MAX_COLS:
        errors.append(f"$.columns: 1 to {MAX_COLS} columns")
    if len(block["rows"]) > MAX_ROWS:
        errors.append(f"$.rows: at most {MAX_ROWS} rows; link to the source for more")
    errors += [f"$.rows[{i}]: {len(r)} cells for {len(block['columns'])} columns"
               for i, r in enumerate(block["rows"]) if len(r) != len(block["columns"])]
    return errors


def render_table(block: dict) -> str:
    e = html.escape
    head = "".join(f"<th scope=\"col\">{e(c)}</th>" for c in block["columns"])
    body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in block["rows"])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
