"""Clean text that a PDF extractor returns, before it is chunked.

Extracted text is not the document. It carries the page's furniture (a header and footer on every
page), words hyphenated across lines, paragraphs broken at every line end, and tables flattened
into runs of spaces. Each cleaner below fixes one of those, and keeps tables as tables.
"""

from __future__ import annotations

import re
from collections import Counter

FOOTER = re.compile(r"^\s*(page\s+\d+(\s+of\s+\d+)?|\d+\s*/\s*\d+|\d+)\s*$", re.IGNORECASE)
TABLE_ROW = re.compile(r"\S {3,}\S")


def strip_furniture(pages: list[str], min_share: float = 0.6) -> list[str]:
    """Drop lines that repeat on most pages (headers) and page-number footers."""
    firsts = Counter(p.splitlines()[0].strip() for p in pages if p.strip())
    repeated = {line for line, n in firsts.items() if len(pages) > 1 and n / len(pages) >= min_share}
    cleaned = []
    for page in pages:
        lines = [l for l in page.splitlines() if l.strip() not in repeated and not FOOTER.match(l)]
        cleaned.append("\n".join(lines))
    return cleaned


def dehyphenate(text: str) -> str:
    """Join words split across a line break with a hyphen: 'in-\\nvoice' -> 'invoice'."""
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def is_table_row(line: str) -> bool:
    return bool(TABLE_ROW.search(line))


def to_blocks(text: str) -> list[dict]:
    """Group lines into paragraphs and tables. Short lines that end a sentence close a paragraph."""
    blocks: list[dict] = []
    para: list[str] = []
    table: list[list[str]] = []

    def flush_para() -> None:
        if para:
            blocks.append({"type": "paragraph", "text": " ".join(para)})
            para.clear()

    def flush_table() -> None:
        if table:
            blocks.append({"type": "table", "rows": [r[:] for r in table]})
            table.clear()

    for line in text.splitlines():
        if not line.strip():
            flush_para(); flush_table(); continue
        if is_table_row(line):
            flush_para()
            table.append(re.split(r" {3,}", line.strip()))
            continue
        flush_table()
        para.append(line.strip())
        if len(para) == 1 and not line.rstrip().endswith((".", ":", "?", "।")) and len(line) < 40:
            blocks.append({"type": "heading", "text": para.pop()})
    flush_para(); flush_table()
    return blocks


def table_to_text(rows: list[list[str]]) -> str:
    """Render a table so each row keeps its column names: retrievable, and readable by a model."""
    header, *body = rows
    return "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, row)) for row in body)


def clean_pages(pages: list[str]) -> list[dict]:
    joined = "\n".join(strip_furniture(pages))
    return to_blocks(dehyphenate(joined))
