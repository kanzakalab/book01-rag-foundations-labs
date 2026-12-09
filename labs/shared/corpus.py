"""Load the Ledgerline policy corpus used by every lab in this book.

Each document is a Markdown file with a small front-matter block:

    ---
    id: refund-policy
    lang: en
    workspace: support
    ---
    # Title ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    lang: str
    workspace: str
    body: str
    meta: dict[str, str] = field(default_factory=dict)
    path: str = ""

    @property
    def withdrawn(self) -> bool:
        return self.meta.get("status") == "withdrawn"


def parse(text: str, path: str = "") -> Document:
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: missing front matter")
    head, _, body = text[4:].partition("\n---\n")
    meta = {}
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    for required in ("id", "title", "lang", "workspace"):
        if required not in meta:
            raise ValueError(f"{path}: front matter has no {required!r}")
    return Document(meta["id"], meta["title"], meta["lang"], meta["workspace"],
                    body.strip(), meta, path)


def load(directory: Path = CORPUS_DIR, include_withdrawn: bool = False) -> list[Document]:
    docs = [parse(p.read_text(encoding="utf-8"), str(p)) for p in sorted(directory.glob("*.md"))]
    return [d for d in docs if include_withdrawn or not d.withdrawn]
