"""Four ways to cut a document into retrievable chunks.

    fixed      every N characters, with overlap        cheap; cuts sentences and tables in half
    recursive  paragraphs, then sentences, then words   respects prose; ignores structure
    structure  one chunk per section, heading attached  respects the document's own outline
    parent     small child chunks for matching, linked to their whole section for answering
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SENTENCE_END = re.compile(r"(?<=[.?!।])\s+")


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str
    heading: str = ""
    parent: str | None = None          # id of the parent chunk (parent-child strategy)
    meta: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.index}"


def fixed(doc_id: str, text: str, size: int = 300, overlap: int = 50) -> list[Chunk]:
    chunks, start, i = [], 0, 0
    while start < len(text):
        chunks.append(Chunk(doc_id, i, text[start:start + size]))
        start += size - overlap
        i += 1
    return chunks


def _split(text: str, size: int, seps: list) -> list[str]:
    """Split on the first separator; pack pieces up to size; recurse into pieces still too long."""
    if len(text) <= size or not seps:
        return [text] if text.strip() else []
    sep, rest = seps[0], seps[1:]
    parts = sep.split(text) if isinstance(sep, re.Pattern) else text.split(sep)
    out, cur = [], ""
    for part in (p.strip() for p in parts):
        if not part:
            continue
        if len(part) > size:                     # too long on its own: split it more finely
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_split(part, size, rest))
            continue
        candidate = f"{cur} {part}" if cur else part
        if len(candidate) <= size:
            cur = candidate
        else:
            out.append(cur)
            cur = part
    if cur:
        out.append(cur)
    return out


def recursive(doc_id: str, text: str, size: int = 300) -> list[Chunk]:
    pieces = _split(text, size, ["\n\n", SENTENCE_END, " "])
    return [Chunk(doc_id, i, p.strip()) for i, p in enumerate(pieces)]


def sections(markdown: str) -> list[tuple[str, str]]:
    """(heading path, body) for each section of a Markdown document."""
    out, path, body = [], [], []
    for line in markdown.splitlines():
        m = re.match(r"^(#+)\s+(.*)", line)
        if m:
            if any(b.strip() for b in body):
                out.append((" > ".join(path), "\n".join(body).strip()))
            level = len(m.group(1))
            path = path[:level - 1] + [m.group(2).strip()]
            body = []
        else:
            body.append(line)
    if any(b.strip() for b in body):
        out.append((" > ".join(path), "\n".join(body).strip()))
    return out


def structure(doc_id: str, markdown: str, size: int = 600) -> list[Chunk]:
    """One chunk per section (split further only if a section is long), heading path kept."""
    chunks: list[Chunk] = []
    for heading, body in sections(markdown):
        for piece in _split(body, size, ["\n\n", SENTENCE_END, " "]):
            chunks.append(Chunk(doc_id, len(chunks), piece.strip(), heading))
    return chunks


def parent_child(doc_id: str, markdown: str, child_size: int = 160) -> tuple[list[Chunk], list[Chunk]]:
    """Return (parents, children). Search children; answer from the parent of the best child."""
    parents, children = [], []
    for heading, body in sections(markdown):
        parent = Chunk(doc_id, len(parents), body, heading)
        parents.append(parent)
        for piece in _split(body, child_size, [SENTENCE_END, " "]):
            children.append(Chunk(f"{doc_id}~c", len(children), piece.strip(), heading,
                                  parent=parent.chunk_id))
    return parents, children


def with_context(chunk: Chunk, title: str) -> str:
    """The text that gets indexed: the chunk plus where it sits, so it is findable on its own."""
    where = " > ".join(x for x in (title, chunk.heading) if x)
    return f"{where}\n{chunk.text}" if where else chunk.text
