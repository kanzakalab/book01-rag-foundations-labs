"""Idempotent ingestion: run it any number of times and the index ends up exactly right.

    python3 labs/ch03/ingest.py labs/shared/corpus /tmp/policydesk.db

Every run compares what is on disk with what is in the index, by content hash, and reports what
it did. Withdrawn documents leave the index; deleted files take their chunks with them; erased
documents are tombstoned so that restoring an old backup cannot bring them back.
"""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.bijoy import convert, looks_like_bijoy  # noqa: E402
from ch02.normalize import display, search_key  # noqa: E402
from ch03.chunking import structure, with_context  # noqa: E402
from shared.corpus import Document, parse  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
  doc_id TEXT PRIMARY KEY, path TEXT NOT NULL, content_hash TEXT NOT NULL,
  version TEXT, status TEXT NOT NULL, ingested_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, workspace TEXT NOT NULL, lang TEXT NOT NULL,
  title TEXT NOT NULL, heading TEXT, text TEXT NOT NULL, key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tombstones (
  doc_id TEXT PRIMARY KEY, reason TEXT NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


@dataclass
class Report:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    withdrawn: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)      # tombstoned; file reappeared
    duplicates: list[str] = field(default_factory=list)   # same content as another document
    legacy_converted: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.__dict__.items()}


def connect(path: str | Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path))
    db.executescript(SCHEMA)
    return db


def read_source(path: Path, report: Report) -> Document:
    text = path.read_text(encoding="utf-8")
    if path.name.endswith(".bijoy.txt"):
        if not looks_like_bijoy(text):
            raise ValueError("named .bijoy.txt but does not look like Bijoy text")
        body = convert(text)
        report.legacy_converted.append(path.name)
        doc_id = path.name[: -len(".bijoy.txt")]
        title = body.splitlines()[0]
        return Document(doc_id, title, "bn", "support", f"# {title}\n\n{body}",
                        {"source_encoding": "bijoy"}, str(path))
    return parse(display(text), str(path))


def content_hash(doc: Document) -> str:
    """Hash of the search key, so invisible edits (joiners, NFD) do not trigger re-ingestion."""
    payload = "\x00".join([doc.workspace, doc.lang, search_key(doc.title), search_key(doc.body),
                           doc.meta.get("status", "")])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def index_document(db: sqlite3.Connection, doc: Document, chunker=structure) -> int:
    db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
    chunks = chunker(doc.doc_id, doc.body)
    db.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(c.chunk_id, doc.doc_id, doc.workspace, doc.lang, doc.title, c.heading, c.text,
          search_key(with_context(c, doc.title))) for c in chunks])
    return len(chunks)


def ingest(directory: Path, db: sqlite3.Connection, chunker=structure, index_withdrawn: bool = False) -> Report:
    report = Report()
    now = time.time()
    seen: set[str] = set()
    hashes_this_run: dict[str, str] = {}
    files = sorted([*directory.glob("*.md"), *directory.glob("*.bijoy.txt")],
                   key=lambda p: (p.name.split(".")[0], p.name))  # "late-payment" before "late-payment-copy"
    with db:  # one transaction: a crash mid-run leaves the previous index intact
        tombstoned = {r[0] for r in db.execute("SELECT doc_id FROM tombstones")}
        # content already indexed wins over a new file with the same content
        hashes_this_run.update({h: d for d, h in db.execute(
            "SELECT doc_id, content_hash FROM sources WHERE status = 'active'")})
        for path in files:
            try:
                doc = read_source(path, report)
            except (ValueError, UnicodeDecodeError) as exc:
                report.failed.append((path.name, str(exc)))
                continue
            if doc.doc_id in tombstoned:
                report.blocked.append(doc.doc_id)
                continue
            seen.add(doc.doc_id)
            h = content_hash(doc)
            if h in hashes_this_run and hashes_this_run[h] != doc.doc_id:
                report.duplicates.append(doc.doc_id)
                seen.discard(doc.doc_id)
                continue
            hashes_this_run[h] = doc.doc_id
            row = db.execute("SELECT content_hash, status FROM sources WHERE doc_id = ?", (doc.doc_id,)).fetchone()
            if doc.withdrawn and not index_withdrawn:
                db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
                if not row or row[1] != "withdrawn":
                    report.withdrawn.append(doc.doc_id)
                status = "withdrawn"
            elif row and row[0] == h and row[1] == "active":
                report.unchanged.append(doc.doc_id)
                continue
            else:
                index_document(db, doc, chunker)
                (report.updated if row else report.added).append(doc.doc_id)
                status = "active"
            db.execute("INSERT OR REPLACE INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                       (doc.doc_id, str(path), h, doc.meta.get("version"), status, now))
        for (doc_id,) in db.execute("SELECT doc_id FROM sources WHERE status != 'deleted'").fetchall():
            if doc_id not in seen and doc_id not in tombstoned:
                db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                db.execute("UPDATE sources SET status = 'deleted', ingested_at = ? WHERE doc_id = ?", (now, doc_id))
                report.deleted.append(doc_id)
    return report


def erase(db: sqlite3.Connection, doc_id: str, reason: str) -> int:
    """Remove a document everywhere and make sure no later ingestion brings it back."""
    with db:
        removed = db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,)).rowcount
        db.execute("DELETE FROM sources WHERE doc_id = ?", (doc_id,))
        db.execute("INSERT OR REPLACE INTO tombstones VALUES (?, ?, ?)", (doc_id, reason, time.time()))
    return removed


if __name__ == "__main__":
    report = ingest(Path(sys.argv[1]), connect(sys.argv[2]))
    for name, count in report.summary().items():
        print(f"{name:17} {count}")
    for name, err in report.failed:
        print(f"FAILED {name}: {err}")
