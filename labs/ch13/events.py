"""Event-driven freshness: when a policy changes, PolicyDesk re-indexes it within seconds, once.

The finance team's document store saves a policy and an event about it in one transaction (the
outbox). A relay publishes outbox events to a broker, at least once. PolicyDesk's consumer applies
each event exactly once in effect: it records the event id in the same transaction as the effect,
skips duplicates, and ignores versions older than the one it already has.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import connect, ingest  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402


class Crash(Exception):
    """Stands in for a process dying at an unlucky moment."""


@dataclass
class Broker:
    """An append-only log, like a Kafka or Redpanda topic with one partition."""
    log: list[dict] = field(default_factory=list)

    def publish(self, event: dict) -> None:
        self.log.append(event)


class DocumentStore:
    """The publisher's side: documents and their outbox, in one SQLite database."""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE documents (doc_id TEXT PRIMARY KEY, version INTEGER, body TEXT);
            CREATE TABLE outbox (event_id TEXT PRIMARY KEY, doc_id TEXT, version INTEGER,
                                 body TEXT, sent INTEGER DEFAULT 0);""")

    def save_dual_write(self, doc_id: str, version: int, body: str, broker: Broker, crash: bool = False) -> None:
        """The tempting way: save, then publish. A crash in between loses the event for good."""
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO documents VALUES (?, ?, ?)", (doc_id, version, body))
        if crash:
            raise Crash("died after saving, before publishing")
        broker.publish({"event_id": str(uuid.uuid4()), "doc_id": doc_id, "version": version, "body": body})

    def save(self, doc_id: str, version: int, body: str) -> None:
        """The outbox way: the document and the event commit together, or neither does."""
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO documents VALUES (?, ?, ?)", (doc_id, version, body))
            self.db.execute("INSERT INTO outbox (event_id, doc_id, version, body) VALUES (?, ?, ?, ?)",
                            (str(uuid.uuid4()), doc_id, version, body))

    def relay(self, broker: Broker, crash_before_mark: bool = False) -> int:
        """Publish unsent outbox events. A crash after publishing and before marking means the next
        run publishes the same event again: delivery is at least once, never at most once."""
        rows = self.db.execute("SELECT event_id, doc_id, version, body FROM outbox WHERE sent = 0 ORDER BY rowid").fetchall()
        for event_id, doc_id, version, body in rows:
            broker.publish({"event_id": event_id, "doc_id": doc_id, "version": version, "body": body})
            if crash_before_mark:
                raise Crash("died after publishing, before marking sent")
            with self.db:
                self.db.execute("UPDATE outbox SET sent = 1 WHERE event_id = ?", (event_id,))
        return len(rows)


class PolicyDeskConsumer:
    """Applies policy events to a working copy of the corpus and its index, and notifies agents."""

    def __init__(self) -> None:
        self.corpus = Path(tempfile.mkdtemp()) / "corpus"
        shutil.copytree(CORPUS_DIR, self.corpus)
        self.index = connect(self.corpus.parent / "index.db")
        ingest(self.corpus, self.index)
        self.state = sqlite3.connect(self.corpus.parent / "consumer.db")
        self.state.executescript("""
            CREATE TABLE IF NOT EXISTS processed (event_id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS applied (doc_id TEXT PRIMARY KEY, version INTEGER);
            CREATE TABLE IF NOT EXISTS notifications (event_id TEXT, doc_id TEXT, version INTEGER);""")
        self.offset = 0

    def handle(self, event: dict) -> str:
        with self.state:   # the effect's record and the event id commit together
            if self.state.execute("SELECT 1 FROM processed WHERE event_id = ?", (event["event_id"],)).fetchone():
                return "duplicate"
            self.state.execute("INSERT INTO processed VALUES (?)", (event["event_id"],))
            row = self.state.execute("SELECT version FROM applied WHERE doc_id = ?", (event["doc_id"],)).fetchone()
            if row and row[0] >= event["version"]:
                return "stale"
            (self.corpus / f"{event['doc_id']}.md").write_text(event["body"], encoding="utf-8")
            report = ingest(self.corpus, self.index)   # idempotent by content hash (Chapter 3)
            self.state.execute("INSERT OR REPLACE INTO applied VALUES (?, ?)", (event["doc_id"], event["version"]))
            self.state.execute("INSERT INTO notifications VALUES (?, ?, ?)",
                               (event["event_id"], event["doc_id"], event["version"]))
            return "updated" if event["doc_id"] in report.updated + report.added else "unchanged"

    def poll(self, broker: Broker, crash_after_handle: bool = False) -> list[str]:
        """Read from the stored offset. The offset moves only after an event is handled, so a crash
        replays the event; the processed table makes the replay harmless."""
        results = []
        while self.offset < len(broker.log):
            results.append(self.handle(broker.log[self.offset]))
            if crash_after_handle:
                raise Crash("died after handling, before committing the offset")
            self.offset += 1
        return results

    def notifications(self) -> list[tuple]:
        return self.state.execute("SELECT doc_id, version FROM notifications").fetchall()

    def text_of(self, doc_id: str) -> str:
        return " ".join(r[0] for r in self.index.execute("SELECT text FROM chunks WHERE doc_id = ?", (doc_id,)))


def vat_circular(version: int, extra: str = "") -> str:
    """The VAT circular as published, with an optional corrected paragraph."""
    body = (CORPUS_DIR / "vat-circular.md").read_text(encoding="utf-8")
    body = body.replace("version: 1", f"version: {version}")
    return body + (f"\n## Correction\n\n{extra}\n" if extra else "")


CORRECTION = ("Educational institutions registered with the education board are also exempt and carry "
              "code VAT-0X. This corrects the circular of 1 July, which listed charities only.")
