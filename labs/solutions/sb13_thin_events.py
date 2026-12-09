"""Chapter 13, exercise 2: thin events; the consumer fetches the current body, so order stops mattering."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import ingest  # noqa: E402
from ch13.events import DocumentStore, PolicyDeskConsumer  # noqa: E402


class ThinConsumer(PolicyDeskConsumer):
    def __init__(self, store: DocumentStore) -> None:
        super().__init__()
        self.store = store

    def handle(self, event: dict) -> str:
        """No version check at all: whatever arrives, apply what the store holds now."""
        with self.state:
            if self.state.execute("SELECT 1 FROM processed WHERE event_id = ?", (event["event_id"],)).fetchone():
                return "duplicate"
            self.state.execute("INSERT INTO processed VALUES (?)", (event["event_id"],))
            row = self.store.db.execute("SELECT version, body FROM documents WHERE doc_id = ?",
                                        (event["doc_id"],)).fetchone()
            if row is None:
                return "unknown document"          # a real consumer would dead-letter this
            (self.corpus / f"{event['doc_id']}.md").write_text(row[1], encoding="utf-8")
            ingest(self.corpus, self.index)
            return f"applied version {row[0]}"
