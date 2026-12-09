"""Chapter 13, exercise 1: an update that would remove half a document is held for a person."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch13.dlq import Poison, SafeConsumer  # noqa: E402
from shared.corpus import parse  # noqa: E402


class CarefulConsumer(SafeConsumer):
    def handle(self, event: dict) -> str:
        if "body" in event and not event.get("rewrite"):
            try:
                new = len(parse(event["body"]).body)
            except ValueError:
                new = None                                  # malformed: SafeConsumer reports it
            old = sum(len(t) for (t,) in self.index.execute("SELECT text FROM chunks WHERE doc_id = ?",
                                                             (event["doc_id"],)))
            if new is not None and old and new <= old / 2:
                raise Poison(f"update would shrink {event['doc_id']} from {old} to {new} characters; "
                             "send rewrite: true if that is intended")
        return super().handle(event)
