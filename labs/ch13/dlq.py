"""One bad event: validate before applying, retry what may pass, dead-letter the rest, keep order."""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch13.events import CORPUS_DIR, CORRECTION, Broker, PolicyDeskConsumer, vat_circular  # noqa: E402
from shared.corpus import parse  # noqa: E402


class Poison(Exception):
    """The event itself is wrong; retrying cannot help."""


class Transient(Exception):
    """Something around the event is wrong for now; retrying may help."""


@dataclass
class DeadLetter:
    event: dict
    error: str
    attempts: int


def problems(event: dict) -> list[str]:
    missing = [k for k in ("event_id", "doc_id", "version", "body") if k not in event]
    if missing:
        return [f"missing fields {missing}"]
    if not isinstance(event["version"], int) or event["version"] < 1:
        return [f"bad version {event['version']!r}"]
    try:
        doc = parse(event["body"], f"event {event['event_id']}")
    except ValueError as exc:
        return [str(exc)]
    if doc.doc_id != event["doc_id"]:
        return [f"body is {doc.doc_id!r}, event says {event['doc_id']!r}"]
    return []


class SafeConsumer(PolicyDeskConsumer):
    def __init__(self, max_attempts: int = 3, faults: dict[str, int] | None = None) -> None:
        super().__init__()
        self.max_attempts = max_attempts
        self.faults = dict(faults or {})          # event_id -> transient failures to simulate
        self.attempts: Counter[str] = Counter()
        self.dead: list[DeadLetter] = []

    def handle(self, event: dict) -> str:
        errors = problems(event)
        if errors:
            raise Poison("; ".join(errors))
        if self.faults.get(event["event_id"], 0) > 0:
            self.faults[event["event_id"]] -= 1
            raise Transient("index database is locked")
        return super().handle(event)

    def poll(self, broker: Broker, crash_after_handle: bool = False) -> list[str]:
        results = []
        while self.offset < len(broker.log):
            event = broker.log[self.offset]
            key = str(event.get("event_id"))
            try:
                results.append(self.handle(event))
            except Poison as exc:
                self.dead.append(DeadLetter(event, str(exc), 1))
                results.append("dead letter")
            except Transient as exc:
                self.attempts[key] += 1
                if self.attempts[key] < self.max_attempts:
                    results.append("retry later")
                    break                              # keep order: nothing behind it goes first
                self.dead.append(DeadLetter(event, str(exc), self.attempts[key]))
                results.append("dead letter")
            self.offset += 1
        return results

    def redrive(self) -> list[str]:
        """After the cause is fixed: try each dead letter once more; the version check keeps it safe."""
        letters, self.dead, results = self.dead, [], []
        for letter in letters:
            try:
                results.append(self.handle(letter.event))
            except (Poison, Transient) as exc:
                self.dead.append(DeadLetter(letter.event, str(exc), letter.attempts + 1))
                results.append("dead letter")
        return results


def edited(doc_id: str, version: int, extra: str) -> str:
    body = (CORPUS_DIR / f"{doc_id}.md").read_text(encoding="utf-8").replace("version: 1", f"version: {version}")
    return body + f"\n\n{extra}\n"


def morning() -> Broker:
    """Five events, as a relay might deliver them on a busy morning."""
    broker = Broker()
    for event in (
        {"event_id": "e1", "doc_id": "vat-circular", "version": 2, "body": vat_circular(2, CORRECTION)},
        {"event_id": "e2", "doc_id": "late-payment", "version": 2, "body": "Late fee is now 5%."},  # no front matter
        {"event_id": "e3", "doc_id": "invoice-numbering", "version": 2,
         "body": edited("invoice-numbering", 2, "Credit notes are numbered CN-YYYY-NNNNN.")},
        {"event_id": "e4", "doc_id": "payment-methods", "version": 2,
         "body": edited("payment-methods", 2, "Upay is accepted from 1 December.")},
        {"event_id": "e5", "doc_id": "data-retention", "version": 2,
         "body": edited("data-retention", 2, "Call recordings are kept for 90 days.")},
    ):
        broker.publish(event)
    return broker


def run_morning() -> dict:
    """The naive consumer and the safe one, on the same five events."""
    naive, broker = PolicyDeskConsumer(), morning()
    late_before = naive.text_of("late-payment")
    naive_results = naive.poll(broker)
    safe = SafeConsumer(faults={"e4": 2, "e5": 5})
    polls = []
    while safe.offset < len(broker.log):
        polls.append(safe.poll(broker))
    dead = [(d.event["event_id"], d.error, d.attempts) for d in safe.dead]
    safe.faults.clear()                           # the lock is released
    return {"naive": naive_results, "naive_lost_late_payment": bool(late_before) and not naive.text_of("late-payment"),
            "safe_polls": polls, "dead": dead, "redrive": safe.redrive(),
            "safe_kept_late_payment": bool(safe.text_of("late-payment")), "still_dead": len(safe.dead)}


if __name__ == "__main__":
    r = run_morning()
    print("naive consumer:", r["naive"], "| late-payment lost from index:", r["naive_lost_late_payment"])
    for i, p in enumerate(r["safe_polls"], 1):
        print(f"safe poll {i}:", p)
    for event_id, error, attempts in r["dead"]:
        print(f"dead letter {event_id} after {attempts} attempt(s): {error}")
    print("redrive:", r["redrive"], "| still dead:", r["still_dead"],
          "| late-payment kept:", r["safe_kept_late_payment"])
