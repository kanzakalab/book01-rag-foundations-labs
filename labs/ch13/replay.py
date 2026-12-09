"""The log as the record: rebuild a consumer from offset zero, or from a compacted log, and compare."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch13.events import CORRECTION, Broker, PolicyDeskConsumer, vat_circular  # noqa: E402


def index_state(c: PolicyDeskConsumer) -> list[tuple[str, str]]:
    return sorted(c.index.execute("SELECT doc_id, text FROM chunks"))


def busy_log() -> Broker:
    """Three VAT versions, delivered out of order and with a duplicate, as a real broker may."""
    b = Broker()
    events = [("e1", 2, CORRECTION), ("e3", 4, CORRECTION + " Charities keep code VAT-0X."),
              ("e2", 3, CORRECTION + " Typo fixed."), ("e3", 4, CORRECTION + " Charities keep code VAT-0X.")]
    for event_id, version, extra in events:
        b.publish({"event_id": event_id, "doc_id": "vat-circular", "version": version,
                   "body": vat_circular(version, extra)})
    return b


def compacted(log: Broker) -> Broker:
    """Keep only the newest version of each document, as a compacted topic does."""
    newest: dict[str, dict] = {}
    for e in log.log:
        if e["doc_id"] not in newest or e["version"] > newest[e["doc_id"]]["version"]:
            newest[e["doc_id"]] = e
    return Broker(list(newest.values()))


def compare() -> dict[str, object]:
    log = busy_log()
    live = PolicyDeskConsumer()
    live.poll(Broker(log.log[:2]))          # the live consumer saw the first two, then the rest later
    live.poll(log)
    rebuilt = PolicyDeskConsumer()
    rebuilt_results = rebuilt.poll(log)     # a new consumer, from offset zero
    small = compacted(log)
    from_compacted = PolicyDeskConsumer()
    from_compacted.poll(small)
    return {"rebuilt_results": rebuilt_results, "events_in_log": len(log.log), "events_compacted": len(small.log),
            "rebuilt_equals_live": index_state(rebuilt) == index_state(live),
            "compacted_equals_live": index_state(from_compacted) == index_state(live),
            "live_has_version_4": "Charities keep code VAT-0X" in live.text_of("vat-circular")}


if __name__ == "__main__":
    for k, v in compare().items():
        print(f"{k:<22} {v}")
