"""When one document changes: diff its proposed edges against the reviewed ones, review only the change."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch08.graph import GRAPH, Edge, Graph  # noqa: E402

REVIEWED = [Edge(*e) for e in json.loads(GRAPH.read_text(encoding="utf-8"))["edges"]]


def edge_diff(reviewed: list[Edge], proposed: list[Edge], doc_id: str) -> dict[str, list[Edge]]:
    """Only the changed document's edges are compared; every other document's edges are untouched."""
    old = {e for e in reviewed if e.doc_id == doc_id}
    new = set(proposed)
    return {"keep": sorted(old & new, key=str), "review_added": sorted(new - old, key=str),
            "confirm_removed": sorted(old - new, key=str)}


def payment_methods_v2() -> list[Edge]:
    """The model's proposals after 'Upay is accepted from 1 December' is added to the page."""
    same = [e for e in REVIEWED if e.doc_id == "payment-methods"]
    return same + [Edge("annual plan", "payable by", "Upay", "payment-methods"),
                   Edge("monthly plan", "payable by", "Upay", "payment-methods")]


def after_review() -> Graph:
    """The graph once a person accepts both new edges and adds Upay's aliases."""
    g = json.loads(GRAPH.read_text(encoding="utf-8"))
    entities = dict(g["entities"], Upay=["upay", "উপায়"])
    diff = edge_diff(REVIEWED, payment_methods_v2(), "payment-methods")
    return Graph(entities, REVIEWED + diff["review_added"])


if __name__ == "__main__":
    diff = edge_diff(REVIEWED, payment_methods_v2(), "payment-methods")
    print({k: len(v) for k, v in diff.items()})
    for e in diff["review_added"]:
        print("review:", e.source, "|", e.relation, "|", e.target)
    print("gaps before:", Graph.load().gaps("payable by", "paid back via"))
    print("gaps after: ", after_review().gaps("payable by", "paid back via"))
