"""Score a model's proposed edges against the reviewed graph, and see what an unreviewed edge does."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch08.graph import GRAPH, Edge, Graph  # noqa: E402

REVIEWED = [Edge(*e) for e in json.loads(GRAPH.read_text(encoding="utf-8"))["edges"]]

# What the model proposed before review: two edges missed, three that the sentences do not say.
MISSED = {("refund", "above BDT 20,000 triggers", "hand-over to a person"), ("data deletion", "keeps", "invoice")}
REJECTED = [
    Edge("refund", "paid back via", "bank transfer", "refund-policy"),        # "original payment method"
    Edge("invoice", "corrected by", "refund", "invoice-numbering"),           # a credit note is not a refund
    Edge("monthly plan", "payable by", "bank transfer", "payment-methods"),   # only annual plans are
]
PROPOSED = [e for e in REVIEWED if (e.source, e.relation, e.target) not in MISSED] + REJECTED


def triple(e: Edge) -> tuple[str, str, str]:
    return e.source, e.relation, e.target


def edge_scores(proposed: list[Edge], reviewed: list[Edge]) -> dict[str, float]:
    p, r = {triple(e) for e in proposed}, {triple(e) for e in reviewed}
    precision, recall = len(p & r) / len(p), len(p & r) / len(r)
    return {"proposed": len(p), "reviewed": len(r), "accepted": len(p & r),
            "precision": round(precision, 3), "recall": round(recall, 3)}


def unreviewed_graph(visible: set[str] | None = None) -> Graph:
    """The graph as it would be if every proposal had been accepted without review."""
    entities = json.loads(GRAPH.read_text(encoding="utf-8"))["entities"]
    return Graph(entities, [e for e in PROPOSED if visible is None or e.doc_id in visible])

if __name__ == "__main__":
    print(json.dumps(edge_scores(PROPOSED, REVIEWED)))
    print("gaps, reviewed:  ", Graph.load().gaps("payable by", "paid back via"))
    print("gaps, unreviewed:", unreviewed_graph().gaps("payable by", "paid back via"))
