"""Chapter 7, exercise 2: fact accuracy weighted by how often each topic is actually asked."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch07.evaluate import GOLDEN, Row  # noqa: E402

# Share of real questions by topic (the first expected document). An assumed mix, for illustration:
# replace it with counts from your own logs.
TRAFFIC = {"refund-policy": 0.45, "payment-methods": 0.15, "vat-circular": 0.12, "invoice-numbering": 0.08,
           "late-payment": 0.08, "support-escalation": 0.05, "data-retention": 0.04, "partner-refund-policy": 0.03}


def weighted_fact_accuracy(rows: list[Row], traffic: dict[str, float] = TRAFFIC) -> dict[str, float]:
    golden = {it["id"]: it for it in json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]}
    by_topic: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if not r.expects_refusal:
            by_topic[golden[r.qid]["expect_docs"][0].removesuffix("-bn")].append(r.fact)
    plain = sum(sum(v) for v in by_topic.values()) / sum(len(v) for v in by_topic.values())
    covered = {t: w for t, w in traffic.items() if t in by_topic}
    weighted = sum(w * sum(by_topic[t]) / len(by_topic[t]) for t, w in covered.items()) / sum(covered.values())
    return {"plain": round(plain, 3), "weighted": round(weighted, 3),
            "per_topic": {t: round(sum(v) / len(v), 3) for t, v in sorted(by_topic.items())}}
