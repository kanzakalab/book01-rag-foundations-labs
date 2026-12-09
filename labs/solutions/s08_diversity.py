"""Chapter 8, exercise 2: multi-hop retrieval by document diversity alone, without a graph."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch06.rag import RAG  # noqa: E402
from ch08.graph import coverage  # noqa: E402

MULTIHOP = Path(__file__).resolve().parents[1] / "ch08" / "multihop.json"


def diverse(rag: RAG, question: str, workspace: str, k: int = 3, pool: int = 20) -> list[str]:
    """From the top `pool` chunks, keep the best chunk of each document, then the top k documents."""
    docs: list[str] = []
    for d, _ in rag.retrieve(question, workspace, k=pool):
        if d.doc_id not in docs:
            docs.append(d.doc_id)
    return docs[:k]


def compare(rag: RAG, k: int = 3) -> dict[str, float]:
    items = json.loads(MULTIHOP.read_text(encoding="utf-8"))["items"]
    plain = [coverage([d.doc_id for d, _ in rag.retrieve(i["question"], i["workspace"])[:k]], i["need_docs"])
             for i in items]
    div = [coverage(diverse(rag, i["question"], i["workspace"], k), i["need_docs"]) for i in items]
    return {"plain_complete": round(sum(c == 1 for c in plain) / len(items), 3),
            "diverse_complete": round(sum(c == 1 for c in div) / len(items), 3),
            "diverse_coverage": round(sum(div) / len(items), 3)}
