"""How many passages to send? Recall at each k, before and after re-ranking, against prompt tokens."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import answerable_items, build_searcher  # noqa: E402
from ch06.rag import RAG  # noqa: E402

TOKENS_PER_PASSAGE = 288          # the median passage in the call log (Chapter 9)


def first_docs(chunks, k: int) -> set[str]:
    return {d.doc_id for d in chunks[:k]}


def recall_curve(rag: RAG, max_k: int = 8) -> list[tuple[int, float, float, int]]:
    """(k, recall in hybrid order, recall after re-ranking, prompt tokens), at the document level."""
    items = answerable_items()
    fused, reranked = [], []
    for it in items:
        candidates = rag.searcher.search(it["question"], it["workspace"], "hybrid", max_k, rag.glossary.expand)
        fused.append(candidates)
        reranked.append([d for d, _ in rag.retrieve(it["question"], it["workspace"], k=max_k)])
    rows = []
    for k in range(1, max_k + 1):
        hit = lambda lists: sum(bool(first_docs(c, k) & set(it["expect_docs"]))  # noqa: E731
                                for c, it in zip(lists, items)) / len(items)
        rows.append((k, round(hit(fused), 3), round(hit(reranked), 3), k * TOKENS_PER_PASSAGE))
    return rows


def smallest_k(rows: list[tuple[int, float, float, int]], target: float, column: int = 2) -> int | None:
    """The fewest passages whose recall reaches the target, or None if none does."""
    return next((r[0] for r in rows if r[column] >= target), None)


if __name__ == "__main__":
    rows = recall_curve(RAG(build_searcher()))
    print(f"{'k':>2}{'hybrid order':>14}{'re-ranked':>11}{'prompt tokens':>15}")
    for k, a, b, t in rows:
        print(f"{k:>2}{a:>14.3f}{b:>11.3f}{t:>15,}")
    print("smallest k for recall 0.97: hybrid", smallest_k(rows, 0.97, 1), "| re-ranked", smallest_k(rows, 0.97, 2))
