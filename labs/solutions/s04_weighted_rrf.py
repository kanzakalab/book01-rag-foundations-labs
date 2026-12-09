"""Chapter 4, exercise 2: weighted reciprocal rank fusion, and the trap of tuning on the test set."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import answerable_items, build_searcher  # noqa: E402
from ch04.search import Searcher, ranked  # noqa: E402


def weighted_rrf(rankings: list[list[int]], weights: list[float], k: int = 60) -> list[int]:
    fused: Counter[int] = Counter()
    for ranking, w in zip(rankings, weights):
        for rank, i in enumerate(ranking, 1):
            fused[i] += w / (k + rank)
    return [i for i, _ in fused.most_common()]


def mrr(searcher: Searcher, items: list[dict], vector_weight: float) -> float:
    total = 0.0
    for it in items:
        allowed = {i for i, d in enumerate(searcher.docs) if d.workspace == it["workspace"]}
        kw = [i for i in ranked(searcher.bm25.scores(it["question"])) if i in allowed]
        vc = [i for i in ranked(searcher.vec.scores(it["question"])) if i in allowed]
        docs = list(dict.fromkeys(searcher.docs[i].doc_id for i in weighted_rrf([kw, vc], [1.0, vector_weight])))
        rank = next((r for r, d in enumerate(docs, 1) if d in set(it["expect_docs"])), None)
        total += 1 / rank if rank else 0.0
    return round(total / len(items), 3)


def sweep(weights=(0.25, 0.5, 1.0, 1.5, 2.0, 3.0)) -> dict[float, float]:
    searcher, items = build_searcher(), answerable_items()
    return {w: mrr(searcher, items, w) for w in weights}


def held_out(weights=(0.25, 0.5, 1.0, 1.5, 2.0, 3.0)) -> dict[str, float]:
    """Tune on the odd-numbered questions, report on the even ones: the honest version."""
    searcher, items = build_searcher(), answerable_items()
    tune, test = items[0::2], items[1::2]
    best = max(weights, key=lambda w: mrr(searcher, tune, w))
    return {"best_weight_on_tuning_half": best, "tuning_mrr": mrr(searcher, tune, best),
            "test_mrr_at_that_weight": mrr(searcher, test, best), "test_mrr_at_1.0": mrr(searcher, test, 1.0)}
