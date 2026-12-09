"""Recall@k of BM25, vector, and hybrid search on the golden set, with and without glossary expansion.

    python3 labs/ch04/benchmark.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Glossary, load as load_glossary  # noqa: E402
from ch03.ingest import connect, ingest  # noqa: E402
from ch04.search import Searcher, load_chunks  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[1] / "shared" / "golden.json"


def build_searcher(embed=None) -> Searcher:
    tmp = Path(tempfile.mkdtemp()) / "index.db"
    db = connect(tmp)
    ingest(CORPUS_DIR, db)
    return Searcher(load_chunks(db), embed)


def answerable_items() -> list[dict]:
    items = json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]
    return [it for it in items if it["expect_docs"]]


def evaluate(searcher: Searcher, method: str, expand=None, langs=None) -> dict[str, float]:
    """Recall@1, recall@3, and mean reciprocal rank, counted per question at the document level."""
    items = [it for it in answerable_items() if not langs or it["lang"] in langs]
    r1 = r3 = mrr = 0.0
    for it in items:
        got = [d.doc_id for d in searcher.search(it["question"], it["workspace"], method, 10, expand)]
        ranks = [i for i, doc in enumerate(got, 1) if doc in it["expect_docs"]]
        first = ranks[0] if ranks else None
        r1 += first == 1
        r3 += bool(first and first <= 3)
        mrr += 1 / first if first else 0
    n = len(items)
    return {"recall@1": r1 / n, "recall@3": r3 / n, "mrr": mrr / n}


def report(searcher: Searcher | None = None) -> dict[str, dict[str, float]]:
    s = searcher or build_searcher()
    g = Glossary(load_glossary())
    out = {}
    for method in ("bm25", "vector", "hybrid"):
        out[method] = evaluate(s, method)
        out[method + "+glossary"] = evaluate(s, method, expand=g.expand)
    return out


if __name__ == "__main__":
    print(f"{'method':17} {'recall@1':>9} {'recall@3':>9} {'MRR':>6}")
    for method, r in report().items():
        print(f"{method:17} {r['recall@1']:9.2f} {r['recall@3']:9.2f} {r['mrr']:6.2f}")
