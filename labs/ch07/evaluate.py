"""Evaluate PolicyDesk configurations on the golden set, compare them, and gate releases in CI.

    python3 labs/ch07/evaluate.py                     # report for the default configuration
    python3 labs/ch07/evaluate.py --compare all-versions   # baseline vs a candidate, per question
    python3 labs/ch07/evaluate.py --gate baseline.json # exit 1 if any metric regressed
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key  # noqa: E402
from ch03.chunking import fixed, structure  # noqa: E402
from ch03.ingest import connect, ingest  # noqa: E402
from ch04.search import Searcher, load_chunks  # noqa: E402
from ch06.rag import RAG, check_citations  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[1] / "shared" / "golden.json"


# ---- retrieval metrics (per question; relevance is binary: the doc is expected or not) ----
def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & relevant))


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = ranked[:k]
    return sum(d in relevant for d in top) / max(len(top), 1)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    return next((1 / i for i, d in enumerate(ranked, 1) if d in relevant), 0.0)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# ---- answer metrics ---------------------------------------------------------------
def has_fact(answer: str, expected: list[str], forbidden: list[str] = ()) -> bool:
    """An expected fact appears and no forbidden one does, compared on search keys (Bangla digits match)."""
    key = search_key(answer)
    return any(search_key(e) in key for e in expected) and not any(search_key(f) in key for f in forbidden)


@dataclass
class Row:
    qid: str
    lang: str
    expects_refusal: bool
    refused: bool
    ranked_docs: list[str]
    cited_docs: list[str]
    fact: bool
    faithful: bool


CONFIGS = {
    "baseline": {"chunking": "structure", "index_withdrawn": False},
    "fixed": {"chunking": "fixed", "index_withdrawn": False},            # smaller chunks, faster ingestion
    "all-versions": {"chunking": "structure", "index_withdrawn": True},  # "so agents can ask about history"
}


def build_rag(config: str = "baseline") -> RAG:
    c = CONFIGS[config]
    db = connect(Path(tempfile.mkdtemp()) / "index.db")
    chunker = structure if c["chunking"] == "structure" else partial(fixed, size=300, overlap=50)
    ingest(CORPUS_DIR, db, chunker, index_withdrawn=c["index_withdrawn"])
    return RAG(Searcher(load_chunks(db)))


def doc_ranking(chunk_docs: list[str]) -> list[str]:
    """Chunk-level results to a document ranking: first occurrence of each document, in order."""
    return list(dict.fromkeys(chunk_docs))


def run(rag: RAG) -> list[Row]:
    rows = []
    for it in json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]:
        ranked = doc_ranking([d.doc_id for d, _ in rag.retrieve(it["question"], it["workspace"])])
        a = rag.ask(it["question"], it["workspace"])
        sources = {d.chunk_id: d for d, _ in rag.retrieve(a.query, it["workspace"])[:3]}
        rows.append(Row(it["id"], it["lang"], bool(it.get("expect_refusal")), a.refused, ranked,
                        [c.split("#")[0] for c in a.citations],
                        (not a.refused) and has_fact(a.text, it["expect_answer"], it.get("forbid_answer", [])),
                        a.refused or not check_citations(a.text, sources)))
    return rows


def summarize(rows: list[Row], golden: dict | None = None) -> dict[str, float]:
    golden = golden or {it["id"]: it for it in json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]}
    ans = [r for r in rows if not r.expects_refusal]
    rel = {r.qid: set(golden[r.qid]["expect_docs"]) for r in ans}
    n = len(ans)
    out = {
        "recall@1": sum(recall_at_k(r.ranked_docs, rel[r.qid], 1) for r in ans) / n,
        "recall@3": sum(recall_at_k(r.ranked_docs, rel[r.qid], 3) for r in ans) / n,
        "precision@3": sum(precision_at_k(r.ranked_docs, rel[r.qid], 3) for r in ans) / n,
        "mrr": sum(reciprocal_rank(r.ranked_docs, rel[r.qid]) for r in ans) / n,
        "ndcg@3": sum(ndcg_at_k(r.ranked_docs, rel[r.qid], 3) for r in ans) / n,
        "fact_accuracy": sum(r.fact for r in ans) / n,
        "citation_accuracy": sum(bool(set(r.cited_docs) & rel[r.qid]) for r in ans) / n,
        "faithfulness": sum(r.faithful for r in rows) / len(rows),
        "false_refusals": sum(r.refused for r in ans) / n,
        "refusal_recall": (sum(r.refused for r in rows if r.expects_refusal)
                           / max(sum(r.expects_refusal for r in rows), 1)),
    }
    for lang in ("en", "bn", "banglish"):
        sub = [r for r in ans if r.lang == lang]
        out[f"fact_accuracy[{lang}]"] = sum(r.fact for r in sub) / max(len(sub), 1)
    return {k: round(v, 3) for k, v in out.items()}


def compare(base: list[Row], cand: list[Row]) -> dict[str, list[str]]:
    """Question-by-question: which answers got better and which broke. Averages hide this."""
    b = {r.qid: r for r in base}
    fixed_, broke = [], []
    for r in cand:
        if r.fact and not b[r.qid].fact:
            fixed_.append(r.qid)
        if b[r.qid].fact and not r.fact:
            broke.append(r.qid)
    return {"fixed": fixed_, "broke": broke}


# Tolerance of one question in 39 (about 0.026): smaller drops are noise; the per-question list still shows them.
GATED = {"recall@3": 0.03, "fact_accuracy": 0.03, "faithfulness": 0.0, "refusal_recall": 0.0}


def gate(current: dict[str, float], baseline: dict[str, float], floors: dict[str, float] | None = None) -> list[str]:
    """Failures: a gated metric fell by more than its tolerance, or below an absolute floor."""
    failures = []
    for metric, tolerance in GATED.items():
        if current[metric] < baseline[metric] - tolerance:
            failures.append(f"{metric} fell from {baseline[metric]} to {current[metric]}")
    for metric, floor in (floors or {"faithfulness": 1.0, "refusal_recall": 1.0}).items():
        if current[metric] < floor:
            failures.append(f"{metric} {current[metric]} is below the floor {floor}")
    return failures


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", choices=sorted(CONFIGS))
    ap.add_argument("--compare", choices=sorted(CONFIGS))
    ap.add_argument("--gate", type=Path)
    ap.add_argument("--write-baseline", type=Path)
    args = ap.parse_args(argv)
    rows = run(build_rag(args.config))
    summary = summarize(rows)
    for k, v in summary.items():
        print(f"{k:24} {v:.3f}")
    if args.compare:
        print(json.dumps(compare(rows, run(build_rag(args.compare))), indent=1))
    if args.write_baseline:
        args.write_baseline.write_text(json.dumps(summary, indent=1))
    if args.gate:
        failures = gate(summary, json.loads(args.gate.read_text()))
        for f in failures:
            print(f"GATE FAILED: {f}")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
