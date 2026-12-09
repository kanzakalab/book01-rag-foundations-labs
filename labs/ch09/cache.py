"""Latency, caching, and cost for PolicyDesk.

Three caches, from safest to riskiest: embeddings of a text (same text, same vector, always safe),
exact answers keyed on the normalized question and the corpus version, and semantic answers reused
for a *similar* question, which is where wrong answers come from.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.token_cost import BDT_PER_USD  # noqa: E402
from ch01.calllog import cost_usd  # noqa: E402
from ch02.normalize import search_key, strip_punctuation  # noqa: E402
from ch04.search import Doc, ngram_embedder  # noqa: E402
from ch06.rag import RAG, Answer  # noqa: E402
from ch08.graph import Graph  # noqa: E402

NUMBER = re.compile(r"\d[\d,.]*")


def corpus_version(docs: list[Doc]) -> str:
    """Changes whenever any chunk's text changes: put it in every answer-cache key."""
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda d: d.chunk_id):
        h.update(f"{d.chunk_id}\0{d.key}\0".encode())
    return h.hexdigest()[:12]


def normalize_question(q: str) -> str:
    return " ".join(strip_punctuation(search_key(q)).split())


@dataclass
class Entry:
    answer: Answer
    stored_at: float


@dataclass
class ExactCache:
    """Same normalized question, same workspace, same corpus version: same answer."""
    ttl_seconds: float = 24 * 3600
    clock: Callable[[], float] = time.time
    entries: dict[str, Entry] = field(default_factory=dict)

    @staticmethod
    def key(question: str, workspace: str, version: str) -> str:
        return f"{workspace}|{version}|{normalize_question(question)}"

    def get(self, question: str, workspace: str, version: str) -> Answer | None:
        e = self.entries.get(self.key(question, workspace, version))
        return e.answer if e and self.clock() - e.stored_at < self.ttl_seconds else None

    def put(self, question: str, workspace: str, version: str, answer: Answer) -> None:
        self.entries[self.key(question, workspace, version)] = Entry(answer, self.clock())


def signature(question: str, graph: Graph) -> frozenset[str]:
    """What a question is about: its entities and its numbers. Two questions with different
    signatures need different answers, however similar their words."""
    return frozenset(graph.entities_in(question)) | frozenset(NUMBER.findall(search_key(question)))


@dataclass
class SemanticCache:
    """Reuse an answer for a similar question. `guarded` also requires the same signature."""
    graph: Graph
    threshold: float = 0.9
    guarded: bool = True
    embed: Callable[[list[str]], list[list[float]]] = field(default_factory=ngram_embedder)
    rows: list[tuple[list[float], frozenset[str], str, str, Answer]] = field(default_factory=list)

    def get(self, question: str, workspace: str, version: str) -> Answer | None:
        q = self.embed([normalize_question(question)])[0]
        sig = signature(question, self.graph)
        best, best_sim = None, self.threshold
        for vec, s, ws, ver, answer in self.rows:
            if ws != workspace or ver != version or (self.guarded and s != sig):
                continue
            sim = sum(a * b for a, b in zip(q, vec))
            if sim >= best_sim:
                best, best_sim = answer, sim
        return best

    def put(self, question: str, workspace: str, version: str, answer: Answer) -> None:
        vec = self.embed([normalize_question(question)])[0]
        self.rows.append((vec, signature(question, self.graph), workspace, version, answer))


def replay(pairs: list[dict], cache: SemanticCache, workspace: str = "support", version: str = "v") -> dict[str, int]:
    """For each pair, cache the first question, ask the later one: count right hits and wrong hits."""
    right = wrong = 0
    for p in pairs:
        cache.rows.clear()
        cache.put(p["first"], workspace, version, Answer(p["first"], [], False, p["first"], 1.0))
        if cache.get(p["later"], workspace, version):
            right += p["same"]
            wrong += not p["same"]
    return {"hits": right + wrong, "right": right, "wrong": wrong,
            "possible": sum(p["same"] for p in pairs)}


# ---- latency ------------------------------------------------------------------------
def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: p95 of 20 values is the 19th smallest."""
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def time_stages(rag: RAG, questions: list[str], workspace: str = "support") -> dict[str, dict[str, float]]:
    """Milliseconds per stage, p50 and p95, measured on this machine."""
    stages: dict[str, list[float]] = {"retrieve": [], "answer (retrieve + extract + check)": []}
    for q in questions:
        t0 = time.perf_counter()
        rag.retrieve(q, workspace)
        t1 = time.perf_counter()
        rag.ask(q, workspace)
        t2 = time.perf_counter()
        stages["retrieve"].append((t1 - t0) * 1000)
        stages["answer (retrieve + extract + check)"].append((t2 - t1) * 1000)
    return {k: {"p50": round(percentile(v, 50), 1), "p95": round(percentile(v, 95), 1)} for k, v in stages.items()}


# ---- cost ---------------------------------------------------------------------------
USD_PER_MTOK_IN, USD_PER_MTOK_OUT = 0.50, 1.50   # placeholder prices: use your provider's current ones


def monthly_cost(questions_per_day: int, prompt_tokens: int, completion_tokens: int,
                 hit_rate: float = 0.0, days: int = 30) -> dict[str, float]:
    """Model cost for a month; cache hits cost nothing at the model."""
    per_q = cost_usd(prompt_tokens, completion_tokens, USD_PER_MTOK_IN, USD_PER_MTOK_OUT)
    usd = per_q * questions_per_day * days * (1 - hit_rate)
    return {"usd_per_question": round(per_q, 6), "usd_per_month": round(usd, 2), "bdt_per_month": round(usd * BDT_PER_USD)}


def load_pairs() -> list[dict]:
    return json.loads((Path(__file__).parent / "repeats.json").read_text(encoding="utf-8"))["pairs"]


if __name__ == "__main__":
    from ch04.benchmark import build_searcher

    rag = RAG(build_searcher())
    graph = Graph.load({d.doc_id for d in rag.searcher.docs if d.workspace == "support"})
    pairs = load_pairs()
    for guarded in (False, True):
        for t in (0.80, 0.90, 0.95):
            print(f"guarded={guarded!s:5} threshold={t}: {replay(pairs, SemanticCache(graph, t, guarded))}")
    golden = json.loads((Path(__file__).resolve().parents[1] / "shared" / "golden.json").read_text(encoding="utf-8"))
    print(json.dumps(time_stages(rag, [i["question"] for i in golden["items"]]), indent=1))
    print(monthly_cost(2000, 1800, 150), monthly_cost(2000, 1800, 150, hit_rate=0.3))
    print("corpus version", corpus_version(rag.searcher.docs))
