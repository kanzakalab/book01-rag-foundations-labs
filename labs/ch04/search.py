"""Keyword (BM25), vector, and hybrid search over the chunks that Chapter 3 indexed.

The vector search here uses a deliberately simple, offline embedding: hashed character n-grams.
It behaves like a real embedding in the ways this chapter needs to show (it tolerates spelling
variation and word forms, and blurs exact codes), and nothing like one in others (it knows no
meaning and no cross-language equivalence). `Embedder` is a protocol: plug in a real multilingual
model (see `ollama_embedder`) and the rest of the code does not change.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key, strip_punctuation  # noqa: E402


def tokens(text: str) -> list[str]:
    return strip_punctuation(search_key(text)).split()


@dataclass
class Doc:
    chunk_id: str
    doc_id: str
    workspace: str
    lang: str
    title: str
    heading: str
    text: str
    key: str


def load_chunks(db: sqlite3.Connection) -> list[Doc]:
    rows = db.execute("SELECT chunk_id, doc_id, workspace, lang, title, heading, text, key FROM chunks")
    return [Doc(*r) for r in rows]


# ---- keyword search ---------------------------------------------------------
class BM25:
    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokens(d.key)) for d in docs]
        self.len = [sum(tf.values()) for tf in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(t for tf in self.tf for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for tf, length in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


# ---- vector search ----------------------------------------------------------
class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> list[list[float]]: ...


def ngram_embedder(dims: int = 512, n: tuple[int, ...] = (3, 4)) -> Embedder:
    """Offline stand-in for an embedding model: hashed character n-grams, L2-normalized."""
    import zlib

    def embed(texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * dims
            for word in tokens(text):
                padded = f" {word} "
                for size in n:
                    for i in range(len(padded) - size + 1):
                        v[zlib.crc32(padded[i:i + size].encode()) % dims] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out
    return embed


def ollama_embedder(model: str = "bge-m3", url: str = "http://localhost:11434") -> Embedder:
    """A real multilingual embedding model served by Ollama (optional path)."""
    def embed(texts: list[str]) -> list[list[float]]:
        req = urllib.request.Request(f"{url}/api/embed", data=json.dumps({"model": model, "input": texts}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())["embeddings"]
    return embed


class VectorIndex:
    def __init__(self, docs: list[Doc], embed: Embedder) -> None:
        self.docs, self.embed = docs, embed
        self.vectors = embed([d.key for d in docs])

    def scores(self, query: str) -> list[float]:
        q = self.embed([query])[0]
        return [sum(a * b for a, b in zip(q, v)) for v in self.vectors]   # cosine: vectors are unit length


# ---- hybrid -----------------------------------------------------------------
def ranked(scores: list[float]) -> list[int]:
    return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: sum 1/(k + rank) across rankings. Needs ranks only, not comparable scores."""
    fused: Counter[int] = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            fused[i] += 1.0 / (k + rank)
    return [i for i, _ in fused.most_common()]


class Searcher:
    def __init__(self, docs: list[Doc], embed: Embedder | None = None) -> None:
        self.docs = docs
        self.bm25 = BM25(docs)
        self.vec = VectorIndex(docs, embed or ngram_embedder())

    def search(self, query: str, workspace: str, method: str = "hybrid", k: int = 5,
               expand: Callable[[str], list[str]] | None = None) -> list[Doc]:
        """Top-k chunks the caller's workspace may see. The filter runs before ranking, never after."""
        q = query if not expand else " ".join([query, *expand(query)])
        allowed = [i for i, d in enumerate(self.docs) if d.workspace == workspace]
        kw = [i for i in ranked(self.bm25.scores(q)) if i in set(allowed)]
        vc = [i for i in ranked(self.vec.scores(q)) if i in set(allowed)]
        order = {"bm25": kw, "vector": vc, "hybrid": rrf([kw, vc])}[method]
        return [self.docs[i] for i in order[:k]]
