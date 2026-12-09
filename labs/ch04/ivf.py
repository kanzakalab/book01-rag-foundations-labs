"""An inverted-file (IVF) vector index in miniature: recall against work, and the filter trap."""

from __future__ import annotations

import math
import random

Vector = list[float]


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def unit(v: Vector) -> Vector:
    n = math.sqrt(dot(v, v)) or 1.0
    return [x / n for x in v]


def synthetic(n: int = 2000, dims: int = 16, topics: int = 40, seed: int = 7) -> list[Vector]:
    """Unit vectors around hidden topics, like chunk embeddings of a mid-sized corpus."""
    rng = random.Random(seed)
    centres = [[rng.gauss(0, 1) for _ in range(dims)] for _ in range(topics)]
    return [unit([c + rng.gauss(0, 0.6) for c in rng.choice(centres)]) for _ in range(n)]


def exact(vectors: list[Vector], q: Vector, k: int) -> list[int]:
    return sorted(range(len(vectors)), key=lambda i: -dot(vectors[i], q))[:k]


class IVF:
    """Cluster the vectors once; at query time scan only the `probes` nearest clusters."""

    def __init__(self, vectors: list[Vector], lists: int = 20, iterations: int = 5, seed: int = 7) -> None:
        self.vectors = vectors
        self.centroids = [vectors[i] for i in random.Random(seed).sample(range(len(vectors)), lists)]
        for _ in range(iterations):                      # k-means on the unit sphere
            groups: list[list[int]] = [[] for _ in self.centroids]
            for i, v in enumerate(vectors):
                groups[self.nearest(v, 1)[0]].append(i)
            self.centroids = [unit([sum(vectors[i][d] for i in g) for d in range(len(vectors[0]))]) if g else c
                              for g, c in zip(groups, self.centroids)]
        self.lists = [[] for _ in self.centroids]
        for i, v in enumerate(vectors):
            self.lists[self.nearest(v, 1)[0]].append(i)

    def add(self, v: Vector) -> None:
        """Insert without re-clustering, as IVFFlat does: file the vector under its nearest centre."""
        self.vectors.append(v)
        self.lists[self.nearest(v, 1)[0]].append(len(self.vectors) - 1)

    def nearest(self, v: Vector, n: int) -> list[int]:
        return sorted(range(len(self.centroids)), key=lambda c: -dot(self.centroids[c], v))[:n]

    def search(self, q: Vector, k: int, probes: int, keep=lambda i: True,
               prefilter: bool = False) -> tuple[list[int], int]:
        """Top k among the probed clusters, filtered after (default) or before ranking."""
        candidates = [i for c in self.nearest(q, probes) for i in self.lists[c]]
        if prefilter:
            candidates = [i for i in candidates if keep(i)]
        top = sorted(candidates, key=lambda i: -dot(self.vectors[i], q))[:k]
        return [i for i in top if keep(i)], len(candidates)


def recall_table(probes: tuple[int, ...] = (1, 2, 4, 8, 20), k: int = 10, queries: int = 50) -> list[tuple[int, float, float]]:
    """Recall@k against exact search, and the share of vectors each query scanned."""
    vectors = synthetic()
    index = IVF(vectors)
    rng = random.Random(11)
    qs = [unit([x + rng.gauss(0, 0.3) for x in rng.choice(vectors)]) for _ in range(queries)]
    truth = [set(exact(vectors, q, k)) for q in qs]
    rows = []
    for p in probes:
        hit = scanned = 0
        for q, t in zip(qs, truth):
            found, n = index.search(q, k, p)
            hit += len(t & set(found))
            scanned += n
        rows.append((p, round(hit / (k * queries), 3), round(scanned / (len(vectors) * queries), 3)))
    return rows


def filtered_shortfall(k: int = 10, probes: int = 4, share: float = 0.2, queries: int = 50,
                       prefilter: bool = False) -> float:
    """Average results returned when only `share` of vectors pass a filter applied after search."""
    vectors = synthetic()
    index = IVF(vectors)
    rng = random.Random(13)
    allowed = set(rng.sample(range(len(vectors)), int(share * len(vectors))))
    qs = [unit([x + rng.gauss(0, 0.3) for x in rng.choice(vectors)]) for _ in range(queries)]
    return sum(len(index.search(q, k, probes, allowed.__contains__, prefilter)[0]) for q in qs) / queries


def drift(k: int = 10, probes: int = 4, queries: int = 50) -> dict[str, float]:
    """Recall on new-topic queries after inserting new-topic vectors, before and after a rebuild."""
    old = synthetic()
    new = synthetic(n=600, topics=8, seed=23)
    rng = random.Random(17)
    qs = [unit([x + rng.gauss(0, 0.3) for x in rng.choice(new)]) for _ in range(queries)]
    stale = IVF(list(old))
    for v in new:
        stale.add(v)
    rebuilt = IVF(old + new)
    everything = old + new
    out = {}
    for name, index in (("inserted", stale), ("rebuilt", rebuilt)):
        hit = scanned = 0
        for q in qs:
            found, n = index.search(q, k, probes)
            hit += len(set(exact(everything, q, k)) & set(found))
            scanned += n
        out[name] = (round(hit / (k * queries), 3), round(scanned / (len(everything) * queries), 3))
    return out


if __name__ == "__main__":
    print(f"{'probes':>6}{'recall@10':>11}{'scanned':>9}")
    for p, r, s in recall_table():
        print(f"{p:>6}{r:>11.3f}{s:>9.1%}")
    print(f"20% of vectors allowed, filter after search: {filtered_shortfall():.1f} of 10 returned")
    print(f"20% of vectors allowed, filter before ranking: {filtered_shortfall(prefilter=True):.1f} of 10 returned")
    for name, (r, s) in drift().items():
        print(f"600 new-topic vectors {name:<9} recall@10 {r:.3f}, scanned {s:.1%}")
