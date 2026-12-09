"""Chapter 8, exercise 1: weight entities by rarity, so a hub like 'invoice' pulls in less."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch08.graph import Graph  # noqa: E402


class RarityGraph(Graph):
    def documents_for(self, entities: list[str], hops: int = 1) -> list[str]:
        """One hop, each touched entity weighted by 1 / (number of edges it has)."""
        degree = Counter(n for e in self.edges for n in (e.source, e.target))
        counts: Counter[str] = Counter()
        for e in self.edges:
            for node in (e.source, e.target):
                if node in entities:
                    counts[e.doc_id] += 1 / degree[node]
        return [d for d, _ in counts.most_common()]

    @classmethod
    def from_graph(cls, g: Graph) -> "RarityGraph":
        out = cls.__new__(cls)
        out.aliases, out.edges = g.aliases, g.edges
        return out
