"""A small knowledge graph over the policies, and multi-hop retrieval that follows it.

Entities and edges live in shared/graph.json: a model proposed them chunk by chunk, people reviewed
them, and every edge names the document it came from. The graph is never answered from directly:
it only decides which documents' passages go into the prompt, and the answer cites those passages.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key, strip_punctuation  # noqa: E402
from ch04.search import Doc  # noqa: E402
from ch06.rag import RAG, REFUSAL, Answer, CITE, check_citations, compress, rerank_score  # noqa: E402

GRAPH = Path(__file__).resolve().parents[1] / "shared" / "graph.json"


@dataclass(frozen=True)
class Edge:
    source: str
    relation: str
    target: str
    doc_id: str


class Graph:
    def __init__(self, entities: dict[str, list[str]], edges: list[Edge]) -> None:
        self.aliases = {name: [search_key(a) for a in names] for name, names in entities.items()}
        self.edges = edges

    @classmethod
    def load(cls, visible_docs: set[str] | None = None) -> "Graph":
        """Only edges from documents the caller can see: an edge is a fact, and facts carry permissions."""
        g = json.loads(GRAPH.read_text(encoding="utf-8"))
        edges = [Edge(*e) for e in g["edges"] if visible_docs is None or e[3] in visible_docs]
        return cls(g["entities"], edges)

    def entities_in(self, text: str) -> list[str]:
        key = " " + " ".join(strip_punctuation(search_key(text)).split()) + " "
        return [name for name, aliases in self.aliases.items() if any(f" {a} " in key for a in aliases)]

    def neighbours(self, entity: str) -> list[Edge]:
        return [e for e in self.edges if entity in (e.source, e.target)]

    def path(self, start: str, goal: str) -> list[Edge] | None:
        """Shortest chain of edges between two entities (breadth-first), or None."""
        seen, queue = {start}, deque([(start, [])])
        while queue:
            node, chain = queue.popleft()
            if node == goal:
                return chain
            for e in self.neighbours(node):
                nxt = e.target if e.source == node else e.source
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, chain + [e]))
        return None

    def documents_for(self, entities: list[str], hops: int = 1) -> list[str]:
        """Documents whose edges touch the question's entities, most-touched first. One hop by default:
        each extra hop pulls in more of the graph, and most of it is noise."""
        counts: Counter[str] = Counter()
        frontier = set(entities)
        for hop in range(hops):
            weight = 1.0 / (hop + 1)
            nxt: set[str] = set()
            for e in self.edges:
                touched = (e.source in frontier) + (e.target in frontier)
                if touched:
                    counts[e.doc_id] += touched * weight
                    nxt |= {e.source, e.target}
            frontier = nxt
        return [d for d, _ in counts.most_common()]

    def gaps(self, have: str, need: str) -> dict[str, list[str]]:
        """For each entity with a `have` edge, the `have` targets that have no `need` edge from anywhere.
        Example: payment methods a plan accepts that no refund rule says how to pay back."""
        covered = {e.target for e in self.edges if e.relation == need}
        out: dict[str, list[str]] = {}
        for e in self.edges:
            if e.relation == have and e.target not in covered:
                out.setdefault(e.source, []).append(e.target)
        return out


def best_chunk(rag: RAG, query: str, doc_id: str, workspace: str) -> Doc | None:
    chunks = [d for d in rag.searcher.docs if d.doc_id == doc_id and d.workspace == workspace]
    return max(chunks, key=lambda d: rerank_score(query, d, rag.glossary), default=None)


def graph_retrieve(rag: RAG, graph: Graph, query: str, workspace: str, k: int = 3) -> list[Doc]:
    """Plain retrieval, then one passage from each document the graph connects to the question.
    Uses the graph only when the question names two or more entities: that is when it can help."""
    plain = [d for d, _ in rag.retrieve(query, workspace)]
    entities = graph.entities_in(query)
    if len(entities) < 2:
        return plain[:k]
    picked: list[Doc] = []
    for doc_id in graph.documents_for(entities)[:k]:
        chunk = best_chunk(rag, query, doc_id, workspace)
        if chunk:
            picked.append(chunk)
    rest = [d for d in plain if d.doc_id not in {p.doc_id for p in picked}]
    return (picked + rest)[:k]


def graph_answer(rag: RAG, graph: Graph, question: str, workspace: str) -> Answer:
    """One cited sentence group per passage, so each document the graph found can speak."""
    docs = graph_retrieve(rag, graph, question, workspace)
    if not docs or rag.about_other_workspaces(question, workspace):
        return Answer(REFUSAL, [], True, question, 0.0)
    text = " ".join(f"{s} [{d.chunk_id}]" for d in docs for s in compress(question, d, 1))
    if check_citations(text, {d.chunk_id: d for d in docs}):
        return Answer(REFUSAL, [], True, question, 0.0)
    return Answer(text, CITE.findall(text), False, question, 1.0)


def coverage(doc_ids: list[str], need: list[str]) -> float:
    """Share of the needed documents present: a multi-hop answer needs all of them, not any."""
    return sum(n in doc_ids for n in need) / len(need)


def evaluate(rag: RAG, k: int = 3, graph: Graph | None = None) -> dict[str, float]:
    items = json.loads((Path(__file__).parent / "multihop.json").read_text(encoding="utf-8"))["items"]
    visible = {d.doc_id for d in rag.searcher.docs if d.workspace == "support"}
    graph = graph or Graph.load(visible)
    plain = [coverage([d.doc_id for d, _ in rag.retrieve(i["question"], i["workspace"])[:k]], i["need_docs"])
             for i in items]
    viagraph = [coverage([d.doc_id for d in graph_retrieve(rag, graph, i["question"], i["workspace"], k)],
                         i["need_docs"]) for i in items]
    return {
        "plain_coverage": round(sum(plain) / len(items), 3),
        "plain_complete": round(sum(c == 1 for c in plain) / len(items), 3),
        "graph_coverage": round(sum(viagraph) / len(items), 3),
        "graph_complete": round(sum(c == 1 for c in viagraph) / len(items), 3),
    }


if __name__ == "__main__":
    from ch04.benchmark import build_searcher

    rag = RAG(build_searcher())
    print(json.dumps(evaluate(rag), indent=1))
    g = Graph.load({d.doc_id for d in rag.searcher.docs if d.workspace == "support"})
    print("gaps:", g.gaps("payable by", "paid back via"))
