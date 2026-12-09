"""Permission-aware retrieval: decide what the caller may read before anything is ranked.

A Principal is who is asking. A document is readable when the caller is in its workspace and in one
of the groups its ACL names (by default, the workspace's own group). Everything derived from a
document (its chunks, its edges, cached answers, the refusal vocabulary) inherits the same check.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.search import Doc, Searcher, ranked, rrf, tokens  # noqa: E402
from ch06.rag import RAG, content_terms  # noqa: E402

ACL = Path(__file__).resolve().parents[1] / "shared" / "acl.json"


@dataclass(frozen=True)
class Principal:
    user: str
    workspace: str
    groups: frozenset[str]


def reader(principal: Principal, acl: dict | None = None) -> Callable[[Doc], bool]:
    rules = (acl or json.loads(ACL.read_text(encoding="utf-8")))["documents"]

    def can_read(doc: Doc) -> bool:
        allowed = rules.get(doc.doc_id, [doc.workspace])
        return doc.workspace == principal.workspace and bool(set(allowed) & principal.groups)
    return can_read


class PermissionedSearcher(Searcher):
    """Shares the indexes of a base searcher; filters by the caller's permissions before ranking."""

    def __init__(self, base: Searcher, can_read: Callable[[Doc], bool]) -> None:
        self.docs, self.bm25, self.vec, self.can_read = base.docs, base.bm25, base.vec, can_read

    def search(self, query, workspace, method="hybrid", k=5, expand=None) -> list[Doc]:
        q = query if not expand else " ".join([query, *expand(query)])
        allowed = {i for i, d in enumerate(self.docs) if self.can_read(d)}
        kw = [i for i in ranked(self.bm25.scores(q)) if i in allowed]
        vc = [i for i in ranked(self.vec.scores(q)) if i in allowed]
        order = {"bm25": kw, "vector": vc, "hybrid": rrf([kw, vc])}[method]
        return [self.docs[i] for i in order[:k]]


class PermissionedRAG(RAG):
    def about_other_workspaces(self, query: str, workspace: str, share: float = 0.25) -> bool:
        """Same test as Chapter 6, but 'elsewhere' means any document this caller cannot read."""
        can_read = self.searcher.can_read
        mine = {t for d in self.searcher.docs if can_read(d) for t in tokens(d.key)}
        others = {t for d in self.searcher.docs if not can_read(d) for t in tokens(d.key)}
        terms = content_terms(query)
        elsewhere = [t for t in terms if t in others and t not in mine]
        return bool(terms) and len(elsewhere) / len(terms) >= share


def rag_for(principal: Principal, base: Searcher) -> PermissionedRAG:
    return PermissionedRAG(PermissionedSearcher(base, reader(principal)))


def post_filter(base: RAG, query: str, principal: Principal, k: int = 3) -> list[Doc]:
    """The tempting mistake: rank everything in the workspace, then drop what the caller cannot read."""
    can_read = reader(principal)
    return [d for d, _ in base.retrieve(query, principal.workspace)[:k] if can_read(d)]


def compare_filters(base: Searcher, principal: Principal, questions: list[str], k: int = 3) -> dict[str, int]:
    """How often post-filtering returns fewer than k passages, or ranked a hidden document first."""
    plain, perm = RAG(base), rag_for(principal, base)
    short = hidden_seen = 0
    for q in questions:
        ranked_all = [d for d, _ in plain.retrieve(q, principal.workspace)[:k]]
        hidden_seen += any(not perm.searcher.can_read(d) for d in ranked_all)
        short += len(post_filter(plain, q, principal, k)) < k
    pre_short = sum(len(perm.retrieve(q, principal.workspace)[:k]) < k for q in questions)
    return {"questions": len(questions), "hidden_doc_in_top_k": hidden_seen,
            "post_filter_short": short, "pre_filter_short": pre_short}


def audience_key(searcher: PermissionedSearcher) -> str:
    """Which documents this caller can read, as a short hash: put it in every cache key in place of
    the workspace, so two callers share cached answers only when they can read exactly the same things."""
    import hashlib
    readable = sorted({d.doc_id for d in searcher.docs if searcher.can_read(d)})
    return hashlib.sha256("\n".join(readable).encode()).hexdigest()[:12]
