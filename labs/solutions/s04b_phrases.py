"""Chapter 4, exercise 1: a third retriever for quoted phrases, fused with RRF."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key  # noqa: E402
from ch04.search import Doc, Searcher, ranked, rrf  # noqa: E402

QUOTED = re.compile(r'"([^"]+)"')


def phrase_ranking(query: str, docs: list[Doc]) -> list[int]:
    """Chunks containing every quoted phrase exactly, on search keys; empty when nothing is quoted."""
    phrases = [search_key(p) for p in QUOTED.findall(query)]
    if not phrases:
        return []
    return [i for i, d in enumerate(docs) if all(p in d.key for p in phrases)]


def search_with_phrases(s: Searcher, query: str, workspace: str, k: int = 5) -> list[Doc]:
    allowed = {i for i, d in enumerate(s.docs) if d.workspace == workspace}
    kw = [i for i in ranked(s.bm25.scores(query)) if i in allowed]
    vc = [i for i in ranked(s.vec.scores(query)) if i in allowed]
    ph = [i for i in phrase_ranking(query, s.docs) if i in allowed]
    return [s.docs[i] for i in rrf([kw, vc, ph] if ph else [kw, vc])[:k]]
