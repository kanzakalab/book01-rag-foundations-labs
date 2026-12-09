"""Chapter 9, exercise 2: how many questions a cache could have answered, counted from a log."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch09.cache import load_pairs, normalize_question  # noqa: E402


def stand_in_log() -> list[str]:
    """The labelled pairs as a day's log: each distinct first question once, then every later one."""
    pairs = load_pairs()
    return list(dict.fromkeys(p["first"] for p in pairs)) + [p["later"] for p in pairs]


def exact_repeats(log: list[str]) -> int:
    """Questions whose normalized form already appeared earlier in the log."""
    seen, hits = set(), 0
    for q in log:
        key = normalize_question(q)
        hits += key in seen
        seen.add(key)
    return hits


def potential(threshold: float = 0.9) -> dict[str, int]:
    """Later questions an exact cache would answer, and those a guarded semantic cache would add."""
    from ch08.graph import Graph
    from ch09.cache import SemanticCache, replay
    pairs = load_pairs()
    semantic = replay(pairs, SemanticCache(Graph.load(), threshold, guarded=True))
    return {"later_questions": len(pairs), "same_answer": semantic["possible"],
            "exact_hits": exact_repeats(stand_in_log()), "guarded_semantic_hits": semantic["right"],
            "guarded_semantic_wrong": semantic["wrong"]}
