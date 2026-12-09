"""Chapter 6, exercise 1: a sentence that names a concept must cite a passage that names it too."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Glossary  # noqa: E402
from ch04.search import Doc  # noqa: E402
from ch06.rag import CITE, RAG, sentences_with_citations  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[1] / "shared" / "golden.json"


def check_terms(answer: str, sources: dict[str, Doc], glossary: Glossary) -> list[str]:
    """Concepts a sentence names that none of its cited passages name (in any variant or script)."""
    problems = []
    for sentence in sentences_with_citations(answer):
        cited = [sources[c] for c in CITE.findall(sentence) if c in sources]
        if not cited:
            continue                                  # the citation checker already reports this
        in_sources = {t.term_en for d in cited for t in glossary.find(d.text)}
        for term in glossary.find(CITE.sub("", sentence)):
            if term.term_en not in in_sources:
                problems.append(f"'{term.term_en}' is not in the cited passage")
    return problems


def golden_refusals(rag: RAG) -> list[tuple[str, list[str]]]:
    """Answers the term check would now refuse: (question id, problems)."""
    out = []
    for it in json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]:
        a = rag.ask(it["question"], it["workspace"])
        if a.refused:
            continue
        sources = {d.chunk_id: d for d, _ in rag.retrieve(a.query, it["workspace"])[:3]}
        problems = check_terms(a.text, sources, rag.glossary)
        if problems:
            out.append((it["id"], problems))
    return out
