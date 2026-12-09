"""Chapter 11, exercise 4: the copy button's plain text, which always carries its sources."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch06.rag import RAG  # noqa: E402
from ch11.genui import spec_from_answer  # noqa: E402


def plain_text(spec: dict) -> str | None:
    """None for a refusal: there is nothing worth pasting to a customer."""
    blocks = {b["type"]: b for b in spec["blocks"]}
    if "answer" not in blocks:
        return None
    text = " ".join(s["text"] for s in blocks["answer"]["sentences"])
    sources = [f"Source: {i['title']} > {i['section']}" for i in blocks.get("sources", {}).get("items", [])]
    return "\n".join([text, *dict.fromkeys(sources)])


def copied_without_source(rag: RAG, items: list[dict]) -> list[str]:
    """Golden questions whose copied answer would lack a source line: should be none."""
    bad = []
    for it in items:
        a = rag.ask(it["question"], it["workspace"])
        docs = [d for d, _ in rag.retrieve(a.query, it["workspace"])[:3]]
        text = plain_text(spec_from_answer(a, docs))
        if text is not None and "Source: " not in text:
            bad.append(it["id"])
    return bad
