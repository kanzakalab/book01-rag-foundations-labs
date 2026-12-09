"""Fit a prompt into a context window: whole passages, best first, with room kept for the answer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.token_cost import build_tokenizers  # noqa: E402
from shared.corpus import load  # noqa: E402


def fit(instructions: str, question: str, passages: list[str], window: int, reserve: int,
        count, skip: bool = False) -> tuple[list[int], int]:
    """Indexes of the passages that fit, in rank order, and the prompt's token count. Passages are
    never cut (half a rule is worse than none). By default filling stops at the first one that does
    not fit; skip=True jumps over it to smaller, lower-ranked passages, which is the tempting mistake."""
    used = count(instructions) + count(question)
    kept = []
    for i, p in enumerate(passages):
        cost = count(p)
        if used + cost + reserve > window:
            if skip:
                continue
            break
        kept.append(i)
        used += cost
    return kept, used


def demo(window: int = 1_024, reserve: int = 300) -> dict[str, tuple[list[int], int]]:
    """The same five passages, in English and in Bangla, counted by a tokenizer trained mostly on English."""
    count = build_tokenizers()["trained on English"].count
    docs = {d.doc_id: d.body for d in load()}
    english = [docs[k] for k in ("refund-policy", "payment-methods", "support-escalation", "late-payment", "vat-circular")]
    bangla = [docs["refund-policy-bn"]] + english[1:]
    instructions = "Answer only from the passages. Cite every sentence. Say NOT FOUND if they do not answer."
    q = "How long is the refund window?"
    return {"English, stop at first misfit": fit(instructions, q, english, window, reserve, count),
            "Bangla, skip what misfits": fit(instructions, q, bangla, window, reserve, count, skip=True),
            "Bangla, stop at first misfit": fit(instructions, q, bangla, window, reserve, count)}


if __name__ == "__main__":
    for name, (kept, used) in demo().items():
        print(f"{name:<30} kept passages {kept}  prompt tokens {used}")
