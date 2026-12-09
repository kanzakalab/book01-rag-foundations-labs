"""Scaled dot-product attention on toy vectors: where the weight goes, and what it costs."""

from __future__ import annotations

import math

# Four meaning axes: refund, annual plan, time limit, withdrawn/old.
QUERY = [1.0, 1.0, 1.0, 0.0]                  # "refund window on an annual plan?"
RIGHT = [1.0, 1.0, 1.0, 0.0]                  # the current refund rule
LOOKALIKE = [1.0, 1.0, 0.6, 1.0]              # the withdrawn rule: similar, not the same
UNRELATED = [0.0, 0.0, 0.2, 0.0]              # office leave policy


def attend(query: list[float], keys: list[list[float]]) -> list[float]:
    """Softmax of query·key / sqrt(d): the share of attention each key receives."""
    d = len(query)
    scores = [sum(q * k for q, k in zip(query, key)) / math.sqrt(d) for key in keys]
    top = max(scores)
    exp = [math.exp(s - top) for s in scores]
    total = sum(exp)
    return [e / total for e in exp]


def weight_on_right(lookalikes: int = 0, unrelated: int = 0) -> float:
    """Attention left on the right passage after adding distractors to the context."""
    keys = [RIGHT] + [LOOKALIKE] * lookalikes + [UNRELATED] * unrelated
    return attend(QUERY, keys)[0]


def pair_count(tokens: int) -> int:
    """Query-key pairs a full attention layer scores for a prompt of this length."""
    return tokens * tokens


def dilution_table() -> list[tuple[str, int, float]]:
    rows = []
    for label, kind in (("unrelated", "u"), ("look-alike", "l")):
        for n in (0, 5, 20, 100):
            w = weight_on_right(lookalikes=n if kind == "l" else 0, unrelated=n if kind == "u" else 0)
            rows.append((label, n, round(w, 3)))
    return rows


if __name__ == "__main__":
    print(f"{'distractor':<12}{'count':>6}{'weight on right':>18}")
    for label, n, w in dilution_table():
        print(f"{label:<12}{n:>6}{w:>18.3f}")
    print(f"pairs scored: 2,000 tokens -> {pair_count(2000):,}; 50,000 tokens -> {pair_count(50000):,}")
