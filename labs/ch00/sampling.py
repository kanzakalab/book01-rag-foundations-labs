"""Temperature, top-p, and seeds, on a vector of next-token scores."""

from __future__ import annotations

import math
import random


def softmax(logits: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    if temperature <= 0:
        best = max(logits, key=logits.get)
        return {t: 1.0 if t == best else 0.0 for t in logits}
    scaled = {t: v / temperature for t, v in logits.items()}
    top = max(scaled.values())
    exp = {t: math.exp(v - top) for t, v in scaled.items()}
    total = sum(exp.values())
    return {t: v / total for t, v in exp.items()}


def top_p(probs: dict[str, float], p: float) -> dict[str, float]:
    """Keep the smallest set of tokens whose probabilities add up to at least p."""
    kept, running = {}, 0.0
    for token, prob in sorted(probs.items(), key=lambda kv: -kv[1]):
        kept[token] = prob
        running += prob
        if running >= p:
            break
    total = sum(kept.values())
    return {t: v / total for t, v in kept.items()}


def sample(logits: dict[str, float], temperature: float, p: float, seed: int | None) -> str:
    probs = top_p(softmax(logits, temperature), p)
    rng = random.Random(seed)
    r, running = rng.random(), 0.0
    for token, prob in probs.items():
        running += prob
        if r <= running:
            return token
    return token


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
