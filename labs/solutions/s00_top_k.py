"""Chapter 0, exercise 2: top-k sampling, and why top-k 1 is greedy decoding."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.sampling import sample  # noqa: E402


def top_k(logits: dict[str, float], k: int) -> dict[str, float]:
    """Keep the k highest-scoring tokens; the rest can never be chosen."""
    keep = sorted(logits, key=logits.get, reverse=True)[:k]
    return {t: logits[t] for t in keep}


def sample_k(logits: dict[str, float], temperature: float, p: float, k: int | None, seed: int | None) -> str:
    return sample(top_k(logits, k) if k else logits, temperature, p, seed)
