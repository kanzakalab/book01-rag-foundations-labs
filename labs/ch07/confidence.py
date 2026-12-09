"""How sure can 39 questions make you? Bootstrap intervals and a paired sign test."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch07.evaluate import Row  # noqa: E402


def bootstrap_ci(values: list[bool], rounds: int = 2000, seed: int = 7, level: float = 0.95) -> tuple[float, float]:
    """Resample the questions with replacement; the middle `level` of the means is the interval."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(rounds))
    lo = means[int((1 - level) / 2 * rounds)]
    hi = means[int((1 + level) / 2 * rounds) - 1]
    return round(lo, 3), round(hi, 3)


def sign_test(fixed: int, broke: int) -> float:
    """Two-sided p-value: the chance of a split this uneven if each flip were a coin toss."""
    n = fixed + broke
    if n == 0:
        return 1.0
    k = min(fixed, broke)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 3)


def flips_needed(alpha: float = 0.05) -> int:
    """The fewest one-sided flips (all fixed, or all broke) that a sign test calls significant."""
    n = 1
    while sign_test(0, n) >= alpha:
        n += 1
    return n


def half_width(p: float, n: int) -> float:
    """Normal-approximation 95% half-width of a proportion: how far n questions let you see."""
    return round(1.96 * math.sqrt(p * (1 - p) / n), 3)


def facts(rows: list[Row]) -> list[bool]:
    return [r.fact for r in rows if not r.expects_refusal]


if __name__ == "__main__":
    from ch07.evaluate import build_rag, compare, run
    base = run(build_rag("baseline"))
    values = facts(base)
    print(f"fact accuracy {sum(values) / len(values):.3f} over {len(values)} questions, "
          f"95% interval {bootstrap_ci(values)}")
    for config in ("fixed", "all-versions"):
        c = compare(base, run(build_rag(config)))
        print(f"{config:<13} fixed {len(c['fixed'])} broke {len(c['broke'])}  "
              f"sign test p = {sign_test(len(c['fixed']), len(c['broke']))}")
    print(f"one-sided flips needed for p < 0.05: {flips_needed()}")
    for n in (39, 100, 400):
        print(f"n = {n:>3}: +/- {half_width(0.9, n)} around 0.9")
