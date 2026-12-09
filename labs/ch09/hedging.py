"""Hedged requests: when the slowest answers are queueing, a second try after a delay cuts the tail."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch09.cache import percentile  # noqa: E402


def model_latency(rng: random.Random) -> float:
    """Seconds for one model call: usually about 1.2 s, and one call in twenty stuck behind a busy queue."""
    base = rng.lognormvariate(0.18, 0.25)
    return base + (rng.uniform(3.0, 7.0) if rng.random() < 0.05 else 0.0)


def simulate(hedge_after: float | None, n: int = 10_000, seed: int = 9) -> dict[str, float]:
    """p50/p95/p99 of the answer time, and the share of questions that cost a second call."""
    rng = random.Random(seed)
    times, extra = [], 0
    for _ in range(n):
        first = model_latency(rng)
        if hedge_after is not None and first > hedge_after:
            extra += 1
            first = min(first, hedge_after + model_latency(rng))
        times.append(first)
    return {"p50": round(percentile(times, 50), 2), "p95": round(percentile(times, 95), 2),
            "p99": round(percentile(times, 99), 2), "extra_calls": round(extra / n, 3)}


if __name__ == "__main__":
    print(f"{'hedge after':<13}{'p50':>6}{'p95':>7}{'p99':>7}{'extra calls':>13}")
    for h in (None, 3.0, 2.0, 1.5):
        r = simulate(h)
        label = "never" if h is None else f"{h:.1f} s"
        print(f"{label:<13}{r['p50']:>6.2f}{r['p95']:>7.2f}{r['p99']:>7.2f}{r['extra_calls']:>13.1%}")
