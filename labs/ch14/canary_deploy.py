"""Deploy to a few first: how big a canary has to be to catch a bad release, and how fast."""

from __future__ import annotations

import math
import random

QUESTIONS_PER_HOUR = 230            # the pilot's 1,840 a day over an eight-hour shift
BASELINE_FAILURE = 0.005            # citation-check failures on the current release


def wilson(bad: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = bad / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n), (centre + spread) / (1 + z * z / n)


def decide(bad: int, n: int, baseline: float = BASELINE_FAILURE, margin: float = 2.0) -> str:
    """Roll back when the canary is surely worse; promote when it is surely not much worse; else wait."""
    low, high = wilson(bad, n)
    if low > baseline:
        return "roll back"
    if high < baseline * margin:
        return "promote"
    return "wait"


def run_canary(share: float, failure: float, seed: int = 4, max_hours: int = 40) -> tuple[str, int, int, int]:
    """Hour by hour until a decision: (decision, hours, questions the canary answered, failures shown)."""
    rng = random.Random(seed)
    bad = n = 0
    for hour in range(1, max_hours + 1):
        for _ in range(round(QUESTIONS_PER_HOUR * share)):
            n += 1
            bad += rng.random() < failure
        verdict = decide(bad, n)
        if verdict != "wait":
            return verdict, hour, n, bad
    return "no decision", max_hours, n, bad


def table() -> list[tuple[str, float, str, int, int, int]]:
    rows = []
    for release, failure in (("bad release (4%)", 0.04), ("good release (0.5%)", 0.005)):
        for share in (0.05, 0.10, 0.25):
            rows.append((release, share, *run_canary(share, failure)))
    return rows


if __name__ == "__main__":
    print(f"{'release':<21}{'canary':>7}{'decision':>13}{'hours':>7}{'questions':>11}{'failures':>10}")
    for release, share, verdict, hours, n, bad in table():
        print(f"{release:<21}{share:>7.0%}{verdict:>13}{hours:>7}{n:>11}{bad:>10}")
