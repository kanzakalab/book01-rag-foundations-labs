"""Chapter 7, exercise 4: cost and latency in the report, and a gate on median latency."""

from __future__ import annotations

import statistics


def report_line(latencies_ms: list[float], costs_usd: list[float | None]) -> dict[str, float | int]:
    known = [c for c in costs_usd if c is not None]
    return {"median_ms": statistics.median(latencies_ms), "cost_usd": round(sum(known), 4),
            "calls_with_unknown_cost": len(costs_usd) - len(known)}


def latency_gate(current: dict, baseline: dict, allowed_rise: float = 0.20) -> list[str]:
    """Fail when the median rose by more than 20%: slower is a regression even when answers are right."""
    limit = baseline["median_ms"] * (1 + allowed_rise)
    if current["median_ms"] > limit:
        return [f"median latency {current['median_ms']:.0f} ms is above {limit:.0f} ms "
                f"(baseline {baseline['median_ms']:.0f} ms + {allowed_rise:.0%})"]
    return []
