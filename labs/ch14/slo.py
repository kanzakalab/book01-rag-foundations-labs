"""An objective, its error budget, and burn-rate alerts, against a plain threshold alert."""

from __future__ import annotations

from itertools import accumulate

DAY = 24 * 60                      # minutes
PERIOD = 28 * DAY
SLO = 0.99                         # 99% of questions answered without an error, over 28 days
BASELINE = 0.002                   # a normal day's error ratio

# (name, window minutes, short window minutes, burn rate, action); thresholds from common SRE practice
BURN_ALERTS = [
    ("fast burn", 60, 5, 14.4, "page"),
    ("slow burn", 6 * 60, 30, 6.0, "page"),
    ("steady leak", 3 * DAY, 6 * 60, 1.0, "ticket"),
]

INCIDENTS = {   # name: (start minute, duration minutes, error ratio while it lasts)
    "busy-minute blip": (10 * DAY, 10, 0.05),
    "model outage": (10 * DAY, 30, 1.0),
    "slow leak": (10 * DAY, 4 * DAY, 0.018),
}


def ratios(incident: str) -> list[float]:
    start, length, ratio = INCIDENTS[incident]
    return [ratio if start <= m < start + length else BASELINE for m in range(PERIOD)]


def budget_used(series: list[float]) -> float:
    """Share of the period's error budget spent (traffic assumed even across minutes)."""
    return round(sum(series) / len(series) / (1 - SLO), 3)


def first_burn_alert(series: list[float], start: int) -> dict[str, int | None]:
    """Minutes after the incident starts until each burn-rate alert fires (both windows over the rate)."""
    sums = [0.0] + list(accumulate(series))
    def burn(end: int, window: int) -> float:
        return (sums[end] - sums[max(0, end - window)]) / min(window, end) / (1 - SLO)
    fired: dict[str, int | None] = {}
    for name, long_w, short_w, rate, _ in BURN_ALERTS:
        fired[name] = next((end - start for end in range(start + 1, PERIOD + 1)
                            if burn(end, long_w) >= rate and burn(end, short_w) >= rate), None)
    return fired


def first_threshold_alert(series: list[float], start: int, ratio: float = 0.02, minutes: int = 5) -> int | None:
    """The pilot's first alert: errors above 2% for five minutes in a row."""
    run = 0
    for m in range(start, PERIOD):
        run = run + 1 if series[m] > ratio else 0
        if run >= minutes:
            return m + 1 - start
    return None


def report() -> list[tuple[str, float, int | None, dict[str, int | None]]]:
    """Per incident: the budget it alone spent, and minutes until each kind of alert fired."""
    normal = budget_used([BASELINE] * PERIOD)
    rows = []
    for name, (start, _, _) in INCIDENTS.items():
        s = ratios(name)
        rows.append((name, round(budget_used(s) - normal, 3), first_threshold_alert(s, start),
                     first_burn_alert(s, start)))
    return rows


if __name__ == "__main__":
    print(f"{'incident':<18}{'budget':>8}{'2% for 5m':>11}{'fast':>7}{'slow':>7}{'leak':>8}   (minutes to alert)")
    for name, used, threshold, burn in report():
        cell = lambda v: "-" if v is None else str(v)
        print(f"{name:<18}{used:>8.1%}{cell(threshold):>11}{cell(burn['fast burn']):>7}"
              f"{cell(burn['slow burn']):>7}{cell(burn['steady leak']):>8}")
