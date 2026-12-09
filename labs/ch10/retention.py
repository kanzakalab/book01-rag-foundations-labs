"""How long logs live: keep the detail briefly, keep the counts for longer, keep nothing personal forever."""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch10.pii import RedactingLog  # noqa: E402

DAY = 86_400
RETENTION = {   # what is kept, for how long, and why
    "request log lines": (30, "debugging and erasure requests; redacted, still about people"),
    "daily counts": (400, "trends and capacity; no questions, no subjects"),
    "golden-set results": (None, "evaluation history; written by staff, about no customer"),
}


@dataclass
class RetainedLog(RedactingLog):
    """The Chapter 10 log, with a time on every line, a sweep, and counts that outlive the lines."""
    clock: float = 0.0
    daily: Counter = field(default_factory=Counter)

    def record(self, question: str, answer: str) -> None:
        super().record(question, answer)
        self.lines[-1]["at"] = self.clock
        self.daily[int(self.clock // DAY)] += 1

    def sweep(self, now: float, days: int = RETENTION["request log lines"][0]) -> int:
        """Delete lines older than the retention period; return how many went."""
        before = len(self.lines)
        self.lines = [line for line in self.lines if now - line["at"] < days * DAY]
        return before - len(self.lines)


def sixty_days() -> RetainedLog:
    """Three questions a day for sixty days, one of them from a customer who later asks to be erased."""
    log = RetainedLog(secret=b"lab-only")
    for day in range(60):
        log.clock = day * DAY
        log.record("How long is the refund window?", "30 days.")
        log.record("When is service paused?", "On day 21.")
        log.record(f"Refund for 017{day:08d}?" if day == 45 else "Is VAT charged to charities?", "See the circular.")
    return log
