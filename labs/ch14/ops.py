"""Operating PolicyDesk: health and readiness, metrics, rate limits, a circuit breaker for the model,
and backups that can be restored without bringing erased documents back.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import connect, erase, ingest  # noqa: E402
from ch04.search import load_chunks  # noqa: E402
from ch09.cache import corpus_version  # noqa: E402


# ---- health and readiness ------------------------------------------------------------
def readiness(index: sqlite3.Connection, consumer_lag: int, model_ok: bool, max_lag: int = 50) -> dict:
    """Ready to take traffic? Liveness only asks 'is the process up'; readiness asks 'can it answer well'."""
    chunks = index.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    checks = {
        "index_loaded": chunks > 0,
        "events_fresh": consumer_lag <= max_lag,
        "model_reachable": model_ok,
    }
    # The model being down degrades answers (sources only) but must not take the service out of rotation.
    ready = checks["index_loaded"] and checks["events_fresh"]
    return {"ready": ready, "degraded": ready and not model_ok, "checks": checks, "chunks": chunks}


# ---- metrics ---------------------------------------------------------------------------
BUCKETS = (0.5, 1, 2, 4, 8)


@dataclass
class Metrics:
    """Counters and one latency histogram, exposed in the Prometheus text format."""
    outcomes: dict[str, int] = field(default_factory=dict)
    buckets: list[int] = field(default_factory=lambda: [0] * (len(BUCKETS) + 1))
    total_seconds: float = 0.0

    def observe(self, outcome: str, seconds: float) -> None:
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1
        for i, bound in enumerate(BUCKETS):
            if seconds <= bound:
                self.buckets[i] += 1
        self.buckets[-1] += 1        # +Inf counts everything
        self.total_seconds += seconds

    def prometheus_text(self) -> str:
        lines = ["# TYPE policydesk_answers_total counter"]
        lines += [f'policydesk_answers_total{{outcome="{k}"}} {v}' for k, v in sorted(self.outcomes.items())]
        lines.append("# TYPE policydesk_answer_seconds histogram")
        for bound, count in zip([*map(str, BUCKETS), "+Inf"], self.buckets):
            lines.append(f'policydesk_answer_seconds_bucket{{le="{bound}"}} {count}')
        lines.append(f"policydesk_answer_seconds_sum {round(self.total_seconds, 3)}")
        lines.append(f"policydesk_answer_seconds_count {self.buckets[-1]}")
        return "\n".join(lines) + "\n"


# ---- rate limiting ---------------------------------------------------------------------
@dataclass
class TokenBucket:
    """Each user may burst `capacity` questions, then `rate` per second on average."""
    capacity: float
    rate: float
    clock: Callable[[], float] = time.monotonic
    state: dict[str, tuple[float, float]] = field(default_factory=dict)   # user -> (tokens, last time)

    def allow(self, user: str) -> bool:
        now = self.clock()
        tokens, last = self.state.get(user, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens >= 1:
            self.state[user] = (tokens - 1, now)
            return True
        self.state[user] = (tokens, now)
        return False


# ---- circuit breaker ---------------------------------------------------------------------
@dataclass
class CircuitBreaker:
    """After `threshold` consecutive failures, stop calling the model for `cooldown` seconds, then let
    one trial call through. Callers get a fast, honest degraded answer instead of a slow timeout."""
    threshold: int = 3
    cooldown: float = 30.0
    clock: Callable[[], float] = time.monotonic
    failures: int = 0
    opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.clock() - self.opened_at >= self.cooldown else "open"

    def call(self, fn: Callable[[], str], fallback: Callable[[], str]) -> str:
        if self.state == "open":
            return fallback()
        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.state == "half-open" or self.failures >= self.threshold:
                self.opened_at = self.clock()
            return fallback()
        self.failures, self.opened_at = 0, None
        return result


def sources_only(titles: list[str]) -> str:
    """The degraded answer: what PolicyDesk can still do without a model."""
    return "The answer service is busy. These policies match your question: " + "; ".join(titles) + "."


# ---- backup and restore --------------------------------------------------------------------
def backup(db: sqlite3.Connection, path: Path) -> None:
    """A consistent copy of a live SQLite database (the online backup API, safe during writes)."""
    with sqlite3.connect(path) as dest:
        db.backup(dest)


def restore(backup_path: Path, live_path: Path, corpus: Path, erasure_log: list[tuple[str, str]]) -> sqlite3.Connection:
    """Restore, then re-apply every erasure made since (the log lives outside the backup), then
    reconcile with the sources. Without the second step, an old backup brings erased data back."""
    with sqlite3.connect(backup_path) as src, sqlite3.connect(live_path) as dest:
        src.backup(dest)
    db = connect(live_path)
    for doc_id, reason in erasure_log:
        erase(db, doc_id, reason)
    ingest(corpus, db)
    return db


def fingerprint(db: sqlite3.Connection) -> str:
    return corpus_version(load_chunks(db))
