"""Chapter 14, exercise 2: one user's limit shared by several service instances, updated atomically."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class SharedStore:
    """Stands in for Redis: one place for every instance, and one atomic read-modify-write."""
    data: dict[str, tuple[float, float]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, key: str, fn: Callable[[tuple[float, float] | None], tuple[tuple[float, float], bool]]) -> bool:
        with self.lock:                 # in Redis: a Lua script, which runs atomically
            new, result = fn(self.data.get(key))
            self.data[key] = new
            return result


@dataclass
class SharedBucket:
    store: SharedStore
    capacity: float
    rate: float
    clock: Callable[[], float] = time.monotonic

    def allow(self, user: str) -> bool:
        now = self.clock()

        def step(state):
            tokens, last = state or (self.capacity, now)
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            return ((tokens - 1, now), True) if tokens >= 1 else ((tokens, now), False)
        return self.store.update(user, step)


def hammer(instances: int = 2, threads_each: int = 8, tries_each: int = 25, capacity: int = 10) -> int:
    """Many threads on several instances spend one user's budget at once; returns requests allowed."""
    store = SharedStore()
    buckets = [SharedBucket(store, capacity, rate=0.0) for _ in range(instances)]
    allowed = []
    lock = threading.Lock()

    def worker(bucket: SharedBucket) -> None:
        for _ in range(tries_each):
            if bucket.allow("agent-17"):
                with lock:
                    allowed.append(1)

    threads = [threading.Thread(target=worker, args=(b,)) for b in buckets for _ in range(threads_each)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return len(allowed)
