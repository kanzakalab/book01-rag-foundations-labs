"""Sharing a provider's rate limit across many questions, and falling back when a model is down."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

from ch01.client import ModelClient, ModelError, Reply


def simulate_batch(n: int, latency_s: float, concurrency: int, rpm: int | None = None) -> float:
    """Seconds to finish n calls with at most `concurrency` in flight and `rpm` starts per minute."""
    free_at = [0.0] * concurrency            # when each worker slot is next free
    heapq.heapify(free_at)
    starts: deque[float] = deque()           # start times in the last 60 s
    finish = 0.0
    for _ in range(n):
        t = heapq.heappop(free_at)
        if rpm is not None:
            while starts and starts[0] <= t - 60:
                starts.popleft()
            if len(starts) >= rpm:           # wait until the oldest start leaves the window
                t = starts[0] + 60
                while starts and starts[0] <= t - 60:
                    starts.popleft()
            starts.append(t)
        done = t + latency_s
        finish = max(finish, done)
        heapq.heappush(free_at, done)
    return round(finish, 1)


def useful_concurrency(latency_s: float, rpm: int) -> int:
    """Beyond this many calls in flight, extra workers only wait for the rate limit."""
    return max(1, math.ceil(rpm * latency_s / 60))


@dataclass
class FallbackChain:
    """Try each client in order; move on only for failures another model could fix."""
    clients: list[ModelClient]

    def chat(self, messages: list[dict]) -> Reply:
        last: ModelError | None = None
        for client in self.clients:
            try:
                return client.chat(messages)
            except ModelError as exc:
                if not exc.retryable:
                    raise                    # a bad request is bad for every model
                last = exc
        assert last is not None
        raise last
