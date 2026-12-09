"""Chapter 1, exercise 1: one time budget for the whole call, retries included."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch01.client import ModelClient, ModelError, Reply  # noqa: E402


@dataclass
class BudgetedClient(ModelClient):
    total_timeout_s: float = 10.0

    def _with_retries(self, attempt) -> Reply:
        start, last = time.monotonic(), None
        for n in range(1, self.config.max_attempts + 1):
            if n > 1 and time.monotonic() - start + self.config.timeout_s > self.total_timeout_s:
                break                         # another attempt could not finish inside the budget
            try:
                reply = attempt()
                reply.attempts = n
                return reply
            except ModelError as exc:
                last = exc
                if not exc.retryable:
                    break
        raise ModelError(f"gave up within the {self.total_timeout_s}s budget: {last}", None, False)
