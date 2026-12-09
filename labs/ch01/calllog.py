"""Record every model call as one JSON line: what was asked, of whom, at what cost.

The log holds the template fingerprint and a hash of the rendered prompt, not the prompt itself,
so it can be kept without storing customers' questions. Anything that looks like a credential is
masked before it is written.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

SECRET = re.compile(r"(sk-[A-Za-z0-9]{8,}|Bearer\s+[A-Za-z0-9._-]{8,})")


def prompt_hash(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def cost_usd(prompt_tokens: int | None, completion_tokens: int | None,
             usd_per_mtok_in: float, usd_per_mtok_out: float) -> float | None:
    if prompt_tokens is None or completion_tokens is None:
        return None  # unknown is not zero
    return (prompt_tokens * usd_per_mtok_in + completion_tokens * usd_per_mtok_out) / 1_000_000


def record(log: Path, *, template: str, messages: list[dict], model: str, prompt_tokens: int | None,
           completion_tokens: int | None, latency_s: float, attempts: int, outcome: str,
           usd_per_mtok_in: float = 0.0, usd_per_mtok_out: float = 0.0, error: str = "") -> dict:
    entry = {
        "ts": round(time.time(), 3), "template": template, "prompt_hash": prompt_hash(messages),
        "model": model, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "latency_ms": round(latency_s * 1000), "attempts": attempts, "outcome": outcome,
        "cost_usd": cost_usd(prompt_tokens, completion_tokens, usd_per_mtok_in, usd_per_mtok_out),
        "error": SECRET.sub("[redacted]", error),
    }
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
