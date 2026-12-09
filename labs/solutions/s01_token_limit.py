"""Chapter 1, exercise 2: a tokens-per-minute limit beside the requests-per-minute one."""

from __future__ import annotations

import math


def binding_limit(tokens_per_request: int, rpm: int, tpm: int) -> tuple[str, int]:
    """Which limit caps the request rate, and the requests per minute it allows."""
    by_tokens = tpm // tokens_per_request
    return ("tokens per minute", by_tokens) if by_tokens < rpm else ("requests per minute", rpm)


def minutes_for(n: int, tokens_per_request: int, rpm: int, tpm: int) -> int:
    """Whole minutes to start n requests under both limits (each minute's budget refills at once)."""
    return math.ceil(n / binding_limit(tokens_per_request, rpm, tpm)[1])
