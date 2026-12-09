"""Which cost lever is worth pulling? Each one applied alone to the same baseline, with labelled assumptions."""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.token_cost import BDT_PER_USD  # noqa: E402
from ch09.cache import USD_PER_MTOK_IN, USD_PER_MTOK_OUT  # noqa: E402


@dataclass(frozen=True)
class Load:
    questions_per_day: int = 2_000
    instructions: int = 300          # system prompt and template: the same on every call
    passages: int = 1_440            # five passages of about 288 tokens
    question: int = 60
    output: int = 150
    hit_rate: float = 0.0            # answers served from the response cache
    usd_in: float = USD_PER_MTOK_IN
    usd_out: float = USD_PER_MTOK_OUT
    cached_ratio: float = 1.0        # price of a cached prompt token, as a share of the normal price
    cache_minimum: int = 1_024       # shortest prefix the provider will cache (check yours)
    prefix_first: bool = True        # static instructions placed before the varying text

    @property
    def prompt(self) -> int:
        return self.instructions + self.passages + self.question


def cached_tokens(load: Load) -> int:
    """Prompt tokens billed at the cached price: the static prefix, if it comes first and is long enough."""
    if not load.prefix_first or load.instructions < load.cache_minimum:
        return 0
    return load.instructions


def usd_per_month(load: Load, days: int = 30) -> float:
    cached = cached_tokens(load)
    prompt_usd = ((load.prompt - cached) + cached * load.cached_ratio) * load.usd_in
    per_q = (prompt_usd + load.output * load.usd_out) / 1e6
    return round(per_q * load.questions_per_day * days * (1 - load.hit_rate), 2)


BASE = Load()
LEVERS = {
    "baseline": BASE,
    "three passages, not five": replace(BASE, passages=864),
    "answers of 100 tokens, not 150": replace(BASE, output=100),
    "a model at half the price": replace(BASE, usd_in=BASE.usd_in / 2, usd_out=BASE.usd_out / 2),
    "provider prompt cache, 300-token prefix": replace(BASE, cached_ratio=0.1),
    "add 1,200 tokens of worked examples": replace(BASE, instructions=1_500),
    "  ...with the provider prompt cache": replace(BASE, instructions=1_500, cached_ratio=0.1),
    "response cache, 30% hits (assumed)": replace(BASE, hit_rate=0.30),
}


def lever_table() -> list[tuple[str, float, int, float]]:
    """(lever, USD per month, BDT per month, saving against the baseline as a share)."""
    base = usd_per_month(BASE)
    return [(name, usd_per_month(load), round(usd_per_month(load) * BDT_PER_USD),
             round(1 - usd_per_month(load) / base, 3)) for name, load in LEVERS.items()]


if __name__ == "__main__":
    print(f"{'lever':<43}{'USD/month':>10}{'BDT/month':>11}{'saving':>8}")
    for name, usd, bdt, saving in lever_table():
        print(f"{name:<43}{usd:>10.2f}{bdt:>11,}{saving:>8.0%}")
