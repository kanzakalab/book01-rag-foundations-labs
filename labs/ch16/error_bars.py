"""The scorecard with its error bars: bootstrap for the golden set, Wilson for the tiny sets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch07.confidence import bootstrap_ci  # noqa: E402
from ch07.evaluate import GOLDEN  # noqa: E402
from ch10.access import Principal  # noqa: E402
from ch11.feedback import wilson_lower  # noqa: E402
from ch14.ops import TokenBucket  # noqa: E402
from ch16.policydesk import PolicyDesk, per_question, scorecard  # noqa: E402


def error_bars(desk: PolicyDesk, who: Principal) -> dict[str, tuple]:
    """Each score as (successes, n, low, high); small sets get only a Wilson lower bound."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]
    answerable = [i for i in golden if not i.get("expect_refusal")]
    flags = per_question({i["id"]: desk.ask(who, i["question"]) for i in answerable}, answerable)
    facts, cites = [f for f, _ in flags.values()], [c for _, c in flags.values()]
    card = scorecard(desk, who)
    hops = len(json.loads((Path(__file__).resolve().parents[1] / "ch08" / "multihop.json").read_text())["items"])
    refusals = sum(bool(i.get("expect_refusal")) for i in golden)
    small = {"multi_hop_complete": hops, "refusal_recall": refusals}
    out = {"fact_accuracy": (sum(facts), len(facts), *bootstrap_ci(facts)),
           "citation_accuracy": (sum(cites), len(cites), *bootstrap_ci(cites))}
    for name, n in small.items():
        k = round(card[name] * n)
        out[name] = (k, n, wilson_lower(k, n), 1.0)
    return out


if __name__ == "__main__":
    from ch04.benchmark import build_searcher
    desk = PolicyDesk(build_searcher(), secret=b"lab-only")
    desk.bucket = TokenBucket(capacity=1000, rate=100)    # one user asking 46 questions at once
    sabbir = Principal("sabbir", "support", frozenset({"support", "partner-desk"}))
    print(f"{'measure':<20}{'score':>10}{'95% range':>18}")
    for name, (k, n, lo, hi) in error_bars(desk, sabbir).items():
        print(f"{name:<20}{f'{k}/{n}':>10}{f'{lo:.2f} to {hi:.2f}':>18}")
