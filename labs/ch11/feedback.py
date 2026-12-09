"""Feedback from the screen: a reason code per thumbs-down, routed to an owner, ranked with care."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

# Each reason has an owner: the person who can actually fix it.
REASONS = {
    "wrong fact": "document owner",
    "out of date": "document owner",
    "incomplete": "PolicyDesk team",
    "wrong language": "PolicyDesk team",
    "hard to read": "PolicyDesk team",
    "other": "PolicyDesk team",
}


@dataclass(frozen=True)
class Feedback:
    answer_id: str            # the trace id of the answer, so the exact answer can be found again
    helpful: bool
    reason: str | None        # required for a thumbs-down, absent for a thumbs-up
    cited_docs: tuple[str, ...]
    template: str             # prompt template fingerprint (Chapter 1)
    corpus: str               # corpus version (Chapter 9)


def validate(f: Feedback) -> list[str]:
    errors = []
    if not f.helpful and f.reason not in REASONS:
        errors.append(f"a thumbs-down needs one of {sorted(REASONS)}")
    if f.helpful and f.reason is not None:
        errors.append("a thumbs-up carries no reason")
    return errors


def wilson_lower(bad: int, total: int, z: float = 1.96) -> float:
    """Lower bound of the share of bad answers: high only when there is enough evidence for it."""
    if total == 0:
        return 0.0
    p = bad / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return round((centre - spread) / (1 + z * z / total), 3)


def review_queue(events: list[Feedback]) -> list[tuple[str, int, int, float, str]]:
    """Documents ranked by how confidently their answers draw thumbs-down, with the commonest reason."""
    total, bad, reasons = Counter(), Counter(), {}
    for f in events:
        for doc in f.cited_docs:
            total[doc] += 1
            if not f.helpful:
                bad[doc] += 1
                reasons.setdefault(doc, Counter())[f.reason] += 1
    rows = [(doc, bad[doc], total[doc], wilson_lower(bad[doc], total[doc]),
             reasons[doc].most_common(1)[0][0] if doc in reasons else "-") for doc in total]
    return sorted(rows, key=lambda r: -r[3])


def simulated_week() -> list[Feedback]:
    """A made-up week of feedback, for the lab only: answers per document and how many drew a thumbs-down."""
    plan = {  # doc: (answers that got a vote, thumbs-down, reason given)
        "refund-policy": (120, 10, "incomplete"),
        "vat-circular": (60, 15, "out of date"),
        "payment-methods": (40, 2, "hard to read"),
        "late-payment": (30, 3, "wrong language"),
        "data-retention": (2, 1, "wrong fact"),
    }
    return [Feedback(f"{doc}-{i}", i >= down, reason if i < down else None, (doc,), "answer-from-policy@v2", "c-41")
            for doc, (n, down, reason) in plan.items() for i in range(n)]

if __name__ == "__main__":
    print(f"{'document':<17}{'down':>5}{'votes':>6}{'share':>7}{'lower':>7}  top reason -> owner")
    for doc, b, n, lo, reason in review_queue(simulated_week()):
        print(f"{doc:<17}{b:>5}{n:>6}{b / n:>7.0%}{lo:>7.3f}  {reason} -> {REASONS.get(reason, '-')}")
