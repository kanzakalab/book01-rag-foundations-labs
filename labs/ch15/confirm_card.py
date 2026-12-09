"""What the person confirming sees: the refund worked out step by step, by code, never by the model."""

from __future__ import annotations

import sys
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch15.tools import ANNUAL_FEE_RATE, APPROVAL_ABOVE_BDT, Proposal, lookup_invoice  # noqa: E402



def day_month(iso: str) -> str:
    """A date as an agent reads it aloud: 20 July. The year adds nothing inside a 30-day window."""
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%B}"

def taka(x: Decimal) -> str:
    return f"BDT {x:,.0f}" if x == x.to_integral_value() else f"BDT {x:,.2f}"


def explain(db, proposal: Proposal) -> list[tuple[str, str]]:
    """(line, value) pairs for an annual-plan refund card; raises if it disagrees with the proposal."""
    inv = lookup_invoice(db, proposal.args["invoice_id"])
    days = (date.fromisoformat(proposal.args["request_date"]) - date.fromisoformat(inv["issued_on"])).days
    paid = Decimal(inv["amount_bdt"])
    used = max(1, -(-days // 30))
    unused = paid * (12 - used) / 12
    fee = unused * ANNUAL_FEE_RATE
    total = (unused - fee).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    if int(total) != proposal.estimate["amount_bdt"] or int(total) != proposal.args["amount_bdt"]:
        raise ValueError("card and proposal disagree; show nothing and report it")
    lines = [
        ("Invoice", f"{inv['invoice_id']}, {inv['plan']} plan, issued {day_month(inv['issued_on'])}"),
        ("Paid", taka(paid)),
        ("Asked on", f"{day_month(proposal.args['request_date'])}, {days} days after purchase (window: 30)"),
        ("Months counted as used", f"{used} (a started month counts as used)"),
        ("Unused months", f"{12 - used} of 12 = {taka(unused)}"),
        ("Processing fee", f"{ANNUAL_FEE_RATE:.0%} = {taka(fee)}"),
        ("Refund", f"{taka(total)} (rounded half up to whole taka)"),
        ("Approval", "support lead must approve" if total > APPROVAL_ABOVE_BDT else
                     f"agent may confirm (at most BDT {APPROVAL_ABOVE_BDT:,})"),
    ]
    return lines


if __name__ == "__main__":
    from ch15.tools import open_sales, refund_estimate
    db = open_sales()
    args = {"invoice_id": "INV-00102", "amount_bdt": 13338, "request_date": "2026-07-20"}
    p = Proposal("create_refund_request", args, refund_estimate(db, args["invoice_id"], args["request_date"]))
    for label, value in explain(db, p):
        print(f"{label:<24}{value}")
