"""From retrieval to tool calling: the model may ask for a function to run; code decides whether it runs.

Every tool has a JSON Schema for its arguments, a permission, and a kind: `read` tools run when the
caller may use them; `action` tools never run on the model's say-so, they become a proposal that a
person confirms. Tool results go back to the model as fenced data, never as instructions.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import uuid
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.schema import validate  # noqa: E402

SALES_SQL = Path(__file__).resolve().parents[1] / "shared" / "sales.sql"
APPROVAL_ABOVE_BDT = 20_000      # refund-policy: above this, the support lead approves
ANNUAL_FEE_RATE = Decimal("0.03")


def open_sales() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(SALES_SQL.read_text(encoding="utf-8"))
    return db


# ---- the tools -------------------------------------------------------------------------
def lookup_invoice(db: sqlite3.Connection, invoice_id: str) -> dict:
    """Read-only, parameterized, and only the fields a refund needs: no names, no contact details."""
    row = db.execute("""SELECT i.id, i.issued_on, i.amount_bdt, i.status, c.plan
                        FROM invoices i JOIN customers c ON c.id = i.customer_id WHERE i.id = ?""",
                     (invoice_id,)).fetchone()
    if not row:
        return {"error": f"no invoice {invoice_id}"}
    return dict(zip(["invoice_id", "issued_on", "amount_bdt", "status", "plan"], row))


def refund_estimate(db: sqlite3.Connection, invoice_id: str, request_date: str) -> dict:
    """The refund policy as arithmetic. Annual: within 30 days, prorated by unused full months (a
    started month counts as used, finance's reading for the pilot), minus 3%. Monthly: full refund
    within 7 days. Amounts in whole taka, rounded half up."""
    inv = lookup_invoice(db, invoice_id)
    if "error" in inv:
        return inv
    if inv["status"] != "paid":
        return {"eligible": False, "reason": f"invoice is {inv['status']}"}
    days = (date.fromisoformat(request_date) - date.fromisoformat(inv["issued_on"])).days
    fee = Decimal(inv["amount_bdt"])
    if inv["plan"] == "annual":
        if days > 30:
            return {"eligible": False, "reason": f"{days} days after purchase; the window is 30"}
        months_used = max(1, -(-days // 30))
        amount = fee * (12 - months_used) / 12 * (1 - ANNUAL_FEE_RATE)
    else:
        if days > 7:
            return {"eligible": False, "reason": f"{days} days after the charge; the window is 7"}
        amount = fee
    taka = int(amount.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return {"eligible": True, "amount_bdt": taka, "needs_support_lead": taka > APPROVAL_ABOVE_BDT,
            "basis": f"{inv['plan']} plan, {days} days after purchase"}


@dataclass
class RefundRequests:
    """The action's target system. Idempotent by key: the same request twice creates one refund."""
    created: dict[str, dict] = field(default_factory=dict)

    def create(self, invoice_id: str, amount_bdt: int, key: str, confirmed_by: str) -> dict:
        if key not in self.created:
            self.created[key] = {"invoice_id": invoice_id, "amount_bdt": amount_bdt, "confirmed_by": confirmed_by}
        return self.created[key]


STR, INT = {"type": "string"}, {"type": "integer"}
TOOLS = {
    "lookup_invoice": {"kind": "read", "permission": "support",
                       "schema": {"type": "object", "additionalProperties": False, "required": ["invoice_id"],
                                  "properties": {"invoice_id": STR}}},
    "refund_estimate": {"kind": "read", "permission": "support",
                        "schema": {"type": "object", "additionalProperties": False,
                                   "required": ["invoice_id", "request_date"],
                                   "properties": {"invoice_id": STR, "request_date": STR}}},
    "create_refund_request": {"kind": "action", "permission": "refunds",
                              "schema": {"type": "object", "additionalProperties": False,
                                         "required": ["invoice_id", "amount_bdt", "request_date"],
                                         "properties": {"invoice_id": STR, "amount_bdt": INT, "request_date": STR}}},
}


READ_TOOLS = {"lookup_invoice": lookup_invoice, "refund_estimate": refund_estimate}


# ---- the loop -----------------------------------------------------------------------------
@dataclass
class Proposal:
    """An action the model asked for, waiting for a person. The amount was checked by code, not taken from the model."""
    tool: str
    args: dict
    estimate: dict
    key: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class Outcome:
    answer: str
    trace: list[dict]
    proposals: list[Proposal]


def fenced(name: str, result: dict) -> str:
    return f'<tool_result name="{name}">\n{json.dumps(result, ensure_ascii=False)}\n</tool_result>'


def run(question: str, model: Callable[[list[dict]], dict], db: sqlite3.Connection,
        groups: set[str], max_steps: int = 4) -> Outcome:
    """Ask the model; run the tools it may run; turn actions into proposals; stop after max_steps."""
    messages = [{"role": "user", "content": question}]
    trace: list[dict] = []
    proposals: list[Proposal] = []
    for _ in range(max_steps):
        reply = model(messages)
        if "answer" in reply:
            return Outcome(reply["answer"], trace, proposals)
        name, args = reply.get("tool"), reply.get("args", {})
        spec = TOOLS.get(name)
        if spec is None:
            result = {"error": f"unknown tool {name!r}"}
        elif errors := validate(args, spec["schema"]):
            result = {"error": "; ".join(errors)}
        elif spec["permission"] not in groups:
            result = {"error": f"not permitted: {name}"}
        elif spec["kind"] == "action":
            result = propose(name, args, db, proposals)
        else:
            result = READ_TOOLS[name](db, **args)
        trace.append({"tool": name, "args": args, "result": result})
        messages.append({"role": "tool", "content": fenced(str(name), result)})
    return Outcome("I could not finish this within the allowed steps. Please handle it by hand.", trace, proposals)


def propose(name: str, args: dict, db: sqlite3.Connection, proposals: list[Proposal]) -> dict:
    """An action becomes a proposal only if its amount matches what the policy allows, computed by code."""
    est = refund_estimate(db, args["invoice_id"], args["request_date"])
    if not est.get("eligible") or est["amount_bdt"] != args["amount_bdt"]:
        return {"error": "amount does not match the policy estimate", "estimate": est}
    p = Proposal(name, args, est)
    proposals.append(p)
    return {"status": "proposed; waiting for the agent to confirm", "needs_support_lead": est["needs_support_lead"]}


def confirm(p: Proposal, agent: str, requests: RefundRequests, approved_by_lead: str | None = None) -> dict:
    """The only path to the side effect: a named person confirms, and the lead approves large refunds."""
    if p.estimate["needs_support_lead"] and not approved_by_lead:
        return {"error": "needs the support lead's approval"}
    return requests.create(p.args["invoice_id"], p.args["amount_bdt"], p.key, approved_by_lead or agent)
