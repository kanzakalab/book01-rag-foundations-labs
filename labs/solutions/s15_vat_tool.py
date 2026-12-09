"""Chapter 15, exercise 2: a VAT tool, checked against every invoice the database already has."""

from __future__ import annotations

import sqlite3
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch15.tools import open_sales  # noqa: E402

RATES = {"VAT-7B": Decimal("0.15"), "VAT-0X": Decimal("0")}     # the VAT circular's categories
VAT_TOOL = {"kind": "read", "permission": "support",
            "schema": {"type": "object", "additionalProperties": False, "required": ["invoice_id"],
                       "properties": {"invoice_id": {"type": "string"}}}}


def vat_amount(db: sqlite3.Connection, invoice_id: str) -> dict:
    row = db.execute("""SELECT i.amount_bdt, c.vat_code FROM invoices i
                        JOIN customers c ON c.id = i.customer_id WHERE i.id = ?""", (invoice_id,)).fetchone()
    if not row:
        return {"error": f"no invoice {invoice_id}"}
    amount, code = row
    if code not in RATES:
        return {"error": f"unknown VAT code {code}; ask finance"}     # never guess a rate
    vat = (Decimal(amount) * RATES[code]).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return {"invoice_id": invoice_id, "vat_code": code, "rate": str(RATES[code]), "vat_bdt": int(vat)}


def disagreements(db: sqlite3.Connection | None = None) -> list[tuple[str, int, int]]:
    """Invoices where the tool and the stored VAT differ: each is a bug in one of them."""
    db = db or open_sales()
    out = []
    for invoice_id, stored in db.execute("SELECT id, vat_bdt FROM invoices"):
        computed = vat_amount(db, invoice_id)["vat_bdt"]
        if computed != stored:
            out.append((invoice_id, stored, computed))
    return out
