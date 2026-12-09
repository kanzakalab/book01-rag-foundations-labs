"""Execution accuracy: compare what queries return, on the real data and on data built to tell them apart."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch05.safe_sql import UnsafeSQL, make_authorizer, run  # noqa: E402

SALES = Path(__file__).resolve().parents[1] / "shared" / "sales.sql"

GOLD = ("SELECT COALESCE(SUM(amount_bdt), 0) FROM invoices "
        "WHERE status = 'paid' AND issued_on BETWEEN '2026-07-01' AND '2026-07-31'")

# What a model might write for "What was revenue in July?"
CANDIDATES = {
    "paraphrase": "SELECT SUM(amount_bdt) AS july FROM invoices WHERE status = 'paid' "
                  "AND strftime('%Y-%m', issued_on) = '2026-07'",
    "includes VAT": "SELECT SUM(amount_bdt + vat_bdt) FROM invoices WHERE status = 'paid' "
                    "AND issued_on LIKE '2026-07%'",
    "counts unpaid": "SELECT SUM(amount_bdt) FROM invoices WHERE status != 'void' AND issued_on LIKE '2026-07%'",
    "by payment date": "SELECT SUM(amount_bdt) FROM payments WHERE paid_on LIKE '2026-07%'",
    "drops the 31st": "SELECT SUM(amount_bdt) FROM invoices WHERE status = 'paid' "
                      "AND issued_on >= '2026-07-01' AND issued_on < '2026-07-31'",
}

# Rows that sit on the edges a wrong query gets wrong: month boundaries, VAT, status.
EDGE_ROWS = """
INSERT INTO invoices VALUES ('INV-09001', 1, '2026-07-31', '2026-08-15', 1500, 225, 'paid');
INSERT INTO invoices VALUES ('INV-09002', 2, '2026-06-30', '2026-07-15', 15000, 2250, 'paid');
INSERT INTO invoices VALUES ('INV-09003', 3, '2026-08-01', '2026-08-16', 1500, 225, 'paid');
INSERT INTO payments VALUES (9001, 'INV-09002', '2026-07-02', 'bkash', 17250);
"""


def database(edges: bool = False) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(SALES.read_text(encoding="utf-8") + (EDGE_ROWS if edges else ""))
    db.set_authorizer(make_authorizer({"customers", "invoices", "payments"}))
    return db


def canonical(rows: list[tuple], ordered: bool = False) -> list[tuple]:
    """Rows as comparable values: NULL sums become 0, floats rounded, order ignored unless it matters."""
    out = [tuple(0 if v is None else round(v, 2) if isinstance(v, float) else v for v in row) for row in rows]
    return out if ordered else sorted(out, key=repr)


def same_result(db: sqlite3.Connection, gold: str, candidate: str, ordered: bool = False) -> bool:
    try:
        got = run(db, candidate).rows
    except (UnsafeSQL, sqlite3.DatabaseError):
        return False
    return canonical(got, ordered) == canonical(run(db, gold).rows, ordered)


def grade(candidates: dict[str, str] = CANDIDATES) -> list[tuple[str, bool, bool]]:
    """For each candidate: matches on the real data, and on the real data plus edge rows."""
    real, suite = database(), database(edges=True)
    return [(name, same_result(real, GOLD, sql), same_result(suite, GOLD, sql)) for name, sql in candidates.items()]


if __name__ == "__main__":
    print(f"{'candidate':<18}{'real data':>10}{'+ edge rows':>13}")
    for name, a, b in grade():
        print(f"{name:<18}{'match' if a else 'WRONG':>10}{'match' if b else 'WRONG':>13}")
