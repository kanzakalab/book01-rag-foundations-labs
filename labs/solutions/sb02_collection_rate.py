"""Chapter 2, exercise 2: collection rate, with the decisions written into its definition."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.semantic_layer import Metric  # noqa: E402

COLLECTION_RATE = Metric(
    "collection_rate",
    "Money received in a period for invoices issued in that period, divided by what those invoices asked "
    "for. Includes VAT on both sides, because customers pay the invoice total. Excludes void invoices, "
    "which ask for nothing.",
    "SELECT ROUND(1.0 * (SELECT COALESCE(SUM(p.amount_bdt), 0) FROM payments p JOIN invoices i "
    "ON i.id = p.invoice_id WHERE i.status != 'void' AND i.issued_on BETWEEN :start AND :end "
    "AND p.paid_on BETWEEN :start AND :end) / (SELECT SUM(amount_bdt + vat_bdt) FROM invoices "
    "WHERE status != 'void' AND issued_on BETWEEN :start AND :end), 3)",
    ("collection rate", "collected share", "আদায়ের হার"),
)
