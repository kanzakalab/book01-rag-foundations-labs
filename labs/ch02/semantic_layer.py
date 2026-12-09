"""A semantic layer over Arif's sales database: one definition per business metric.

"Revenue", "overdue", and "active customer" each have exactly one definition here, written
in SQL by people who know the business. Questions in any language are mapped to these names
(by the glossary or, in Chapter 5, by a model) and never to raw columns.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    name: str
    description: str
    sql: str                 # a complete, read-only SELECT with named parameters
    synonyms: tuple[str, ...]


METRICS = {
    "revenue": Metric(
        "revenue",
        "Subscription fees on paid invoices, excluding VAT, issued in a period.",
        "SELECT COALESCE(SUM(amount_bdt), 0) FROM invoices "
        "WHERE status = 'paid' AND issued_on BETWEEN :start AND :end",
        ("revenue", "income", "sales", "আয়", "বিক্রি", "ay")),
    "vat_collected": Metric(
        "vat_collected",
        "VAT on paid invoices issued in a period.",
        "SELECT COALESCE(SUM(vat_bdt), 0) FROM invoices "
        "WHERE status = 'paid' AND issued_on BETWEEN :start AND :end",
        ("vat collected", "mushak", "মূসক", "vat")),
    "overdue_count": Metric(
        "overdue_count",
        "Unpaid invoices whose due date is before :today. Void invoices are never overdue.",
        "SELECT COUNT(*) FROM invoices WHERE status = 'unpaid' AND due_on < :today",
        ("overdue", "late", "বকেয়া", "bokeya", "baki")),
    "active_customers": Metric(
        "active_customers",
        "Customers with at least one non-void invoice issued in a period.",
        "SELECT COUNT(DISTINCT customer_id) FROM invoices "
        "WHERE status != 'void' AND issued_on BETWEEN :start AND :end",
        ("active customers", "active shops", "সক্রিয় গ্রাহক")),
}
