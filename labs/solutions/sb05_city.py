"""Chapter 5, exercise 1: unpaid totals by city, with city names in English and Bangla."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key  # noqa: E402

CITIES = {"Dhaka": ("dhaka", "ঢাকা"), "Chattogram": ("chattogram", "chittagong", "ctg",
          "চট্টগ্রাম"), "Sylhet": ("sylhet", "সিলেট"),
          "Khulna": ("khulna", "খুলনা")}
UNPAID_BY_CITY = ("SELECT COALESCE(SUM(i.amount_bdt + i.vat_bdt), 0) FROM invoices i "
                  "JOIN customers c ON c.id = i.customer_id WHERE i.status = 'unpaid' AND c.city = :city")


def find_city(question: str) -> str | None:
    key = " " + search_key(question) + " "
    return next((city for city, names in CITIES.items() if any(f" {search_key(n)}" in key for n in names)), None)


def unpaid_in(db, question: str) -> tuple[str, int] | None:
    city = find_city(question)
    return None if city is None else (city, db.execute(UNPAID_BY_CITY, {"city": city}).fetchone()[0])
