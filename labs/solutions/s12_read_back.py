"""Chapter 12, exercise 2: say the exact thing back before answering, when a mishearing would matter."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key  # noqa: E402

VAT_CODE = re.compile(r"\bvat-?\s?(\d[a-z])\b", re.IGNORECASE)
INVOICE = re.compile(r"\binv-?(\d{5})\b", re.IGNORECASE)
AMOUNT = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{4,})\b")


def spell(chars: str) -> str:
    return " ".join(chars.upper())


def read_back(question: str) -> str | None:
    """The phrase to speak first, or None if nothing in the question is worth confirming."""
    q = search_key(question)
    parts = []
    if m := VAT_CODE.search(q):
        parts.append(f"code V A T {spell(m.group(1))}")
    if m := INVOICE.search(q):
        parts.append(f"invoice {spell(m.group(1))}")
    if m := AMOUNT.search(INVOICE.sub(" ", q)):        # an invoice number is not an amount
        parts.append(f"{int(m.group(1).replace(',', '')):,} taka")
    return ("For " + " and ".join(parts) + ":") if parts else None
