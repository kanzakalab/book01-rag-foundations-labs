"""Route a question to the database, to the documents, or to both.

    "How many invoices are overdue?"                       -> sql
    "What is the late fee?"                                -> rag
    "How many invoices are overdue, and what is the fee?"  -> both
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch05.nl2metric import find_metric, words  # noqa: E402

COUNTING = {"how", "many", "much", "total", "count", "number", "koto", "kotogulo", "koyti", "কত", "কয়টি", "মোট"}
POLICY_CUES = {"policy", "rule", "fee", "allowed", "can", "should", "when", "why", "niyom", "নিয়ম", "নীতি",
               "ফি", "কখন", "কেন"}


def route(question: str) -> str:
    w = set(words(question))
    wants_number = bool(find_metric(question)) and bool(w & COUNTING)
    wants_policy = bool(w & POLICY_CUES) or not wants_number
    if wants_number and wants_policy and (w & POLICY_CUES):
        return "both"
    return "sql" if wants_number else "rag"
