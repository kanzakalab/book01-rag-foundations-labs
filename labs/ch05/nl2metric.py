"""Answer questions about numbers by choosing a semantic-layer metric, not by writing SQL.

    "What was revenue in July?"     -> metric revenue, start 2026-07-01, end 2026-07-31
    "জুলাই মাসের আয় কত?"             -> the same
    "august er revenue koto?"        -> metric revenue, August

The model's job (or, here, the rules' job) shrinks to two small, checkable choices: which metric,
and which period. The SQL is the one the metric's owner wrote.
"""

from __future__ import annotations

import calendar
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key, strip_punctuation  # noqa: E402
from ch02.semantic_layer import METRICS, Metric  # noqa: E402

YEAR = 2026  # the lab data's year; a real system takes it from the question or today's date
MONTHS = {
    1: ("january", "jan", "জানুয়ারি"), 2: ("february", "feb", "ফেব্রুয়ারি"), 3: ("march", "mar", "মার্চ"),
    4: ("april", "apr", "এপ্রিল"), 5: ("may", "মে"), 6: ("june", "jun", "জুন"), 7: ("july", "jul", "জুলাই"),
    8: ("august", "aug", "আগস্ট", "অগাস্ট"), 9: ("september", "sep", "sept", "সেপ্টেম্বর"),
    10: ("october", "oct", "অক্টোবর"), 11: ("november", "nov", "নভেম্বর"), 12: ("december", "dec", "ডিসেম্বর"),
}


@dataclass
class Plan:
    metric: Metric
    params: dict[str, str]


def words(text: str) -> list[str]:
    return strip_punctuation(search_key(text)).split()


def find_metric(question: str) -> Metric | None:
    w = " " + " ".join(words(question)) + " "
    best: tuple[int, Metric] | None = None
    for m in METRICS.values():
        for syn in m.synonyms:
            key = " " + " ".join(words(syn)) + " "
            if key in w and (best is None or len(key) > best[0]):
                best = (len(key), m)
    return best[1] if best else None


def find_month(question: str) -> int | None:
    w = set(words(question))
    for n, names in MONTHS.items():
        if any(search_key(name) in w for name in names):
            return n
    return None


def plan(question: str, today: str) -> Plan | None:
    """A plan to answer from the semantic layer, or None if the question needs something it lacks."""
    metric = find_metric(question)
    if metric is None:
        return None
    params: dict[str, str] = {}
    if ":today" in metric.sql:
        params["today"] = today
    if ":start" in metric.sql:
        month = find_month(question)
        if month is None:
            return None  # a period is required and the question has none: ask, do not guess
        last = calendar.monthrange(YEAR, month)[1]
        params.update(start=f"{YEAR}-{month:02}-01", end=f"{YEAR}-{month:02}-{last}")
    return Plan(metric, params)
