"""Chapter 5, exercise 3: "last month", "this quarter", and "গত মাসে", as exact date ranges."""

from __future__ import annotations

import calendar
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key  # noqa: E402

LAST_MONTH = ("last month", "previous month", "গত মাসে", "goto mashe", "goto mase")
THIS_MONTH = ("this month", "এই মাসে", "ei mashe")
THIS_QUARTER = ("this quarter", "এই কোয়ার্টারে", "ei quarter")


def month_range(year: int, month: int) -> tuple[str, str]:
    return f"{year}-{month:02}-01", f"{year}-{month:02}-{calendar.monthrange(year, month)[1]:02}"


def relative_period(question: str, today: date) -> tuple[str, str] | None:
    """The period a relative phrase names, judged on `today`. On 1 August, "last month" is all of July."""
    q = search_key(question)
    if any(search_key(p) in q for p in LAST_MONTH):
        year, month = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
        return month_range(year, month)
    if any(search_key(p) in q for p in THIS_MONTH):
        return f"{today.year}-{today.month:02}-01", today.isoformat()     # to date, not to month end
    if any(search_key(p) in q for p in THIS_QUARTER):
        first = 3 * ((today.month - 1) // 3) + 1
        return f"{today.year}-{first:02}-01", today.isoformat()
    return None
