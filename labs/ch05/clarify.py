"""When a number needs a period the question lacks: ask, in the asker's register, with choices that run."""

from __future__ import annotations

import calendar
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import script_of  # noqa: E402
from ch05.nl2metric import MONTHS, find_metric, find_month, words  # noqa: E402

PROMPTS = {   # "Which period?" in each register, kept short enough for a chat bubble
    "en": "For which period? {name} needs one.",
    "bn": "কোন সময়ের? {name}",
    "banglish": "Kon shomoyer? {name} er jonno ekta period lagbe.",
}


@dataclass
class Clarification:
    text: str
    choices: list[tuple[str, str, str]]     # (label, start, end): each one runs without another question


def register(question: str) -> str:
    if script_of(question) in ("bn", "mixed"):
        return "bn"
    return "banglish" if set(words(question)) & {"koto", "ki", "er", "kivabe", "chilo"} else "en"


def month_name(month: int, reg: str) -> str:
    if reg == "bn":
        return next(n for n in MONTHS[month] if script_of(n) == "bn")
    return calendar.month_name[month]


def clarify(question: str, today: date) -> Clarification | None:
    """None when the question can be answered or names no metric; otherwise a question with choices."""
    metric = find_metric(question)
    if metric is None or ":start" not in metric.sql or find_month(question) is not None:
        return None
    reg = register(question)
    last = today.replace(day=1) - date.resolution
    so_far = " (\u098f \u09aa\u09b0\u09cd\u09af\u09a8\u09cd\u09a4)" if reg == "bn" else " (so far)"   # "up to now"
    choices = [
        (month_name(today.month, reg) + so_far, f"{today:%Y-%m}-01", today.isoformat()),
        (month_name(last.month, reg), f"{last:%Y-%m}-01", last.isoformat()),
        (("\u098f\u0987 \u09ac\u099b\u09b0" if reg == "bn" else "This year") + so_far, f"{today.year}-01-01",
         today.isoformat()),
    ]
    name = next((s for s in metric.synonyms if script_of(s) == "bn"), metric.name) if reg == "bn" \
        else metric.name.replace("_", " ")
    return Clarification(PROMPTS[reg].format(name=name), choices)


def answer(question: str, choice: tuple[str, str, str], db) -> int:
    """Run the metric for the period the person picked: the same signed SQL, now with dates."""
    _, start, end = choice
    return db.execute(find_metric(question).sql, {"start": start, "end": end}).fetchone()[0]
