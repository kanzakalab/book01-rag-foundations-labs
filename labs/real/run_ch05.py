"""Chapter 5 on real tools: a real model writes SQL for the answer key's questions, run through safe_sql.

    python3 labs/real/run_ch05.py
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.semantic_layer import METRICS  # noqa: E402
import calendar  # noqa: E402

from ch05.nl2metric import YEAR  # noqa: E402
from ch05.safe_sql import UnsafeSQL, run  # noqa: E402
from ch05.sql_eval import SALES, database  # noqa: E402
from real.backends import chat  # noqa: E402

KEY = Path(__file__).resolve().parents[1] / "shared" / "sql_key.json"
SCHEMA = SALES.read_text(encoding="utf-8").split("INSERT INTO")[0]

PROMPT = ("You write one SQLite SELECT statement that answers the question from this schema. "
          "{definitions}Today is {today}. Reply with the SQL only, no explanation.\n\n{schema}")
# The business meaning the schema does not carry: Chapter 2's metric descriptions, one line each.
DEFINITIONS = "Definitions: " + " ".join(f"{m.name.replace('_', ' ')}: {m.description.replace(':today', 'today')}" for m in METRICS.values()) + " "


def extract_sql(text: str) -> str:
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (fenced.group(1) if fenced else text).strip().rstrip(";")


def first_value(db: sqlite3.Connection, sql: str):
    try:
        rows = run(db, sql).rows
    except (UnsafeSQL, sqlite3.DatabaseError) as exc:
        return f"error: {exc}"
    return rows[0][0] if rows and rows[0] else None


def grade(model_chat=None, definitions: bool = True) -> list[dict]:
    key = json.loads(KEY.read_text(encoding="utf-8"))
    model_chat = model_chat or chat(300)
    system = PROMPT.format(definitions=DEFINITIONS if definitions else "", today=key["today"], schema=SCHEMA)
    out = []
    for it in key["items"]:
        sql = extract_sql(model_chat([{"role": "system", "content": system}, {"role": "user", "content": it["q"]}]))
        got = first_value(database(), sql)
        out.append({"q": it["q"], "sql": sql, "got": got, "want": it["answer"],
                    "correct": got == it["answer"] or (isinstance(got, float) and round(got) == it["answer"])})
    return out


CHOOSE = ("Map the question to one metric and one month. Metrics: {names}. Reply with JSON only: "
          '{{"metric": <one of the names, or null>, "month": <1-12, or null>}}. '
          "Questions may be in English, Bangla, or Banglish; mushak means VAT.")


def grade_metric(model_chat=None) -> list[dict]:
    """Chapter 5's recommended path: the model only chooses a metric and a month; the SQL is the
    semantic layer's, written by people, with parameters."""
    key = json.loads(KEY.read_text(encoding="utf-8"))
    model_chat = model_chat or chat(60)
    system = CHOOSE.format(names=", ".join(f"{n} ({m.description})" for n, m in METRICS.items()))
    out = []
    for it in key["items"]:
        reply = model_chat([{"role": "system", "content": system}, {"role": "user", "content": it["q"]}])
        try:
            choice = json.loads(extract_sql(reply))
            metric = METRICS[choice["metric"]]
            params = {"today": key["today"]} if ":today" in metric.sql else {}
            if ":start" in metric.sql:
                month = int(choice["month"])
                params.update(start=f"{YEAR}-{month:02}-01",
                              end=f"{YEAR}-{month:02}-{calendar.monthrange(YEAR, month)[1]}")
            got = run(database(), metric.sql, params).rows[0][0]
        except (ValueError, KeyError, TypeError) as exc:
            got = f"error: {exc!r}"
        out.append({"q": it["q"], "sql": reply, "got": got, "want": it["answer"], "correct": got == it["answer"]})
    return out


if __name__ == "__main__":
    for with_definitions in (False, True):
        rows = grade(definitions=with_definitions)
        print("schema + definitions" if with_definitions else "schema only")
        for r in rows:
            print(("  ok   " if r["correct"] else "  WRONG"), r["q"], "->", r["got"], "want", r["want"])
            if not r["correct"]:
                print("        ", r["sql"].replace("\n", " ")[:160])
        print(f"  execution accuracy: {sum(r['correct'] for r in rows)}/{len(rows)}")
    rows = grade_metric()
    print("model chooses a metric; the semantic layer writes the SQL")
    for r in rows:
        print(("  ok   " if r["correct"] else "  WRONG"), r["q"], "->", r["got"], "want", r["want"])
    print(f"  execution accuracy: {sum(r['correct'] for r in rows)}/{len(rows)}")
