"""Run SQL that a model wrote, without trusting it.

Three independent layers, each enough to stop most bad queries on its own:
  1. a static check: one statement, read-only verbs, no comments hiding a second statement
  2. the database engine: opened read-only, with an authorizer that denies every write and every
     table not on the allowlist (SQLite's authorizer; in PostgreSQL, a read-only role and grants)
  3. limits: a statement timeout and a row cap, so a valid query cannot exhaust the server
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

ALLOWED_TABLES = {"customers", "invoices", "payments"}
SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|vacuum|reindex)\b|\bpragma\w*",
                       re.IGNORECASE)


class UnsafeSQL(Exception):
    pass


@dataclass
class Result:
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_ms: int


def static_check(sql: str) -> str:
    """Return the query to run, or raise UnsafeSQL. Never edits meaning, only adds a LIMIT."""
    s = sql.strip().rstrip(";").strip()
    if "--" in s or "/*" in s:
        raise UnsafeSQL("comments are not allowed in generated SQL")
    if ";" in s:
        raise UnsafeSQL("only one statement is allowed")
    if not re.match(r"^(select|with)\b", s, re.IGNORECASE):
        raise UnsafeSQL("only SELECT queries are allowed")
    if FORBIDDEN.search(s):
        raise UnsafeSQL(f"forbidden keyword: {FORBIDDEN.search(s).group(0).upper()}")
    if not re.search(r"\blimit\s+\d+\s*$", s, re.IGNORECASE):
        s = f"{s} LIMIT 1000"
    return s


def make_authorizer(real_tables: set[str]):
    """Deny every write and every real table not on the allowlist. CTE names are not real tables."""
    blocked = real_tables - ALLOWED_TABLES

    def authorizer(action: int, arg1, arg2, dbname, source) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            return sqlite3.SQLITE_DENY if (arg1 in blocked or arg1.startswith("sqlite_")) else sqlite3.SQLITE_OK
        if action in (sqlite3.SQLITE_FUNCTION, SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK      # function calls and recursive CTEs; the timeout bounds them
        return sqlite3.SQLITE_DENY        # every write, schema change, ATTACH, PRAGMA, and transaction
    return authorizer


def open_readonly(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    real = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
    db.set_authorizer(make_authorizer(real))
    return db


def run(db: sqlite3.Connection, sql: str, params: dict | None = None,
        timeout_ms: int = 500, max_rows: int = 200) -> Result:
    query = static_check(sql)
    deadline = time.monotonic() + timeout_ms / 1000
    db.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
    start = time.monotonic()
    try:
        cur = db.execute(query, params or {})
        rows = cur.fetchmany(max_rows + 1)
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if "interrupted" in msg:
            raise UnsafeSQL(f"query exceeded {timeout_ms} ms and was stopped") from None
        if "not authorized" in msg or "prohibited" in msg:
            raise UnsafeSQL(f"denied by the database: {msg}") from None
        raise
    finally:
        db.set_progress_handler(None, 0)
    return Result([c[0] for c in cur.description or []], rows[:max_rows], len(rows) > max_rows,
                  round((time.monotonic() - start) * 1000))
