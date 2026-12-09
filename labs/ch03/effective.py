"""Policies have dates: which version is in force on a given day, including ones announced in advance."""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.corpus import Document, load  # noqa: E402


def in_force(docs: list[Document], day: date) -> list[str]:
    """Documents whose effective date has come, not withdrawn before `day`, and not superseded by one in force."""
    def started(d: Document) -> bool:
        return date.fromisoformat(d.meta.get("effective", "1900-01-01")) <= day

    def not_ended(d: Document) -> bool:
        return "withdrawn" not in d.meta or day <= date.fromisoformat(d.meta["withdrawn"])

    live = [d for d in docs if started(d) and not_ended(d)]
    superseded = {d.meta["supersedes"] for d in live if "supersedes" in d.meta}
    return sorted(d.doc_id for d in live if d.doc_id not in superseded)


def announced_late_fee() -> Document:
    """Finance publishes in August a late-fee change that takes effect on 1 January."""
    old = next(d for d in load() if d.doc_id == "late-payment")
    body = old.body.replace("2% of the overdue amount", "3% of the overdue amount").replace("BDT 1,000", "BDT 1,500")
    meta = dict(old.meta, id="late-payment-v2", version="2", effective="2027-01-01", supersedes="late-payment")
    return replace(old, doc_id="late-payment-v2", body=body, meta=meta)


def indexed_today() -> list[str]:
    """What Chapter 3's ingestion indexes once the announcement is on the drive: both versions, at once."""
    import shutil
    import tempfile
    from ch03.ingest import connect, ingest
    from shared.corpus import CORPUS_DIR
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(CORPUS_DIR, tmp / "corpus")
    doc = announced_late_fee()
    head = "\n".join(f"{k}: {v}" for k, v in doc.meta.items())
    (tmp / "corpus" / "late-payment-v2.md").write_text(f"---\n{head}\n---\n{doc.body}\n", encoding="utf-8")
    db = connect(tmp / "index.db")
    ingest(tmp / "corpus", db)
    rows = db.execute("SELECT doc_id FROM sources WHERE status = 'active' AND doc_id LIKE 'late-payment%'")
    return sorted(r[0] for r in rows)


def timeline(days: tuple[str, ...] = ("2026-06-25", "2026-07-01", "2026-12-31", "2027-01-01")) -> dict[str, list[str]]:
    """The refund and late-fee documents in force on each day."""
    docs = load(include_withdrawn=True) + [announced_late_fee()]
    watch = {"refund-policy", "refund-policy-v1", "late-payment", "late-payment-v2"}
    return {d: [x for x in in_force(docs, date.fromisoformat(d)) if x in watch] for d in days}


if __name__ == "__main__":
    for day, docs in timeline().items():
        d = date.fromisoformat(day)
        print(f"{d.day:>2} {d:%B}".ljust(12), " ".join(docs))
    print("indexed by Chapter 3's ingestion on any day:", " ".join(indexed_today()))
