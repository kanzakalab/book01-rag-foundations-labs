"""Chapter 3, exercise 1: refuse a run that would delete more than 10% of the index."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import Report, ingest, read_source  # noqa: E402


class MassDeletion(Exception):
    pass


def would_delete(directory: Path, db: sqlite3.Connection) -> list[str]:
    """Indexed documents whose source no longer appears in the directory."""
    on_disk = set()
    for path in [*directory.glob("*.md"), *directory.glob("*.bijoy.txt")]:
        try:
            on_disk.add(read_source(path, Report()).doc_id)
        except (ValueError, UnicodeDecodeError):
            continue
    indexed = {r[0] for r in db.execute("SELECT doc_id FROM sources WHERE status != 'deleted'")}
    return sorted(indexed - on_disk)


def guarded_ingest(directory: Path, db: sqlite3.Connection, max_share: float = 0.10) -> Report:
    """Check before acting: a run that would remove too much stops and says why, touching nothing."""
    indexed = db.execute("SELECT count(*) FROM sources WHERE status != 'deleted'").fetchone()[0]
    gone = would_delete(directory, db)
    if indexed and len(gone) / indexed > max_share:
        raise MassDeletion(f"{len(gone)} of {indexed} documents would be deleted; "
                           f"check that {directory} is mounted, or pass a larger max_share on purpose")
    return ingest(directory, db)
