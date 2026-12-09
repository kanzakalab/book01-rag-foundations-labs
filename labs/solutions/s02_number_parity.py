"""Chapter 2, exercise 4: numbers that appear in one language's policy and not its translation."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key  # noqa: E402
from shared.corpus import load  # noqa: E402

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    """Digits in either script, separators dropped: 20,000 and its Bangla form are both 20000."""
    return {n.replace(",", "") for n in NUMBER.findall(search_key(text))}


def parity(english: str, bangla: str) -> dict[str, list[str]]:
    en, bn = numbers(english), numbers(bangla)
    return {"only_in_english": sorted(en - bn), "only_in_bangla": sorted(bn - en)}


def refund_pair() -> tuple[str, str]:
    docs = {d.doc_id: d for d in load()}
    return docs["refund-policy"].body, docs["refund-policy-bn"].body
