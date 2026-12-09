"""Character and word error rates for OCR output, measured over Bangla grapheme clusters.

A Bangla "character" as a reader sees it is often several code points: a consonant, a hasant and
another consonant, then a vowel sign. Counting code points overstates or understates errors
depending on where the mistake falls, so CER here counts grapheme clusters.
"""

from __future__ import annotations

import unicodedata

HASANT = "্"


def graphemes(text: str) -> list[str]:
    """Split text into user-perceived characters (an approximation sufficient for Bangla)."""
    text = unicodedata.normalize("NFC", text)
    out: list[str] = []
    for ch in text:
        joins = out and (unicodedata.category(ch) in ("Mn", "Mc") or ch in "‌‍"
                         or out[-1].endswith(HASANT))
        if joins:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref = graphemes(reference)
    return edit_distance(ref, graphemes(hypothesis)) / max(len(ref), 1)


def wer(reference: str, hypothesis: str) -> float:
    ref = reference.split()
    return edit_distance(ref, hypothesis.split()) / max(len(ref), 1)
