"""Normalize Bangla, English, and mixed text into search keys.

Display text is stored as NFC and left alone. Search keys are a separate, more aggressive
normalization, applied the same way to documents and to queries, so that strings that look the
same to a reader compare equal to the program.
"""

from __future__ import annotations

import re
import unicodedata

ZWJ, ZWNJ = "\u200d", "\u200c"          # zero-width joiner and non-joiner
HASANT = "\u09cd"                        # ্
TA, KHANDA_TA = "\u09a4", "\u09ce"       # ত and ৎ
DARI = "\u0964"                          # ।
BANGLA_DIGITS = str.maketrans("\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef",
                              "0123456789")
SPACES = {"\u00a0": " ", "\u2009": " ", "\u202f": " "}  # no-break, thin, narrow no-break
SPACE = re.compile(r"\s+")


def display(text: str) -> str:
    """What we store and show: Unicode NFC, nothing else changed."""
    return unicodedata.normalize("NFC", text)


def search_key(text: str) -> str:
    """What we compare: NFC, old khanda-ta unified, joiners removed, digits ASCII, Latin casefolded."""
    s = unicodedata.normalize("NFC", text)
    s = s.replace(TA + HASANT + ZWJ, KHANDA_TA)   # old encoding of khanda-ta -> one code point
    s = s.replace(ZWJ, "").replace(ZWNJ, "")      # joiners change shape, not meaning
    for odd, plain in SPACES.items():
        s = s.replace(odd, plain)
    s = s.translate(BANGLA_DIGITS)
    s = s.replace(DARI, ".")                      # the dari ends a sentence like a full stop
    s = s.casefold()
    return SPACE.sub(" ", s).strip()


def strip_punctuation(text: str) -> str:
    """Replace punctuation and symbols with spaces, by Unicode category.

    Never use a regex like [^\w\s] for this: in Python, \w does not match Bangla vowel signs
    or the hasant (categories Mc and Mn), so it would cut a word like "refund" in Bangla into pieces.
    """
    return "".join(ch if unicodedata.category(ch)[0] in "LMN" or ch.isspace() or ch == "%" else " "
                   for ch in text)


def script_of(text: str) -> str:
    """'bn', 'latin', 'mixed', or 'other', from the letters present (digits and punctuation ignored)."""
    bn = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff" and ch.isalpha())
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if bn and latin:
        return "mixed"
    if bn:
        return "bn"
    if latin:
        return "latin"
    return "other"
