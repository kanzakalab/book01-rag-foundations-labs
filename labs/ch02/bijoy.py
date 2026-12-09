"""Convert legacy Bijoy (SutonnyMJ) ASCII text to Unicode Bangla. Partial table.

Before Unicode was common, Bangla documents were typed in fonts that drew Bangla glyphs at
ASCII code points. The file holds "Avgv‡`i", which only looks like আমাদের in that font. Two
things make conversion more than a lookup table:

  1. Pre-base vowel signs (ি ে ৈ) are typed BEFORE the consonant they follow in Unicode.
  2. ো and ৌ are typed as ে + consonant + া (or ৗ), and must be recombined.

This table covers the characters used in this book's lab files and their tests. Production
conversion needs a complete, tested converter; check its output on a sample before trusting it.
"""

from __future__ import annotations

import unicodedata

INDEPENDENT = {"Av": "আ", "A": "অ", "B": "ই", "C": "ঈ", "D": "উ", "E": "ঊ", "G": "এ", "H": "ঐ",
               "I": "ও", "J": "ঔ"}
CONSONANT = {"K": "ক", "L": "খ", "M": "গ", "N": "ঘ", "O": "ঙ", "P": "চ", "Q": "ছ", "R": "জ",
             "S": "ঝ", "T": "ঞ", "U": "ট", "V": "ঠ", "W": "ড", "X": "ঢ", "Y": "ণ", "Z": "ত",
             "_": "থ", "`": "দ", "a": "ধ", "b": "ন", "c": "প", "d": "ফ", "e": "ব", "f": "ভ",
             "g": "ম", "h": "য", "i": "র", "j": "ল", "k": "শ", "l": "ষ", "m": "স", "n": "হ",
             "o": "ড়", "p": "ঢ়", "q": "য়", "r": "ৎ"}
POST_SIGN = {"v": "া", "x": "ী", "y": "ু", "s": "ং", "t": "ঃ", "u": "ঁ", "&": "্"}
PRE_SIGN = {"w": "ি", "‡": "ে", "†": "ে", "‰": "ৈ"}
DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def convert(text: str) -> str:
    out: list[str] = []
    pending_pre: str | None = None      # a pre-base sign waiting for its consonant
    i = 0
    while i < len(text):
        two, ch = text[i:i + 2], text[i]
        if two in INDEPENDENT:
            out.append(INDEPENDENT[two]); i += 2; continue
        if ch in PRE_SIGN:
            pending_pre = PRE_SIGN[ch]; i += 1; continue
        if ch in CONSONANT:
            out.append(CONSONANT[ch])
            # absorb conjunct tails typed as hasant + consonant before placing the vowel sign
            while text[i + 1:i + 2] == "&" and text[i + 2:i + 3] in CONSONANT:
                out.append("্" + CONSONANT[text[i + 2]]); i += 2
            if pending_pre:
                if pending_pre == "ে" and text[i + 1:i + 2] == "v":
                    out.append("ো"); i += 1           # ে + consonant + া  ->  consonant + ো
                else:
                    out.append(pending_pre)
                pending_pre = None
            i += 1; continue
        if ch in INDEPENDENT:
            out.append(INDEPENDENT[ch]); i += 1; continue
        if ch in POST_SIGN:
            out.append(POST_SIGN[ch]); i += 1; continue
        out.append(ch.translate(DIGITS)); i += 1
    return unicodedata.normalize("NFC", "".join(out))


def looks_like_bijoy(text: str) -> bool:
    """Heuristic: Latin-only text with Bijoy's telltale pairs and symbols, and few real English words."""
    if any("ঀ" <= c <= "৿" for c in text):
        return False
    tells = sum(text.count(t) for t in ("Av", "‡", "†", "w", "v", "`"))
    words = [w for w in text.split() if w.isalpha()]
    vowelless = sum(1 for w in words if not any(c in "aeiouAEIOU" for c in w))
    return tells >= 2 and (vowelless >= 1 or "‡" in text or "†" in text)
