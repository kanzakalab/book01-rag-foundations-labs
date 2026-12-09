"""A bilingual business glossary: one canonical term, many ways people say it.

Support agents write "refund", "ferot", "রিফান্ড", and "টাকা ফেরত"; the policy says "refund"
in English and "ফেরত" in Bangla. The glossary maps every variant to one canonical concept, so
retrieval (Chapter 4) and text-to-SQL (Chapter 5) can match a question to documents and tables
in any register.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key, strip_punctuation  # noqa: E402

GLOSSARY_CSV = Path(__file__).resolve().parents[1] / "shared" / "glossary.csv"


@dataclass(frozen=True)
class Term:
    term_en: str
    term_bn: str
    variants: tuple[str, ...]
    definition: str
    source: str


def load(path: Path = GLOSSARY_CSV) -> list[Term]:
    with path.open(encoding="utf-8") as f:
        return [Term(r["term_en"], r["term_bn"], tuple(v for v in r["variants"].split("|") if v),
                     r["definition"], r["source"]) for r in csv.DictReader(f)]


class Glossary:
    def __init__(self, terms: list[Term]) -> None:
        self.terms = terms
        self._index: list[tuple[str, Term]] = []
        for t in terms:
            for v in {t.term_en, t.term_bn, *t.variants}:
                self._index.append((search_key(v), t))
        self._index.sort(key=lambda kv: -len(kv[0]))  # longest variant first: "credit note" before "note"

    def find(self, text: str) -> list[Term]:
        """Canonical terms mentioned in text, matched on search keys at word boundaries."""
        key = " " + " ".join(strip_punctuation(search_key(text)).split()) + " "
        found: list[Term] = []
        for variant, term in self._index:
            if f" {variant} " in key and term not in found:
                found.append(term)
                key = key.replace(f" {variant} ", " ")
        return found

    def expand(self, text: str) -> list[str]:
        """Extra search phrases for a query: both canonical names of every term it mentions."""
        out: list[str] = []
        for t in self.find(text):
            for phrase in (t.term_en, t.term_bn):
                if phrase not in out:
                    out.append(phrase)
        return out
