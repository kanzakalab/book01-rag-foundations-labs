"""Lint the glossary file before anything reads it: the checks a reviewer would otherwise do by eye."""

from __future__ import annotations

import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Term, load  # noqa: E402
from ch02.normalize import search_key  # noqa: E402


def lint(terms: list[Term]) -> list[str]:
    problems = []
    owners: dict[str, set[str]] = defaultdict(set)
    for t in terms:
        if not t.definition.strip() or not t.source.strip():
            problems.append(f"{t.term_en}: needs a definition and a source")
        for v in (t.term_en, t.term_bn, *t.variants):
            if v != unicodedata.normalize("NFC", v):
                problems.append(f"{t.term_en}: a variant is not in NFC form; normalize it before saving")
            owners[search_key(v)].add(t.term_en)
    for key, concepts in sorted(owners.items()):
        if len(concepts) > 1:
            problems.append(f"{key!r} belongs to {sorted(concepts)}: a match cannot tell them apart")
    return problems


def careless_edit() -> list[Term]:
    """Two plausible edits: 'bill' added to late fee, and an invoice spelling typed with a precomposed letter."""
    from dataclasses import replace
    terms = load()
    late = next(i for i, t in enumerate(terms) if t.term_en == "late fee")
    inv = next(i for i, t in enumerate(terms) if t.term_en == "invoice")
    terms[late] = replace(terms[late], variants=terms[late].variants + ("bill",))
    precomposed = "\u0987\u09a8\u09ad\u09df\u09c7\u099c"   # a spelling of invoice with U+09DF, which NFC splits
    terms[inv] = replace(terms[inv], variants=terms[inv].variants + (precomposed,))
    return terms


if __name__ == "__main__":
    print("shared glossary:", lint(load()) or "no problems")
    for p in lint(careless_edit()):
        print("after the edit: ", p)
