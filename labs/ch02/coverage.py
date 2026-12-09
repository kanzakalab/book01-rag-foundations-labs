"""Test a glossary against real questions: what it misses, and what it matches by mistake."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Glossary, Term, load  # noqa: E402
from ch02.normalize import search_key, strip_punctuation  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[1] / "shared" / "golden.json"

# Words that carry no domain meaning in the three registers the questions use.
STOPWORDS = set("""a an the is are was do does did can i we our my to of on in for by with what which who
when how long much many there that this it its be after up their they have has not right like get
er ki koto kivabe din lage jay e te r moddhe paite
কত কি কী দিন দিনের মধ্যে হয় যায় চাইতে পাওয়া আমার""".split())


def questions(path: Path = GOLDEN) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def words(text: str) -> list[str]:
    return [w for w in strip_punctuation(search_key(text)).split() if w not in STOPWORDS and not w.isdigit()]


def coverage(glossary: Glossary, items: list[dict]) -> dict:
    """Share of questions with at least one concept, and the commonest unmatched words."""
    missed, unmatched = [], Counter()
    known = {w for t in glossary.terms for v in (t.term_en, t.term_bn, *t.variants) for w in search_key(v).split()}
    for item in items:
        if not glossary.find(item["question"]):
            missed.append(item["id"])
        unmatched.update(w for w in words(item["question"]) if w not in known)
    return {"questions": len(items), "with_concept": len(items) - len(missed),
            "share": round(1 - len(missed) / len(items), 3), "missed": missed,
            "top_unmatched": unmatched.most_common(8)}


def false_matches(glossary: Glossary, items: list[dict]) -> list[tuple[str, str]]:
    """Out-of-scope questions (expected refusals) that still match a glossary concept."""
    out = []
    for item in items:
        if item.get("expect_refusal"):
            for term in glossary.find(item["question"]):
                out.append((item["id"], term.term_en))
    return out


def candidate_glossary() -> Glossary:
    """The additions the coverage report suggested, after Nadia reviewed them."""
    extra = {"refund": ("refunded", "return", "returned"), "VAT": ("tax",)}
    terms = [replace(t, variants=t.variants + extra.get(t.term_en, ())) for t in load()]
    terms.append(Term("mobile wallet", "মোবাইল ওয়ালেট",
                      ("wallet", "wallets", "bkash", "nagad", "rocket", "বিকাশ", "নগদ"),
                      "A phone-based payment account", "payment-methods"))
    return Glossary(terms)


if __name__ == "__main__":
    g, items = Glossary(load()), questions()
    report = coverage(g, items)
    print(f"questions with a concept: {report['with_concept']}/{report['questions']} ({report['share']})")
    print("no concept:", " ".join(report["missed"]))
    print("top unmatched:", ", ".join(f"{w} ({n})" for w, n in report["top_unmatched"]))
    print("false matches:", false_matches(g, items))
    after = coverage(candidate_glossary(), items)
    print(f"with candidate additions: {after['with_concept']}/{after['questions']} ({after['share']})")
