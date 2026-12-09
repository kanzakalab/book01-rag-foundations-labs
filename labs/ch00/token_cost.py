"""Token-cost calculator: the same question in English, Bangla, and Banglish.

    python3 labs/ch00/token_cost.py

Trains three tokenizers on the lab corpus and prints tokens, characters, and cost per
million questions. Prices are placeholders: put your provider's rates in PRICE_USD_PER_MTOK
and today's exchange rate in BDT_PER_USD.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.bpe import BPETokenizer  # noqa: E402
from shared.corpus import load  # noqa: E402

PRICE_USD_PER_MTOK = 0.50   # placeholder input price, USD per million tokens
BDT_PER_USD = 122.0          # placeholder exchange rate

PROMPTS = {
    "English": "How many days do I have to ask for a refund on an annual plan?",
    "Bangla": "বার্ষিক প্ল্যানে ফেরত চাওয়ার জন্য আমার কত দিন সময় আছে?",
    "Banglish": "annual plan e refund chawar jonno amar koto din somoy ache?",
}


# The documents the tokenizers train on, fixed so the chapter's numbers do not move as the corpus grows.
TRAINING_DOCS = {"refund-policy", "refund-policy-bn", "vat-circular", "invoice-numbering", "data-retention",
                 "late-payment", "payment-methods", "support-escalation", "leave-policy-bn"}


def build_tokenizers(merges: int = 300) -> dict[str, BPETokenizer]:
    docs = [d for d in load() if d.doc_id in TRAINING_DOCS]
    english = " ".join(d.body for d in docs if d.lang == "en")
    bangla = " ".join(d.body for d in docs if d.lang == "bn")
    return {
        "bytes only (no merges)": BPETokenizer([]),
        "trained on English": BPETokenizer.train(english, merges),
        "trained on English + Bangla": BPETokenizer.train(english + " " + bangla * 3, merges),
    }


def cost_bdt_per_million_questions(tokens: int) -> float:
    return tokens * PRICE_USD_PER_MTOK * BDT_PER_USD  # tokens per question x 1M questions / 1M


def report() -> list[dict]:
    rows = []
    for name, tok in build_tokenizers().items():
        for lang, text in PROMPTS.items():
            n = tok.count(text)
            rows.append({"tokenizer": name, "lang": lang, "chars": len(text), "tokens": n,
                         "bdt_per_million": round(cost_bdt_per_million_questions(n))})
    return rows


if __name__ == "__main__":
    print(f"{'tokenizer':30} {'prompt':9} {'chars':>5} {'tokens':>6} {'BDT/1M qs':>10}")
    for r in report():
        print(f"{r['tokenizer']:30} {r['lang']:9} {r['chars']:5} {r['tokens']:6} {r['bdt_per_million']:10,}")
