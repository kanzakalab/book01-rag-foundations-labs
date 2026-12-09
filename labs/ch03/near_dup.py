"""Near-duplicate documents: copies that differ by a footer, or by one number someone edited."""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key, strip_punctuation  # noqa: E402
from shared.corpus import Document, load  # noqa: E402

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def shingles(text: str, k: int = 3) -> set[str]:
    words = strip_punctuation(search_key(text)).split()
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def minhash(items: set[str], n: int = 64) -> list[int]:
    """n salted hashes; the share of equal positions estimates Jaccard similarity."""
    return [min(int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8, salt=i.to_bytes(8, "big")).digest(), "big")
                for s in items) for i in range(n)]


def estimate(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def near_duplicates(docs: list[Document], threshold: float = 0.6) -> list[tuple[str, str, float]]:
    sigs = {d.doc_id: minhash(shingles(d.body)) for d in docs}
    ids = sorted(sigs)
    pairs = [(a, b, estimate(sigs[a], sigs[b])) for i, a in enumerate(ids) for b in ids[i + 1:]]
    return [(a, b, round(s, 2)) for a, b, s in pairs if s >= threshold]


def number_conflicts(a: Document, b: Document) -> tuple[list[str], list[str]]:
    """Numbers in one copy and not the other: the edit that matters."""
    na, nb = set(NUMBER.findall(search_key(a.body))), set(NUMBER.findall(search_key(b.body)))
    return sorted(na - nb), sorted(nb - na)


def drive_copies() -> list[Document]:
    """The corpus plus two copies of the refund policy, as found on a shared drive."""
    docs = load(include_withdrawn=True)
    policy = next(d for d in docs if d.doc_id == "refund-policy")
    printed = replace(policy, doc_id="refund-policy (printed copy)",
                      body=policy.body + "\n\nPrinted from the intranet on 2 August. Uncontrolled copy.")
    edited = replace(policy, doc_id="refund-policy (Sohel's copy)",
                     body=policy.body.replace("within 30 days", "within 45 days"))
    return docs + [printed, edited]


if __name__ == "__main__":
    docs = {d.doc_id: d for d in drive_copies()}
    for a, b, s in near_duplicates(list(docs.values())):
        only_a, only_b = number_conflicts(docs[a], docs[b])
        flag = f"  numbers differ: {only_a} vs {only_b}" if only_a or only_b else ""
        print(f"{s:.2f}  {a}  ~  {b}{flag}")
