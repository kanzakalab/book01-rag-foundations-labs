"""Find and replace personal data before it reaches a prompt, a log, a cache, or session memory.

Detection runs on a digit-normalized copy of the text (Bangla digits become ASCII, one character
for one, so offsets still line up), and replaces spans in the original. Invoice and credit-note
numbers are business identifiers, not personal data, and are kept.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field

BN_DIGITS = {0x09E6 + i: str(i) for i in range(10)}   # Bangla digits ০-৯ to ASCII, one for one

PATTERNS = [   # order matters: earlier kinds claim their spans first
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("PHONE", re.compile(r"(?<![\d-])(?:\+?88)?01[3-9]\d{8}(?!\d)")),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("NID", re.compile(r"(?<![\d-])(?:\d{17}|\d{13}|\d{10})(?![\d-])")),
    ("TXN", re.compile(r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{10}\b")),
]


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def find(text: str) -> list[tuple[int, int, str]]:
    """Non-overlapping (start, end, kind) spans of personal data."""
    norm = text.translate(BN_DIGITS)
    spans: list[tuple[int, int, str]] = []
    for kind, pattern in PATTERNS:
        for m in pattern.finditer(norm):
            if kind == "CARD" and not luhn_ok(re.sub(r"\D", "", m.group())):
                continue        # a long number that is not a card number
            if any(s < m.end() and m.start() < e for s, e, _ in spans):
                continue
            spans.append((m.start(), m.end(), kind))
    return sorted(spans)


@dataclass
class Redaction:
    text: str
    vault: dict[str, str] = field(default_factory=dict)   # placeholder -> original, never logged


def redact(text: str) -> Redaction:
    """Replace each personal value with a typed placeholder; the same value gets the same placeholder."""
    out, vault, seen, last = [], {}, {}, 0
    counts: dict[str, int] = {}
    for start, end, kind in find(text):
        value = text[start:end]
        if value not in seen:
            counts[kind] = counts.get(kind, 0) + 1
            seen[value] = f"[{kind}_{counts[kind]}]"
            vault[seen[value]] = value
        out.append(text[last:start] + seen[value])
        last = end
    out.append(text[last:])
    return Redaction("".join(out), vault)


def subject_key(identifier: str, secret: bytes) -> str:
    """A stable, non-reversible key for a person (keyed hash of their normalized phone or email),
    stored with log lines so an erasure request can find them without the log holding the number."""
    norm = re.sub(r"\D", "", identifier.translate(BN_DIGITS))[-11:] if "@" not in identifier else identifier.lower()
    return hmac.new(secret, norm.encode(), hashlib.sha256).hexdigest()[:16]


@dataclass
class RedactingLog:
    """A request log that never stores personal data, and can still erase one person's lines."""
    secret: bytes
    lines: list[dict] = field(default_factory=list)

    def record(self, question: str, answer: str) -> None:
        r = redact(question)
        subjects = sorted({subject_key(v, self.secret) for k, v in r.vault.items() if k[1:6] in ("PHONE", "EMAIL")})
        self.lines.append({"question": r.text, "answer": redact(answer).text, "subjects": subjects})

    def erase(self, identifier: str) -> int:
        key = subject_key(identifier, self.secret)
        before = len(self.lines)
        self.lines = [line for line in self.lines if key not in line["subjects"]]
        return before - len(self.lines)
