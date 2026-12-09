"""Amounts as words for a speech engine: lakh and crore for the floor, or the international style."""

from __future__ import annotations

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def below_thousand(n: int) -> str:
    words = []
    if n >= 100:
        words += [ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        words.append(TENS[n // 10] + (f"-{ONES[n % 10]}" if n % 10 else ""))
    elif n or not words:
        words.append(ONES[n])
    return " ".join(words)


def say(n: int, style: str = "lakh") -> str:
    """Whole numbers to words. 'lakh': 1,25,000 is one lakh twenty-five thousand."""
    if n == 0:
        return "zero"
    units = ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")) if style == "lakh" else \
            ((10**9, "billion"), (10**6, "million"), (1000, "thousand"))
    parts = []
    for size, name in units:
        if n >= size:
            head = n // size
            parts.append(f"{say(head, style) if head >= 1000 else below_thousand(head)} {name}")
            n %= size
    if n:
        parts.append(below_thousand(n))
    return " ".join(parts)


def say_taka(n: int, style: str = "lakh") -> str:
    return f"{say(n, style)} taka"
