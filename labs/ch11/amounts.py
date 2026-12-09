"""Show amounts the way the reader writes them: lakh grouping, and Bangla digits for Bangla text."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

BANGLA_DIGITS = str.maketrans("0123456789", "".join(chr(0x09E6 + i) for i in range(10)))


def group(whole: str, style: str) -> str:
    """'lakh': 12,34,567 (last three digits, then pairs); 'international': 1,234,567."""
    if style == "international" or len(whole) <= 3:
        return f"{int(whole):,}"
    head, tail = whole[:-3], whole[-3:]
    pairs = []
    while len(head) > 2:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *pairs, tail])


def taka(amount: Decimal | int, style: str = "lakh", bangla: bool = False, decimals: int = 0) -> str:
    """Display only: the stored amount never changes, and rounding happens here, once."""
    q = Decimal(amount).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    whole, _, frac = f"{abs(q):.{decimals}f}".partition(".")
    text = ("-" if q < 0 else "") + group(whole, style) + (f".{frac}" if decimals else "")
    return ("\u09f3" + text.translate(BANGLA_DIGITS)) if bangla else f"BDT {text}"


if __name__ == "__main__":
    for n in (1_000, 20_000, 100_000, 2_500_000, 12_345_678):
        print(f"{n:>12,}  lakh: {taka(n):>16}  international: {taka(n, 'international'):>16}")
    print("with paisa:", taka(Decimal("412.505"), decimals=2))
