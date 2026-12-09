"""A minimal byte-level BPE tokenizer, trained from scratch.

Real tokenizers work the same way at a much larger scale: start from bytes, repeatedly merge
the most frequent adjacent pair, and keep the merges in order. A tokenizer trained on mostly
English text learns many English merges and almost none for Bangla, so Bangla text stays close
to one token per UTF-8 byte (three bytes per Bangla letter).
"""

from __future__ import annotations

from collections import Counter


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = merges
        self.ranks = {pair: 256 + i for i, pair in enumerate(merges)}

    @classmethod
    def train(cls, text: str, num_merges: int) -> "BPETokenizer":
        words = [list(w.encode("utf-8")) for w in _pieces(text)]
        merges: list[tuple[int, int]] = []
        for _ in range(num_merges):
            pairs: Counter[tuple[int, int]] = Counter()
            for w in words:
                pairs.update(zip(w, w[1:]))
            if not pairs:
                break
            best, count = pairs.most_common(1)[0]
            if count < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            words = [_merge(w, best, new_id) for w in words]
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in _pieces(text):
            ids = list(piece.encode("utf-8"))
            while len(ids) > 1:
                ranked = [(self.ranks.get(p, 1 << 30), i) for i, p in enumerate(zip(ids, ids[1:]))]
                rank, i = min(ranked)
                if rank == 1 << 30:
                    break
                ids = ids[:i] + [rank] + ids[i + 2:]
            out.extend(ids)
        return out

    def count(self, text: str) -> int:
        return len(self.encode(text))


def _pieces(text: str) -> list[str]:
    """Split into words with their leading space, like GPT-style pre-tokenizers."""
    pieces, current = [], ""
    for ch in text:
        if ch.isspace() and current and not current.isspace():
            pieces.append(current)
            current = ch
        else:
            current += ch
    if current:
        pieces.append(current)
    return pieces


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
