"""Chapter 9, exercise 3: an embedding cache keyed on the text and the embedder's name."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class CachedEmbedder:
    embed: Callable[[list[str]], list[list[float]]]
    name: str                                     # model and version: a new model must miss everything
    store: dict[str, list[float]] = field(default_factory=dict)
    computed: int = 0

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.name}\x00{text}".encode()).hexdigest()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if self.key(t) not in self.store))
        if missing:
            for t, v in zip(missing, self.embed(missing)):
                self.store[self.key(t)] = v
            self.computed += len(missing)
        return [self.store[self.key(t)] for t in texts]
