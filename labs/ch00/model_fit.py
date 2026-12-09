"""Will a model fit? Weights plus the key-value cache, in gigabytes (10^9 bytes)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    """The few numbers from a model card that decide its memory."""
    params_billion: float
    layers: int
    kv_heads: int
    head_dim: int


# A typical 8B-class shape (grouped-query attention); illustrative, not one named model.
EIGHT_B = Shape(params_billion=8.0, layers=32, kv_heads=8, head_dim=128)
THREE_B = Shape(params_billion=3.0, layers=28, kv_heads=8, head_dim=128)


def weights_gb(shape: Shape, bits: int) -> float:
    return shape.params_billion * bits / 8


def kv_cache_gb(shape: Shape, context_tokens: int, bytes_per_value: int = 2) -> float:
    """Keys and values (the 2) for every layer, KV head, and token held in context."""
    return 2 * shape.layers * shape.kv_heads * shape.head_dim * context_tokens * bytes_per_value / 1e9


def needs_gb(shape: Shape, bits: int, context_tokens: int, overhead: float = 1.2) -> float:
    """Weights plus cache, with 20% for the runtime's own buffers."""
    return round((weights_gb(shape, bits) + kv_cache_gb(shape, context_tokens)) * overhead, 1)


def fits(shape: Shape, bits: int, context_tokens: int, free_gb: float) -> bool:
    return needs_gb(shape, bits, context_tokens) <= free_gb


if __name__ == "__main__":
    print(f"{'model':<6}{'bits':>5}{'context':>9}{'needs GB':>10}")
    for name, shape in (("3B", THREE_B), ("8B", EIGHT_B)):
        for bits in (16, 4):
            for ctx in (4_096, 32_768):
                print(f"{name:<6}{bits:>5}{ctx:>9,}{needs_gb(shape, bits, ctx):>10}")
