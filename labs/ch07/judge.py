"""Judging the judge: agreement with people, corrected for chance, and split by language."""

from __future__ import annotations

# Twenty answers a person labelled faithful (1) or not (0); first ten in English, last ten in Bangla.
# Made up for the lab, shaped like what teams report: judges do worse on the language they saw less.
PEOPLE = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]
JUDGES = {
    "model judge": [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1],
    "always says faithful": [1] * 20,
}


def agreement(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def kappa(a: list[int], b: list[int]) -> float:
    """Cohen's kappa: agreement beyond what two raters with these label rates would reach by chance."""
    observed = agreement(a, b)
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    chance = pa * pb + (1 - pa) * (1 - pb)
    return 0.0 if chance == 1 else round((observed - chance) / (1 - chance), 3)


def report() -> dict[str, dict[str, tuple[float, float]]]:
    """Per judge: (raw agreement, kappa) overall, in English, and in Bangla."""
    out = {}
    for name, verdicts in JUDGES.items():
        out[name] = {part: (round(agreement(PEOPLE[s], verdicts[s]), 3), kappa(PEOPLE[s], verdicts[s]))
                     for part, s in (("all", slice(0, 20)), ("English", slice(0, 10)), ("Bangla", slice(10, 20)))}
    return out


if __name__ == "__main__":
    print(f"{'judge':<22}{'part':<9}{'agreement':>10}{'kappa':>8}")
    for name, parts in report().items():
        for part, (a, k) in parts.items():
            print(f"{name:<22}{part:<9}{a:>10.2f}{k:>8.2f}")
