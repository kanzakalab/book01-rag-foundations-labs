"""Before handing a system over: every part has an owner, a runbook, and a signal that it broke."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Part:
    name: str
    owner: str | None          # a team or a named person, never "everyone"
    runbook: str | None        # the page an on-call engineer opens at 3 a.m. (Chapter 14)
    signal: str | None         # the alert, check, or report that says it is broken
    chapter: int


PARTS = [
    Part("ingestion and reconciliation", "support tooling", "runbooks/ingestion.md", "nightly reconciliation report", 3),
    Part("glossary", "Nadia's team", None, "monthly coverage report", 2),
    Part("search index", "support tooling", "runbooks/index.md", "readiness check", 4),
    Part("answer pipeline and citation checker", "support tooling", "runbooks/answers.md",
         "citation-check failure rate", 6),
    Part("golden set and gate", "support tooling", "runbooks/golden-set.md", "nightly gate", 7),
    Part("policy graph and edge review", None, None, "gap report", 8),
    Part("exact answer cache", "support tooling", "runbooks/cache.md", "hit-rate dashboard", 9),
    Part("permissions and redaction", "support tooling", "runbooks/privacy.md", "canary probes", 10),
    Part("event consumer and dead letters", "support tooling", "runbooks/events.md", "event-lag and dead-letter alerts", 13),
    Part("model client and circuit breaker", "support tooling", "runbooks/model.md", "burn-rate alerts", 14),
    Part("backups and erasure log", "platform team", "runbooks/restore.md", None, 14),
    Part("refund tools", "refund desk lead", "runbooks/refunds.md", "trajectory gate", 15),
]


def gaps(parts: list[Part] = PARTS) -> list[tuple[str, list[str]]]:
    """Parts that cannot be handed over yet, and what each is missing."""
    out = []
    for p in parts:
        missing = [field for field in ("owner", "runbook", "signal") if getattr(p, field) is None]
        if missing:
            out.append((p.name, missing))
    return out


if __name__ == "__main__":
    for name, missing in gaps():
        print(f"{name:<36} missing: {', '.join(missing)}")
