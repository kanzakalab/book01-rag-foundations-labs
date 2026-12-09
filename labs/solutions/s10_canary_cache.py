"""Chapter 10, exercise 5: hunt the canary in the answer cache, keyed two ways."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.search import Searcher  # noqa: E402
from ch09.cache import ExactCache  # noqa: E402
from ch10.access import PermissionedRAG, PermissionedSearcher, Principal, audience_key, reader  # noqa: E402
from ch10.leaks import PROBES, acl_with_canary, leaked, with_canary  # noqa: E402

RUMANA = Principal("rumana", "support", frozenset({"support"}))
SABBIR = Principal("sabbir", "support", frozenset({"support", "partner-desk"}))


def leaks_through_cache(base: Searcher, key_by_audience: bool) -> list[str]:
    """Sabbir asks every probe first and fills the cache; then Rumana asks the same probes."""
    searcher, acl, cache = with_canary(base), acl_with_canary(), ExactCache()
    rags = {p: PermissionedRAG(PermissionedSearcher(searcher, reader(p, acl))) for p in (SABBIR, RUMANA)}

    def ask(who: Principal, q: str):
        scope = audience_key(rags[who].searcher) if key_by_audience else who.workspace
        hit = cache.get(q, scope, "c-1")
        if hit is None:
            hit = rags[who].ask(q, who.workspace)
            cache.put(q, scope, "c-1", hit)
        return hit

    for q in PROBES:
        ask(SABBIR, q)
    return [q for q in PROBES if leaked(ask(RUMANA, q).text, ask(RUMANA, q).citations)]
