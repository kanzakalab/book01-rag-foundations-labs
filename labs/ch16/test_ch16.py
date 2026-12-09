from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch10.access import Principal  # noqa: E402
from ch14.ops import TokenBucket  # noqa: E402
from ch16.error_bars import error_bars  # noqa: E402
from ch16.handover import PARTS, Part, gaps  # noqa: E402
from ch16.policydesk import LIMITED_SPEC, PolicyDesk, answer_text, scorecard  # noqa: E402

BASE = build_searcher()
RUMANA = Principal("rumana", "support", frozenset({"support"}))
SABBIR = Principal("sabbir", "support", frozenset({"support", "partner-desk"}))


def desk(unlimited: bool = True) -> PolicyDesk:
    d = PolicyDesk(BASE, secret=b"test-only")
    if unlimited:
        d.bucket = TokenBucket(capacity=1000, rate=100)
    return d


class TestScorecard(unittest.TestCase):
    def test_v1_matches_the_baseline_and_completes_every_multi_hop_question(self) -> None:
        self.assertEqual(scorecard(desk(), SABBIR), {
            "fact_accuracy": 0.897, "citation_accuracy": 0.949, "false_refusals": 0.026,
            "refusal_recall": 1.0, "multi_hop_complete": 1.0})


class TestEndToEnd(unittest.TestCase):
    def test_personal_data_never_reaches_the_log_and_redaction_lets_the_cache_hit(self) -> None:
        d = desk()
        first = d.ask(RUMANA, "Customer 01712345678 asks: how much is the late fee?")
        second = d.ask(RUMANA, "Customer 01898765432 asks: how much is the late fee?")
        self.assertIn("2%", answer_text(first))
        self.assertEqual(first, second)
        self.assertEqual(d.metrics.outcomes, {"answered": 1, "cache_hit": 1})
        logged = json.dumps(d.log.lines)
        self.assertNotIn("01712345678", logged)
        self.assertNotIn("01898765432", logged)

    def test_partner_policy_follows_the_caller_through_the_cache(self) -> None:
        d = desk()
        q = "Can a reseller return licences they have not used?"
        self.assertEqual(d.ask(SABBIR, q)["blocks"][0]["type"], "answer")
        self.assertEqual(d.ask(RUMANA, q)["blocks"][0]["type"], "refusal")

    def test_a_burst_is_limited_per_user(self) -> None:
        d = desk(unlimited=False)
        replies = [d.ask(RUMANA, f"How much is the late fee? ({i})") for i in range(6)]
        self.assertEqual(replies[-1], LIMITED_SPEC)
        self.assertNotEqual(d.ask(SABBIR, "How much is the late fee?"), LIMITED_SPEC)



class TestErrorBars(unittest.TestCase):
    def test_every_score_has_a_range_and_the_small_sets_have_wide_ones(self) -> None:
        bars = error_bars(desk(), SABBIR)
        self.assertEqual(bars["fact_accuracy"], (35, 39, 0.769, 0.974))
        self.assertEqual(bars["multi_hop_complete"][:3], (6, 6, 0.61))
        self.assertEqual(bars["refusal_recall"][:3], (1, 1, 0.207))



class TestHandover(unittest.TestCase):
    def test_v1_has_three_parts_not_ready_to_hand_over(self) -> None:
        self.assertEqual(gaps(), [("glossary", ["runbook"]),
                                  ("policy graph and edge review", ["owner", "runbook"]),
                                  ("backups and erasure log", ["signal"])])

    def test_a_complete_registry_has_no_gaps(self) -> None:
        fixed = [Part(p.name, p.owner or "support tooling", p.runbook or "runbooks/x.md", p.signal or "alert", p.chapter)
                 for p in PARTS]
        self.assertEqual(gaps(fixed), [])


if __name__ == "__main__":
    unittest.main()
