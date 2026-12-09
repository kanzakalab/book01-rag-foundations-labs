from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch06.rag import Answer  # noqa: E402
from ch08.graph import Graph  # noqa: E402
from ch09.cache import (ExactCache, SemanticCache, corpus_version, load_pairs, monthly_cost,  # noqa: E402
                        percentile, replay, signature)
from ch09.hedging import simulate  # noqa: E402
from ch09.levers import BASE, cached_tokens, lever_table, usd_per_month  # noqa: E402

DOCS = build_searcher().docs
GRAPH = Graph.load({d.doc_id for d in DOCS if d.workspace == "support"})
A = Answer("Within 30 days. [refund-policy#2]", ["refund-policy#2"], False, "q", 1.0)


class TestExactCache(unittest.TestCase):
    def test_punctuation_and_case_do_not_matter(self) -> None:
        c = ExactCache()
        c.put("How much is the late fee?", "support", "v1", A)
        self.assertIs(c.get("how much is the late fee", "support", "v1"), A)

    def test_a_new_corpus_version_misses(self) -> None:
        c = ExactCache()
        c.put("How much is the late fee?", "support", "v1", A)
        self.assertIsNone(c.get("How much is the late fee?", "support", "v2"))

    def test_entries_expire(self) -> None:
        now = [0.0]
        c = ExactCache(ttl_seconds=60, clock=lambda: now[0])
        c.put("q", "support", "v1", A)
        now[0] = 61
        self.assertIsNone(c.get("q", "support", "v1"))

    def test_corpus_version_changes_with_any_chunk(self) -> None:
        edited = [replace(DOCS[0], key=DOCS[0].key + " edited")] + DOCS[1:]
        self.assertNotEqual(corpus_version(DOCS), corpus_version(edited))


class TestSemanticCache(unittest.TestCase):
    def test_unguarded_cache_serves_a_wrong_answer_even_at_095(self) -> None:
        self.assertEqual(replay(load_pairs(), SemanticCache(GRAPH, 0.95, guarded=False))["wrong"], 1)

    def test_guarded_cache_serves_no_wrong_answer(self) -> None:
        for t in (0.8, 0.9, 0.95):
            self.assertEqual(replay(load_pairs(), SemanticCache(GRAPH, t))["wrong"], 0)

    def test_signature_separates_plans_methods_and_amounts(self) -> None:
        self.assertNotEqual(signature("refund on an annual plan", GRAPH), signature("refund on a monthly plan", GRAPH))
        self.assertNotEqual(signature("approve a refund above 20,000", GRAPH), signature("approve a refund above 15,000", GRAPH))

    def test_never_across_workspaces(self) -> None:
        c = SemanticCache(GRAPH)
        c.put("How much is the late fee?", "support", "v1", A)
        self.assertIsNone(c.get("How much is the late fee?", "hr", "v1"))


class TestLatencyAndCost(unittest.TestCase):
    def test_nearest_rank_percentile(self) -> None:
        values = list(range(1, 21))
        self.assertEqual((percentile(values, 50), percentile(values, 95)), (10, 19))

    def test_monthly_cost_and_cache_savings(self) -> None:
        self.assertEqual(monthly_cost(2000, 1800, 150)["bdt_per_month"], 8235)
        self.assertEqual(monthly_cost(2000, 1800, 150, hit_rate=0.3)["usd_per_month"], 47.25)



class TestCostLevers(unittest.TestCase):
    def test_baseline_matches_the_pilot_estimate(self) -> None:
        self.assertEqual(usd_per_month(BASE), 67.50)

    def test_each_lever_against_the_baseline(self) -> None:
        saving = {name: s for name, _, _, s in lever_table()}
        self.assertEqual(saving["three passages, not five"], 0.256)
        self.assertEqual(saving["a model at half the price"], 0.5)
        self.assertEqual(saving["provider prompt cache, 300-token prefix"], 0.0)   # below the minimum
        self.assertEqual(saving["add 1,200 tokens of worked examples"], -0.533)
        self.assertEqual(saving["  ...with the provider prompt cache"], 0.067)

    def test_the_prefix_must_come_first(self) -> None:
        from dataclasses import replace
        long_prefix = replace(BASE, instructions=1_500, cached_ratio=0.1)
        self.assertEqual(cached_tokens(long_prefix), 1_500)
        self.assertEqual(cached_tokens(replace(long_prefix, prefix_first=False)), 0)



class TestHedging(unittest.TestCase):
    def test_a_hedge_after_two_seconds_halves_the_p99_for_seven_percent_more_calls(self) -> None:
        never, two = simulate(None), simulate(2.0)
        self.assertEqual((never["p50"], never["p99"]), (1.22, 7.19))
        self.assertEqual((two["p50"], two["p99"], two["extra_calls"]), (1.22, 3.54, 0.071))

    def test_hedging_too_early_multiplies_calls(self) -> None:
        self.assertEqual(simulate(1.5)["extra_calls"], 0.229)


if __name__ == "__main__":
    unittest.main()
