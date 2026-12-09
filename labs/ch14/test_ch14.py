from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import connect, erase, ingest  # noqa: E402
from ch14.canary_deploy import run_canary  # noqa: E402
from ch14.ops import (CircuitBreaker, Metrics, TokenBucket, backup, fingerprint, readiness, restore,  # noqa: E402
                      sources_only)
from ch14.slo import report  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def fresh_index() -> tuple[Path, Path]:
    tmp = Path(tempfile.mkdtemp())
    corpus = tmp / "corpus"
    shutil.copytree(CORPUS_DIR, corpus)
    ingest(corpus, connect(tmp / "index.db"))
    return tmp, corpus


class TestReadiness(unittest.TestCase):
    def test_empty_index_is_not_ready_and_model_outage_is_degraded_not_down(self) -> None:
        tmp, _ = fresh_index()
        self.assertFalse(readiness(connect(tmp / "empty.db"), 0, True)["ready"])
        r = readiness(connect(tmp / "index.db"), consumer_lag=0, model_ok=False)
        self.assertEqual((r["ready"], r["degraded"]), (True, True))

    def test_stale_events_take_the_instance_out_of_rotation(self) -> None:
        tmp, _ = fresh_index()
        self.assertFalse(readiness(connect(tmp / "index.db"), consumer_lag=500, model_ok=True)["ready"])


class TestMetrics(unittest.TestCase):
    def test_prometheus_histogram_is_cumulative(self) -> None:
        m = Metrics()
        for outcome, s in [("answered", 0.4), ("answered", 1.5), ("refused", 0.3), ("answered", 9.0)]:
            m.observe(outcome, s)
        text = m.prometheus_text()
        self.assertIn('policydesk_answers_total{outcome="answered"} 3', text)
        self.assertIn('policydesk_answer_seconds_bucket{le="0.5"} 2', text)
        self.assertIn('policydesk_answer_seconds_bucket{le="2"} 3', text)
        self.assertIn('policydesk_answer_seconds_bucket{le="+Inf"} 4', text)


class TestLimits(unittest.TestCase):
    def test_token_bucket_allows_a_burst_then_the_rate(self) -> None:
        clock = Clock()
        bucket = TokenBucket(capacity=5, rate=0.2, clock=clock)   # 5 at once, then one every 5 s
        self.assertEqual([bucket.allow("rumana") for _ in range(6)], [True] * 5 + [False])
        self.assertTrue(bucket.allow("jamal"))                    # one user's burst does not block another
        clock.t = 5
        self.assertTrue(bucket.allow("rumana"))
        self.assertFalse(bucket.allow("rumana"))

    def test_breaker_opens_after_failures_and_recovers_through_half_open(self) -> None:
        clock, calls = Clock(), []

        def down() -> str:
            calls.append(clock.t)
            raise TimeoutError("model timed out")

        breaker = CircuitBreaker(threshold=3, cooldown=30, clock=clock)
        fallback = lambda: sources_only(["Refund Policy"])  # noqa: E731
        for _ in range(5):
            self.assertTrue(breaker.call(down, fallback).startswith("The answer service is busy"))
        self.assertEqual((len(calls), breaker.state), (3, "open"))   # calls 4 and 5 never reached the model
        clock.t = 31
        self.assertEqual(breaker.state, "half-open")
        self.assertEqual(breaker.call(lambda: "Within 30 days.", fallback), "Within 30 days.")
        self.assertEqual(breaker.state, "closed")


class TestBackup(unittest.TestCase):
    def test_restore_does_not_bring_an_erased_document_back(self) -> None:
        tmp, corpus = fresh_index()
        live = connect(tmp / "index.db")
        before = fingerprint(live)
        backup(live, tmp / "backup.db")
        erase(live, "wallet-integration-faq", "removed at partner's request")
        erasures = [("wallet-integration-faq", "removed at partner's request")]
        live.close()
        (tmp / "index.db").unlink()
        restored = restore(tmp / "backup.db", tmp / "index.db", corpus, erasures)
        docs = {r[0] for r in restored.execute("SELECT DISTINCT doc_id FROM chunks")}
        self.assertNotIn("wallet-integration-faq", docs)
        self.assertNotEqual(fingerprint(restored), before)

    def test_restore_without_the_erasure_log_resurrects_it(self) -> None:
        tmp, corpus = fresh_index()
        live = connect(tmp / "index.db")
        backup(live, tmp / "backup.db")
        erase(live, "wallet-integration-faq", "removed")
        live.close()
        (tmp / "index.db").unlink()
        restored = restore(tmp / "backup.db", tmp / "index.db", corpus, erasure_log=[])
        docs = {r[0] for r in restored.execute("SELECT DISTINCT doc_id FROM chunks")}
        self.assertIn("wallet-integration-faq", docs)



class TestErrorBudget(unittest.TestCase):
    ROWS = {name: (used, threshold, burn) for name, used, threshold, burn in report()}

    def test_a_blip_pages_the_threshold_alert_and_no_burn_alert(self) -> None:
        used, threshold, burn = self.ROWS["busy-minute blip"]
        self.assertEqual((used, threshold), (0.001, 5))
        self.assertEqual(set(burn.values()), {None})

    def test_an_outage_pages_within_minutes(self) -> None:
        used, _, burn = self.ROWS["model outage"]
        self.assertEqual(used, 0.074)
        self.assertEqual((burn["fast burn"], burn["slow burn"]), (9, 21))

    def test_a_slow_leak_is_invisible_to_the_threshold_but_not_to_the_budget(self) -> None:
        used, threshold, burn = self.ROWS["slow leak"]
        self.assertEqual(used, 0.229)
        self.assertIsNone(threshold)
        self.assertEqual(burn["steady leak"], 2161)



class TestCanaryDeploy(unittest.TestCase):
    def test_a_bad_release_is_caught_faster_by_a_bigger_canary(self) -> None:
        self.assertEqual(run_canary(0.05, 0.04)[:2], ("roll back", 8))
        self.assertEqual(run_canary(0.25, 0.04)[:2], ("roll back", 3))

    def test_proving_a_good_release_takes_far_longer_than_catching_a_bad_one(self) -> None:
        self.assertEqual(run_canary(0.10, 0.005)[0], "no decision")
        self.assertEqual(run_canary(0.25, 0.005)[:3], ("promote", 30, 1740))


if __name__ == "__main__":
    unittest.main()
