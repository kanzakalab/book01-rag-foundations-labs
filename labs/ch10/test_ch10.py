from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch06.rag import RAG, forgettable  # noqa: E402
from ch09.cache import ExactCache  # noqa: E402
from ch10.access import Principal, audience_key, compare_filters, post_filter, rag_for  # noqa: E402
from ch10.leaks import pipelines, probe  # noqa: E402
from ch10.pii import RedactingLog, find, redact, subject_key  # noqa: E402
from ch10.retention import DAY, sixty_days  # noqa: E402

BASE = build_searcher()
AGENT = Principal("rumana", "support", frozenset({"support"}))
DESK = Principal("sabbir", "support", frozenset({"support", "partner-desk"}))
RESELLER_Q = "Can a reseller return licences they have not used?"
QUESTIONS = [i["question"] for i in json.loads(
    (Path(__file__).resolve().parents[1] / "shared" / "golden.json").read_text(encoding="utf-8"))["items"]]


class TestAccess(unittest.TestCase):
    def test_partner_policy_only_for_the_partner_desk(self) -> None:
        self.assertTrue(rag_for(AGENT, BASE).ask(RESELLER_Q, "support").refused)
        self.assertFalse(rag_for(DESK, BASE).ask(RESELLER_Q, "support").refused)

    def test_post_filter_leaves_too_few_passages_and_pre_filter_never_does(self) -> None:
        scores = compare_filters(BASE, AGENT, QUESTIONS)
        self.assertEqual((scores["post_filter_short"], scores["pre_filter_short"]), (2, 0))
        self.assertEqual([d.doc_id for d in post_filter(RAG(BASE), RESELLER_Q, AGENT)], ["invoice-templates"])

    def test_cache_keys_differ_by_audience(self) -> None:
        agent_key = audience_key(rag_for(AGENT, BASE).searcher)
        desk_key = audience_key(rag_for(DESK, BASE).searcher)
        self.assertNotEqual(agent_key, desk_key)
        cache = ExactCache()
        cache.put(RESELLER_Q, desk_key, "v1", rag_for(DESK, BASE).ask(RESELLER_Q, "support"))
        self.assertIsNone(cache.get(RESELLER_Q, agent_key, "v1"))


class TestPII(unittest.TestCase):
    def test_finds_phone_transaction_and_keeps_invoice_numbers(self) -> None:
        r = redact("Customer 01712345678 paid by bKash TXN 8N7A6D5C4B, wants refund on INV-00012")
        self.assertEqual(r.text, "Customer [PHONE_1] paid by bKash TXN [TXN_1], wants refund on INV-00012")

    def test_bangla_digits_are_found_where_chapter_6_missed_them(self) -> None:
        text = "নম্বর ০১৭১২৩৪৫৬৭৮"
        self.assertEqual(forgettable(text), text)
        self.assertEqual(redact(text).text, "নম্বর [PHONE_1]")

    def test_card_numbers_need_a_valid_checksum(self) -> None:
        self.assertEqual([k for *_, k in find("card 4111 1111 1111 1111")], ["CARD"])
        self.assertEqual(find("ref 4111111111111112"), [])

    def test_same_value_same_placeholder(self) -> None:
        r = redact("01712345678 called. Call 01712345678 back, not 01898765432.")
        self.assertEqual(r.text, "[PHONE_1] called. Call [PHONE_1] back, not [PHONE_2].")

    def test_log_holds_no_number_and_can_still_erase_a_person(self) -> None:
        log = RedactingLog(secret=b"test-only")
        log.record("01712345678 wants a refund", "Within 30 days.")
        log.record("০১৭১২৩৪৫৬৭৮ asks again", "Within 30 days.")
        log.record("01898765432 asks about VAT", "15%.")
        self.assertNotIn("01712345678", json.dumps(log.lines, ensure_ascii=False))
        self.assertEqual(subject_key("+8801712345678", b"k"), subject_key("০১৭১২৩৪৫৬৭৮", b"k"))
        self.assertEqual(log.erase("+88 01712-345678"), 2)
        self.assertEqual(len(log.lines), 1)



class TestCanary(unittest.TestCase):
    PIPES = pipelines(BASE)

    def test_a_workspace_filter_alone_leaks_the_canary(self) -> None:
        r = probe(self.PIPES["workspace filter only"])
        self.assertEqual(len(r["leaked"]), 4)
        self.assertIn("ZEBRA-4471", r["leaked"])

    def test_permissions_before_ranking_leak_nothing_and_refuse_alike(self) -> None:
        r = probe(self.PIPES["permissions before ranking"])
        self.assertEqual(r["leaked"], [])
        self.assertEqual(r["refusal_differs_from_control"], [])
        self.assertTrue(r["control_refused"])



class TestRetention(unittest.TestCase):
    def test_lines_go_after_thirty_days_and_counts_stay(self) -> None:
        log = sixty_days()
        self.assertEqual((len(log.lines), log.sweep(60 * DAY), len(log.lines)), (180, 93, 87))
        self.assertEqual(sum(log.daily.values()), 180)

    def test_erasure_still_works_inside_the_window(self) -> None:
        log = sixty_days()
        log.sweep(60 * DAY)
        self.assertEqual(log.erase("01700000045"), 1)


if __name__ == "__main__":
    unittest.main()
