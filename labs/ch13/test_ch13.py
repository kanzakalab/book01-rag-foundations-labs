from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.search import load_chunks  # noqa: E402
from ch09.cache import corpus_version  # noqa: E402
from ch13.dlq import problems, run_morning  # noqa: E402
from ch13.events import CORRECTION, Broker, Crash, DocumentStore, PolicyDeskConsumer, vat_circular  # noqa: E402
from ch13.replay import compare as compare_replay  # noqa: E402

V2 = vat_circular(2, CORRECTION)


class TestPublishing(unittest.TestCase):
    def test_dual_write_loses_the_event_when_the_process_dies(self) -> None:
        broker, store = Broker(), DocumentStore()
        with self.assertRaises(Crash):
            store.save_dual_write("vat-circular", 2, V2, broker, crash=True)
        self.assertEqual(store.db.execute("SELECT version FROM documents").fetchone(), (2,))
        self.assertEqual(broker.log, [])            # saved, and nobody will ever hear about it

    def test_outbox_publishes_at_least_once(self) -> None:
        broker, store = Broker(), DocumentStore()
        store.save("vat-circular", 2, V2)
        with self.assertRaises(Crash):
            store.relay(broker, crash_before_mark=True)
        store.relay(broker)
        self.assertEqual(len(broker.log), 2)
        self.assertEqual(broker.log[0]["event_id"], broker.log[1]["event_id"])


class TestConsuming(unittest.TestCase):
    def setUp(self) -> None:
        self.broker, self.store, self.desk = Broker(), DocumentStore(), PolicyDeskConsumer()

    def test_duplicate_delivery_updates_and_notifies_once(self) -> None:
        self.store.save("vat-circular", 2, V2)
        with self.assertRaises(Crash):
            self.store.relay(self.broker, crash_before_mark=True)
        self.store.relay(self.broker)
        self.assertEqual(self.desk.poll(self.broker), ["updated", "duplicate"])
        self.assertEqual(self.desk.notifications(), [("vat-circular", 2)])
        self.assertIn("Educational institutions", self.desk.text_of("vat-circular"))

    def test_a_crash_before_the_offset_moves_replays_harmlessly(self) -> None:
        self.store.save("vat-circular", 2, V2)
        self.store.relay(self.broker)
        with self.assertRaises(Crash):
            self.desk.poll(self.broker, crash_after_handle=True)
        self.assertEqual(self.desk.poll(self.broker), ["duplicate"])
        self.assertEqual(len(self.desk.notifications()), 1)

    def test_an_older_version_arriving_late_is_ignored(self) -> None:
        self.store.save("vat-circular", 3, vat_circular(3, CORRECTION + " Version three."))
        self.store.save("vat-circular", 2, V2)
        self.store.relay(self.broker)
        self.assertEqual(self.desk.poll(self.broker), ["updated", "stale"])
        self.assertIn("Version three", self.desk.text_of("vat-circular"))

    def test_an_update_changes_the_corpus_version_so_caches_miss(self) -> None:
        before = corpus_version(load_chunks(self.desk.index))
        self.store.save("vat-circular", 2, V2)
        self.store.relay(self.broker)
        self.desk.poll(self.broker)
        self.assertNotEqual(before, corpus_version(load_chunks(self.desk.index)))



class TestDeadLetters(unittest.TestCase):
    R = run_morning()

    def test_a_malformed_event_silently_empties_a_document_in_the_naive_consumer(self) -> None:
        self.assertEqual(self.R["naive"][1], "unchanged")
        self.assertTrue(self.R["naive_lost_late_payment"])

    def test_the_safe_consumer_dead_letters_it_and_keeps_order(self) -> None:
        self.assertEqual(self.R["safe_polls"][0], ["updated", "dead letter", "updated", "retry later"])
        self.assertEqual([(e, n) for e, _, n in self.R["dead"]], [("e2", 1), ("e5", 3)])
        self.assertTrue(self.R["safe_kept_late_payment"])

    def test_redrive_applies_the_transient_failure_and_keeps_the_poison(self) -> None:
        self.assertEqual(self.R["redrive"], ["dead letter", "updated"])
        self.assertEqual(self.R["still_dead"], 1)

    def test_validation(self) -> None:
        self.assertIn("missing fields", problems({"event_id": "x"})[0])
        self.assertIn("missing front matter", problems({"event_id": "x", "doc_id": "d", "version": 1, "body": "hi"})[0])



class TestReplay(unittest.TestCase):
    def test_rebuilding_from_the_log_or_its_compaction_gives_the_live_state(self) -> None:
        r = compare_replay()
        self.assertEqual(r["rebuilt_results"], ["updated", "updated", "stale", "duplicate"])
        self.assertEqual((r["events_in_log"], r["events_compacted"]), (4, 1))
        self.assertTrue(r["rebuilt_equals_live"] and r["compacted_equals_live"] and r["live_has_version_4"])


if __name__ == "__main__":
    unittest.main()
