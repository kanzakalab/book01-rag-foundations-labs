from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch06.rag import RAG  # noqa: E402
from ch11.genui import spec_from_answer  # noqa: E402
from ch12.endpoint import endpoint, evaluate, synthetic  # noqa: E402
from ch12.say_amount import say_taka  # noqa: E402
from ch12.voice import first_audio_ms, load, normalize_for_wer, score, speakable, task_accuracy, wer  # noqa: E402

ITEMS = {i["id"]: i for i in load()}
RAG_ = RAG(build_searcher())


class TestScoring(unittest.TestCase):
    def test_wer_counts_substitutions_insertions_and_deletions(self) -> None:
        self.assertEqual(wer("a b c d", "a x c"), 0.5)

    def test_normalization_removes_differences_that_are_not_errors(self) -> None:
        for vid in ("v2", "v4", "v6"):
            i = ITEMS[vid]
            self.assertGreater(wer(i["ref"], i["hyp"]), 0)
            self.assertEqual(wer(normalize_for_wer(i["ref"]), normalize_for_wer(i["hyp"])), 0)

    def test_raw_wer_overstates_english_errors_fourfold(self) -> None:
        raw, norm = score(load(), False), score(load(), True)
        self.assertGreater(raw["wer[en]"], 3.5 * norm["wer[en]"])

    def test_code_mixed_speech_scores_as_all_wrong_but_retrieves_right(self) -> None:
        i = ITEMS["v8"]
        self.assertEqual(wer(normalize_for_wer(i["ref"]), normalize_for_wer(i["hyp"])), 1.0)
        self.assertIn(RAG_.retrieve(i["hyp"], "support")[0][0].doc_id, i["expect_docs"])

    def test_task_accuracy_finds_the_error_that_matters(self) -> None:
        self.assertEqual(task_accuracy(RAG_, load(), "ref"), 1.0)
        self.assertEqual(task_accuracy(RAG_, load()), 0.9)
        self.assertNotIn(RAG_.retrieve(ITEMS["v10"]["hyp"], "support")[0][0].doc_id, ITEMS["v10"]["expect_docs"])


class TestSpeaking(unittest.TestCase):
    def test_spoken_answer_has_no_ids_or_symbols(self) -> None:
        a = RAG_.ask("Is there a processing fee on annual plan refunds?", "support")
        docs = [d for d, _ in RAG_.retrieve(a.query, "support")[:3]]
        text = speakable(spec_from_answer(a, docs))
        for symbol in ("#", "[", "%"):
            self.assertNotIn(symbol, text)
        self.assertIn("3 percent", text)
        self.assertTrue(text.endswith("That is from the Refund Policy."))

    def test_first_audio_waits_for_every_stage(self) -> None:
        self.assertEqual(first_audio_ms(endpoint=600, asr_final=250, answer_first_sentence=1200, tts_first_chunk=300), 2350)



class TestEndpointing(unittest.TestCase):
    QUIET, NOISY = synthetic(), synthetic(noise_db=-44.0)

    def test_longer_silence_trades_cut_offs_for_delay(self) -> None:
        fast, safe = evaluate(self.QUIET, 300), evaluate(self.QUIET, 1000)
        self.assertEqual((fast["cut_off"], fast["median_delay_ms"]), (0.75, 300))
        self.assertEqual((safe["cut_off"], safe["median_delay_ms"]), (0.015, 1000))

    def test_noise_above_the_threshold_means_the_question_never_ends(self) -> None:
        self.assertEqual(evaluate(self.NOISY, 1000)["never_ended"], 1.0)
        self.assertEqual(evaluate(self.NOISY, 1000, threshold_db=-32.0), evaluate(self.QUIET, 1000))

    def test_endpoint_waits_for_speech_first(self) -> None:
        self.assertIsNone(endpoint([-60.0] * 100, 300))
        self.assertEqual(endpoint([-20.0] * 5 + [-60.0] * 20, 300), 20)



class TestSayAmount(unittest.TestCase):
    def test_amounts_read_the_way_the_floor_says_them(self) -> None:
        self.assertEqual(say_taka(125_000), "one lakh twenty-five thousand taka")
        self.assertEqual(say_taka(125_000, "international"), "one hundred twenty-five thousand taka")
        self.assertEqual(say_taka(13_338), "thirteen thousand three hundred thirty-eight taka")
        self.assertEqual(say_taka(12_345_678), "one crore twenty-three lakh forty-five thousand six hundred seventy-eight taka")
        self.assertEqual(say_taka(0), "zero taka")


if __name__ == "__main__":
    unittest.main()
