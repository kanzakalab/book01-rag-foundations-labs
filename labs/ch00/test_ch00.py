from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.attention import attend, pair_count, weight_on_right  # noqa: E402
from ch00.bpe import BPETokenizer  # noqa: E402
from ch00.budget import demo as budget_demo  # noqa: E402
from ch00.model_fit import EIGHT_B, THREE_B, fits, kv_cache_gb, needs_gb, weights_gb  # noqa: E402
from ch00.sampling import cosine, sample, softmax, top_p  # noqa: E402
from ch00.schema import parse_model_output  # noqa: E402
from ch00.token_cost import PROMPTS, build_tokenizers, report  # noqa: E402


class TestTokenizer(unittest.TestCase):
    def test_bytes_only_counts_utf8_bytes(self) -> None:
        tok = BPETokenizer([])
        self.assertEqual(tok.count("ab"), 2)
        self.assertEqual(tok.count("ফ"), 3)  # one Bangla letter is three UTF-8 bytes

    def test_training_learns_merges_and_round_trips_counts(self) -> None:
        tok = BPETokenizer.train("refund refund refund policy policy", 20)
        self.assertGreater(len(tok.merges), 0)
        self.assertLess(tok.count("refund policy"), len("refund policy".encode()))

    def test_english_trained_tokenizer_charges_bangla_more(self) -> None:
        tok = build_tokenizers()["trained on English"]
        en, bn = tok.count(PROMPTS["English"]), tok.count(PROMPTS["Bangla"])
        self.assertGreater(bn, 3 * en)

    def test_adding_bangla_to_training_narrows_the_gap(self) -> None:
        toks = build_tokenizers()
        bn = PROMPTS["Bangla"]
        self.assertLess(toks["trained on English + Bangla"].count(bn), toks["trained on English"].count(bn))

    def test_report_has_nine_rows(self) -> None:
        self.assertEqual(len(report()), 9)


class TestSampling(unittest.TestCase):
    LOGITS = {"30": 3.0, "14": 2.0, "45": 1.0, "zero": -1.0}

    def test_temperature_zero_is_greedy(self) -> None:
        self.assertEqual(softmax(self.LOGITS, 0)["30"], 1.0)

    def test_higher_temperature_flattens(self) -> None:
        self.assertLess(softmax(self.LOGITS, 2.0)["30"], softmax(self.LOGITS, 0.5)["30"])

    def test_top_p_drops_the_tail(self) -> None:
        kept = top_p(softmax(self.LOGITS), 0.9)
        self.assertNotIn("zero", kept)
        self.assertAlmostEqual(sum(kept.values()), 1.0)

    def test_same_seed_same_answer(self) -> None:
        a = [sample(self.LOGITS, 1.0, 1.0, seed=s) for s in range(20)]
        b = [sample(self.LOGITS, 1.0, 1.0, seed=s) for s in range(20)]
        self.assertEqual(a, b)
        self.assertGreater(len(set(a)), 1)

    def test_cosine(self) -> None:
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)


class TestSchema(unittest.TestCase):
    SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "days"],
              "properties": {"answer": {"type": "string"}, "days": {"type": "integer"},
                             "lang": {"type": "string", "enum": ["en", "bn"]}}}

    def test_valid_output(self) -> None:
        value, errors = parse_model_output('{"answer": "Within 30 days.", "days": 30}', self.SCHEMA)
        self.assertEqual(errors, [])
        self.assertEqual(value["days"], 30)

    def test_broken_json_is_an_error_not_an_exception(self) -> None:
        value, errors = parse_model_output('{"answer": "30 days",', self.SCHEMA)
        self.assertIsNone(value)
        self.assertIn("not valid JSON", errors[0])

    def test_wrong_type_missing_and_extra_fields(self) -> None:
        _, errors = parse_model_output('{"days": "30", "lang": "fr", "note": 1}', self.SCHEMA)
        text = " ".join(errors)
        self.assertIn("missing required field 'answer'", text)
        self.assertIn("expected integer", text)
        self.assertIn("unexpected field 'note'", text)
        self.assertIn("is not one of", text)


class TestAttention(unittest.TestCase):
    def test_weights_sum_to_one(self) -> None:
        self.assertAlmostEqual(sum(attend([1, 0], [[1, 0], [0, 1], [1, 1]])), 1.0)

    def test_distractors_dilute_and_lookalikes_dilute_more(self) -> None:
        self.assertEqual(weight_on_right(), 1.0)
        self.assertAlmostEqual(weight_on_right(unrelated=20), 0.169, places=3)
        self.assertAlmostEqual(weight_on_right(lookalikes=20), 0.058, places=3)
        self.assertLess(weight_on_right(lookalikes=5), weight_on_right(unrelated=5))

    def test_attention_work_grows_with_the_square(self) -> None:
        self.assertEqual(pair_count(50_000) // pair_count(2_000), 625)


class TestModelFit(unittest.TestCase):
    def test_weights_scale_with_bits(self) -> None:
        self.assertEqual(weights_gb(EIGHT_B, 16), 16.0)
        self.assertEqual(weights_gb(EIGHT_B, 4), 4.0)

    def test_kv_cache_grows_with_context(self) -> None:
        self.assertAlmostEqual(kv_cache_gb(EIGHT_B, 8_192), 1.07, places=2)
        self.assertAlmostEqual(kv_cache_gb(EIGHT_B, 32_768) / kv_cache_gb(EIGHT_B, 8_192), 4.0)

    def test_laptop_tiers(self) -> None:
        self.assertTrue(fits(THREE_B, 4, 4_096, free_gb=5))       # 8 GB laptop
        self.assertFalse(fits(EIGHT_B, 4, 4_096, free_gb=5))
        self.assertTrue(fits(EIGHT_B, 4, 4_096, free_gb=9))       # 16 GB laptop
        self.assertFalse(fits(EIGHT_B, 4, 32_768, free_gb=9))
        self.assertEqual(needs_gb(EIGHT_B, 16, 4_096), 19.8)



class TestBudget(unittest.TestCase):
    def test_skipping_a_passage_that_misfits_drops_the_best_one(self) -> None:
        d = budget_demo()
        self.assertEqual(d["English, stop at first misfit"][0], [0, 1, 2, 3])
        self.assertEqual(d["Bangla, skip what misfits"][0], [1, 2, 3, 4])    # the refund rule is gone
        self.assertEqual(d["Bangla, stop at first misfit"][0], [])           # say so instead


if __name__ == "__main__":
    unittest.main()
