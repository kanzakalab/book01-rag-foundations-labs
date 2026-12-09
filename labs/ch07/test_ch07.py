from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch07.confidence import bootstrap_ci, facts, flips_needed, half_width, sign_test  # noqa: E402
from ch07.evaluate import (build_rag, compare, gate, has_fact, main, ndcg_at_k, precision_at_k,  # noqa: E402
                           reciprocal_rank, recall_at_k, run, summarize)
from ch07.judge import report as judge_report  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_retrieval_metrics_on_a_known_ranking(self) -> None:
        ranked, rel = ["late-payment", "refund-policy", "vat-circular"], {"refund-policy"}
        self.assertEqual(recall_at_k(ranked, rel, 1), 0.0)
        self.assertEqual(recall_at_k(ranked, rel, 3), 1.0)
        self.assertAlmostEqual(precision_at_k(ranked, rel, 3), 1 / 3)
        self.assertEqual(reciprocal_rank(ranked, rel), 0.5)
        self.assertAlmostEqual(ndcg_at_k(ranked, rel, 3), 1 / 1.5849625, places=4)
        self.assertEqual(ndcg_at_k(["refund-policy"], rel, 3), 1.0)

    def test_facts_compare_on_search_keys_and_respect_forbidden(self) -> None:
        self.assertTrue(has_fact("৩০ দিনের মধ্যে ফেরত", ["30"]))
        self.assertFalse(has_fact("30 days, or 14 days under the old rule", ["30"], ["14 days"]))


class TestConfigurations(unittest.TestCase):
    BASE = run(build_rag("baseline"))
    SB = summarize(BASE)

    def test_baseline_floors(self) -> None:
        self.assertEqual(self.SB["faithfulness"], 1.0)
        self.assertEqual(self.SB["refusal_recall"], 1.0)
        self.assertGreaterEqual(self.SB["fact_accuracy"], 0.85)
        for lang in ("en", "bn", "banglish"):
            self.assertIn(f"fact_accuracy[{lang}]", self.SB)

    def test_indexing_withdrawn_versions_is_caught(self) -> None:
        rows = run(build_rag("all-versions"))
        self.assertIn("q31", compare(self.BASE, rows)["broke"])
        self.assertTrue(any("fact_accuracy" in f for f in gate(summarize(rows), self.SB)))
        self.assertLess(summarize(rows)["ndcg@3"], self.SB["ndcg@3"])

    def test_noise_sized_change_passes_the_gate_but_is_listed(self) -> None:
        rows = run(build_rag("fixed"))
        self.assertEqual(gate(summarize(rows), self.SB), [])
        self.assertEqual(compare(self.BASE, rows)["broke"], ["q16"])

    def test_cli_gate_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            better = dict(self.SB, fact_accuracy=1.0)
            path = Path(tmp) / "baseline.json"
            path.write_text(json.dumps(better))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--gate", str(path)]), 1)
                path.write_text(json.dumps(self.SB))
                self.assertEqual(main(["--gate", str(path)]), 0)



class TestConfidence(unittest.TestCase):
    def test_thirty_nine_questions_give_a_wide_interval(self) -> None:
        values = facts(run(build_rag("baseline")))
        self.assertEqual(len(values), 39)
        self.assertEqual(bootstrap_ci(values), (0.769, 0.974))

    def test_sign_test_on_the_configuration_flips(self) -> None:
        self.assertEqual(sign_test(0, 1), 1.0)
        self.assertEqual(sign_test(0, 4), 0.125)
        self.assertEqual(sign_test(3, 3), 1.0)
        self.assertEqual(flips_needed(), 6)

    def test_more_questions_narrow_the_interval(self) -> None:
        self.assertEqual(half_width(0.9, 39), 0.094)
        self.assertEqual(half_width(0.9, 400), 0.029)



class TestJudge(unittest.TestCase):
    def test_kappa_sees_what_raw_agreement_hides(self) -> None:
        r = judge_report()
        self.assertEqual(r["model judge"]["all"], (0.85, 0.571))
        self.assertEqual(r["model judge"]["Bangla"], (0.7, 0.211))
        self.assertEqual(r["always says faithful"]["Bangla"], (0.7, 0.0))


if __name__ == "__main__":
    unittest.main()
