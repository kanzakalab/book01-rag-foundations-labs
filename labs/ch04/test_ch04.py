from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Glossary, load as load_glossary  # noqa: E402
from ch04.benchmark import build_searcher, report  # noqa: E402
from ch04.ivf import drift, filtered_shortfall, recall_table  # noqa: E402
from ch04.search import BM25, Doc, ngram_embedder, rrf, tokens  # noqa: E402


def doc(i: int, text: str, ws: str = "support") -> Doc:
    return Doc(f"d{i}#0", f"d{i}", ws, "en", f"Doc {i}", "", text, text.lower())


class TestTokens(unittest.TestCase):
    def test_bangla_words_survive_tokenizing(self) -> None:
        self.assertEqual(tokens("রিফান্ড কবে পাব?"), ["রিফান্ড", "কবে", "পাব"])
        self.assertEqual(tokens("VAT-7B, ৩০ দিন"), ["vat", "7b", "30", "দিন"])


class TestBM25(unittest.TestCase):
    def test_rare_terms_weigh_more(self) -> None:
        docs = [doc(0, "refund refund policy"), doc(1, "refund within 30 days for annual plans"),
                doc(2, "refund for monthly plans")]
        s = BM25(docs).scores("annual refund")
        self.assertEqual(max(range(3), key=s.__getitem__), 1)   # "annual" is rare; "refund" is everywhere

    def test_exact_code_wins_on_keywords(self) -> None:
        s = build_searcher()
        self.assertEqual(s.search("VAT-0X", "support", "bm25", 1)[0].doc_id, "vat-circular")


class TestVector(unittest.TestCase):
    def test_spelling_variants_land_close(self) -> None:
        e = ngram_embedder()
        a, b, c = e(["refunded within thirty days", "refund within thirty days", "office leave policy"])
        cos = lambda x, y: sum(p * q for p, q in zip(x, y))  # noqa: E731
        self.assertGreater(cos(a, b), cos(a, c))


class TestFusion(unittest.TestCase):
    def test_rrf_rewards_agreement(self) -> None:
        fused = rrf([[5, 1, 2], [1, 7, 2]])
        self.assertEqual(fused[0], 1)        # second and first beats first and absent
        self.assertIn(7, fused)              # one ranking alone is enough to appear

    def test_rrf_needs_no_score_scaling(self) -> None:
        self.assertEqual(rrf([[3, 1]]), [3, 1])


class TestWorkspaceIsolation(unittest.TestCase):
    S = build_searcher()

    def test_support_never_sees_hr_even_when_it_matches_best(self) -> None:
        q = "expense refunds receipts salary account"
        for method in ("bm25", "vector", "hybrid"):
            got = {d.workspace for d in self.S.search(q, "support", method, 10)}
            self.assertEqual(got, {"support"}, method)
        self.assertEqual(self.S.search(q, "hr", "hybrid", 1)[0].doc_id, "hr-expense-policy")

    def test_unknown_workspace_sees_nothing(self) -> None:
        self.assertEqual(self.S.search("refund", "sales", "hybrid", 5), [])


class TestBenchmark(unittest.TestCase):
    R = report()

    def test_glossary_expansion_helps_keyword_search(self) -> None:
        self.assertGreater(self.R["bm25+glossary"]["recall@1"], self.R["bm25"]["recall@1"])

    def test_hybrid_is_never_worse_than_its_weaker_half(self) -> None:
        self.assertGreaterEqual(self.R["hybrid"]["mrr"], self.R["vector"]["mrr"])

    def test_quality_bar(self) -> None:
        self.assertGreaterEqual(self.R["hybrid+glossary"]["recall@3"], 0.9)


class TestSchema(unittest.TestCase):
    def test_pgvector_schema_enforces_rls(self) -> None:
        sql = (Path(__file__).parent / "pgvector.sql").read_text(encoding="utf-8")
        for needle in ("ENABLE ROW LEVEL SECURITY", "FORCE ROW LEVEL SECURITY", "NOBYPASSRLS", "USING hnsw"):
            self.assertIn(needle, sql)


class TestIVF(unittest.TestCase):
    def test_more_probes_buy_recall_with_work(self) -> None:
        rows = {p: (r, s) for p, r, s in recall_table()}
        self.assertEqual(rows[1], (0.624, 0.052))
        self.assertEqual(rows[4], (0.944, 0.202))
        self.assertEqual(rows[20], (1.0, 1.0))                # every list probed: exact search
        recalls = [r for r, _ in rows.values()]
        self.assertEqual(recalls, sorted(recalls))

    def test_inserting_new_topics_without_rebuilding_loses_recall(self) -> None:
        d = drift()
        self.assertEqual(d["inserted"][0], 0.814)
        self.assertEqual(d["rebuilt"][0], 0.918)

    def test_filtering_after_search_starves_the_results(self) -> None:
        self.assertAlmostEqual(filtered_shortfall(), 2.1, places=1)
        self.assertEqual(filtered_shortfall(prefilter=True), 10.0)


if __name__ == "__main__":
    unittest.main()
