from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.coverage import candidate_glossary  # noqa: E402
from ch03.ingest import connect, ingest  # noqa: E402
from ch04.benchmark import build_searcher  # noqa: E402
from ch04.search import Doc  # noqa: E402
from ch06.rag import RAG  # noqa: E402
from ch07.evaluate import build_rag, run  # noqa: E402
from ch13.events import CORPUS_DIR, Broker  # noqa: E402
from solutions.s00_top_k import sample_k  # noqa: E402
from solutions.sb00_bounds import validate_with_bounds  # noqa: E402
from solutions.sb01_total_timeout import BudgetedClient  # noqa: E402
from solutions.sb02_collection_rate import COLLECTION_RATE  # noqa: E402
from solutions.sb05_city import unpaid_in  # noqa: E402
from solutions.sb06_bilingual_refusal import REFUSAL_BN, refusal_for  # noqa: E402
from solutions.sb07_latency_gate import latency_gate, report_line  # noqa: E402
from solutions.sb08_rarity import RarityGraph  # noqa: E402
from solutions.sb09_embedding_cache import CachedEmbedder  # noqa: E402
from solutions.sb11_copy_text import copied_without_source  # noqa: E402
from solutions.sb13_thin_events import ThinConsumer  # noqa: E402
from solutions.sb14_golden_gauges import golden_gauges  # noqa: E402
from solutions.sb15_undo import UNDO_SECONDS, UndoableRequests  # noqa: E402
from solutions.s01_token_limit import binding_limit, minutes_for  # noqa: E402
from solutions.s02_number_parity import parity, refund_pair  # noqa: E402
from solutions.s03_deletion_guard import MassDeletion, guarded_ingest  # noqa: E402
from solutions.s04_weighted_rrf import held_out, sweep  # noqa: E402
from solutions.s04b_phrases import search_with_phrases  # noqa: E402
from solutions.s05_relative_periods import relative_period  # noqa: E402
from solutions.s06_term_check import check_terms, golden_refusals  # noqa: E402
from solutions.s07_weighted_accuracy import weighted_fact_accuracy  # noqa: E402
from solutions.s08_diversity import compare  # noqa: E402
from solutions.s09_potential_hits import potential  # noqa: E402
from solutions.s10_canary_cache import leaks_through_cache  # noqa: E402
from solutions.s11_table import render_table, validate_table  # noqa: E402
from solutions.s12_read_back import read_back  # noqa: E402
from solutions.s13_shrinkage import CarefulConsumer  # noqa: E402
from solutions.s14_shared_bucket import hammer  # noqa: E402
from solutions.s15_vat_tool import disagreements, open_sales, vat_amount  # noqa: E402

BASE = build_searcher()
LOGITS = {"30": 3.0, "14": 2.0, "45": 1.0, "zero": -1.0}


class TestFoundations(unittest.TestCase):
    def test_s00_top_k_one_is_greedy(self) -> None:
        self.assertEqual({sample_k(LOGITS, 1.0, 1.0, 1, s) for s in range(30)}, {"30"})
        self.assertGreater(len({sample_k(LOGITS, 1.0, 1.0, None, s) for s in range(30)}), 1)

    def test_s01_tokens_bind_before_requests(self) -> None:
        self.assertEqual(binding_limit(2_000, 60, 100_000), ("tokens per minute", 50))
        self.assertEqual(binding_limit(500, 60, 100_000), ("requests per minute", 60))
        self.assertEqual(minutes_for(200, 2_000, 60, 100_000), 4)

    def test_s02_translations_agree_and_a_changed_digit_is_caught(self) -> None:
        en, bn = refund_pair()
        self.assertEqual(parity(en, bn), {"only_in_english": [], "only_in_bangla": []})
        self.assertEqual(parity(en, bn.replace("৩০", "৪৫")), {"only_in_english": ["30"], "only_in_bangla": ["45"]})


class TestData(unittest.TestCase):
    def test_s03_an_empty_source_is_refused_and_the_index_kept(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        corpus, empty = tmp / "corpus", tmp / "empty"
        shutil.copytree(CORPUS_DIR, corpus)
        empty.mkdir()
        db = connect(tmp / "index.db")
        ingest(corpus, db)
        before = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        with self.assertRaises(MassDeletion):
            guarded_ingest(empty, db)
        self.assertEqual(db.execute("SELECT count(*) FROM chunks").fetchone()[0], before)
        (corpus / "late-payment.md").unlink()                      # one document of many: allowed
        self.assertEqual(guarded_ingest(corpus, db).deleted, ["late-payment"])

    def test_s04_the_tuned_weight_does_not_survive_held_out_questions(self) -> None:
        self.assertEqual(sweep()[1.0], 0.921)
        self.assertEqual(max(sweep().values()), 0.936)
        h = held_out()
        self.assertEqual(h["test_mrr_at_that_weight"], h["test_mrr_at_1.0"])

    def test_s05_relative_periods(self) -> None:
        self.assertEqual(relative_period("Revenue last month?", date(2026, 8, 1)), ("2026-07-01", "2026-07-31"))
        self.assertEqual(relative_period("গত মাসে আয় কত?", date(2026, 1, 15)), ("2025-12-01", "2025-12-31"))
        self.assertEqual(relative_period("revenue this quarter", date(2026, 8, 20)), ("2026-07-01", "2026-08-20"))
        self.assertIsNone(relative_period("revenue", date(2026, 8, 1)))


class TestContext(unittest.TestCase):
    def test_s06_a_concept_must_be_in_the_cited_passage(self) -> None:
        text = "An annual plan may be refunded within 30 days of purchase."
        src = {"refund-policy#2": Doc("refund-policy#2", "refund-policy", "support", "en", "T", "", text, text.lower())}
        self.assertEqual(check_terms("Refunds to bKash take 30 days. [refund-policy#2]", src, candidate_glossary()),
                         ["'mobile wallet' is not in the cited passage"])
        self.assertEqual(golden_refusals(RAG(BASE)), [])            # quoted answers pass by construction

    def test_s07_weighting_by_traffic(self) -> None:
        w = weighted_fact_accuracy(run(build_rag()))
        self.assertEqual((w["plain"], w["weighted"]), (0.897, 0.906))
        self.assertEqual(w["per_topic"]["vat-circular"], 0.75)

    def test_s08_diversity_alone_does_not_complete_multi_hop(self) -> None:
        self.assertEqual(compare(RAG(BASE)), {"plain_complete": 0.5, "diverse_complete": 0.5, "diverse_coverage": 0.75})

    def test_s09_potential_hits(self) -> None:
        self.assertEqual(potential(), {"later_questions": 12, "same_answer": 6, "exact_hits": 1,
                                       "guarded_semantic_hits": 4, "guarded_semantic_wrong": 0})

    def test_s10_workspace_keys_leak_through_the_cache(self) -> None:
        self.assertEqual(len(leaks_through_cache(BASE, key_by_audience=False)), 4)
        self.assertEqual(leaks_through_cache(BASE, key_by_audience=True), [])


class TestInterfacesAndOperations(unittest.TestCase):
    def test_s11_table_limits_and_escaping(self) -> None:
        ok = {"type": "table", "columns": ["Wallet", "Days"], "rows": [["bKash", "3"], ["card", "10"]]}
        self.assertEqual(validate_table(ok), [])
        too_long = dict(ok, rows=[["x", "1"]] * 7)
        self.assertIn("at most 6 rows", validate_table(too_long)[0])
        self.assertIn("&lt;b&gt;", render_table(dict(ok, rows=[["<b>", "1"]])))

    def test_s12_read_back(self) -> None:
        self.assertEqual(read_back("What does code VAT-7B mean?"), "For code V A T 7 B:")
        self.assertEqual(read_back("Refund INV-00102 for 15,000 taka"),
                         "For invoice 0 0 1 0 2 and 15,000 taka:")
        self.assertIsNone(read_back("How long is the refund window?"))

    def test_s13_a_shrinking_update_waits_unless_marked_as_a_rewrite(self) -> None:
        front = (CORPUS_DIR / "late-payment.md").read_text(encoding="utf-8").split("\n---\n")[0] + "\n---\n"
        broker = Broker()
        for i, v in enumerate((2, 3)):
            broker.publish({"event_id": f"x{i}", "doc_id": "late-payment", "version": v, "rewrite": v == 3,
                            "body": front.replace("version: 1", f"version: {v}") + "Late fee is now 5%."})
        c = CarefulConsumer()
        self.assertEqual(c.poll(broker), ["dead letter", "updated"])
        self.assertIn("256 to 19 characters", c.dead[0].error)

    def test_s14_two_instances_share_one_budget(self) -> None:
        self.assertEqual(hammer(), 10)

    def test_s15_vat_tool_agrees_with_every_invoice(self) -> None:
        self.assertEqual(disagreements(), [])
        self.assertEqual(vat_amount(open_sales(), "INV-00102")["vat_bdt"], 2250)



class TestSecondSolutions(unittest.TestCase):
    def test_sb00_bounds_after_types(self) -> None:
        schema = {"type": "object", "required": ["days"],
                  "properties": {"days": {"type": "integer", "minimum": 0, "maximum": 365}}}
        self.assertEqual(validate_with_bounds({"days": -3}, schema), ["$.days: -3 is below the minimum 0"])
        self.assertEqual(validate_with_bounds({"days": "x"}, schema), ["$.days: expected integer, got str"])
        self.assertEqual(validate_with_bounds({"days": 30}, schema), [])

    def test_sb01_the_budget_stops_retries(self) -> None:
        from ch01.client import ClientConfig, ModelError
        from ch01.fake_server import FakeServer
        with FakeServer() as srv:
            srv.script = [("slow", 1.0)] * 3
            c = BudgetedClient(ClientConfig(base_url=srv.url + "/v1", model="m", timeout_s=0.2, max_attempts=3),
                               sleep=lambda s: None, total_timeout_s=0.5)
            with self.assertRaises(ModelError) as ctx:
                c.chat([{"role": "user", "content": "q"}])
            self.assertEqual(len(srv.requests), 2)
        self.assertIn("0.5s budget", str(ctx.exception))

    def test_sb02_collection_rate_for_july(self) -> None:
        db = open_sales()
        self.assertEqual(db.execute(COLLECTION_RATE.sql, {"start": "2026-07-01", "end": "2026-07-31"}).fetchone()[0],
                         0.969)

    def test_sb05_city_names_in_three_registers(self) -> None:
        db = open_sales()
        self.assertEqual(unpaid_in(db, "How much is unpaid in Dhaka?"), ("Dhaka", 1725))
        self.assertEqual(unpaid_in(db, "\u09a2\u09be\u0995\u09be\u09df \u0995\u09a4 \u09ac\u09be\u0995\u09bf?"),
                         ("Dhaka", 1725))                      # with a case ending attached
        self.assertEqual(unpaid_in(db, "unpaid in ctg?"), ("Chattogram", 5175))
        self.assertIsNone(unpaid_in(db, "unpaid total?"))

    def test_sb06_refusal_follows_the_script(self) -> None:
        self.assertEqual(refusal_for("\u09ac\u09be\u09b0\u09cd\u09b7\u09bf\u0995 \u099b\u09c1\u099f\u09bf?"),
                         REFUSAL_BN)
        self.assertTrue(refusal_for("barshik chuti koto din?").startswith("I could not find"))

    def test_sb08_rarity_reorders_m5_and_breaks_nothing(self) -> None:
        from ch08.graph import Graph, evaluate, graph_retrieve
        rag = RAG(BASE)
        visible = {d.doc_id for d in rag.searcher.docs if d.workspace == "support"}
        rarity = RarityGraph.from_graph(Graph.load(visible))
        self.assertEqual(evaluate(rag, graph=rarity)["graph_complete"], 1.0)
        m5 = "If we correct an invoice with a credit note, does VAT have to show on it?"
        self.assertEqual([d.doc_id for d in graph_retrieve(rag, rarity, m5, "support")],
                         ["invoice-numbering", "vat-circular", "late-payment"])

    def test_sb11_every_copied_answer_carries_a_source(self) -> None:
        import json
        items = json.loads((Path(__file__).resolve().parents[1] / "shared" / "golden.json").read_text())["items"]
        self.assertEqual(copied_without_source(RAG(BASE), items), [])

    def test_sb13_thin_events_apply_the_latest_whatever_the_order(self) -> None:
        from ch13.events import CORRECTION, DocumentStore, vat_circular
        store = DocumentStore()
        store.save("vat-circular", 2, vat_circular(2, CORRECTION))
        store.save("vat-circular", 3, vat_circular(3, CORRECTION + " Typo fixed."))
        c, broker = ThinConsumer(store), Broker()
        broker.publish({"event_id": "t3", "doc_id": "vat-circular", "version": 3})
        broker.publish({"event_id": "t2", "doc_id": "vat-circular", "version": 2})
        self.assertEqual(c.poll(broker), ["applied version 3", "applied version 3"])
        self.assertIn("Typo fixed", c.text_of("vat-circular"))

    def test_sb15_undo_inside_the_window_only(self) -> None:
        r = UndoableRequests()
        r.create("INV-00102", 13338, "k1", "sabbir", now=0)
        self.assertEqual(r.cancel("k1", "sabbir", now=UNDO_SECONDS - 1)["status"], "cancelled")
        r.create("INV-00102", 13338, "k1", "sabbir", now=700)            # same key: still cancelled
        self.assertEqual(r.created["k1"]["status"], "cancelled")
        r.create("INV-00103", 1500, "k2", "sabbir", now=0)
        self.assertIn("error", r.cancel("k2", "sabbir", now=UNDO_SECONDS + 1))
        self.assertEqual(r.release(now=UNDO_SECONDS + 1), ["k2"])


    def test_sb09_unchanged_corpus_embeds_nothing_new_model_everything(self) -> None:
        from ch04.search import VectorIndex, ngram_embedder
        cache = CachedEmbedder(ngram_embedder(), "ngram-512@v1")
        VectorIndex(BASE.docs, cache)
        first = cache.computed
        VectorIndex(BASE.docs, cache)
        self.assertEqual((first, cache.computed), (31, 31))
        upgraded = CachedEmbedder(ngram_embedder(), "ngram-512@v2", store=cache.store)
        VectorIndex(BASE.docs, upgraded)
        self.assertEqual(upgraded.computed, 31)

    def test_sb14_gauges_with_register_labels(self) -> None:
        text = golden_gauges({"fact_accuracy": 0.897, "fact_accuracy[bn]": 1.0}, True, 1_790_000_000)
        self.assertIn('policydesk_golden_score{metric="fact_accuracy",register="bn"} 1.0', text)
        self.assertIn("policydesk_golden_gate_passed 1", text)


    def test_sb07_latency_gate(self) -> None:
        base = report_line([900, 1000, 1100], [0.001, 0.001, None])
        self.assertEqual(base, {"median_ms": 1000, "cost_usd": 0.002, "calls_with_unknown_cost": 1})
        self.assertEqual(latency_gate(report_line([1100, 1150, 1300], []), base), [])
        self.assertEqual(latency_gate(report_line([1200, 1250, 1400], []), base),
                         ["median latency 1250 ms is above 1200 ms (baseline 1000 ms + 20%)"])


    def test_s04b_quoted_phrases_rank_the_exact_passage_first(self) -> None:
        from ch04.benchmark import answerable_items
        for it in answerable_items():                   # no golden question quotes a phrase
            self.assertEqual([d.doc_id for d in search_with_phrases(BASE, it["question"], it["workspace"])],
                             [d.doc_id for d in BASE.search(it["question"], it["workspace"], "hybrid", 5)])
        top = search_with_phrases(BASE, '"original payment method" bank', "support", 3)[0]
        self.assertEqual(top.chunk_id, "refund-policy#3")


if __name__ == "__main__":
    unittest.main()
