from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch06.rag import RAG  # noqa: E402
from ch08.extraction import PROPOSED, REVIEWED, edge_scores, unreviewed_graph  # noqa: E402
from ch08.graph import GRAPH, Edge, Graph, evaluate, graph_answer, graph_retrieve  # noqa: E402
from ch08.refresh import REVIEWED as REVIEWED_EDGES, after_review, edge_diff, payment_methods_v2  # noqa: E402

RAG_ = RAG(build_searcher())
SUPPORT = {d.doc_id for d in RAG_.searcher.docs if d.workspace == "support"}


class TestGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = Graph.load(SUPPORT)

    def test_entities_are_found_across_scripts_and_punctuation(self) -> None:
        self.assertEqual(self.graph.entities_in("bKash diye barshik plan, ferot chai."), ["annual plan", "refund", "bKash"])

    def test_path_explains_a_multi_hop_link(self) -> None:
        chain = self.graph.path("Rocket", "support lead")
        self.assertEqual([e.doc_id for e in chain], ["payment-methods", "refund-policy", "refund-policy"])

    def test_gaps_find_payment_methods_with_no_refund_rule(self) -> None:
        self.assertEqual(self.graph.gaps("payable by", "paid back via"),
                         {"annual plan": ["Rocket", "bank transfer"], "monthly plan": ["Rocket"]})

    def test_edges_from_documents_the_caller_cannot_see_are_dropped(self) -> None:
        everything = Graph.load(None)
        self.assertIn("hr-expense-policy", everything.documents_for(["refund"]))
        self.assertNotIn("hr-expense-policy", self.graph.documents_for(["refund"]))


class TestMultiHop(unittest.TestCase):
    def test_graph_finds_every_needed_document(self) -> None:
        scores = evaluate(RAG_)
        self.assertEqual(scores["plain_complete"], 0.5)
        self.assertEqual(scores["graph_complete"], 1.0)

    def test_answer_cites_both_documents(self) -> None:
        a = graph_answer(RAG_, Graph.load(SUPPORT), "A shop paid by Rocket and wants a refund. How long until the money arrives?", "support")
        self.assertFalse(a.refused)
        self.assertTrue({"refund-policy", "payment-methods"} <= {c.split("#")[0] for c in a.citations})

    def test_an_ambiguous_alias_breaks_a_single_hop_question(self) -> None:
        g = json.loads(GRAPH.read_text(encoding="utf-8"))
        g["entities"]["data deletion"].append("delete")
        loose = Graph(g["entities"], [Edge(*e) for e in g["edges"] if e[3] in SUPPORT])
        q = "Can I delete an invoice that was already issued?"
        self.assertIn("invoice-numbering", [d.doc_id for d in graph_retrieve(RAG_, Graph.load(SUPPORT), q, "support")])
        self.assertNotIn("invoice-numbering", [d.doc_id for d in graph_retrieve(RAG_, loose, q, "support")])



class TestExtractionReview(unittest.TestCase):
    def test_proposals_scored_against_the_reviewed_graph(self) -> None:
        self.assertEqual(edge_scores(PROPOSED, REVIEWED),
                         {"proposed": 24, "reviewed": 23, "accepted": 21, "precision": 0.875, "recall": 0.913})

    def test_a_wrong_edge_hides_a_real_gap(self) -> None:
        reviewed = Graph.load().gaps("payable by", "paid back via")
        unreviewed = unreviewed_graph().gaps("payable by", "paid back via")
        self.assertIn("bank transfer", reviewed["annual plan"])
        self.assertNotIn("bank transfer", unreviewed["annual plan"])

    def test_unreviewed_graph_breaks_a_multi_hop_question(self) -> None:
        rag = RAG(build_searcher())
        visible = {d.doc_id for d in rag.searcher.docs if d.workspace == "support"}
        self.assertEqual(evaluate(rag, graph=unreviewed_graph(visible))["graph_complete"], 0.833)
        m2 = graph_retrieve(rag, unreviewed_graph(visible), "A customer asked us to delete their data. "
                            "Does a person handle it, and what happens to their invoices?", "support")
        self.assertNotIn("data-retention", [d.doc_id for d in m2])



class TestRefresh(unittest.TestCase):
    def test_only_the_changed_edges_go_to_review(self) -> None:
        diff = edge_diff(REVIEWED_EDGES, payment_methods_v2(), "payment-methods")
        self.assertEqual({k: len(v) for k, v in diff.items()}, {"keep": 9, "review_added": 2, "confirm_removed": 0})

    def test_removed_edges_need_confirmation(self) -> None:
        without_rocket = [e for e in REVIEWED_EDGES if e.doc_id == "payment-methods" and e.target != "Rocket"]
        self.assertEqual(len(edge_diff(REVIEWED_EDGES, without_rocket, "payment-methods")["confirm_removed"]), 2)

    def test_the_new_wallet_appears_in_the_gap_report(self) -> None:
        self.assertIn("Upay", after_review().gaps("payable by", "paid back via")["annual plan"])


if __name__ == "__main__":
    unittest.main()
