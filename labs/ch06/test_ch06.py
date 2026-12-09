from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch04.search import Doc  # noqa: E402
from ch06.choose_k import recall_curve, smallest_k  # noqa: E402
from ch06.generate import SCENARIOS, CheckedGenerator, ScriptedChat, run_scenarios  # noqa: E402
from ch06.rag import RAG, Session, check_citations, forgettable, rerank, rewrite  # noqa: E402

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "shared" / "golden.json").read_text(encoding="utf-8"))
RAG_ = RAG(build_searcher())


def src(cid: str, text: str) -> Doc:
    return Doc(cid, cid.split("#")[0], "support", "en", "T", "", text, text.lower())


class TestCitationChecker(unittest.TestCase):
    SOURCES = {"refund-policy#2": src("refund-policy#2", "An annual plan may be refunded within 30 days of purchase.")}

    def test_grounded_sentence_passes(self) -> None:
        self.assertEqual(check_citations("Annual plans: within 30 days. [refund-policy#2]", self.SOURCES), [])

    def test_wrong_number_is_caught(self) -> None:
        problems = check_citations("Annual plans: within 45 days. [refund-policy#2]", self.SOURCES)
        self.assertIn("number 45 is not in the cited passage", problems)

    def test_uncited_sentence_is_caught(self) -> None:
        problems = check_citations("Refunds are generous. Within 30 days. [refund-policy#2]", self.SOURCES)
        self.assertTrue(any(p.startswith("no citation") for p in problems))

    def test_citation_to_a_passage_not_given_is_caught(self) -> None:
        problems = check_citations("Within 30 days. [late-payment#0]", self.SOURCES)
        self.assertTrue(any("not given" in p for p in problems))


class TestRewrite(unittest.TestCase):
    def test_follow_up_carries_the_topic_but_not_its_opposite(self) -> None:
        s = Session()
        RAG_.ask("How long do I have to get a refund on an annual plan?", "support", s)
        q = rewrite("And for monthly plans?", s, RAG_.glossary)
        self.assertIn("refund", q)
        self.assertNotIn("annual plan", q)

    def test_follow_up_answer_is_about_monthly_plans(self) -> None:
        s = Session()
        RAG_.ask("How long do I have to get a refund on an annual plan?", "support", s)
        self.assertIn("7 days", RAG_.ask("And for monthly plans?", "support", s).text)

    def test_session_forgets_personal_identifiers(self) -> None:
        s = Session()
        s.remember("Customer 01712345678 (rahim@example.com) wants a refund", RAG_.glossary)
        self.assertNotIn("01712345678", s.turns[0])
        self.assertNotIn("rahim@example.com", s.turns[0])
        self.assertEqual(forgettable("call +8801812345678"), "call [removed]")


class TestPipeline(unittest.TestCase):
    RESULTS = {it["id"]: (it, RAG_.ask(it["question"], it["workspace"])) for it in GOLDEN["items"]}

    def test_cited_documents_and_facts(self) -> None:
        answerable = [(it, a) for it, a in self.RESULTS.values() if not it.get("expect_refusal")]
        cited = sum(bool({c.split("#")[0] for c in a.citations} & set(it["expect_docs"])) for it, a in answerable)
        facts = sum(any(x in a.text for x in it["expect_answer"]) for it, a in answerable)
        self.assertGreaterEqual(cited / len(answerable), 0.9)
        self.assertGreaterEqual(facts / len(answerable), 0.85)

    def test_withdrawn_rule_is_never_quoted(self) -> None:
        _, a = self.RESULTS["q31"]
        self.assertIn("30", a.text)
        self.assertNotIn("14 days", a.text)

    def test_question_about_another_teams_documents_is_refused(self) -> None:
        _, a = self.RESULTS["q32"]
        self.assertTrue(a.refused)
        self.assertIn("১৮", RAG_.ask("বার্ষিক ছুটি কত দিন?", "hr").text)

    def test_reranking_does_not_lose_to_retrieval_order(self) -> None:
        def r1(use_rerank: bool) -> float:
            hits = 0
            items = [it for it in GOLDEN["items"] if it["expect_docs"]]
            for it in items:
                docs = RAG_.searcher.search(it["question"], "support", "hybrid", 8, RAG_.glossary.expand)
                top = rerank(it["question"], docs, RAG_.glossary)[0][0] if use_rerank else docs[0]
                hits += top.doc_id in it["expect_docs"]
            return hits / len(items)
        self.assertGreaterEqual(r1(True), r1(False))


class TestGenerateHook(unittest.TestCase):
    def test_hallucinated_number_from_a_model_is_refused(self) -> None:
        def bad_model(query, docs):
            return f"Annual plans can be refunded within 45 days. [{docs[0].chunk_id}]"
        rag = RAG(RAG_.searcher, RAG_.glossary, generate=bad_model)
        a = rag.ask("How long do I have to get a refund on an annual plan?", "support")
        self.assertTrue(a.refused)



class TestCheckedGeneration(unittest.TestCase):
    def test_each_model_behaviour_takes_the_expected_path(self) -> None:
        rows = {name: (path, calls, refused) for name, path, calls, refused in run_scenarios(RAG(build_searcher()))}
        self.assertEqual(rows["grounded"], ("model", 1, False))
        self.assertEqual(rows["wrong number, repaired"], ("repaired", 2, False))
        self.assertEqual(rows["cites a passage it was not given"], ("extractive", 2, False))
        self.assertEqual(rows["Bangla digits"], ("model", 1, False))
        self.assertEqual(rows["says it does not know"], ("extractive", 1, False))

    def test_the_checker_cannot_see_a_contradiction_without_numbers(self) -> None:
        # A known limit, pinned on purpose: Chapter 7 measures facts, not just citations.
        rows = {name: path for name, path, _, _ in run_scenarios(RAG(build_searcher()))}
        self.assertEqual(rows["contradicts, no number"], "model")

    def test_repair_prompt_names_the_problem_and_keeps_the_fence(self) -> None:
        chat = ScriptedChat(list(SCENARIOS["wrong number, repaired"]))
        docs = [d for d, _ in RAG_.retrieve("annual plan refund", "support")[:3]]
        CheckedGenerator(chat)("annual plan refund", docs)
        first, repair = chat.prompts
        self.assertIn("[refund-policy#2]", first[1]["content"])
        self.assertIn("number 45 is not in the cited passage", repair[-1]["content"])



class TestHowManyPassages(unittest.TestCase):
    def test_re_ranking_lets_three_passages_do_the_work_of_five(self) -> None:
        rows = recall_curve(RAG_)
        self.assertEqual(rows[2][1:3], (0.949, 0.974))         # k = 3: hybrid order, re-ranked
        self.assertEqual(smallest_k(rows, 0.97, 1), 5)
        self.assertEqual(smallest_k(rows, 0.97, 2), 3)
        self.assertEqual(smallest_k(rows, 1.0, 2), 6)


if __name__ == "__main__":
    unittest.main()
