from __future__ import annotations

import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.benchmark import build_searcher  # noqa: E402
from ch06.rag import RAG  # noqa: E402
from ch11.amounts import taka  # noqa: E402
from ch11.feedback import Feedback, review_queue, simulated_week, validate, wilson_lower  # noqa: E402
from ch11.genui import parse_sse, render_html, spec_from_answer, stream_answer, validate_spec  # noqa: E402

RAG_ = RAG(build_searcher())


def answer_spec(question: str) -> tuple[dict, set[str]]:
    a = RAG_.ask(question, "support")
    docs = [d for d, _ in RAG_.retrieve(a.query, "support")[:3]]
    return spec_from_answer(a, docs), {d.chunk_id for d in docs}


EN, EN_IDS = answer_spec("How long do I have to get a refund on an annual plan?")
BN, BN_IDS = answer_spec("বার্ষিক প্ল্যানের ফেরত কত দিনের মধ্যে চাইতে হয়?")


class TestSpec(unittest.TestCase):
    def test_answer_becomes_a_valid_spec_with_only_cited_sources(self) -> None:
        self.assertEqual(validate_spec(EN, EN_IDS), [])
        self.assertEqual([i["id"] for i in EN["blocks"][1]["items"]], ["refund-policy#2"])

    def test_refusal_is_its_own_component(self) -> None:
        spec, ids = answer_spec("বার্ষিক ছুটি কত দিন?")
        self.assertEqual([b["type"] for b in spec["blocks"]], ["refusal"])

    def test_unknown_components_extra_fields_and_foreign_citations_are_rejected(self) -> None:
        bad = {"blocks": [{"type": "html", "html": "<b>30 days</b>"},
                          {"type": "notice", "tone": "info", "text": "x", "onclick": "steal()"},
                          {"type": "answer", "sentences": [{"text": "30 days.", "cites": ["hr-expense-policy#0"]}]}]}
        errors = validate_spec(bad, EN_IDS)
        self.assertEqual(len(errors), 3)

    def test_rendering_escapes_text(self) -> None:
        spec = {"blocks": [{"type": "notice", "tone": "info", "text": "<script>alert(1)</script>"}]}
        self.assertIn("&lt;script&gt;", render_html(spec))

    def test_bangla_text_is_marked_for_a_bangla_font(self) -> None:
        self.assertIn('<p lang="bn">', render_html(BN))
        self.assertNotIn('lang="bn"', render_html(EN).split("<ol")[0])


class TestStream(unittest.TestCase):
    def test_resume_after_a_dropped_connection_loses_nothing(self) -> None:
        stream = stream_answer(EN)
        seen = parse_sse("".join(stream.events[:5]))              # connection drops after five events
        rest = parse_sse(stream.replay(last_event_id=seen[-1][0]))
        self.assertEqual(seen + rest, parse_sse(stream.replay()))
        self.assertEqual(rest[-1][1], "done")

    def test_framing_by_character_costs_five_times_the_bytes_in_bangla(self) -> None:
        per_char = len("".join(stream_answer(BN, 1, words=False).events).encode())
        per_8_words = len("".join(stream_answer(BN, 8).events).encode())
        self.assertGreater(per_char, 5 * per_8_words)



class TestFeedback(unittest.TestCase):
    def test_a_thumbs_down_needs_a_known_reason(self) -> None:
        down = Feedback("a1", False, None, ("vat-circular",), "t@v2", "c-41")
        self.assertTrue(validate(down))
        self.assertEqual(validate(Feedback("a1", False, "out of date", ("vat-circular",), "t@v2", "c-41")), [])
        self.assertTrue(validate(Feedback("a1", True, "wrong fact", ("vat-circular",), "t@v2", "c-41")))

    def test_two_votes_do_not_outrank_sixty(self) -> None:
        queue = review_queue(simulated_week())
        self.assertEqual([doc for doc, *_ in queue][:2], ["vat-circular", "data-retention"])
        self.assertEqual(queue[0][4], "out of date")

    def test_wilson_lower_bound(self) -> None:
        self.assertEqual(wilson_lower(1, 2), 0.095)
        self.assertEqual(wilson_lower(15, 60), 0.158)
        self.assertEqual(wilson_lower(0, 0), 0.0)



class TestAmounts(unittest.TestCase):
    def test_lakh_and_international_grouping(self) -> None:
        self.assertEqual(taka(100_000), "BDT 1,00,000")
        self.assertEqual(taka(12_345_678), "BDT 1,23,45,678")
        self.assertEqual(taka(12_345_678, "international"), "BDT 12,345,678")
        self.assertEqual(taka(-1_500), "BDT -1,500")

    def test_bangla_digits_and_one_rounding(self) -> None:
        self.assertEqual(taka(100_000, bangla=True), "৳১,০০,০০০")
        self.assertEqual(taka(Decimal("412.505"), decimals=2), "BDT 412.51")


if __name__ == "__main__":
    unittest.main()
