from __future__ import annotations

import sqlite3
import sys
import unicodedata
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.bijoy import convert, looks_like_bijoy  # noqa: E402
from ch02.coverage import candidate_glossary, coverage, false_matches, questions  # noqa: E402
from ch02.glossary import Glossary, load  # noqa: E402
from ch02.lint import careless_edit, lint  # noqa: E402
from ch02.normalize import script_of, search_key, strip_punctuation  # noqa: E402
from ch02.semantic_layer import METRICS  # noqa: E402

SHARED = Path(__file__).resolve().parents[1] / "shared"
ZWJ, ZWNJ, NBSP = "\u200d", "\u200c", "\u00a0"

WORDS = ["বার্ষিক", "প্ল্যান", "ফেরত", "রিফান্ড", "কর্মদিবস", "ইনভয়েস", "নীতি", "মূসক",
         "বিকাশ", "নগদ", "বকেয়া", "আমাদের", "কোড", "ছাড়", "সাপোর্ট", "অনুমোদন", "মাসিক",
         "বাতিল", "হিসাব", "পরের"]


def variants(word: str) -> list[str]:
    """Five spellings of the same word that a reader cannot tell apart."""
    nfd = unicodedata.normalize("NFD", word)
    with_joiners = word[:2] + ZWJ + word[2:] if len(word) > 2 else word + ZWNJ
    padded = f"  {word}{NBSP}"
    precomposed = word.replace("য়", "য়")  # য় typed as one code point
    return [word, nfd, with_joiners, padded, precomposed]


class TestNormalizer(unittest.TestCase):
    def test_one_hundred_strings(self) -> None:
        cases = [(v, w) for w in WORDS for v in variants(w)]
        self.assertEqual(len(cases), 100)
        for variant, word in cases:
            with self.subTest(variant=variant.encode("unicode_escape")):
                self.assertEqual(search_key(variant), search_key(word))

    def test_digits_case_and_dari(self) -> None:
        self.assertEqual(search_key("৩০ দিন।"), "30 দিন.")
        self.assertEqual(search_key("VAT-7B"), "vat-7b")

    def test_old_khanda_ta_matches_new(self) -> None:
        self.assertEqual(search_key("উৎস"), search_key("উত্\u200dস"))

    def test_regex_w_would_split_bangla(self) -> None:
        import re
        self.assertEqual(re.findall(r"\w+", "রিফান্ড"), ["র", "ফ", "ন", "ড"])   # the trap
        self.assertEqual(strip_punctuation("রিফান্ড?").split(), ["রিফান্ড"])     # the fix

    def test_script_detection(self) -> None:
        self.assertEqual(script_of("ফেরত কত দিন?"), "bn")
        self.assertEqual(script_of("refund koto din?"), "latin")
        self.assertEqual(script_of("refund কত দিন"), "mixed")
        self.assertEqual(script_of("৩০"), "other")


class TestBijoy(unittest.TestCase):
    def test_lab_file(self) -> None:
        legacy = (SHARED / "corpus" / "discount-notice.bijoy.txt").read_text(encoding="utf-8")
        self.assertEqual(convert(legacy).splitlines(), ["আমাদের ছাড় নীতি", "১০% ছাড়"])

    def test_pre_base_vowels_and_o_kar(self) -> None:
        self.assertEqual(convert("Avwg evsjvq Mvb MvB"), "আমি বাংলায় গান গাই")
        self.assertEqual(convert("‡Kvb"), "কোন")
        self.assertEqual(convert("bxwZ"), "নীতি")

    def test_detects_legacy_text_but_not_english(self) -> None:
        self.assertTrue(looks_like_bijoy("Avgv‡`i Qvo bxwZ"))
        self.assertFalse(looks_like_bijoy("Our discount policy"))
        self.assertFalse(looks_like_bijoy("আমাদের ছাড় নীতি"))


class TestGlossary(unittest.TestCase):
    G = Glossary(load())

    def names(self, text: str) -> list[str]:
        return [t.term_en for t in self.G.find(text)]

    def test_three_registers_find_the_same_concept(self) -> None:
        for q in ("How do I get a refund?", "রিফান্ড কবে পাব?", "টাকা ফেরত চাই", "ferot kobe pabo?"):
            with self.subTest(q=q):
                self.assertIn("refund", self.names(q))

    def test_longest_variant_wins(self) -> None:
        self.assertEqual(self.names("credit note issue korbo"), ["credit note"])

    def test_expand_adds_both_languages(self) -> None:
        self.assertEqual(self.G.expand("mushak koto?"), ["VAT", "মূসক"])

    def test_no_false_match_inside_a_word(self) -> None:
        self.assertEqual(self.names("vatican"), [])


class TestSemanticLayer(unittest.TestCase):
    def setUp(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.executescript((SHARED / "sales.sql").read_text(encoding="utf-8"))

    def value(self, name: str, **params: str) -> int:
        return self.db.execute(METRICS[name].sql, params).fetchone()[0]

    def test_july_revenue_excludes_vat_unpaid_and_void(self) -> None:
        self.assertEqual(self.value("revenue", start="2026-07-01", end="2026-07-31"), 48000)

    def test_overdue_count(self) -> None:
        self.assertEqual(self.value("overdue_count", today="2026-09-20"), 5)

    def test_active_customers_ignores_void(self) -> None:
        self.assertEqual(self.value("active_customers", start="2026-07-01", end="2026-07-31"), 8)

    def test_every_metric_is_a_single_select(self) -> None:
        for m in METRICS.values():
            self.assertTrue(m.sql.lstrip().upper().startswith("SELECT"), m.name)
            self.assertNotIn(";", m.sql, m.name)


class TestCoverage(unittest.TestCase):
    def test_coverage_report_on_the_golden_questions(self) -> None:
        report = coverage(Glossary(load()), questions())
        self.assertEqual((report["with_concept"], report["questions"]), (29, 40))
        self.assertIn("q24", report["missed"])               # "mobile wallets": no concept yet
        self.assertIn(("bkash", 2), report["top_unmatched"])

    def test_reviewed_additions_raise_coverage_without_new_false_matches(self) -> None:
        before, after = Glossary(load()), candidate_glossary()
        self.assertEqual(coverage(after, questions())["share"], 0.85)
        self.assertEqual(false_matches(before, questions()), [("q32", "annual plan")])
        self.assertEqual(false_matches(after, questions()), false_matches(before, questions()))



class TestLint(unittest.TestCase):
    def test_the_shared_glossary_is_clean(self) -> None:
        self.assertEqual(lint(load()), [])

    def test_a_careless_edit_is_caught_twice(self) -> None:
        problems = lint(careless_edit())
        self.assertEqual(len(problems), 2)
        self.assertIn("not in NFC form", problems[0])
        self.assertIn("'bill' belongs to ['invoice', 'late fee']", problems[1])


if __name__ == "__main__":
    unittest.main()
