from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.chunking import fixed, parent_child, recursive, structure, with_context  # noqa: E402
from ch03.effective import indexed_today, timeline  # noqa: E402
from ch03.ingest import connect, erase, ingest  # noqa: E402
from ch03.layout import clean_pages, dehyphenate, strip_furniture, table_to_text  # noqa: E402
from ch03.near_dup import (drive_copies, estimate, jaccard, minhash, near_duplicates,  # noqa: E402
                           number_conflicts, shingles)
from ch03.ocr_quality import cer, graphemes, wer  # noqa: E402
from shared.corpus import CORPUS_DIR, load  # noqa: E402

SHARED = Path(__file__).resolve().parents[1] / "shared"


class TestLayout(unittest.TestCase):
    PAGES = json.loads((SHARED / "pdf_extract_fixture.json").read_text(encoding="utf-8"))["pages"]

    def test_header_and_page_numbers_removed(self) -> None:
        text = "\n".join(strip_furniture(self.PAGES))
        self.assertNotIn("FINANCE CIRCULAR FC-07\n", text.split("VAT on")[1])
        self.assertNotIn("Page 1 of 2", text)

    def test_dehyphenation(self) -> None:
        self.assertEqual(dehyphenate("subscription in-\nvoice"), "subscription invoice")
        self.assertEqual(dehyphenate("VAT-7B"), "VAT-7B")  # real hyphens stay

    def test_table_stays_a_table_with_column_names(self) -> None:
        blocks = clean_pages(self.PAGES)
        tables = [b for b in blocks if b["type"] == "table"]
        self.assertEqual(len(tables), 1)
        self.assertEqual(len(tables[0]["rows"]), 3)
        self.assertIn("Category code: VAT-0X; Meaning: Exempt account", table_to_text(tables[0]["rows"]))

    def test_paragraph_rejoined_across_lines(self) -> None:
        paras = [b["text"] for b in clean_pages(self.PAGES) if b["type"] == "paragraph"]
        self.assertTrue(any("VAT (mushak) separately on every subscription invoice" in p for p in paras))


class TestOCRQuality(unittest.TestCase):
    FIX = json.loads((SHARED / "ocr_fixture.json").read_text(encoding="utf-8"))

    def test_graphemes_keep_vowel_signs_and_conjuncts_together(self) -> None:
        self.assertEqual(graphemes("ক্ষমা"), ["ক্ষ", "মা"])
        self.assertEqual(len(graphemes("প্রযোজ্য")), 3)

    def test_engine_scores(self) -> None:
        gt = self.FIX["ground_truth"]
        self.assertEqual(cer(gt, self.FIX["engine_a"]), 0.0)
        self.assertGreater(cer(gt, self.FIX["engine_b"]), 0.1)
        self.assertGreater(wer(gt, self.FIX["engine_b"]), cer(gt, self.FIX["engine_b"]))


class TestChunking(unittest.TestCase):
    DOC = {d.doc_id: d for d in load()}["refund-policy"]

    def test_fixed_cuts_mid_sentence(self) -> None:
        chunks = fixed(self.DOC.doc_id, self.DOC.body, size=120, overlap=20)
        self.assertTrue(any(not c.text.rstrip().endswith((".", ")")) for c in chunks[:-1]))

    def test_recursive_respects_size(self) -> None:
        self.assertTrue(all(len(c.text) <= 200 for c in recursive(self.DOC.doc_id, self.DOC.body, 200)))

    def test_structure_keeps_headings_and_sections_whole(self) -> None:
        chunks = structure(self.DOC.doc_id, self.DOC.body)
        annual = [c for c in chunks if c.heading.endswith("Annual plans")]
        self.assertEqual(len(annual), 1)
        self.assertIn("30 days", annual[0].text)
        self.assertIn("3%", annual[0].text)   # the window and the fee stay in one chunk
        self.assertTrue(with_context(annual[0], self.DOC.title).startswith("Refund Policy > "))

    def test_parent_child_links(self) -> None:
        parents, children = parent_child(self.DOC.doc_id, self.DOC.body)
        ids = {p.chunk_id for p in parents}
        self.assertGreater(len(children), len(parents))
        self.assertTrue(all(c.parent in ids for c in children))


class TestIngestion(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "corpus"
        shutil.copytree(CORPUS_DIR, self.src)
        self.db = connect(self.tmp / "index.db")

    def tearDown(self) -> None:
        self.db.close()
        shutil.rmtree(self.tmp)

    def count(self, sql: str = "SELECT COUNT(*) FROM chunks", *args) -> int:
        return self.db.execute(sql, args).fetchone()[0]

    def test_second_run_changes_nothing(self) -> None:
        first = ingest(self.src, self.db)
        n = self.count()
        second = ingest(self.src, self.db)
        self.assertEqual(len(first.added), 15)
        self.assertEqual(second.added + second.updated, [])
        self.assertEqual(len(second.unchanged), 15)
        self.assertEqual(self.count(), n)

    def test_withdrawn_policy_is_not_indexed(self) -> None:
        report = ingest(self.src, self.db)
        self.assertIn("refund-policy-v1", report.withdrawn)
        self.assertEqual(self.count("SELECT COUNT(*) FROM chunks WHERE doc_id = ?", "refund-policy-v1"), 0)

    def test_legacy_file_converted_and_searchable(self) -> None:
        report = ingest(self.src, self.db)
        self.assertEqual(report.legacy_converted, ["discount-notice.bijoy.txt"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM chunks WHERE key LIKE ?", "%ছাড়%"), 1)

    def test_edit_updates_and_invisible_edit_does_not(self) -> None:
        ingest(self.src, self.db)
        p = self.src / "late-payment.md"
        p.write_text(p.read_text(encoding="utf-8").replace("day 21", "day 28"), encoding="utf-8")
        self.assertEqual(ingest(self.src, self.db).updated, ["late-payment"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM chunks WHERE text LIKE '%day 21%'"), 0)
        bn = self.src / "refund-policy.bn.md"
        bn.write_text(bn.read_text(encoding="utf-8").replace("ফেরত", "ফে‍রত", 1), encoding="utf-8")
        self.assertEqual(ingest(self.src, self.db).updated, [])

    def test_deleted_file_takes_its_chunks(self) -> None:
        ingest(self.src, self.db)
        (self.src / "payment-methods.md").unlink()
        self.assertEqual(ingest(self.src, self.db).deleted, ["payment-methods"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM chunks WHERE doc_id = 'payment-methods'"), 0)

    def test_erased_document_stays_gone_after_restore(self) -> None:
        ingest(self.src, self.db)
        backup = (self.src / "data-retention.md").read_text(encoding="utf-8")
        self.assertGreater(erase(self.db, "data-retention", "deletion request DR-0412"), 0)
        (self.src / "data-retention.md").write_text(backup, encoding="utf-8")  # restored from backup
        self.assertEqual(ingest(self.src, self.db).blocked, ["data-retention"])
        self.assertEqual(self.count("SELECT COUNT(*) FROM chunks WHERE doc_id = 'data-retention'"), 0)

    def test_same_content_under_two_names_is_indexed_once(self) -> None:
        text = (self.src / "late-payment.md").read_text(encoding="utf-8")
        (self.src / "late-payment-copy.md").write_text(text.replace("id: late-payment", "id: late-payment-copy"),
                                                       encoding="utf-8")
        report = ingest(self.src, self.db)
        self.assertEqual(report.duplicates, ["late-payment-copy"])

    def test_two_hundred_documents_twice_zero_duplicates(self) -> None:
        bulk = self.tmp / "bulk"
        bulk.mkdir()
        for i in range(200):
            (bulk / f"note-{i:03}.md").write_text(
                f"---\nid: note-{i:03}\ntitle: Note {i}\nlang: en\nworkspace: support\n---\n"
                f"# Note {i}\n\n## Rule\n\nRule number {i} applies to shops in group {i % 7}.\n",
                encoding="utf-8")
        ingest(bulk, self.db)
        ingest(bulk, self.db)
        self.assertEqual(self.count(), 200)
        self.assertEqual(self.count("SELECT COUNT(DISTINCT chunk_id) FROM chunks"), 200)

    def test_unreadable_file_is_reported_not_skipped_silently(self) -> None:
        (self.src / "broken.md").write_text("no front matter here", encoding="utf-8")
        report = ingest(self.src, self.db)
        self.assertEqual([name for name, _ in report.failed], ["broken.md"])


class TestNearDuplicates(unittest.TestCase):
    def test_finds_the_drive_copies_and_nothing_in_the_clean_corpus(self) -> None:
        pairs = {(a, b) for a, b, _ in near_duplicates(drive_copies())}
        self.assertEqual(len(pairs), 3)
        self.assertTrue(all("refund-policy" in a and "refund-policy" in b for a, b in pairs))
        self.assertEqual(near_duplicates(load(include_withdrawn=True)), [])

    def test_a_new_version_is_not_a_near_duplicate(self) -> None:
        docs = {d.doc_id: d for d in drive_copies()}
        self.assertLess(jaccard(shingles(docs["refund-policy"].body), shingles(docs["refund-policy-v1"].body)), 0.1)

    def test_the_edited_number_is_reported(self) -> None:
        docs = {d.doc_id: d for d in drive_copies()}
        self.assertEqual(number_conflicts(docs["refund-policy"], docs["refund-policy (Sohel's copy)"]), (["30"], ["45"]))
        self.assertEqual(number_conflicts(docs["refund-policy"], docs["refund-policy (printed copy)"]), ([], []))

    def test_minhash_estimates_jaccard(self) -> None:
        docs = {d.doc_id: d for d in drive_copies()}
        a, b = shingles(docs["refund-policy"].body), shingles(docs["refund-policy (Sohel's copy)"].body)
        self.assertAlmostEqual(estimate(minhash(a), minhash(b)), jaccard(a, b), delta=0.1)



class TestEffectiveDates(unittest.TestCase):
    def test_the_version_in_force_follows_the_dates(self) -> None:
        t = timeline()
        self.assertEqual(t["2026-06-25"], ["late-payment", "refund-policy-v1"])
        self.assertEqual(t["2026-12-31"], ["late-payment", "refund-policy"])
        self.assertEqual(t["2027-01-01"], ["late-payment-v2", "refund-policy"])

    def test_ingestion_without_dates_indexes_an_announced_change_at_once(self) -> None:
        self.assertEqual(indexed_today(), ["late-payment", "late-payment-v2"])


if __name__ == "__main__":
    unittest.main()
