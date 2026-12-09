from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch05.clarify import answer, clarify, register  # noqa: E402
from ch05.nl2metric import find_month, plan  # noqa: E402
from ch05.router import route  # noqa: E402
from ch05.safe_sql import UnsafeSQL, open_readonly, run, static_check  # noqa: E402
from ch05.sql_eval import canonical, grade  # noqa: E402

SHARED = Path(__file__).resolve().parents[1] / "shared"
KEY = json.loads((SHARED / "sql_key.json").read_text(encoding="utf-8"))


class DBCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp())
        path = cls.tmp / "sales.db"
        con = sqlite3.connect(path)
        con.executescript((SHARED / "sales.sql").read_text(encoding="utf-8"))
        con.execute("CREATE TABLE staff_salaries (name TEXT, salary INTEGER)")
        con.commit()
        con.close()
        cls.db = open_readonly(path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.db.close()
        shutil.rmtree(cls.tmp)


class TestAnswerKey(DBCase):
    def test_every_question_in_the_key(self) -> None:
        correct = 0
        for item in KEY["items"]:
            with self.subTest(q=item["q"]):
                p = plan(item["q"], KEY["today"])
                self.assertIsNotNone(p)
                self.assertEqual(p.metric.name, item["metric"])
                value = run(self.db, p.metric.sql, p.params).rows[0][0]
                self.assertEqual(value, item["answer"])
                correct += 1
        self.assertEqual(correct, len(KEY["items"]))

    def test_questions_the_layer_cannot_answer_get_no_plan(self) -> None:
        for q in KEY["unanswerable"]:
            with self.subTest(q=q):
                self.assertIsNone(plan(q, KEY["today"]))

    def test_months_in_three_registers(self) -> None:
        self.assertEqual(find_month("জুলাই মাসের আয়"), 7)
        self.assertEqual(find_month("august er revenue"), 8)
        self.assertEqual(find_month("Revenue in Sept?"), 9)


class TestStaticCheck(unittest.TestCase):
    def test_rejections(self) -> None:
        for sql, reason in [("DELETE FROM invoices", "only SELECT"),
                            ("SELECT 1; DROP TABLE invoices", "one statement"),
                            ("SELECT * FROM invoices -- ; DROP TABLE x", "comments"),
                            ("SELECT * FROM invoices WHERE id IN (SELECT 1) UNION SELECT 1 FROM pragma_table_info('x')",
                             "PRAGMA")]:
            with self.subTest(sql=sql):
                with self.assertRaises(UnsafeSQL) as ctx:
                    static_check(sql)
                self.assertIn(reason, str(ctx.exception))

    def test_adds_a_limit_and_keeps_one(self) -> None:
        self.assertTrue(static_check("SELECT * FROM invoices").endswith("LIMIT 1000"))
        self.assertTrue(static_check("SELECT * FROM invoices LIMIT 5").endswith("LIMIT 5"))


class TestEngineLayer(DBCase):
    def test_unlisted_table_is_denied_even_if_the_static_check_passes(self) -> None:
        with self.assertRaises(UnsafeSQL) as ctx:
            run(self.db, "SELECT * FROM staff_salaries")
        self.assertIn("denied by the database", str(ctx.exception))

    def test_pragma_functions_are_denied_by_the_engine_too(self) -> None:
        # bypass the static check on purpose: the engine layer must stop this on its own
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("SELECT * FROM pragma_table_info('staff_salaries')").fetchall()

    def test_system_catalogue_is_denied(self) -> None:
        with self.assertRaises(UnsafeSQL):
            run(self.db, "SELECT name FROM sqlite_master")

    def test_writes_fail_at_the_engine_without_any_static_check(self) -> None:
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("DELETE FROM invoices")
        self.assertEqual(run(self.db, "SELECT COUNT(*) FROM invoices").rows[0][0], 19)

    def test_ctes_are_allowed(self) -> None:
        self.assertEqual(run(self.db, "WITH t AS (SELECT * FROM invoices) SELECT COUNT(*) FROM t").rows[0][0], 19)


class TestLimits(DBCase):
    def test_runaway_query_is_stopped(self) -> None:
        with self.assertRaises(UnsafeSQL) as ctx:
            run(self.db, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n",
                timeout_ms=200)
        self.assertIn("200 ms", str(ctx.exception))

    def test_row_cap_marks_truncation(self) -> None:
        r = run(self.db, "SELECT * FROM invoices", max_rows=5)
        self.assertEqual(len(r.rows), 5)
        self.assertTrue(r.truncated)


class TestRouter(unittest.TestCase):
    def test_routes(self) -> None:
        cases = {"How many invoices are overdue?": "sql", "বকেয়া ইনভয়েস কয়টি?": "sql",
                 "What is the late fee?": "rag", "refund kobe pabo?": "rag",
                 "How many invoices are overdue, and what is the late fee?": "both"}
        for q, expected in cases.items():
            with self.subTest(q=q):
                self.assertEqual(route(q), expected)



class TestExecutionAccuracy(unittest.TestCase):
    def test_edge_rows_expose_a_query_the_real_data_cannot(self) -> None:
        result = {name: (real, suite) for name, real, suite in grade()}
        self.assertEqual(result["paraphrase"], (True, True))
        self.assertEqual(result["drops the 31st"], (True, False))
        for name in ("includes VAT", "counts unpaid", "by payment date"):
            self.assertEqual(result[name], (False, False))

    def test_comparison_ignores_order_and_null_sums_unless_asked(self) -> None:
        self.assertEqual(canonical([("b", 2), ("a", 1)]), canonical([("a", 1), ("b", 2)]))
        self.assertNotEqual(canonical([("b", 2), ("a", 1)], ordered=True), canonical([("a", 1), ("b", 2)], ordered=True))
        self.assertEqual(canonical([(None,)]), canonical([(0,)]))



class TestClarify(unittest.TestCase):
    def test_a_missing_period_becomes_a_question_with_choices(self) -> None:
        from datetime import date
        c = clarify("What was revenue?", date(2026, 8, 12))
        self.assertEqual(c.text, "For which period? revenue needs one.")
        self.assertEqual([x[0] for x in c.choices], ["August (so far)", "July", "This year (so far)"])
        db = sqlite3.connect(":memory:")
        db.executescript((SHARED / "sales.sql").read_text(encoding="utf-8"))
        self.assertEqual(answer("What was revenue?", c.choices[1], db), 48000)

    def test_answerable_and_unanswerable_questions_get_no_clarification(self) -> None:
        from datetime import date
        self.assertIsNone(clarify("What was revenue in July?", date(2026, 8, 12)))
        self.assertIsNone(clarify("Which customer pays most often by bKash?", date(2026, 8, 12)))

    def test_the_question_comes_back_in_the_askers_register(self) -> None:
        self.assertEqual(register("revenue koto chilo?"), "banglish")
        self.assertEqual(register("মোট আয় কত?"), "bn")


if __name__ == "__main__":
    unittest.main()
