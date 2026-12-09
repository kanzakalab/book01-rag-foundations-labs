"""Chapter 4 on real tools: the golden-set benchmark with bge-m3, then the same chunks in PostgreSQL.

    python3 labs/real/run_ch04.py            # needs the compose services and psycopg
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Glossary, load as load_glossary  # noqa: E402
from ch03.ingest import connect, ingest  # noqa: E402
from ch04.benchmark import answerable_items, build_searcher, report  # noqa: E402
from ch04.search import Searcher, load_chunks  # noqa: E402
from real.backends import PG_DSN, embedder  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402

SCHEMA = Path(__file__).resolve().parents[1] / "ch04" / "pgvector.sql"

# Keyword half of the hybrid query. OR the words: plainto_tsquery ANDs them, and a whole question
# rarely appears in one chunk (measured: Appendix G).
HYBRID = """
WITH q AS (SELECT to_tsquery('simple', %(terms)s) AS tsq),
kw AS (
  SELECT chunk_id, row_number() OVER (ORDER BY ts_rank(tsv, q.tsq) DESC) AS r
  FROM chunks, q WHERE tsv @@ q.tsq ORDER BY ts_rank(tsv, q.tsq) DESC LIMIT 20),
vec AS (
  SELECT chunk_id, row_number() OVER (ORDER BY embedding <=> %(qvec)s::vector) AS r
  FROM chunks ORDER BY embedding <=> %(qvec)s::vector LIMIT 20)
SELECT c.doc_id, sum(1.0 / (60 + r)) AS score
FROM (SELECT * FROM kw UNION ALL SELECT * FROM vec) ranked JOIN chunks c USING (chunk_id)
GROUP BY c.chunk_id, c.doc_id ORDER BY score DESC LIMIT 10
"""


def vector_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def tsquery_terms(text: str, operator: str = "|") -> str:
    from ch04.search import tokens
    words = [w.replace("'", "") for w in tokens(text) if w.replace("'", "")]
    return f" {operator} ".join(f"'{w}'" for w in words) or "''"


def load_postgres(conn, docs, embed) -> int:
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("DROP ROLE IF EXISTS policydesk_app")
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
    vectors = embed([d.key for d in docs])
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, workspace, lang, title, heading, body, search_key, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            [(d.chunk_id, d.doc_id, d.workspace, d.lang, d.title, d.heading, d.text, d.key, vector_literal(v))
             for d, v in zip(docs, vectors)])
    conn.commit()
    return len(docs)


def postgres_recall(conn, embed, operator: str = "|", expand=None) -> dict[str, float]:
    """Recall@3 of the SQL hybrid query, run inside the caller's workspace by row-level security."""
    items = answerable_items()
    hits = 0
    for it in items:
        q = it["question"] if not expand else " ".join([it["question"], *expand(it["question"])])
        with conn.transaction():
            conn.execute("SET LOCAL ROLE policydesk_app")
            conn.execute("SELECT set_config('app.workspace', %s, true)", (it["workspace"],))
            rows = conn.execute(HYBRID, {"terms": tsquery_terms(q, operator),
                                         "qvec": vector_literal(embed([q])[0])}).fetchall()
        ranked = list(dict.fromkeys(doc for doc, _ in rows))
        hits += bool(set(ranked[:3]) & set(it["expect_docs"]))
    return {"recall@3": round(hits / len(items), 3), "questions": len(items)}


def rls_probe(conn) -> dict[str, dict[str, int]]:
    """Per session: rows of its own workspace and of others it can read, even with a hand-written query.
    The last row is the compose superuser without the role switch: it bypasses the policy."""
    out = {}
    for ws in ("support", "hr", None):
        with conn.transaction():
            conn.execute("SET LOCAL ROLE policydesk_app")
            if ws:
                conn.execute("SELECT set_config('app.workspace', %s, true)", (ws,))
            own, other = conn.execute("SELECT count(*) FILTER (WHERE workspace = %s),"
                                      " count(*) FILTER (WHERE workspace <> %s) FROM chunks",
                                      (ws or "", ws or "")).fetchone()
        out[str(ws)] = {"own": own, "others": other}
    with conn.transaction():
        conn.execute("SELECT set_config('app.workspace', 'support', true)")
        out["superuser"] = {"own": 0, "others": conn.execute(
            "SELECT count(*) FROM chunks WHERE workspace <> 'support'").fetchone()[0]}
    return out


def keyword_misses(conn, operator: str) -> int:
    """Answerable questions for which the keyword half returns nothing at all."""
    misses = 0
    for it in answerable_items():
        with conn.transaction():
            conn.execute("SET LOCAL ROLE policydesk_app")
            conn.execute("SELECT set_config('app.workspace', %s, true)", (it["workspace"],))
            n = conn.execute("SELECT count(*) FROM chunks WHERE tsv @@ to_tsquery('simple', %s)",
                             (tsquery_terms(it["question"], operator),)).fetchone()[0]
        misses += n == 0
    return misses


def main() -> None:
    import psycopg
    embed = embedder()
    print("in-memory search, stand-in embedder vs bge-m3 (recall@3):")
    stand_in, real = report(), report(build_searcher(embed))
    for method in stand_in:
        print(f"  {method:17} {stand_in[method]['recall@3']:.3f}  {real[method]['recall@3']:.3f}")
    db = connect(Path(tempfile.mkdtemp()) / "index.db")
    ingest(CORPUS_DIR, db)
    docs = load_chunks(db)
    # The compose user is a superuser, which bypasses row-level security even when FORCEd, so every
    # query switches to the application role first, as the service's own connection would be.
    with psycopg.connect(PG_DSN, autocommit=False) as conn:
        print("loaded", load_postgres(conn, docs, embed), "chunks into PostgreSQL")
        g = Glossary(load_glossary())
        print("postgres hybrid, AND of words :", postgres_recall(conn, embed, "&"))
        print("postgres hybrid, OR of words  :", postgres_recall(conn, embed, "|"))
        print("postgres hybrid, OR + glossary:", postgres_recall(conn, embed, "|", g.expand))
        print("questions with no keyword match, AND / OR:", keyword_misses(conn, "&"), keyword_misses(conn, "|"))
        print("row-level security:", rls_probe(conn))


if __name__ == "__main__":
    main()
