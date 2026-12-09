-- PolicyDesk chunks in PostgreSQL with pgvector: the production version of labs/ch04/search.py.
-- Run with: psql -f labs/ch04/pgvector.sql   (needs PostgreSQL 16+ with the vector extension)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
  chunk_id   text PRIMARY KEY,
  doc_id     text NOT NULL,
  workspace  text NOT NULL,
  lang       text NOT NULL,
  title      text NOT NULL,
  heading    text,
  body       text NOT NULL,                       -- display text, quoted in answers
  search_key text NOT NULL,                       -- normalized text with title and heading
  tsv        tsvector GENERATED ALWAYS AS (to_tsvector('simple', search_key)) STORED,
  embedding  vector(1024) NOT NULL                -- dimension must match the embedding model
);

CREATE INDEX chunks_tsv  ON chunks USING gin (tsv);                                  -- keyword
CREATE INDEX chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)          -- vector
  WITH (m = 16, ef_construction = 64);
CREATE INDEX chunks_ws   ON chunks (workspace);

-- Workspace isolation in the database itself: a session sees only its own workspace's rows.
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;
CREATE POLICY chunks_by_workspace ON chunks
  USING (workspace = current_setting('app.workspace', true));

-- The application connects as a role that cannot bypass RLS, and sets the workspace per request:
--   SET LOCAL app.workspace = 'support';
CREATE ROLE policydesk_app NOLOGIN NOBYPASSRLS;
GRANT SELECT ON chunks TO policydesk_app;

-- Hybrid query: top 20 by keyword and top 20 by vector, fused with reciprocal rank fusion (k = 60).
-- :terms is the question's search-key words joined with OR ('refund' | 'annual' | 'plan'), :qvec its
-- embedding. Not plainto_tsquery(:q): it ANDs every word, and on the golden set the keyword half then
-- matched nothing for 38 of 39 questions, leaving a "hybrid" search that was vector-only (Appendix G).
-- WITH q AS (SELECT to_tsquery('simple', :terms) AS tsq),
-- kw AS (
--   SELECT chunk_id, row_number() OVER (ORDER BY ts_rank(tsv, q.tsq) DESC) AS r
--   FROM chunks, q WHERE tsv @@ q.tsq ORDER BY ts_rank(tsv, q.tsq) DESC LIMIT 20),
-- vec AS (
--   SELECT chunk_id, row_number() OVER (ORDER BY embedding <=> :qvec) AS r
--   FROM chunks ORDER BY embedding <=> :qvec LIMIT 20)
-- SELECT chunk_id, sum(1.0 / (60 + r)) AS score
-- FROM (SELECT * FROM kw UNION ALL SELECT * FROM vec) ranked
-- GROUP BY chunk_id ORDER BY score DESC LIMIT 5;
