"""Chapters 6 and 7 on real tools: the golden set through PolicyDesk with bge-m3 and a real model writing
the answers, scored by the same harness as the offline baseline.

    python3 labs/real/run_ch07.py            # writes labs/real/measured_ch07.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import connect, ingest  # noqa: E402
from ch04.search import Searcher, load_chunks  # noqa: E402
from ch06.generate import CheckedGenerator  # noqa: E402
from ch06.rag import RAG  # noqa: E402
from ch07.confidence import bootstrap_ci  # noqa: E402
from ch07.evaluate import build_rag, compare, run, summarize  # noqa: E402
from real.backends import CHAT_MODEL, EMBED_MODEL, chat, embedder  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402

OUT = Path(__file__).with_name("measured_ch07.json")


def real_rag(generate: bool = True) -> tuple[RAG, CheckedGenerator | None]:
    db = connect(Path(tempfile.mkdtemp()) / "index.db")
    ingest(CORPUS_DIR, db)
    gen = CheckedGenerator(chat(300)) if generate else None
    return RAG(Searcher(load_chunks(db), embedder()), generate=gen), gen


def main() -> None:
    base_rows = run(build_rag())
    t0 = time.monotonic()
    retr_rows = run(real_rag(generate=False)[0])
    rag, gen = real_rag()
    rows = run(rag)
    seconds = time.monotonic() - t0
    ans = [r for r in rows if not r.expects_refusal]
    paths: dict[str, int] = {}
    for entry in gen.log:
        paths[entry["path"]] = paths.get(entry["path"], 0) + 1
    result = {
        "models": {"chat": CHAT_MODEL, "embed": EMBED_MODEL},
        "offline_baseline": summarize(base_rows),
        "real_embeddings_extractive": summarize(retr_rows),
        "real_embeddings_and_model": summarize(rows),
        "fact_accuracy_95ci": [round(x, 3) for x in bootstrap_ci([r.fact for r in ans])],
        "answer_paths": paths,
        "vs_baseline": compare(base_rows, rows),
        "wall_seconds": round(seconds),
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
