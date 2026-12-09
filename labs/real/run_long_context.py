"""RAG or the whole corpus in the prompt? The same model answers the golden set both ways.

The corpus is small enough to fit a small model's window, which is the case where skipping retrieval
is most tempting. The long-context run still filters by workspace and drops withdrawn documents:
leaving retrieval out does not leave permissions out.

    python3 labs/real/run_long_context.py      # writes labs/real/measured_long_context.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch03.ingest import connect, ingest  # noqa: E402
from ch04.search import load_chunks  # noqa: E402
from ch06.generate import CITED_ANSWER  # noqa: E402
from ch07.evaluate import GOLDEN, has_fact  # noqa: E402
from real.backends import CHAT_MODEL, MODEL_URL  # noqa: E402
from shared.corpus import CORPUS_DIR  # noqa: E402

OUT = Path(__file__).with_name("measured_long_context.json")


def ask(messages: list[dict], num_ctx: int = 16_384) -> tuple[str, int, float]:
    body = {"model": CHAT_MODEL, "messages": messages, "stream": False,
            "options": {"temperature": 0, "seed": 7, "num_ctx": num_ctx, "num_predict": 300}}
    req = urllib.request.Request(f"{MODEL_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as resp:
        reply = json.loads(resp.read())
    return reply["message"]["content"], reply.get("prompt_eval_count", 0), time.monotonic() - t0


def main() -> dict:
    db = connect(Path(tempfile.mkdtemp()) / "index.db")
    ingest(CORPUS_DIR, db)
    by_ws: dict[str, list] = {}
    for d in load_chunks(db):
        by_ws.setdefault(d.workspace, []).append(d)
    rows = []
    for it in json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]:
        passages = "\n\n".join(f"[{d.chunk_id}] {d.text}" for d in by_ws.get(it["workspace"], []))
        text, prompt_tokens, seconds = ask(CITED_ANSWER.render(passages=passages, question=it["question"]))
        refused = "NOT FOUND" in text
        rows.append({"id": it["id"], "lang": it["lang"], "expects_refusal": bool(it.get("expect_refusal")),
                     "refused": refused, "prompt_tokens": prompt_tokens, "seconds": round(seconds, 1),
                     "answer": text,
                     "fact": (not refused) and has_fact(text, it["expect_answer"], it.get("forbid_answer", []))})
    ans = [r for r in rows if not r["expects_refusal"]]
    refusals = [r for r in rows if r["expects_refusal"]]
    result = {
        "model": CHAT_MODEL,
        "fact_accuracy": round(sum(r["fact"] for r in ans) / len(ans), 3),
        "fact_accuracy_by_lang": {lang: round(sum(r["fact"] for r in ans if r["lang"] == lang)
                                              / max(sum(r["lang"] == lang for r in ans), 1), 3)
                                  for lang in ("en", "bn", "banglish")},
        "refusal_recall": round(sum(r["refused"] for r in refusals) / max(len(refusals), 1), 3),
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows)),
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    return result


if __name__ == "__main__":
    main()
