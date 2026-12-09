"""Chapter 0 on real tools: what a real tokenizer charges for each register, and what a real model
occupies in memory at two context lengths, next to Chapter 0's estimate.

    python3 labs/real/run_ch00.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from real.backends import CHAT_MODEL, EMBED_MODEL, MODEL_URL  # noqa: E402

PROMPTS = {
    "English": "How many days do I have to ask for a refund on an annual plan?",
    "Bangla": "বার্ষিক প্ল্যানে ফেরত চাওয়ার জন্য আমার কত দিন সময় আছে?",
    "Banglish": "annual plan e refund chaite amar koto din somoy ache?",
}


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"{MODEL_URL}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def prompt_tokens(model: str, text: str) -> int:
    if model == EMBED_MODEL:
        return post("/api/embed", {"model": model, "input": [text]})["prompt_eval_count"]
    return post("/api/generate", {"model": model, "prompt": text, "raw": True, "stream": False,
                                  "options": {"num_predict": 1}})["prompt_eval_count"]


def resident_gb(num_ctx: int) -> float:
    """Load the chat model with this context length and read what the server says it occupies."""
    post("/api/generate", {"model": CHAT_MODEL, "prompt": "ok", "stream": False, "keep_alive": "5m",
                           "options": {"num_ctx": num_ctx, "num_predict": 1}})
    with urllib.request.urlopen(f"{MODEL_URL}/api/ps", timeout=10) as resp:
        running = json.loads(resp.read())["models"]
    size = next(m["size"] for m in running if m["name"].startswith(CHAT_MODEL))
    post("/api/generate", {"model": CHAT_MODEL, "keep_alive": 0})     # unload before the next size
    return round(size / 1e9, 2)


def main() -> dict:
    tokens = {m: {reg: prompt_tokens(m, text) for reg, text in PROMPTS.items()} for m in (CHAT_MODEL, EMBED_MODEL)}
    memory = {ctx: resident_gb(ctx) for ctx in (4_096, 32_768)}
    result = {"prompt_tokens": tokens, "resident_gb_by_context": memory}
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
