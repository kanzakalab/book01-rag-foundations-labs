"""Voice basics: score speech recognition fairly, budget the latency of a spoken answer, and turn a
written answer into one that can be spoken.

No audio here: the lab works on transcripts (what was said, and what the recognizer heard), which is
where most of the engineering decisions are made.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import search_key, strip_punctuation  # noqa: E402
from ch06.rag import CITE  # noqa: E402

TRANSCRIPTS = Path(__file__).parent / "transcripts.json"

# shortcut: only the number words the corpus uses; a full speller needs every word up to 99 in both languages.
NUMBER_WORDS = {
    "one": "1", "three": "3", "seven": "7", "ten": "10", "fourteen": "14", "fifteen": "15", "twenty": "20",
    "thirty": "30", "forty five": "45", "one thousand": "1000", "twenty thousand": "20000",
    "এক": "1", "তিন": "3", "সাত": "7", "দশ": "10", "চৌদ্দ": "14", "পনেরো": "15", "বিশ": "20", "ত্রিশ": "30",
    "এক হাজার": "1000", "বিশ হাজার": "20000",
}


def normalize_for_wer(text: str) -> str:
    """Case, punctuation, digits in either script, number words, and thousands separators."""
    t = " " + " ".join(strip_punctuation(search_key(text).replace(",", "")).split()) + " "
    for words in sorted(NUMBER_WORDS, key=len, reverse=True):
        t = t.replace(f" {words} ", f" {NUMBER_WORDS[words]} ")
    return " ".join(t.split())


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    """Word error rate: substitutions, deletions, and insertions over the reference's word count."""
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h) / max(len(r), 1)


def cer(ref: str, hyp: str) -> float:
    """Character error rate, kinder to Bangla, where one wrong vowel sign makes a whole word wrong."""
    r, h = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    return edit_distance(r, h) / max(len(r), 1)


def score(items: list[dict], normalize: bool) -> dict[str, float]:
    f = normalize_for_wer if normalize else (lambda s: s)
    out = {}
    for lang in ("en", "bn", "banglish"):
        sub = [i for i in items if i["lang"] == lang]
        out[f"wer[{lang}]"] = round(sum(wer(f(i["ref"]), f(i["hyp"])) for i in sub) / len(sub), 3)
        out[f"cer[{lang}]"] = round(sum(cer(f(i["ref"]), f(i["hyp"])) for i in sub) / len(sub), 3)
    return out


def task_accuracy(rag, items: list[dict], field: str = "hyp", workspace: str = "support") -> float:
    """What matters downstream: does the text (what was said, or what was heard) retrieve a right document first?"""
    hits = sum(rag.retrieve(i[field], workspace)[0][0].doc_id in i["expect_docs"] for i in items)
    return round(hits / len(items), 3)


def load() -> list[dict]:
    return json.loads(TRANSCRIPTS.read_text(encoding="utf-8"))["items"]


# ---- latency ----------------------------------------------------------------------
def first_audio_ms(endpoint: int, asr_final: int, answer_first_sentence: int, tts_first_chunk: int) -> int:
    """Time from the caller stopping speaking to the first sound of the answer. Every stage waits for
    the one before; streaming TTS sentence by sentence means only the first sentence counts."""
    return endpoint + asr_final + answer_first_sentence + tts_first_chunk


# ---- speakable answers ---------------------------------------------------------------
def speakable(spec: dict, max_sentences: int = 2) -> str:
    """A spoken version of a Chapter 11 spec: no citation IDs, sources named once, symbols said aloud."""
    blocks = spec["blocks"]
    if blocks[0]["type"] == "refusal":
        return blocks[0]["text"]
    text = " ".join(CITE.sub("", s["text"]).strip() for b in blocks if b["type"] == "answer" for s in b["sentences"][:max_sentences])
    text = re.sub(r"BDT\s*([\d,]+)", r"\1 taka", text)
    text = re.sub(r"(\d)%", r"\1 percent", text)
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)          # 20,000 -> 20000, which TTS reads as a number
    titles = list(dict.fromkeys(i["title"] for b in blocks if b["type"] == "sources" for i in b["items"]))
    return text + (f" That is from the {' and the '.join(titles)}." if titles else "")
