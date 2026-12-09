"""Chapter 7 on real tools: a real model as faithfulness judge, checked against labels known by construction.

Each answer is PolicyDesk's own extractive answer (faithful: it quotes its passages) or the same answer
with one number changed (unfaithful: the passage says otherwise). Each answer is judged both ways, so
the labels need no person and cannot be wrong; the judge's agreement with them is measured.

    python3 labs/real/run_judge.py           # writes labs/real/measured_judge.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch07.evaluate import GOLDEN, build_rag  # noqa: E402
from ch07.judge import agreement, kappa  # noqa: E402
from real.backends import CHAT_MODEL, chat  # noqa: E402

OUT = Path(__file__).with_name("measured_judge.json")
DIGITS = re.compile(r"[0-9০-৯]+")
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
JUDGE = ("You check answers for faithfulness. Reply FAITHFUL if every claim in the answer, including every "
         "number, is supported by the passages; otherwise reply UNFAITHFUL. Reply with one word.")


def corrupt(text: str) -> str | None:
    """Change the first number to a different one, in the same script."""
    m = DIGITS.search(text)
    if not m:
        return None
    bangla = m.group()[0] in "০১২৩৪৫৬৭৮৯"
    value = int(m.group().translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")))
    new = str(value + 15 if value < 100 else value * 2)
    return text[:m.start()] + (new.translate(BN) if bangla else new) + text[m.end():]


def cases() -> list[dict]:
    """Every golden answer that quotes a number, twice: as given (faithful) and with the number changed."""
    rag = build_rag()
    out = []
    for it in json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]:
        if it.get("expect_refusal"):
            continue
        a = rag.ask(it["question"], it["workspace"])
        wrong = None if a.refused else corrupt(a.text)
        if wrong is None:
            continue
        lang = "bn" if re.search("[\u0980-\u09ff]", a.text) else "en"    # the answer's script, not the question's
        passages = "\n\n".join(f"[{d.chunk_id}] {d.text}" for d, _ in rag.retrieve(a.query, it["workspace"])[:3])
        for label, text in ((1, a.text), (0, wrong)):
            out.append({"id": it["id"], "lang": lang, "label": label, "question": it["question"],
                        "passages": passages, "answer": text})
    return out


def verdict(model_chat, case: dict) -> int:
    reply = model_chat([{"role": "system", "content": JUDGE},
                        {"role": "user", "content": f"Passages:\n{case['passages']}\n\nQuestion: {case['question']}"
                                                    f"\n\nAnswer: {case['answer']}"}])
    return int("UNFAITHFUL" not in reply.upper())


def main() -> dict:
    model_chat = chat(5)
    rows = cases()
    for c in rows:
        c["judge"] = verdict(model_chat, c)
    result = {"model": CHAT_MODEL, "n": len(rows)}
    for part in ("all", "en", "bn"):
        sub = [c for c in rows if part == "all" or c["lang"] == part]
        labels, judged = [c["label"] for c in sub], [c["judge"] for c in sub]
        result[part] = {"n": len(sub), "agreement": round(agreement(labels, judged), 3), "kappa": kappa(labels, judged),
                        "missed_corruptions": sum(1 for c in sub if c["label"] == 0 and c["judge"] == 1)}
    OUT.write_text(json.dumps({**result, "cases": [{k: c[k] for k in ("id", "lang", "label", "judge")} for c in rows]},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
