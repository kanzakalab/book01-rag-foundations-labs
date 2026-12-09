"""Generative UI for PolicyDesk: answers as validated component specs, streamed over SSE with resume.

The model (or the extractive answerer) never produces HTML. It produces a small JSON spec drawn from
a fixed catalogue of components; the server validates the spec, and the client renders it with
escaping. A stream of Server-Sent Events carries it, and a dropped connection resumes from the last
event the client saw instead of starting again.
"""

from __future__ import annotations

import html
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.schema import validate  # noqa: E402
from ch02.normalize import script_of  # noqa: E402
from ch04.search import Doc  # noqa: E402
from ch06.rag import CITE, Answer, sentences_with_citations  # noqa: E402

STRING = {"type": "string"}
CATALOGUE = {   # the only components a spec may use, and their fields
    "answer": {"type": "object", "additionalProperties": False, "required": ["type", "sentences"],
               "properties": {"type": STRING, "sentences": {"type": "array", "items": {
                   "type": "object", "additionalProperties": False, "required": ["text", "cites"],
                   "properties": {"text": STRING, "cites": {"type": "array", "items": STRING}}}}}},
    "sources": {"type": "object", "additionalProperties": False, "required": ["type", "items"],
                "properties": {"type": STRING, "items": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["id", "title", "section"],
                    "properties": {"id": STRING, "title": STRING, "section": STRING}}}}},
    "notice": {"type": "object", "additionalProperties": False, "required": ["type", "tone", "text"],
               "properties": {"type": STRING, "tone": {"type": "string", "enum": ["info", "warning"]}, "text": STRING}},
    "refusal": {"type": "object", "additionalProperties": False, "required": ["type", "text"],
                "properties": {"type": STRING, "text": STRING}},
}
MAX_BLOCKS = 6


def validate_spec(spec: dict, source_ids: set[str]) -> list[str]:
    """Catalogue components only, each valid, and every citation pointing at a passage we supplied."""
    blocks = spec.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        return ["$.blocks: expected a non-empty list"]
    errors = [] if len(blocks) <= MAX_BLOCKS else [f"$.blocks: more than {MAX_BLOCKS} blocks"]
    for i, block in enumerate(blocks):
        kind = block.get("type") if isinstance(block, dict) else None
        if kind not in CATALOGUE:
            errors.append(f"$.blocks[{i}]: unknown component {kind!r}")
            continue
        errors += validate(block, CATALOGUE[kind], f"$.blocks[{i}]")
        for s in block.get("sentences", []):
            errors += [f"$.blocks[{i}]: cites unknown passage {c!r}" for c in s.get("cites", []) if c not in source_ids]
    return errors


def spec_from_answer(answer: Answer, sources: list[Doc]) -> dict:
    """The deterministic path: an Answer from Chapter 6 becomes an answer block and a sources block."""
    if answer.refused:
        return {"blocks": [{"type": "refusal", "text": answer.text}]}
    sentences = [{"text": CITE.sub("", s).strip(), "cites": CITE.findall(s)} for s in sentences_with_citations(answer.text)]
    cited = {c for s in sentences for c in s["cites"]}
    items = [{"id": d.chunk_id, "title": d.title, "section": d.heading} for d in sources if d.chunk_id in cited]
    return {"blocks": [{"type": "answer", "sentences": sentences}, {"type": "sources", "items": items}]}


def lang_attr(text: str) -> str:
    return ' lang="bn"' if script_of(text) in ("bn", "mixed") else ""


def render_html(spec: dict) -> str:
    """Render a validated spec. Every string is escaped; Bangla text is marked so the browser picks a Bangla font."""
    e = html.escape
    out = []
    for b in spec["blocks"]:
        if b["type"] == "answer":
            for s in b["sentences"]:
                chips = "".join(f'<a class="cite" href="#{e(c)}">{e(c)}</a>' for c in s["cites"])
                out.append(f'<p{lang_attr(s["text"])}>{e(s["text"])} {chips}</p>')
        elif b["type"] == "sources":
            lis = "".join(f'<li id="{e(i["id"])}"{lang_attr(i["title"])}>{e(i["title"])}: {e(i["section"])}</li>'
                          for i in b["items"])
            out.append(f"<ol class=\"sources\">{lis}</ol>")
        elif b["type"] == "notice":
            out.append(f'<div class="notice {e(b["tone"])}"{lang_attr(b["text"])}>{e(b["text"])}</div>')
        else:
            out.append(f'<div class="refusal"{lang_attr(b["text"])}>{e(b["text"])}</div>')
    return "\n".join(out)


# ---- streaming with resume ------------------------------------------------------------
def sse(event_id: int, event: str, data: dict) -> str:
    return f"id: {event_id}\nevent: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def parse_sse(stream: str) -> list[tuple[int, str, dict]]:
    events = []
    for frame in stream.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        events.append((int(fields["id"]), fields["event"], json.loads(fields["data"])))
    return events


@dataclass
class AnswerStream:
    """Events for one answer, kept until the answer is done so a reconnecting client can resume."""
    events: list[str] = field(default_factory=list)

    def emit(self, event: str, data: dict) -> None:
        self.events.append(sse(len(self.events) + 1, event, data))

    def replay(self, last_event_id: int = 0) -> str:
        """Everything after the last event the client saw (the browser sends it as Last-Event-ID)."""
        return "".join(self.events[last_event_id:])


def stream_answer(spec: dict, pieces_per_frame: int = 1, words: bool = True) -> AnswerStream:
    """Status first, then the answer text in frames, then the full validated spec, then done."""
    s = AnswerStream()
    s.emit("status", {"text": "searching"})
    text = " ".join(x["text"] for b in spec["blocks"] if b["type"] == "answer" for x in b["sentences"])
    pieces = re.findall(r"\S+\s*", text) if words else list(text)
    for i in range(0, len(pieces), pieces_per_frame):
        s.emit("delta", {"text": "".join(pieces[i:i + pieces_per_frame])})
    s.emit("spec", spec)
    s.emit("done", {})
    return s


def transfer_seconds(n_bytes: int, frames: int, kbps: float = 400, rtt_ms: float = 300) -> float:
    """Rough time on a slow mobile link: bandwidth plus one round trip to start; frames add TCP/TLS framing."""
    overhead = frames * 60            # rough per-frame cost of TLS record and TCP/IP headers, in bytes
    return round(rtt_ms / 1000 + (n_bytes + overhead) * 8 / (kbps * 1000), 2)
