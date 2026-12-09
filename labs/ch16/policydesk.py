"""PolicyDesk v1: every chapter's piece behind one call.

    rate limit (14) -> redact (10) -> cache by audience and corpus version (9, 10)
      -> permissioned retrieval (10), graph for multi-hop questions (8), answer and citation check (6)
      -> validated spec (11) -> metrics and a redacted log (14, 10)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch04.search import Searcher  # noqa: E402
from ch06.rag import CITE, REFUSAL, Answer, check_citations, compress  # noqa: E402
from ch08.graph import Graph, graph_retrieve  # noqa: E402
from ch09.cache import ExactCache, corpus_version  # noqa: E402
from ch10.access import Principal, audience_key, rag_for  # noqa: E402
from ch10.pii import RedactingLog, redact  # noqa: E402
from ch11.genui import spec_from_answer, validate_spec  # noqa: E402
from ch14.ops import Metrics, TokenBucket  # noqa: E402

REFUSAL_SPEC = {"blocks": [{"type": "refusal", "text": "I could not find this in the policies you can see. "
                                                      "Please ask the policy owner or your team lead."}]}
LIMITED_SPEC = {"blocks": [{"type": "notice", "tone": "warning",
                            "text": "Too many questions in a short time. Please wait a few seconds."}]}


@dataclass
class PolicyDesk:
    base: Searcher
    secret: bytes = b"replace-me-from-the-secret-store"
    cache: ExactCache = field(default_factory=ExactCache)
    metrics: Metrics = field(default_factory=Metrics)
    bucket: TokenBucket = field(default_factory=lambda: TokenBucket(capacity=5, rate=0.2))
    log: RedactingLog = field(init=False)

    def __post_init__(self) -> None:
        self.log = RedactingLog(self.secret)
        self.version = corpus_version(self.base.docs)

    def ask(self, who: Principal, question: str) -> dict:
        if not self.bucket.allow(who.user):
            self.metrics.observe("rate_limited", 0.0)
            return LIMITED_SPEC
        start = time.perf_counter()
        clean = redact(question).text
        rag = rag_for(who, self.base)
        audience = audience_key(rag.searcher)
        spec = self.cache.get(clean, audience, self.version)
        outcome = "cache_hit"
        if spec is None:
            spec, outcome = self.answer(rag, who, clean)
            self.cache.put(clean, audience, self.version, spec)
        self.metrics.observe(outcome, time.perf_counter() - start)
        self.log.record(question, json.dumps(spec, ensure_ascii=False))
        return spec

    def answer(self, rag, who: Principal, question: str) -> tuple[dict, str]:
        graph = Graph.load({d.doc_id for d in self.base.docs if rag.searcher.can_read(d)})
        if len(graph.entities_in(question)) >= 2 and len(graph.documents_for(graph.entities_in(question))) >= 2:
            a = multi_hop_answer(rag, graph, question, who.workspace)
            docs = graph_retrieve(rag, graph, question, who.workspace)
        else:
            a = rag.ask(question, who.workspace)
            docs = [d for d, _ in rag.retrieve(a.query, who.workspace)[:3]]
        spec = spec_from_answer(a, docs)
        if validate_spec(spec, {d.chunk_id for d in docs}):
            return REFUSAL_SPEC, "invalid_spec"
        return spec, "refused" if a.refused else "answered"


def multi_hop_answer(rag, graph: Graph, question: str, workspace: str) -> Answer:
    """Chapter 8's graph answer, with one change found in integration: the lead passage keeps two
    sentences, because one was not enough for q04 (the fee sentence was dropped)."""
    docs = graph_retrieve(rag, graph, question, workspace)
    if not docs or rag.about_other_workspaces(question, workspace):
        return Answer(REFUSAL, [], True, question, 0.0)
    text = " ".join(f"{s} [{d.chunk_id}]" for i, d in enumerate(docs) for s in compress(question, d, 2 if i == 0 else 1))
    if check_citations(text, {d.chunk_id: d for d in docs}):
        return Answer(REFUSAL, [], True, question, 0.0)
    return Answer(text, CITE.findall(text), False, question, 1.0)


def answer_text(spec: dict) -> str:
    return " ".join(s["text"] for b in spec["blocks"] if b["type"] == "answer" for s in b["sentences"])


def cited_docs(spec: dict) -> set[str]:
    return {c.split("#")[0] for b in spec["blocks"] if b["type"] == "answer" for s in b["sentences"] for c in s["cites"]}


def per_question(specs: dict[str, dict], answerable: list[dict]) -> dict[str, tuple[bool, bool]]:
    """For each answerable question: (states the right fact, cites an expected document)."""
    from ch07.evaluate import has_fact
    out = {}
    for i in answerable:
        spec = specs[i["id"]]
        refused = spec["blocks"][0]["type"] == "refusal"
        out[i["id"]] = ((not refused) and has_fact(answer_text(spec), i["expect_answer"], i.get("forbid_answer", [])),
                        bool(cited_docs(spec) & set(i["expect_docs"])))
    return out


def scorecard(desk: PolicyDesk, who: Principal) -> dict[str, float]:
    """The v1 numbers for the viva, computed live: golden set (Chapter 7) and multi-hop set (Chapter 8)."""
    from ch07.evaluate import GOLDEN
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["items"]
    multihop = json.loads((Path(__file__).resolve().parents[1] / "ch08" / "multihop.json").read_text(encoding="utf-8"))["items"]
    answerable = [i for i in golden if not i.get("expect_refusal")]
    specs = {i["id"]: desk.ask(who, i["question"]) for i in golden}
    refused = {k: s["blocks"][0]["type"] == "refusal" for k, s in specs.items()}
    flags = per_question(specs, answerable)
    fact = sum(f for f, _ in flags.values())
    cite = sum(c for _, c in flags.values())
    must_refuse = [i for i in golden if i.get("expect_refusal")]
    complete = sum(set(m["need_docs"]) <= cited_docs(desk.ask(who, m["question"])) for m in multihop)
    return {
        "fact_accuracy": round(fact / len(answerable), 3),
        "citation_accuracy": round(cite / len(answerable), 3),
        "false_refusals": round(sum(refused[i["id"]] for i in answerable) / len(answerable), 3),
        "refusal_recall": round(sum(refused[i["id"]] for i in must_refuse) / len(must_refuse), 3),
        "multi_hop_complete": round(complete / len(multihop), 3),
    }
