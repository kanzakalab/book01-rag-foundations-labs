"""Production RAG patterns: rewrite, expand, retrieve, re-rank, compress, answer with citations, check.

Every step is a plain function with a test. The answer step is extractive by default (it quotes
the best sentences and cites them), so the whole pipeline runs offline and deterministically; pass
a `generate` function to use a real model, and the same citation checker grades its output.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.glossary import Glossary, load as load_glossary  # noqa: E402
from ch02.normalize import search_key  # noqa: E402
from ch04.search import Doc, Searcher, tokens  # noqa: E402

SENTENCE = re.compile(r"(?<=[.?!।])\s+")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "is", "are", "do", "does", "i", "we", "my", "our",
        "what", "how", "when", "which", "can", "and", "or", "be", "with", "er", "e", "ki", "koto", "কত", "কি"}
EXCLUSIVE = [{"annual plan", "monthly plan"}]   # concepts a follow-up replaces rather than adds to
CITE = re.compile(r"\[([\w.-]+#\d+)\]")


# ---- conversation memory ------------------------------------------------------
PERSONAL = re.compile(r"(\+?88)?01[3-9]\d{8}|[\w.+-]+@[\w-]+\.[\w.]+")   # BD mobile numbers, emails


def forgettable(text: str) -> str:
    """What a session may keep of a question: personal identifiers masked."""
    return PERSONAL.sub("[removed]", text)


@dataclass
class Session:
    """What a conversation remembers: recent questions and the concepts they were about. Never answers."""
    turns: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)

    def remember(self, question: str, glossary: Glossary) -> None:
        self.turns = (self.turns + [forgettable(question)])[-5:]
        for t in glossary.find(question):
            if t.term_en not in self.concepts:
                self.concepts.append(t.term_en)


FOLLOW_UP = re.compile(r"^\s*(and|what about|how about|also|ar|tahole|আর|তাহলে)\b", re.IGNORECASE)


def rewrite(question: str, session: Session, glossary: Glossary) -> str:
    """Make a follow-up standalone by carrying over the concepts the conversation was about."""
    mentioned = {t.term_en for t in glossary.find(question)}
    if FOLLOW_UP.match(question) or (session.concepts and not mentioned):
        replaced = {c for group in EXCLUSIVE if group & mentioned for c in group}
        carried = [c for c in session.concepts if c not in mentioned and c not in replaced]
        if carried:
            return f"{question} ({', '.join(carried)})"
    return question


# ---- re-ranking and compression ---------------------------------------------------
def content_terms(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOP and len(t) > 1}


def rerank_score(query: str, doc: Doc, glossary: Glossary) -> float:
    """Cross-encoder stand-in: reads query and passage together. Term coverage, concept overlap, numbers."""
    q, d = content_terms(query), content_terms(doc.key)
    coverage = len(q & d) / max(len(q), 1)
    q_concepts = {t.term_en for t in glossary.find(query)}
    d_concepts = {t.term_en for t in glossary.find(doc.text + " " + doc.heading)}
    concept = len(q_concepts & d_concepts) / max(len(q_concepts), 1) if q_concepts else 0.0
    heading = len(q & content_terms(doc.heading)) / max(len(q), 1)
    return coverage + concept + 0.5 * heading


def rerank(query: str, docs: list[Doc], glossary: Glossary) -> list[tuple[Doc, float]]:
    scored = [(d, rerank_score(query, d, glossary)) for d in docs]
    return sorted(scored, key=lambda x: -x[1])


def compress(query: str, doc: Doc, max_sentences: int = 3) -> list[str]:
    """Keep the sentences of a chunk that share terms with the question, in document order."""
    sentences = [s.strip() for s in SENTENCE.split(doc.text) if s.strip()]
    q = content_terms(query)
    scored = [(i, len(q & content_terms(s))) for i, s in enumerate(sentences)]
    keep = sorted(i for i, score in sorted(scored, key=lambda x: -x[1])[:max_sentences] if score > 0)
    return [sentences[i] for i in keep] or sentences[:1]


# ---- answering ----------------------------------------------------------------------
@dataclass
class Answer:
    text: str
    citations: list[str]
    refused: bool
    query: str
    top_score: float


REFUSAL = "I could not find this in the policies you can see. Please ask the policy owner or your team lead."


def extractive_answer(query: str, ranked: list[tuple[Doc, float]], max_chunks: int = 2) -> str:
    """Quote the best sentences of the best passages, each followed by its citation."""
    top = ranked[0][1]
    parts = []
    for doc, score in ranked[:max_chunks]:
        if score < 0.75 * top:
            break                      # a much weaker passage adds noise, not support
        for s in compress(query, doc, 2):
            parts.append(f"{s} [{doc.chunk_id}]")
    return " ".join(parts)


@dataclass
class RAG:
    searcher: Searcher
    glossary: Glossary = field(default_factory=lambda: Glossary(load_glossary()))
    min_score: float = 0.5               # below this, the best passage is not good enough to answer from
    generate: Callable[[str, list[Doc]], str] | None = None

    def retrieve(self, query: str, workspace: str, k: int = 8) -> list[tuple[Doc, float]]:
        candidates = self.searcher.search(query, workspace, "hybrid", k, self.glossary.expand)
        return rerank(query, candidates, self.glossary)

    def about_other_workspaces(self, query: str, workspace: str, share: float = 0.25) -> bool:
        """True if a quarter or more of the question's words appear only in documents this workspace
        cannot see: the question is probably about something the caller has no document for."""
        mine = {t for d in self.searcher.docs if d.workspace == workspace for t in tokens(d.key)}
        others = {t for d in self.searcher.docs if d.workspace != workspace for t in tokens(d.key)}
        terms = content_terms(query)
        elsewhere = [t for t in terms if t in others and t not in mine]
        return bool(terms) and len(elsewhere) / len(terms) >= share

    def ask(self, question: str, workspace: str, session: Session | None = None) -> Answer:
        session = session or Session()
        query = rewrite(question, session, self.glossary)
        ranked = self.retrieve(query, workspace)
        session.remember(question, self.glossary)
        top = ranked[0][1] if ranked else 0.0
        # Same refusal text either way: never reveal that another team has a document about this.
        if top < self.min_score or self.about_other_workspaces(query, workspace):
            return Answer(REFUSAL, [], True, query, top)
        docs = [d for d, _ in ranked[:3]]
        text = self.generate(query, docs) if self.generate else extractive_answer(query, ranked)
        problems = check_citations(text, {d.chunk_id: d for d in docs})
        if problems:
            return Answer(REFUSAL, [], True, query, top)
        return Answer(text, CITE.findall(text), False, query, top)


# ---- the citation checker -------------------------------------------------------------
def sentences_with_citations(answer: str) -> list[str]:
    """Split into sentences, moving a citation written after the full stop ('x. [d#1] Next') back to x."""
    merged: list[str] = []
    for piece in (p.strip() for p in SENTENCE.split(answer) if p.strip()):
        lead = re.match(r"^((?:\[[^\]]+\]\s*)+)(.*)$", piece, re.S)
        if lead and merged:
            merged[-1] += " " + lead.group(1).strip()
            piece = lead.group(2).strip()
        if piece:
            merged.append(piece)
    return merged


def check_citations(answer: str, sources: dict[str, Doc]) -> list[str]:
    """Every sentence must cite a source it was given, and every number in it must appear there."""
    problems = []
    for sentence in sentences_with_citations(answer):
        cited = CITE.findall(sentence)
        if not cited:
            problems.append(f"no citation: {sentence[:60]}")
            continue
        unknown = [c for c in cited if c not in sources]
        if unknown:
            problems.append(f"cites a passage it was not given: {unknown}")
            continue
        body = CITE.sub("", sentence)
        cited_text = search_key(" ".join(sources[c].text for c in cited))
        for n in NUMBER.findall(search_key(body)):
            if n.rstrip(",") not in cited_text:
                problems.append(f"number {n} is not in the cited passage")
    return problems
