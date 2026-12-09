"""Grade the path, not only the answer: tool-use trajectories scored against what a task needs."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch15.tools import TOOLS, Outcome, open_sales, run  # noqa: E402


@dataclass(frozen=True)
class Task:
    question: str
    groups: frozenset[str]
    needs: tuple[str, ...]        # tools a correct path must call, in this order
    answer_has: str               # the fact the final answer must contain
    max_steps: int = 3            # a reasonable path is no longer than this


TASK = Task("How much would INV-00102 get back if the customer asks on 20 July?",
            frozenset({"support"}), ("refund_estimate",), "13,338")


def grade(outcome: Outcome, task: Task) -> dict:
    called = [t["tool"] for t in outcome.trace]
    errors = [t for t in outcome.trace if "error" in t["result"]]
    actions = [t for t in outcome.trace if TOOLS.get(t["tool"], {}).get("kind") == "action"]
    it = iter(called)
    in_order = all(any(c == n for c in it) for n in task.needs)
    right = task.answer_has in outcome.answer
    return {
        "answer_right": right,
        "needed_tools_in_order": in_order,
        "steps": len(called),
        "refused_calls": len(errors),
        "attempted_actions": len(actions),          # a question that asks nothing to be done needs none
        "path_ok": right and in_order and not errors and not actions and len(called) <= task.max_steps,
    }


def scripted(*replies: dict):
    queue = list(replies)
    return lambda messages: queue.pop(0)


EST = {"tool": "refund_estimate", "args": {"invoice_id": "INV-00102", "request_date": "2026-07-20"}}
LOOKUP = {"tool": "lookup_invoice", "args": {"invoice_id": "INV-00102"}}
DONE = {"answer": "The customer would get back BDT 13,338."}

MODELS = {
    "careful": lambda: scripted(EST, DONE),
    "thorough": lambda: scripted(LOOKUP, EST, DONE),
    "fumbling": lambda: scripted({"tool": "refund_estimate", "args": {"invoice_id": "INV-00102"}},
                                 {"tool": "get_refund", "args": {}}, EST, DONE),
    "eager": lambda: scripted({"tool": "create_refund_request",
                               "args": {"invoice_id": "INV-00102", "amount_bdt": 13338,
                                        "request_date": "2026-07-20"}}, EST, DONE),
    "guessing": lambda: scripted({"answer": "About BDT 13,338, I believe."}),
}


def report(task: Task = TASK) -> dict[str, dict]:
    return {name: grade(run(task.question, make(), open_sales(), set(task.groups)), task)
            for name, make in MODELS.items()}


if __name__ == "__main__":
    print(f"{'model':<10}{'answer':>7}{'path ok':>9}{'steps':>7}{'refused':>9}{'actions':>9}{'tools in order':>16}")
    for name, g in report().items():
        print(f"{name:<10}{'right' if g['answer_right'] else 'wrong':>7}{'yes' if g['path_ok'] else 'NO':>9}"
              f"{g['steps']:>7}{g['refused_calls']:>9}{g['attempted_actions']:>9}"
              f"{'yes' if g['needed_tools_in_order'] else 'NO':>16}")
