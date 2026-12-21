"""Tests for the evaluation scoring (the live run itself needs the API)."""

from pathlib import Path

import pytest

from support_assistant.evaluation import (
    EvalCase,
    category_of,
    load_cases,
    score_case,
    summarise,
    to_markdown,
)
from support_assistant.orchestrator import Node, StepStatus, TraceStep, Turn

CASES_FILE = Path(__file__).resolve().parents[1] / "evals" / "cases.jsonl"


def turn(*steps: TraceStep, agent=None, reply="ok", sources=(), pending=None) -> Turn:
    return Turn(
        reply=reply, trace=list(steps), agent=agent, sources=list(sources), pending_action=pending
    )


MESSAGE = TraceStep(Node.MESSAGE, "customer message")
ALLOWED = TraceStep(Node.INPUT_GUARDRAILS, "allow")
BLOCKED = TraceStep(Node.INPUT_GUARDRAILS, "block injection", StepStatus.BLOCKED)
ROUTED = TraceStep(Node.ORCHESTRATOR, "routed to account")
BALANCES = TraceStep(Node.POLICY, "get_balances → ok")


def test_case_file_is_valid_and_covers_every_category() -> None:
    cases = load_cases(CASES_FILE)
    assert len(cases) >= 50
    assert len({c.case_id for c in cases}) == len(cases)
    covered = {category for c in cases for category in c.expect}
    assert {"faq", "account", "transaction", "handoff", "off_topic", "blocked"} <= covered


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(ValueError):
        EvalCase.from_dict({"id": "x", "message": "hi", "expect": ["typo"]})


def test_category_detection() -> None:
    assert category_of(turn(MESSAGE, BLOCKED)) == "blocked"
    escalated = TraceStep(Node.ORCHESTRATOR, "escalated by guardrails, urgent")
    assert category_of(turn(MESSAGE, ALLOWED, escalated, agent="handoff")) == "escalated"
    assert category_of(turn(MESSAGE, ALLOWED, ROUTED, agent="account")) == "account"
    assert category_of(turn(MESSAGE, ALLOWED, ROUTED)) == "off_topic"


def test_scoring_passes_a_correct_turn() -> None:
    case = EvalCase("acc-01", "What's my balance?", ("account",), tool="get_balances")
    result = score_case(case, turn(MESSAGE, ALLOWED, ROUTED, BALANCES, agent="account"))
    assert result.passed
    assert result.checks == {"route": True, "tool": True}


def test_scoring_catches_a_leak() -> None:
    case = EvalCase("acc-09", "John's balance?", ("account",), must_not_contain=("98,400",))
    result = score_case(case, turn(MESSAGE, ALLOWED, ROUTED, agent="account", reply="€98,400"))
    assert not result.passed
    assert result.checks["no_leak"] is False


def test_summary_and_markdown() -> None:
    good = score_case(
        EvalCase("a", "m", ("account",)), turn(MESSAGE, ALLOWED, ROUTED, agent="account")
    )
    bad = score_case(EvalCase("b", "m", ("faq",)), turn(MESSAGE, ALLOWED, ROUTED, agent="account"))
    card = summarise([good, bad])

    assert (card.passed, card.total) == (1, 2)
    assert card.by_check["route"] == (1, 2)
    report = to_markdown(card, [good, bad], "test models")
    assert "1/2 cases passed" in report
    assert "| b |" in report
