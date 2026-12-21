"""Tests for the FAQ agent's grounding rules."""

from pathlib import Path

import pytest

from support_assistant.agents.faq import FAQAgent
from support_assistant.config import Settings
from support_assistant.guardrails import NO_SOURCE_REPLACEMENT
from support_assistant.knowledge import KnowledgeBase, load_help_pages
from support_assistant.session import CustomerSession
from tests.fakes import ScriptedLLM, json_reply, text_reply

HELP_PAGES = Path(__file__).resolve().parents[1] / "data" / "help_pages"
SESSION = CustomerSession("C-1001", "Camille", home_branch="Lyon Centre")
SETTINGS = Settings(api_key="test")


@pytest.fixture(scope="module")
def knowledge():
    return KnowledgeBase(load_help_pages(HELP_PAGES))


def ask(knowledge, llm, message="What are the opening hours of my branch?"):
    return FAQAgent(llm, knowledge, SETTINGS).handle(message, SESSION, history=[])


def test_grounded_answer_keeps_its_sources(knowledge) -> None:
    llm = ScriptedLLM(
        json_reply(
            {
                "answerable": True,
                "answer": "Lyon Centre is open Tuesday to Saturday, 9:30 to 17:30.",
                "source_ids": ["branches#lyon-centre-branch"],
            }
        )
    )
    reply = ask(knowledge, llm)

    assert reply.text.startswith("Lyon Centre is open")
    assert reply.sources == ["Branch opening hours › Lyon Centre branch"]
    assert reply.sources_required


def test_home_branch_is_given_to_the_model(knowledge) -> None:
    llm = ScriptedLLM(json_reply({"answerable": False, "answer": "", "source_ids": []}))
    ask(knowledge, llm)
    assert "Customer's home branch: Lyon Centre" in llm.requests[0]["messages"][-1]["content"]


def test_unanswerable_question_gets_the_safe_reply(knowledge) -> None:
    llm = ScriptedLLM(json_reply({"answerable": False, "answer": "", "source_ids": []}))
    assert ask(knowledge, llm, "What's the share price today?").text == NO_SOURCE_REPLACEMENT


def test_invented_source_is_rejected(knowledge) -> None:
    llm = ScriptedLLM(
        json_reply({"answerable": True, "answer": "Open 24/7.", "source_ids": ["made-up#page"]})
    )
    reply = ask(knowledge, llm)
    assert reply.text == NO_SOURCE_REPLACEMENT
    assert reply.sources == []


def test_invalid_json_gets_the_safe_reply(knowledge) -> None:
    reply = ask(knowledge, ScriptedLLM(text_reply("Sure! Branches open at 9.")))
    assert reply.text == NO_SOURCE_REPLACEMENT
