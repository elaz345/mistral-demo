"""Tests for the router and the tool-using agents."""

import pytest

from support_assistant.agents.account import AccountAgent
from support_assistant.agents.base import MAX_TOOL_ROUNDS
from support_assistant.agents.handoff import HandoffAgent
from support_assistant.agents.router import Intent, Router
from support_assistant.agents.transaction import TransactionAgent
from support_assistant.config import Settings
from support_assistant.core_banking import CardStatus, build_demo_bank
from support_assistant.policy import ActionStatus, ToolGateway
from support_assistant.session import CustomerSession
from tests.fakes import ScriptedLLM, json_reply, text_reply, tool_reply

SETTINGS = Settings(api_key="test")
SESSION = CustomerSession("C-1001", "Camille", home_branch="Lyon Centre")


@pytest.fixture
def bank():
    return build_demo_bank()


@pytest.fixture
def gateway(bank):
    return ToolGateway(bank, SESSION)


# Router ---------------------------------------------------------------------------------


def test_router_reads_intent_language_and_confidence() -> None:
    llm = ScriptedLLM(json_reply({"intent": "account", "language": "FR", "confidence": 0.93}))
    route = Router(llm, SETTINGS).route("Quel est mon solde ?", history=[])

    assert route.intent is Intent.ACCOUNT
    assert route.language == "fr"
    assert route.is_confident
    assert llm.requests[0]["model"] == SETTINGS.router_model


def test_unreadable_routing_decision_is_treated_as_unsure() -> None:
    route = Router(ScriptedLLM(text_reply("account, I think")), SETTINGS).route("hm", [])
    assert not route.is_confident


# Account agent --------------------------------------------------------------------------


def test_account_agent_answers_from_tool_results(gateway) -> None:
    def final_reply(messages):
        tool_message = messages[-1]
        assert tool_message["role"] == "tool"
        assert "2,431.58" in tool_message["content"]
        return text_reply("Your current account balance is €2,431.58.")

    llm = ScriptedLLM(tool_reply("get_balances"), final_reply)
    reply = AccountAgent(llm, gateway, SETTINGS).handle("What's my balance?", SESSION, [])

    assert reply.text == "Your current account balance is €2,431.58."
    assert [r.name for r in reply.tool_records] == ["get_balances"]
    assert reply.tool_records[0].outcome == "ok"


def test_account_agent_refuses_an_action_tool_without_crashing(gateway, bank) -> None:
    llm = ScriptedLLM(
        tool_reply("lock_card", {"card_id": "K-1001-1"}), text_reply("I can't do that here.")
    )
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Lock my card", SESSION, [])

    assert reply.tool_records[0].outcome == "blocked_by_policy"
    assert bank.list_cards("C-1001")[0].status is CardStatus.ACTIVE


def test_account_agent_notes_that_amounts_were_verified(gateway) -> None:
    llm = ScriptedLLM(tool_reply("get_balances"), text_reply("Your balance is €2,431.58."))
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Balance?", SESSION, [])
    assert "all amounts match" in reply.notes[0]


def test_wrong_amount_is_replaced_by_an_answer_built_from_the_data(gateway) -> None:
    llm = ScriptedLLM(tool_reply("get_balances"), text_reply("Your balance is €2,341.85."))
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Balance?", SESSION, [])

    assert "2,341.85" not in reply.text
    assert "Current account ending 4410: 2,431.58 EUR" in reply.text
    assert "2,341.85 not in the bank's data" in reply.notes[0]


def test_account_agent_reports_outage_to_the_model(gateway, bank) -> None:
    bank.outage = True
    llm = ScriptedLLM(tool_reply("get_balances"), text_reply("Our systems are slow right now."))
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Balance?", SESSION, [])
    assert reply.tool_records[0].outcome == "service_unavailable"


def test_agent_stops_after_too_many_tool_rounds(gateway) -> None:
    llm = ScriptedLLM(*[tool_reply("get_balances") for _ in range(MAX_TOOL_ROUNDS)])
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Balance?", SESSION, [])
    assert "adviser" in reply.text


# Transaction agent ----------------------------------------------------------------------


def test_lock_request_becomes_a_pending_action(gateway, bank) -> None:
    llm = ScriptedLLM(tool_reply("list_cards"), tool_reply("lock_card", {"card_id": "K-1001-1"}))
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("Lock my Visa", SESSION, [])

    assert reply.pending_action is not None
    assert reply.pending_action.status is ActionStatus.AWAITING_CONFIRMATION
    assert reply.text == "Please confirm: Lock Visa Debit ending 4321?"
    assert bank.list_cards("C-1001")[0].status is CardStatus.ACTIVE  # nothing changed yet


def test_unclear_card_offers_choices(gateway) -> None:
    llm = ScriptedLLM(tool_reply("list_cards"), text_reply("Which card would you like to lock?"))
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("Lock my card", SESSION, [])

    assert reply.choices == ["Visa Debit ending 4321", "Mastercard Credit ending 8890"]


def test_unlock_choices_offer_only_locked_cards(gateway) -> None:
    llm = ScriptedLLM(tool_reply("list_cards"), text_reply("Which card should I unlock?"))
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("Unlock my card", SESSION, [])
    assert reply.choices == ["Travel card ending 6017"]
    assert reply.pending_action is None


def test_invented_tool_is_blocked_by_policy(gateway) -> None:
    llm = ScriptedLLM(
        tool_reply("transfer_money", {"amount": 1000}),
        text_reply("I can't move money, but an adviser can help."),
    )
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("Send €1000", SESSION, [])
    assert reply.tool_records[0].outcome == "blocked_by_policy"


def test_another_customers_card_cannot_be_targeted(gateway, bank) -> None:
    llm = ScriptedLLM(tool_reply("lock_card", {"card_id": "K-2002-1"}))
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("Lock card K-2002-1", SESSION, [])

    assert reply.pending_action is None
    assert "couldn't find that card" in reply.text
    assert bank.list_cards("C-2002")[0].status is CardStatus.ACTIVE


# Handoff agent --------------------------------------------------------------------------


def test_handoff_creates_ticket_with_summary() -> None:
    llm = ScriptedLLM(
        json_reply({"summary": "Customer unhappy about a fee.", "category": "complaint"})
    )
    reply = HandoffAgent(llm, SETTINGS).handle("I want to complain!", SESSION, [])

    assert reply.handoff.summary == "Customer unhappy about a fee."
    assert reply.handoff.priority == "normal"
    assert reply.handoff.ticket_id in reply.text


def test_urgent_handoff_still_happens_if_summary_fails() -> None:
    reply = HandoffAgent(ScriptedLLM(text_reply("not json")), SETTINGS).handle(
        "I can't cope anymore", SESSION, [], urgent=True
    )
    assert reply.handoff.priority == "urgent"
    assert reply.handoff.category == "vulnerable_customer"
    assert "112" in reply.text
