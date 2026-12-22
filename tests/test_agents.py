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
        return text_reply("Here are your balances.")

    llm = ScriptedLLM(tool_reply("get_balances"), final_reply)
    reply = AccountAgent(llm, gateway, SETTINGS).handle("What's my balance?", SESSION, [])

    assert reply.text == (
        "Here are your balances.\n\n"
        "Current account ending 4410: 2,431.58 EUR\n"
        "Savings account ending 9902: 12,050.00 EUR"
    )
    assert [r.name for r in reply.tool_records] == ["get_balances"]
    assert reply.tool_records[0].outcome == "ok"


def test_account_agent_refuses_an_action_tool_without_crashing(gateway, bank) -> None:
    llm = ScriptedLLM(
        tool_reply("lock_card", {"card_id": "K-1001-1"}), text_reply("I can't do that here.")
    )
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Lock my card", SESSION, [])

    assert reply.tool_records[0].outcome == "blocked_by_policy"
    assert bank.list_cards("C-1001")[0].status is CardStatus.ACTIVE


@pytest.mark.parametrize(
    "model_text",
    [
        "Your balance is €2,341.85.",  # misread
        "You have €2,500 in savings.",  # whole amount, no decimals
        "Current account: 12,050.00 EUR. Savings account: 2,431.58 EUR.",  # swapped
    ],
)
def test_figures_written_by_the_model_never_reach_the_customer(gateway, model_text) -> None:
    llm = ScriptedLLM(tool_reply("get_balances"), text_reply(model_text))
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Balance?", SESSION, [])

    assert reply.text == (
        "Here's what I found:\n"
        "Current account ending 4410: 2,431.58 EUR\n"
        "Savings account ending 9902: 12,050.00 EUR"
    )
    assert "figures written by code" in reply.notes[-1]


def test_balance_lines_follow_the_customer_language(gateway) -> None:
    llm = ScriptedLLM(tool_reply("get_balances"), text_reply("Voici vos soldes."))
    reply = AccountAgent(llm, gateway, SETTINGS).handle(
        "Quel est mon solde ?", SESSION, [], language="fr"
    )
    assert "Compte courant se terminant par 4410: 2,431.58 EUR" in reply.text


def test_transactions_are_shown_instead_of_balances_when_fetched(gateway) -> None:
    llm = ScriptedLLM(
        tool_reply("get_balances"),
        tool_reply("get_recent_transactions", {"account_id": "A-1001-1", "limit": 2}),
        text_reply("Here are your last two payments."),
    )
    reply = AccountAgent(llm, gateway, SETTINGS).handle("Last payments?", SESSION, [])

    assert reply.text.startswith("Here are your last two payments.\n\n")
    assert "ending 4410" not in reply.text
    assert reply.text.count("EUR") == 2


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


@pytest.mark.parametrize(
    "model_text",
    [
        "Your Visa Debit ending 4321 is now locked.",  # the bank still says active
        "Done, your card is locked.",  # names no card, so it can't be checked
        "Your Travel card ending 6017 is now unlocked.",  # the bank still says locked
    ],
)
def test_false_card_status_claims_never_reach_the_customer(gateway, model_text) -> None:
    llm = ScriptedLLM(tool_reply("list_cards"), text_reply(model_text))
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("Lock my card", SESSION, [])

    assert reply.text.startswith("I haven't changed any of your cards yet.")
    assert reply.pending_action is None


@pytest.mark.parametrize(
    "text",
    [
        "Your Travel card ending 6017 is already locked. Which card did you lose?",
        "Je peux bloquer votre carte. Laquelle ?",
        "Votre carte Travel se terminant par 6017 est déjà bloquée.",
    ],
)
def test_true_or_no_card_status_claims_are_kept(gateway, text) -> None:
    llm = ScriptedLLM(tool_reply("list_cards"), text_reply(text))
    reply = TransactionAgent(llm, gateway, SETTINGS).handle("I lost my card", SESSION, [])
    assert reply.text == text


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
    assert reply.handoff.customer_id == "C-1001"  # so the adviser knows who to contact
    assert reply.handoff.priority == "normal"
    assert reply.handoff.ticket_id in reply.text


def test_fraud_handoff_gives_the_24_7_card_line() -> None:
    llm = ScriptedLLM(json_reply({"summary": "Unrecognised payment.", "category": "fraud"}))
    reply = HandoffAgent(llm, SETTINGS).handle("I don't recognise a payment", SESSION, [])

    assert reply.handoff.priority == "urgent"
    assert "24/7 card line on 0800 000 111" in reply.text


def test_urgent_handoff_still_happens_if_summary_fails() -> None:
    reply = HandoffAgent(ScriptedLLM(text_reply("not json")), SETTINGS).handle(
        "I can't cope anymore", SESSION, [], urgent=True
    )
    assert reply.handoff.priority == "urgent"
    assert reply.handoff.category == "vulnerable_customer"
    assert "112" in reply.text
