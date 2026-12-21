"""Tests for the tool gateway: the rules the model can never get around."""

import pytest

from support_assistant.core_banking import CardStatus, build_demo_bank
from support_assistant.policy import (
    ACTION_TTL_SECONDS,
    MAX_CODE_ATTEMPTS,
    ActionStatus,
    PolicyViolationError,
    ToolGateway,
)
from support_assistant.session import CustomerSession

CAMILLE = CustomerSession(customer_id="C-1001", display_name="Camille")
VISA = "K-1001-1"
JOHNS_CARD = "K-2002-1"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def bank():
    return build_demo_bank()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def gateway(bank, clock):
    return ToolGateway(bank, CAMILLE, clock=clock)


def card_status(bank, card_id: str) -> CardStatus:
    customer = "C-2002" if card_id == JOHNS_CARD else "C-1001"
    return next(c.status for c in bank.list_cards(customer) if c.card_id == card_id)


# Identity and access ------------------------------------------------------------------


def test_balances_are_for_the_session_customer_only(gateway) -> None:
    result = gateway.run_read("get_balances", {})
    names = {a["account_id"] for a in result["accounts"]}
    assert names == {"A-1001-1", "A-1001-2"}


def test_model_supplied_customer_id_is_ignored(gateway) -> None:
    result = gateway.run_read("get_balances", {"customer_id": "C-2002"})
    assert all(a["account_id"].startswith("A-1001") for a in result["accounts"])


def test_another_customers_account_returns_not_found(gateway) -> None:
    result = gateway.run_read("get_recent_transactions", {"account_id": "A-2002-1"})
    assert result == {"error": "not_found"}


def test_cannot_propose_action_on_another_customers_card(gateway, bank) -> None:
    outcome = gateway.propose("lock_card", {"card_id": JOHNS_CARD})
    assert outcome.status is ActionStatus.FAILED
    assert card_status(bank, JOHNS_CARD) is CardStatus.ACTIVE


def test_unauthenticated_session_cannot_use_tools(bank) -> None:
    gateway = ToolGateway(bank, CustomerSession("C-1001", "Camille", authenticated=False))
    with pytest.raises(PolicyViolationError):
        gateway.run_read("get_balances", {})


# Tools that are not allowed -------------------------------------------------------------


def test_there_is_no_tool_that_moves_money(gateway) -> None:
    with pytest.raises(PolicyViolationError):
        gateway.propose("transfer_money", {"amount": 1000, "to": "attacker"})


def test_action_cannot_be_run_as_a_read(gateway, bank) -> None:
    with pytest.raises(PolicyViolationError):
        gateway.run_read("lock_card", {"card_id": VISA})
    assert card_status(bank, VISA) is CardStatus.ACTIVE


# Risk tiers -----------------------------------------------------------------------------


def test_proposing_an_action_changes_nothing(gateway, bank) -> None:
    outcome = gateway.propose("lock_card", {"card_id": VISA})
    assert outcome.status is ActionStatus.AWAITING_CONFIRMATION
    assert outcome.message == "Lock Visa Debit ending 4321?"
    assert card_status(bank, VISA) is CardStatus.ACTIVE


def test_lock_runs_after_one_confirmation(gateway, bank) -> None:
    proposed = gateway.propose("lock_card", {"card_id": VISA})
    done = gateway.confirm(proposed.action.action_id)

    assert done.status is ActionStatus.COMPLETED
    assert done.reference.startswith("OP-")
    assert card_status(bank, VISA) is CardStatus.LOCKED
    assert bank.audit_log[-1].action == "card_locked"


def lock_visa(gateway) -> None:
    proposed = gateway.propose("lock_card", {"card_id": VISA})
    gateway.confirm(proposed.action.action_id)


def test_unlock_needs_a_one_time_code(gateway, bank) -> None:
    lock_visa(gateway)
    proposed = gateway.propose("unlock_card", {"card_id": VISA})
    after_confirm = gateway.confirm(proposed.action.action_id)

    assert after_confirm.status is ActionStatus.AWAITING_CODE
    assert card_status(bank, VISA) is CardStatus.LOCKED

    done = gateway.submit_code(proposed.action.action_id, gateway.codes.last_sent)
    assert done.status is ActionStatus.COMPLETED
    assert card_status(bank, VISA) is CardStatus.ACTIVE


def test_wrong_codes_cancel_the_request(gateway, bank) -> None:
    lock_visa(gateway)
    proposed = gateway.propose("unlock_card", {"card_id": VISA})
    gateway.confirm(proposed.action.action_id)

    for _ in range(MAX_CODE_ATTEMPTS):
        outcome = gateway.submit_code(proposed.action.action_id, "000000x")

    assert outcome.status is ActionStatus.CANCELLED
    assert card_status(bank, VISA) is CardStatus.LOCKED


def test_already_locked_card_needs_no_action(gateway) -> None:
    lock_visa(gateway)
    outcome = gateway.propose("lock_card", {"card_id": VISA})
    assert outcome.status is ActionStatus.NO_CHANGE
    assert "already locked" in outcome.message


def test_cancelled_action_cannot_be_confirmed(gateway, bank) -> None:
    proposed = gateway.propose("lock_card", {"card_id": VISA})
    gateway.cancel(proposed.action.action_id)

    outcome = gateway.confirm(proposed.action.action_id)
    assert outcome.status is ActionStatus.FAILED
    assert card_status(bank, VISA) is CardStatus.ACTIVE


def test_stale_action_expires(gateway, bank, clock) -> None:
    proposed = gateway.propose("lock_card", {"card_id": VISA})
    clock.now += ACTION_TTL_SECONDS + 1

    outcome = gateway.confirm(proposed.action.action_id)
    assert outcome.status is ActionStatus.EXPIRED
    assert card_status(bank, VISA) is CardStatus.ACTIVE


# Outages --------------------------------------------------------------------------------


def test_read_during_outage_returns_error_not_exception(gateway, bank) -> None:
    bank.outage = True
    assert gateway.run_read("get_balances", {}) == {"error": "service_unavailable"}


def test_confirm_during_outage_can_be_retried_without_acting_twice(gateway, bank) -> None:
    proposed = gateway.propose("lock_card", {"card_id": VISA})
    bank.outage = True
    failed = gateway.confirm(proposed.action.action_id)
    assert failed.status is ActionStatus.FAILED

    bank.outage = False
    assert card_status(bank, VISA) is CardStatus.ACTIVE
    done = gateway.confirm(proposed.action.action_id)
    assert done.status is ActionStatus.COMPLETED
    assert len(bank.audit_log) == 1
