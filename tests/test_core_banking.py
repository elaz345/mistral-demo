"""Tests for the simulated core banking system."""

from decimal import Decimal

import pytest

from support_assistant.core_banking import (
    CardStatus,
    CoreBankingUnavailableError,
    NotFoundError,
    build_demo_bank,
)


@pytest.fixture
def bank():
    return build_demo_bank()


def test_customer_sees_only_their_own_accounts(bank) -> None:
    accounts = bank.list_accounts("C-1001")
    assert {a.account_id for a in accounts} == {"A-1001-1", "A-1001-2"}
    assert all(a.customer_id == "C-1001" for a in accounts)


def test_balances_use_decimal(bank) -> None:
    current = bank.list_accounts("C-1001")[0]
    assert current.balance == Decimal("2431.58")


def test_transactions_are_newest_first_and_limited(bank) -> None:
    transactions = bank.list_transactions("C-1001", "A-1001-1", limit=3)
    assert len(transactions) == 3
    dates = [t.booked_on for t in transactions]
    assert dates == sorted(dates, reverse=True)


def test_cannot_read_another_customers_transactions(bank) -> None:
    with pytest.raises(NotFoundError):
        bank.list_transactions("C-1001", "A-2002-1")


def test_lock_card_changes_status_and_writes_audit_entry(bank) -> None:
    change = bank.set_card_status("C-1001", "K-1001-1", CardStatus.LOCKED, "key-1", "customer")

    assert change.status is CardStatus.LOCKED
    assert change.reference.startswith("OP-")
    assert bank.list_cards("C-1001")[0].status is CardStatus.LOCKED
    assert len(bank.audit_log) == 1
    assert bank.audit_log[0].action == "card_locked"


def test_repeated_request_with_same_key_acts_once(bank) -> None:
    first = bank.set_card_status("C-1001", "K-1001-1", CardStatus.LOCKED, "key-1", "customer")
    retry = bank.set_card_status("C-1001", "K-1001-1", CardStatus.LOCKED, "key-1", "customer")

    assert retry == first
    assert len(bank.audit_log) == 1


def test_cannot_act_on_another_customers_card(bank) -> None:
    with pytest.raises(NotFoundError):
        bank.set_card_status("C-1001", "K-2002-1", CardStatus.LOCKED, "key-1", "customer")
    assert bank.audit_log == []


def test_outage_raises_unavailable(bank) -> None:
    bank.outage = True
    with pytest.raises(CoreBankingUnavailableError):
        bank.list_accounts("C-1001")
