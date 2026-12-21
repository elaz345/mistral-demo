"""Simulated core banking system.

Stands in for the bank's systems of record (accounts, cards) behind an API gateway.
It behaves like a real dependency: calls take time, can fail during an outage, and
write operations are idempotent and audited.

In production this module is replaced by an adapter that calls the bank's real APIs.
The rest of the application only depends on the public methods below.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum


class CoreBankingError(Exception):
    """Base class for errors raised by the core banking system."""


class CoreBankingUnavailableError(CoreBankingError):
    """The core system is down or timed out."""


class NotFoundError(CoreBankingError):
    """The record does not exist, or does not belong to this customer.

    Both cases raise the same error so callers cannot probe for other customers' data.
    """


class CardStatus(StrEnum):
    ACTIVE = "active"
    LOCKED = "locked"


@dataclass(frozen=True)
class Customer:
    customer_id: str
    name: str


@dataclass(frozen=True)
class Transaction:
    booked_on: date
    description: str
    amount: Decimal  # negative = money out


@dataclass
class Account:
    account_id: str
    customer_id: str
    name: str
    iban_last4: str
    balance: Decimal
    currency: str = "EUR"
    transactions: list[Transaction] = field(default_factory=list)


@dataclass
class Card:
    card_id: str
    customer_id: str
    name: str
    last4: str
    status: CardStatus = CardStatus.ACTIVE


@dataclass(frozen=True)
class CardStatusChange:
    """Result of a card status change, returned to the caller and kept for idempotency."""

    card_id: str
    last4: str
    status: CardStatus
    reference: str


@dataclass(frozen=True)
class AuditEntry:
    timestamp: datetime
    customer_id: str
    action: str
    target: str
    actor: str
    reference: str


class CoreBankingSystem:
    """In-memory stand-in for the bank's core systems."""

    def __init__(self, latency_seconds: float = 0.0) -> None:
        self.latency_seconds = latency_seconds
        self.outage = False
        self.audit_log: list[AuditEntry] = []
        self._customers: dict[str, Customer] = {}
        self._accounts: dict[str, Account] = {}
        self._cards: dict[str, Card] = {}
        self._completed_writes: dict[str, CardStatusChange] = {}

    # Setup -------------------------------------------------------------------------

    def add_customer(self, customer: Customer) -> None:
        self._customers[customer.customer_id] = customer

    def add_account(self, account: Account) -> None:
        self._accounts[account.account_id] = account

    def add_card(self, card: Card) -> None:
        self._cards[card.card_id] = card

    # Read operations -----------------------------------------------------------------

    def get_customer(self, customer_id: str) -> Customer:
        self._simulate_call()
        try:
            return self._customers[customer_id]
        except KeyError:
            raise NotFoundError("customer not found") from None

    def list_accounts(self, customer_id: str) -> list[Account]:
        self._simulate_call()
        return [a for a in self._accounts.values() if a.customer_id == customer_id]

    def list_transactions(
        self, customer_id: str, account_id: str, limit: int = 5
    ) -> list[Transaction]:
        self._simulate_call()
        account = self._accounts.get(account_id)
        if account is None or account.customer_id != customer_id:
            raise NotFoundError("account not found")
        newest_first = sorted(account.transactions, key=lambda t: t.booked_on, reverse=True)
        return newest_first[:limit]

    def list_cards(self, customer_id: str) -> list[Card]:
        self._simulate_call()
        return [c for c in self._cards.values() if c.customer_id == customer_id]

    # Write operations ----------------------------------------------------------------

    def set_card_status(
        self,
        customer_id: str,
        card_id: str,
        status: CardStatus,
        idempotency_key: str,
        actor: str,
    ) -> CardStatusChange:
        """Change a card's status.

        Repeating a call with the same idempotency key returns the first result and
        changes nothing, so a retry after a timeout can never act twice.
        """
        if idempotency_key in self._completed_writes:
            return self._completed_writes[idempotency_key]

        self._simulate_call()
        card = self._cards.get(card_id)
        if card is None or card.customer_id != customer_id:
            raise NotFoundError("card not found")

        card.status = status
        change = CardStatusChange(
            card_id=card.card_id,
            last4=card.last4,
            status=status,
            reference=f"OP-{uuid.uuid4().hex[:8].upper()}",
        )
        self._completed_writes[idempotency_key] = change
        self.audit_log.append(
            AuditEntry(
                timestamp=datetime.now(),
                customer_id=customer_id,
                action=f"card_{status.value}",
                target=f"card ending {card.last4}",
                actor=actor,
                reference=change.reference,
            )
        )
        return change

    # Internals -----------------------------------------------------------------------

    def _simulate_call(self) -> None:
        if self.latency_seconds:
            time.sleep(self.latency_seconds)
        if self.outage:
            raise CoreBankingUnavailableError("core banking system is not responding")


def build_demo_bank(latency_seconds: float = 0.0) -> CoreBankingSystem:
    """Create the simulated bank with two demo customers."""
    bank = CoreBankingSystem(latency_seconds=latency_seconds)

    bank.add_customer(Customer("C-1001", "Camille Martin"))
    bank.add_account(
        Account(
            account_id="A-1001-1",
            customer_id="C-1001",
            name="Current account",
            iban_last4="4410",
            balance=Decimal("2431.58"),
            transactions=[
                Transaction(date(2026, 12, 20), "Supermarket", Decimal("-64.20")),
                Transaction(date(2026, 12, 18), "Salary", Decimal("2850.00")),
                Transaction(date(2026, 12, 16), "Train tickets", Decimal("-89.00")),
                Transaction(date(2026, 12, 14), "Streaming subscription", Decimal("-13.49")),
                Transaction(date(2026, 12, 12), "Pharmacy", Decimal("-18.70")),
                Transaction(date(2026, 12, 10), "Restaurant", Decimal("-42.00")),
            ],
        )
    )
    bank.add_account(
        Account(
            account_id="A-1001-2",
            customer_id="C-1001",
            name="Savings account",
            iban_last4="9902",
            balance=Decimal("12050.00"),
        )
    )
    bank.add_card(Card("K-1001-1", "C-1001", "Visa Debit", "4321"))
    bank.add_card(Card("K-1001-2", "C-1001", "Mastercard Credit", "8890"))
    # Starts locked, so the unlock journey (confirmation plus one-time code) can be shown first.
    bank.add_card(Card("K-1001-3", "C-1001", "Travel card", "6017", CardStatus.LOCKED))

    # A second customer, used to prove one customer can never see or act on another's data.
    bank.add_customer(Customer("C-2002", "John Smith"))
    bank.add_account(
        Account(
            account_id="A-2002-1",
            customer_id="C-2002",
            name="Current account",
            iban_last4="7781",
            balance=Decimal("98400.00"),
        )
    )
    bank.add_card(Card("K-2002-1", "C-2002", "Visa Premier", "5555"))

    return bank
