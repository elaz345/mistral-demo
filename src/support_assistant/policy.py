"""The tool gateway: the only path from an agent to the bank.

Agents propose tool calls; this module decides what actually happens:

- The customer ID always comes from the session, never from the model.
- Read tools run straight away and return masked data.
- Actions are never executed directly. They become a pending action the customer must
  confirm, and higher-risk actions also need a one-time code (risk tiers in tools.py).
- Each action carries an idempotency key, so a retry after a timeout cannot act twice.
"""

from __future__ import annotations

import secrets
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any

from support_assistant.core_banking import (
    CardStatus,
    CoreBankingSystem,
    CoreBankingUnavailableError,
    NotFoundError,
)
from support_assistant.session import CustomerSession
from support_assistant.tools import TOOLS, RiskTier, ToolSpec

ACTION_TTL_SECONDS = 300
MAX_CODE_ATTEMPTS = 3
MAX_TRANSACTIONS = 10


class PolicyViolationError(Exception):
    """A tool call that is never allowed, whatever the conversation says."""


class ActionStatus(StrEnum):
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    AWAITING_CODE = "awaiting_code"
    COMPLETED = "completed"
    NO_CHANGE = "no_change"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    FAILED = "failed"


@dataclass
class PendingAction:
    action_id: str
    tool: str
    risk: RiskTier
    card_id: str
    card_name: str
    card_last4: str
    target_status: CardStatus
    idempotency_key: str
    created_at: float
    status: ActionStatus = ActionStatus.AWAITING_CONFIRMATION
    code_attempts: int = 0

    @property
    def summary(self) -> str:
        verb = "Lock" if self.target_status is CardStatus.LOCKED else "Unlock"
        return f"{verb} {self.card_name} ending {self.card_last4}"


@dataclass(frozen=True)
class ActionOutcome:
    """What happened to an action, with a customer-facing message."""

    status: ActionStatus
    message: str
    action: PendingAction | None = None
    reference: str | None = None


@dataclass
class OneTimeCodeService:
    """Simulates sending a one-time code to the customer's phone.

    In production this is the bank's existing strong customer authentication (for
    example an in-app approval or SMS code). Here the last code is kept so the demo
    UI can display it as if it had arrived by text message.
    """

    _codes: dict[str, str] = field(default_factory=dict)
    last_sent: str | None = None

    def send(self, action_id: str) -> str:
        code = f"{secrets.randbelow(1_000_000):06d}"
        self._codes[action_id] = code
        self.last_sent = code
        return code

    def verify(self, action_id: str, code: str) -> bool:
        expected = self._codes.get(action_id)
        return expected is not None and secrets.compare_digest(expected, code.strip())


class ToolGateway:
    """Runs read tools and manages actions for one customer session."""

    def __init__(
        self,
        bank: CoreBankingSystem,
        session: CustomerSession,
        codes: OneTimeCodeService | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.bank = bank
        self.session = session
        self.codes = codes or OneTimeCodeService()
        self._clock = clock
        self.pending: dict[str, PendingAction] = {}

    # Read tools ----------------------------------------------------------------------

    def run_read(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a read-only tool and return a JSON-serialisable result for the model."""
        self._check_allowed(tool, expected=RiskTier.READ)
        customer_id = self.session.customer_id
        try:
            if tool == "get_balances":
                return {
                    "accounts": [
                        {
                            "account_id": a.account_id,
                            "name": a.name,
                            "account_ending": a.iban_last4,
                            "balance": format_money(a.balance),
                            "currency": a.currency,
                        }
                        for a in self.bank.list_accounts(customer_id)
                    ]
                }
            if tool == "get_recent_transactions":
                limit = _clamp(args.get("limit", 5), 1, MAX_TRANSACTIONS)
                rows = self.bank.list_transactions(customer_id, str(args["account_id"]), limit)
                return {
                    "account_id": args["account_id"],
                    "transactions": [
                        {
                            "date": t.booked_on.isoformat(),
                            "description": t.description,
                            "amount": format_money(t.amount),
                        }
                        for t in rows
                    ],
                }
            if tool == "list_cards":
                return {
                    "cards": [
                        {
                            "card_id": c.card_id,
                            "name": c.name,
                            "card_ending": c.last4,
                            "status": c.status.value,
                        }
                        for c in self.bank.list_cards(customer_id)
                    ]
                }
        except CoreBankingUnavailableError:
            return {"error": "service_unavailable"}
        except (NotFoundError, KeyError):
            return {"error": "not_found"}
        raise PolicyViolationError(f"no handler for read tool {tool!r}")

    # Actions -------------------------------------------------------------------------

    def propose(self, tool: str, args: dict[str, Any]) -> ActionOutcome:
        """Turn an agent's action request into a pending action. Nothing changes yet."""
        spec = self._check_allowed(tool, expected=None)
        if spec.risk is RiskTier.READ:
            raise PolicyViolationError(f"{tool!r} is a read tool, not an action")

        target = CardStatus.LOCKED if tool == "lock_card" else CardStatus.ACTIVE
        try:
            card = next(
                c
                for c in self.bank.list_cards(self.session.customer_id)
                if c.card_id == str(args.get("card_id", ""))
            )
        except CoreBankingUnavailableError:
            return ActionOutcome(ActionStatus.FAILED, _UNAVAILABLE_MESSAGE)
        except StopIteration:
            return ActionOutcome(ActionStatus.FAILED, "I couldn't find that card on your account.")

        if card.status is target:
            state = "locked" if target is CardStatus.LOCKED else "active"
            return ActionOutcome(
                ActionStatus.NO_CHANGE, f"Your {card.name} ending {card.last4} is already {state}."
            )

        action = PendingAction(
            action_id=uuid.uuid4().hex[:12],
            tool=tool,
            risk=spec.risk,
            card_id=card.card_id,
            card_name=card.name,
            card_last4=card.last4,
            target_status=target,
            idempotency_key=uuid.uuid4().hex,
            created_at=self._clock(),
        )
        self.pending[action.action_id] = action
        return ActionOutcome(ActionStatus.AWAITING_CONFIRMATION, f"{action.summary}?", action)

    def confirm(self, action_id: str) -> ActionOutcome:
        """The customer tapped confirm. Low-risk actions run; high-risk ones need a code."""
        action = self._get_live_action(action_id, ActionStatus.AWAITING_CONFIRMATION)
        if isinstance(action, ActionOutcome):
            return action
        if action.risk is RiskTier.STEP_UP:
            self.codes.send(action.action_id)
            action.status = ActionStatus.AWAITING_CODE
            return ActionOutcome(
                ActionStatus.AWAITING_CODE,
                f"For your security, enter the code we sent to your phone "
                f"to {action.summary.lower()}.",
                action,
            )
        return self._execute(action)

    def submit_code(self, action_id: str, code: str) -> ActionOutcome:
        """The customer entered a one-time code for a high-risk action."""
        action = self._get_live_action(action_id, ActionStatus.AWAITING_CODE)
        if isinstance(action, ActionOutcome):
            return action
        if self.codes.verify(action.action_id, code):
            return self._execute(action)

        action.code_attempts += 1
        if action.code_attempts >= MAX_CODE_ATTEMPTS:
            action.status = ActionStatus.CANCELLED
            return ActionOutcome(
                ActionStatus.CANCELLED,
                "That code didn't match too many times, so I've cancelled this request. "
                "An adviser can help you instead.",
                action,
            )
        remaining = MAX_CODE_ATTEMPTS - action.code_attempts
        return ActionOutcome(
            ActionStatus.AWAITING_CODE,
            f"That code didn't match. You have {remaining} attempt(s) left.",
            action,
        )

    def cancel(self, action_id: str) -> ActionOutcome:
        action = self.pending.get(action_id)
        awaiting = (ActionStatus.AWAITING_CONFIRMATION, ActionStatus.AWAITING_CODE)
        if action is None or action.status not in awaiting:
            return ActionOutcome(ActionStatus.FAILED, "There's no open request to cancel.")
        action.status = ActionStatus.CANCELLED
        return ActionOutcome(
            ActionStatus.CANCELLED, "No problem, I haven't changed anything.", action
        )

    # Internals -----------------------------------------------------------------------

    def _check_allowed(self, tool: str, expected: RiskTier | None) -> ToolSpec:
        if not self.session.authenticated:
            raise PolicyViolationError("customer is not authenticated")
        spec = TOOLS.get(tool)
        if spec is None:
            raise PolicyViolationError(f"unknown tool {tool!r}")
        if expected is not None and spec.risk is not expected:
            raise PolicyViolationError(f"{tool!r} cannot be run as {expected.value}")
        return spec

    def _get_live_action(
        self, action_id: str, expected: ActionStatus
    ) -> PendingAction | ActionOutcome:
        action = self.pending.get(action_id)
        if action is None or action.status is not expected:
            return ActionOutcome(ActionStatus.FAILED, "That request is no longer active.")
        if self._clock() - action.created_at > ACTION_TTL_SECONDS:
            action.status = ActionStatus.EXPIRED
            return ActionOutcome(
                ActionStatus.EXPIRED, "That request timed out. Please ask again.", action
            )
        return action

    def _execute(self, action: PendingAction) -> ActionOutcome:
        try:
            change = self.bank.set_card_status(
                customer_id=self.session.customer_id,
                card_id=action.card_id,
                status=action.target_status,
                idempotency_key=action.idempotency_key,
                actor="customer",
            )
        except CoreBankingUnavailableError:
            # Keep the action open: a retry reuses the same idempotency key.
            return ActionOutcome(ActionStatus.FAILED, _UNAVAILABLE_MESSAGE, action)

        action.status = ActionStatus.COMPLETED
        if action.target_status is CardStatus.LOCKED:
            message = (
                f"Done. Your {action.card_name} ending {action.card_last4} is locked. "
                "You can unlock it any time in the app."
            )
        else:
            message = f"Done. Your {action.card_name} ending {action.card_last4} is active again."
        return ActionOutcome(ActionStatus.COMPLETED, message, action, change.reference)


_UNAVAILABLE_MESSAGE = (
    "Our systems aren't responding right now, so I couldn't complete that. "
    "Nothing has changed. Please try again in a moment."
)


def format_money(amount: Decimal) -> str:
    """Format an amount with thousands separators and two decimals, e.g. 2,431.58."""
    return f"{amount:,.2f}"


def _clamp(value: Any, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = low
    return max(low, min(high, number))
