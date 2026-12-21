"""Tool definitions the agents may use, and the risk tier of each.

The schemas are what the model sees. None of them takes a customer ID: the gateway
adds it from the session. There is deliberately no tool that moves money.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RiskTier(StrEnum):
    READ = "read"  # runs immediately, no side effects
    CONFIRM = "confirm"  # customer taps to confirm (protective, reversible actions)
    STEP_UP = "step_up"  # customer confirms and enters a one-time code


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: RiskTier

    def to_mistral(self) -> dict[str, Any]:
        """Format the tool for the Mistral function-calling API."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_NO_ARGS: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

_CARD_ARG: dict[str, Any] = {
    "type": "object",
    "properties": {
        "card_id": {"type": "string", "description": "Card ID as returned by list_cards."}
    },
    "required": ["card_id"],
}

TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            name="get_balances",
            description="Get the balance of each of the customer's accounts.",
            parameters=_NO_ARGS,
            risk=RiskTier.READ,
        ),
        ToolSpec(
            name="get_recent_transactions",
            description="Get the most recent transactions on one of the customer's accounts.",
            parameters={
                "type": "object",
                "properties": {
                    "account_id": {
                        "type": "string",
                        "description": "Account ID as returned by get_balances.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "How many transactions to return (1-10).",
                    },
                },
                "required": ["account_id"],
            },
            risk=RiskTier.READ,
        ),
        ToolSpec(
            name="list_cards",
            description="List the customer's cards with their status.",
            parameters=_NO_ARGS,
            risk=RiskTier.READ,
        ),
        ToolSpec(
            name="lock_card",
            description="Request to lock one of the customer's cards, for example if lost.",
            parameters=_CARD_ARG,
            risk=RiskTier.CONFIRM,
        ),
        ToolSpec(
            name="unlock_card",
            description="Request to unlock one of the customer's locked cards.",
            parameters=_CARD_ARG,
            risk=RiskTier.STEP_UP,
        ),
    ]
}

ACCOUNT_AGENT_TOOLS = ("get_balances", "get_recent_transactions")
TRANSACTION_AGENT_TOOLS = ("list_cards", "lock_card", "unlock_card")


def mistral_tools(names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Return the Mistral tool definitions for the given tool names."""
    return [TOOLS[name].to_mistral() for name in names]
