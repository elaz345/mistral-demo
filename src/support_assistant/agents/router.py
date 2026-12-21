"""Router: decides which specialist agent should handle a message."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum

from support_assistant.config import Settings
from support_assistant.llm import CallStats, LLMClient, Message


class Intent(StrEnum):
    FAQ = "faq"
    ACCOUNT = "account"
    TRANSACTION = "transaction"
    HANDOFF = "handoff"
    OFF_TOPIC = "off_topic"


# Below this confidence the assistant asks the customer to clarify instead of guessing.
MIN_CONFIDENCE = 0.5
ROUTER_HISTORY_TURNS = 4

SYSTEM_PROMPT = """You route messages for a retail bank's customer support assistant.
Choose one intent:
- faq: general questions about the bank (opening hours, fees, limits, how-to, policies).
- account: the customer's own balances or transactions.
- transaction: locking or unlocking one of the customer's cards, including follow-up
  answers such as which card to use.
- handoff: the customer wants a person, is complaining, reports fraud, or asks for
  something the assistant cannot do (moving money, loans, changing limits).
- off_topic: anything unrelated to banking.
Use the conversation so far to understand short follow-ups.
Also give the ISO 639-1 code of the language the customer wrote in, and your confidence."""

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": [intent.value for intent in Intent]},
        "language": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["intent", "language", "confidence"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Route:
    intent: Intent
    language: str
    confidence: float
    stats: CallStats | None

    @property
    def is_confident(self) -> bool:
        return self.confidence >= MIN_CONFIDENCE


class Router:
    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings

    def route(self, message: str, history: list[Message]) -> Route:
        result = self.llm.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *history[-ROUTER_HISTORY_TURNS:],
                {"role": "user", "content": message},
            ],
            model=self.settings.router_model,
            purpose="router",
            json_schema=ROUTE_SCHEMA,
            reasoning_effort=self.settings.router_reasoning_effort,
        )
        try:
            parsed = json.loads(result.content)
            return Route(
                intent=Intent(parsed["intent"]),
                language=str(parsed.get("language") or "en").lower()[:2],
                confidence=float(parsed.get("confidence", 0.0)),
                stats=result.stats,
            )
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            # An unreadable decision is treated as "not sure": the customer is asked to clarify.
            return Route(Intent.OFF_TOPIC, "en", 0.0, result.stats)
