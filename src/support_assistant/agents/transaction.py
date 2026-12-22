"""Transaction agent: locks and unlocks cards, always through a customer confirmation."""

from __future__ import annotations

import re
import time
from typing import Any

from support_assistant.agents.base import (
    HISTORY_TURNS,
    AgentReply,
    StopWith,
    ToolRecord,
    elapsed_ms,
    run_tool_loop,
)
from support_assistant.config import Settings
from support_assistant.core_banking import CardStatus
from support_assistant.llm import LLMClient, Message, ToolCallRequest
from support_assistant.policy import ActionStatus, PolicyViolationError, ToolGateway
from support_assistant.session import CustomerSession
from support_assistant.tools import TOOLS, TRANSACTION_AGENT_TOOLS, RiskTier, mistral_tools

SYSTEM_PROMPT = """You are a retail bank's assistant, helping a logged-in customer with
their cards. You can lock or unlock a card.
- Call list_cards first to see the customer's cards and their IDs.
- If it is unclear which card the customer means, ask them to choose. Name each card by
  type and last four digits. Do not call lock_card or unlock_card until you know the card.
- When you know the card, call lock_card or unlock_card. The customer will be asked to
  confirm in the app; you do not need to ask for confirmation yourself.
- You cannot move money, change limits or order cards. For those, offer an adviser.
- Keep replies short and friendly, in plain text without Markdown.
- Reply in the language the customer wrote in."""


class TransactionAgent:
    name = "transaction"

    def __init__(self, llm: LLMClient, gateway: ToolGateway, settings: Settings) -> None:
        self.llm = llm
        self.gateway = gateway
        self.settings = settings

    def handle(
        self,
        message: str,
        session: CustomerSession,
        history: list[Message],
        *,
        language: str = "en",
    ) -> AgentReply:
        records: list[ToolRecord] = []
        listed_cards: list[dict[str, Any]] = []

        def handle_tool(call: ToolCallRequest) -> dict[str, Any] | StopWith:
            started = time.perf_counter()
            spec = TOOLS.get(call.name)
            try:
                if spec is not None and spec.risk is RiskTier.READ:
                    result = self.gateway.run_read(call.name, call.arguments)
                    listed_cards[:] = result.get("cards", listed_cards)
                    records.append(_record(call, result.get("error", "ok"), started))
                    return result

                outcome = self.gateway.propose(call.name, call.arguments)
            except PolicyViolationError:
                records.append(_record(call, "blocked_by_policy", started, reached_bank=False))
                return {"error": "not_allowed"}

            records.append(_record(call, outcome.status.value, started))
            if outcome.status is ActionStatus.AWAITING_CONFIRMATION:
                return StopWith(f"Please confirm: {outcome.message}", outcome.action)
            return StopWith(outcome.message)

        loop = run_tool_loop(
            self.llm,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *history[-HISTORY_TURNS:],
                {"role": "user", "content": message},
            ],
            tools=mistral_tools(TRANSACTION_AGENT_TOOLS),
            model=self.settings.agent_model,
            purpose="transaction_agent",
            reasoning_effort=self.settings.agent_reasoning_effort,
            handle_tool=handle_tool,
        )

        reply = AgentReply(self.name, "", llm_calls=loop.llm_calls, tool_records=records)
        if loop.stop:
            reply.text = loop.stop.text
            reply.pending_action = loop.stop.pending_action
        else:
            reply.text = loop.final.content.strip()
            if false_card_status_claims(reply.text, listed_cards):
                # Only code reports what happened to a card. If the model says a card is locked
                # or unlocked when the bank's data says otherwise, the customer never sees it.
                reply.notes.append(
                    "model claimed a card status the bank's data does not show; replaced"
                )
                reply.text = _NOTHING_CHANGED.get(language, _NOTHING_CHANGED["en"])
            # If the model is asking which card, offer the relevant cards as one-tap choices:
            # locked cards when unlocking, active cards otherwise.
            if listed_cards and reply.text.endswith("?"):
                wanted = "locked" if "unlock" in message.lower() else "active"
                reply.choices = [
                    f"{c['name']} ending {c['card_ending']}"
                    for c in listed_cards
                    if c.get("status") == wanted
                ]
        return reply


# Past participles only ("is locked", "est bloquée"), so "I can lock it" claims nothing.
_LOCKED = re.compile(
    r"\b(?:locked|blocked|frozen|bloquée?s?|verrouillée?s?|bloquead[ao]s?)\b", re.IGNORECASE
)
_UNLOCKED = re.compile(r"\b(?:unlocked|unblocked|débloquée?s?|desbloquead[ao]s?)\b", re.IGNORECASE)
_NOTHING_CHANGED = {
    "en": "I haven't changed any of your cards yet. "
          "Which card would you like me to lock or unlock?",
    "fr": "Je n'ai encore modifié aucune de vos cartes. "
          "Quelle carte voulez-vous bloquer ou débloquer ?",
    "es": "Todavía no he cambiado ninguna de sus tarjetas. "
          "¿Qué tarjeta quiere bloquear o desbloquear?",
}  # fmt: skip


def false_card_status_claims(text: str, cards: list[dict[str, Any]]) -> list[str]:
    """Sentences that say a card is locked or unlocked when the bank's data says otherwise.

    The agent's own text never reports an action: actions finish only after the customer
    confirms, in code. So a status claim must match the card's status from list_cards.
    A claim that names no known card cannot be checked, so it counts as false.
    """
    false_claims = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if sentence.rstrip().endswith("?"):
            continue  # a question claims nothing
        says_unlocked = bool(_UNLOCKED.search(sentence))
        says_locked = bool(_LOCKED.search(sentence)) and not says_unlocked
        if not (says_locked or says_unlocked):
            continue
        named = [c for c in cards if str(c.get("card_ending", "")) in sentence]
        if not named:
            false_claims.append(sentence)
            continue
        claimed = CardStatus.LOCKED if says_locked else CardStatus.ACTIVE
        if any(c.get("status") != claimed for c in named):
            false_claims.append(sentence)
    return false_claims


def _record(
    call: ToolCallRequest, outcome: str, started: float, reached_bank: bool = True
) -> ToolRecord:
    return ToolRecord(call.name, call.arguments, outcome, elapsed_ms(started), reached_bank)
