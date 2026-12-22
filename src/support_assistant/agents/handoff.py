"""Handoff agent: passes the conversation to a human adviser with a written summary."""

from __future__ import annotations

import json
import uuid

from support_assistant.agents.base import HISTORY_TURNS, AgentReply, HandoffTicket
from support_assistant.config import Settings
from support_assistant.llm import LLMClient, LLMError, Message
from support_assistant.session import CustomerSession

SYSTEM_PROMPT = """You write handover notes for a bank's customer support advisers.
Summarise the conversation so the adviser can help without the customer repeating
themselves: what the customer wants, what has been tried, and anything urgent.
Two or three sentences, factual, in English. Do not include card or account numbers."""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "category": {
            "type": "string",
            "enum": ["complaint", "fraud", "request_not_supported", "vulnerable_customer", "other"],
        },
    },
    "required": ["summary", "category"],
    "additionalProperties": False,
}

ADVISER_HOURS = "Monday to Friday 8:00 to 20:00, and Saturday 9:00 to 17:00"
# The demo bank's 24/7 line for stolen cards and unrecognised payments (see help page "contact").
CARD_LINE = "0800 000 111"


class HandoffAgent:
    name = "handoff"

    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings

    def handle(
        self,
        message: str,
        session: CustomerSession,
        history: list[Message],
        *,
        urgent: bool = False,
    ) -> AgentReply:
        reply = AgentReply(self.name, "")
        transcript = [*history[-HISTORY_TURNS:], {"role": "user", "content": message}]
        summary, category = message, "vulnerable_customer" if urgent else "other"
        try:
            result = self.llm.chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _format_transcript(transcript)},
                ],
                model=self.settings.router_model,
                purpose="handoff_summary",
                json_schema=SUMMARY_SCHEMA,
                reasoning_effort=self.settings.router_reasoning_effort,
            )
            reply.llm_calls.append(result.stats)
            parsed = json.loads(result.content)
            summary = parsed["summary"]
            category = "vulnerable_customer" if urgent else parsed["category"]
        except (LLMError, json.JSONDecodeError, KeyError):
            # The handover must still happen; the adviser gets the raw message instead.
            reply.notes.append("summary unavailable, adviser receives the last message")

        priority = "urgent" if urgent or category in ("fraud", "vulnerable_customer") else "normal"
        ticket = HandoffTicket(
            f"H-{uuid.uuid4().hex[:6].upper()}", session.customer_id, priority, summary, category
        )
        reply.handoff = ticket
        reply.text = _customer_message(ticket)
        return reply


def _customer_message(ticket: HandoffTicket) -> str:
    if ticket.category == "vulnerable_customer":
        return (
            "I'm really sorry you're going through this. I've asked a member of our team to "
            "contact you as a priority. If you are in immediate danger, please call 112."
        )
    message = (
        "I've passed this to an adviser with a summary, so you won't need to repeat yourself. "
        f"Advisers are available {ADVISER_HOURS}. Your reference is {ticket.ticket_id}."
    )
    if ticket.category == "fraud":
        # Fraud can't wait for office hours.
        message += (
            f" If your card was stolen or you see payments you don't recognise, call the 24/7 "
            f"card line on {CARD_LINE} now, and lock your card in the app."
        )
    return message


def _format_transcript(messages: list[Message]) -> str:
    lines = [f"{m['role']}: {m['content']}" for m in messages if m.get("content")]
    return "Conversation:\n" + "\n".join(lines)
