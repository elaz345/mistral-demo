"""Account agent: answers questions about the customer's own balances and transactions."""

from __future__ import annotations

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
from support_assistant.guardrails import contains_amount
from support_assistant.llm import LLMClient, Message, ToolCallRequest
from support_assistant.policy import PolicyViolationError, ToolGateway
from support_assistant.session import CustomerSession
from support_assistant.tools import ACCOUNT_AGENT_TOOLS, mistral_tools

SYSTEM_PROMPT = """You are a retail bank's assistant, helping a logged-in customer with
their own accounts. Use the tools to look up balances and recent transactions.
- Never write amounts or balances yourself. The app adds the figures from the bank's data
  below your reply, so write at most one short sentence, for example whether a payment
  has arrived. Do not calculate totals or averages.
- Refer to accounts by name and last four digits only.
- If a tool returns "service_unavailable", say our systems are slow right now and suggest
  trying again shortly. If it returns "not_found", say you couldn't find that account.
- You cannot move money. If asked, say the customer can do it in the app or with an adviser.
- Never give financial or investment advice.
- Keep replies short and friendly, in plain text without Markdown.
- Reply in the language the customer wrote in."""


class AccountAgent:
    name = "account"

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
        results: list[dict[str, Any]] = []

        def handle_tool(call: ToolCallRequest) -> dict[str, Any] | StopWith:
            started = time.perf_counter()
            try:
                result = self.gateway.run_read(call.name, call.arguments)
            except PolicyViolationError:
                # e.g. the model asked for an action or a tool that does not exist
                result = {"error": "not_allowed"}
                outcome = "blocked_by_policy"
            else:
                results.append(result)
                outcome = result.get("error", "ok")
            records.append(
                ToolRecord(
                    name=call.name,
                    arguments=call.arguments,
                    outcome=outcome,
                    latency_ms=elapsed_ms(started),
                    reached_bank=True,
                )
            )
            return result

        loop = run_tool_loop(
            self.llm,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *history[-HISTORY_TURNS:],
                {"role": "user", "content": message},
            ],
            tools=mistral_tools(ACCOUNT_AGENT_TOOLS),
            model=self.settings.agent_model,
            purpose="account_agent",
            reasoning_effort=self.settings.agent_reasoning_effort,
            handle_tool=handle_tool,
        )
        reply = AgentReply(self.name, "", llm_calls=loop.llm_calls, tool_records=records)
        if loop.stop:
            reply.text = loop.stop.text
            reply.resolved = not loop.exhausted
            return reply

        # Figures are written by code from the bank's data, never by the model. This rules out
        # misread, invented, whole-number or swapped amounts. The model only adds a short lead-in.
        lead_in = loop.final.content.strip()
        if contains_amount(lead_in):
            reply.notes.append("model wrote figures; removed, figures written by code")
            lead_in = ""
        figures = render_account_data(results, language)
        if figures:
            reply.notes.append("figures written by code from the bank's data")
            reply.text = (
                f"{lead_in}\n\n{figures}" if lead_in else f"{_text('found', language)}\n{figures}"
            )
        elif lead_in:
            reply.text = lead_in
        else:
            reply.text = _text("unavailable", language)
        return reply


# Fixed text in the languages the assistant serves; anything else falls back to English.
_TEXT = {
    "found": {"en": "Here's what I found:", "fr": "Voici ce que j'ai trouvé :",
              "es": "Esto es lo que he encontrado:"},
    "ending": {"en": "ending", "fr": "se terminant par", "es": "terminada en"},
    "unavailable": {
        "en": "Sorry, I couldn't get your account details just now. Please try again shortly.",
        "fr": "Désolé, je n'arrive pas à afficher vos comptes pour le moment. "
              "Réessayez dans un instant.",
        "es": "Lo siento, ahora mismo no puedo ver sus cuentas. Inténtelo de nuevo en un momento.",
    },
}  # fmt: skip
_ACCOUNT_NAMES = {
    "Current account": {"fr": "Compte courant", "es": "Cuenta corriente"},
    "Savings account": {"fr": "Livret d'épargne", "es": "Cuenta de ahorro"},
}


def _text(key: str, language: str) -> str:
    return _TEXT[key].get(language, _TEXT[key]["en"])


def render_account_data(results: list[dict[str, Any]], language: str = "en") -> str:
    """The figures the customer asked for, written from tool results only.

    Shows transactions if any were fetched (balances may only have been looked up to find
    the account), otherwise balances. Amounts are copied exactly as the bank returned them.
    Returns "" if there is no data to show.
    """
    transactions = [row for r in results for row in r.get("transactions", [])]
    if transactions:
        return "\n".join(
            f"{row['date']}  {row['description']}  {row['amount']} EUR" for row in transactions
        )
    ending = _text("ending", language)
    return "\n".join(
        f"{_ACCOUNT_NAMES.get(a['name'], {}).get(language, a['name'])} {ending} "
        f"{a['account_ending']}: {a['balance']} {a['currency']}"
        for r in results
        for a in r.get("accounts", [])
    )
