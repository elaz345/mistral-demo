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
from support_assistant.guardrails import find_unverified_amounts
from support_assistant.llm import LLMClient, Message, ToolCallRequest
from support_assistant.policy import PolicyViolationError, ToolGateway
from support_assistant.session import CustomerSession
from support_assistant.tools import ACCOUNT_AGENT_TOOLS, mistral_tools

SYSTEM_PROMPT = """You are a retail bank's assistant, helping a logged-in customer with
their own accounts. Use the tools to look up balances and recent transactions.
- Only state figures that come from a tool result. Never estimate or invent numbers.
- Quote amounts exactly as the tools return them. Do not calculate totals or averages.
- Amounts are in euros. Refer to accounts by name and last four digits only.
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

    def handle(self, message: str, session: CustomerSession, history: list[Message]) -> AgentReply:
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

        reply.text = loop.final.content.strip()
        unverified = find_unverified_amounts(reply.text, _amounts_in(results))
        if unverified:
            # Never show a figure we cannot trace to the bank's data: rebuild the answer from it.
            reply.notes.append(
                "amount check: " + ", ".join(unverified) + " not in the bank's data; "
                "reply rebuilt from the data"
            )
            reply.text = render_account_data(results)
        elif results:
            reply.notes.append("amount check: all amounts match the bank's data")
        return reply


def _amounts_in(results: list[dict[str, Any]]) -> list[str]:
    amounts = [a["balance"] for r in results for a in r.get("accounts", [])]
    amounts += [t["amount"] for r in results for t in r.get("transactions", [])]
    return amounts


def render_account_data(results: list[dict[str, Any]]) -> str:
    """An answer built only from tool results, used when the model's figures don't check out."""
    lines: list[str] = []
    for result in results:
        for account in result.get("accounts", []):
            lines.append(
                f"{account['name']} ending {account['account_ending']}: "
                f"{account['balance']} {account['currency']}"
            )
        for row in result.get("transactions", []):
            lines.append(f"{row['date']}  {row['description']}  {row['amount']} EUR")
    if not lines:
        return "Sorry, I couldn't get your account details just now. Please try again shortly."
    return "Here's what I found:\n" + "\n".join(lines)
