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
from support_assistant.llm import LLMClient, Message, ToolCallRequest
from support_assistant.policy import ToolGateway
from support_assistant.session import CustomerSession
from support_assistant.tools import ACCOUNT_AGENT_TOOLS, mistral_tools

SYSTEM_PROMPT = """You are a retail bank's assistant, helping a logged-in customer with
their own accounts. Use the tools to look up balances and recent transactions.
- Only state figures that come from a tool result. Never estimate or invent numbers.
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

        def handle_tool(call: ToolCallRequest) -> dict[str, Any] | StopWith:
            started = time.perf_counter()
            result = self.gateway.run_read(call.name, call.arguments)
            records.append(
                ToolRecord(
                    name=call.name,
                    arguments=call.arguments,
                    outcome=result.get("error", "ok"),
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
        text = loop.stop.text if loop.stop else loop.final.content.strip()
        return AgentReply(self.name, text, llm_calls=loop.llm_calls, tool_records=records)
