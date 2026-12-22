"""What every agent returns, and the tool-calling loop shared by the tool-using agents."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from support_assistant.llm import CallStats, ChatResult, LLMClient, Message, ToolCallRequest
from support_assistant.policy import PendingAction

# Recent turns given to an agent for context ("and on Saturday?").
HISTORY_TURNS = 6
# Most model/tool round trips an agent may take for one customer message.
MAX_TOOL_ROUNDS = 4


@dataclass(frozen=True)
class ToolRecord:
    """One tool call, as shown in the engineer view."""

    name: str
    arguments: dict[str, Any]
    outcome: str  # e.g. "ok", "service_unavailable", "awaiting_confirmation"
    latency_ms: int
    reached_bank: bool


@dataclass
class HandoffTicket:
    ticket_id: str
    customer_id: str  # from the login session, so the adviser knows who to contact
    priority: str  # "normal" or "urgent"
    summary: str
    category: str


@dataclass
class AgentReply:
    agent: str
    text: str
    sources: list[str] = field(default_factory=list)  # help-page sections used
    sources_required: bool = False  # the output check rejects an answer with no sources
    llm_calls: list[CallStats] = field(default_factory=list)
    tool_records: list[ToolRecord] = field(default_factory=list)
    pending_action: PendingAction | None = None
    choices: list[str] = field(default_factory=list)  # quick replies, e.g. card names
    handoff: HandoffTicket | None = None
    notes: list[str] = field(default_factory=list)  # shown in the engineer view
    resolved: bool = True  # False if the agent could not help (counts towards a handoff)


@dataclass(frozen=True)
class StopWith:
    """Returned by a tool handler to end the loop with a fixed reply (e.g. a confirmation)."""

    text: str
    pending_action: PendingAction | None = None


ToolHandler = Callable[[ToolCallRequest], "dict[str, Any] | StopWith"]


@dataclass
class LoopResult:
    final: ChatResult | None
    stop: StopWith | None
    llm_calls: list[CallStats]
    exhausted: bool = False  # the model was still calling tools when the round limit was hit


def run_tool_loop(
    llm: LLMClient,
    messages: list[Message],
    *,
    tools: list[dict[str, Any]],
    model: str,
    purpose: str,
    reasoning_effort: str,
    handle_tool: ToolHandler,
) -> LoopResult:
    """Let the model call tools until it writes a reply, a handler stops it, or rounds run out.

    The model only ever *asks* for a tool. `handle_tool` decides what really happens,
    which is where the tool gateway's rules apply.
    """
    messages = list(messages)
    calls: list[CallStats] = []
    for _ in range(MAX_TOOL_ROUNDS):
        result = llm.chat(
            messages,
            model=model,
            purpose=purpose,
            tools=tools,
            reasoning_effort=reasoning_effort,
        )
        calls.append(result.stats)
        if not result.tool_calls:
            return LoopResult(result, None, calls)

        messages.append(result.as_assistant_message())
        for call in result.tool_calls:
            outcome = handle_tool(call)
            if isinstance(outcome, StopWith):
                return LoopResult(None, outcome, calls)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": json.dumps(outcome),
                }
            )
    return LoopResult(None, StopWith(_TOO_MANY_STEPS), calls, exhausted=True)


_TOO_MANY_STEPS = "Sorry, I couldn't finish that. Would you like me to connect you with an adviser?"


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
