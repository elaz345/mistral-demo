"""What every agent returns to the orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field

from support_assistant.llm import CallStats

# Recent turns given to an agent for context ("and on Saturday?").
HISTORY_TURNS = 6


@dataclass
class AgentReply:
    agent: str
    text: str
    sources: list[str] = field(default_factory=list)  # help-page sections used
    sources_required: bool = False  # the output check rejects an answer with no sources
    llm_calls: list[CallStats] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # shown in the engineer view
