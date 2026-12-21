"""Test doubles shared by the agent and orchestrator tests. No network calls."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from typing import Any

from support_assistant.llm import CallStats, ChatResult, ModerationResult, ToolCallRequest


def stats(purpose: str = "test", model: str = "fake-model") -> CallStats:
    return CallStats(purpose, model, latency_ms=1, prompt_tokens=10, completion_tokens=5,
                     cost_usd=0.0)  # fmt: skip


def text_reply(content: str) -> ChatResult:
    return ChatResult(content=content, tool_calls=[], stats=stats())


def json_reply(payload: dict[str, Any]) -> ChatResult:
    return text_reply(json.dumps(payload))


def tool_reply(name: str, arguments: dict[str, Any] | None = None, call_id: str = "c1"):
    arguments = arguments or {}
    call = ToolCallRequest(call_id, name, arguments, json.dumps(arguments))
    return ChatResult(content="", tool_calls=[call], stats=stats())


Response = ChatResult | Callable[[list[dict[str, Any]]], ChatResult]


class ScriptedLLM:
    """Returns scripted replies in order and records every request it receives."""

    def __init__(self, *responses: Response, flagged: list[str] | None = None) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.flagged = flagged or []

    def chat(self, messages, **kwargs) -> ChatResult:
        self.requests.append({"messages": messages, **kwargs})
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        response = self.responses.pop(0)
        return response(messages) if callable(response) else response

    def moderate(self, text: str) -> ModerationResult:
        return ModerationResult(flagged_categories=self.flagged)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [hashed_bag_of_words(text) for text in texts]


def hashed_bag_of_words(text: str, dimensions: int = 128) -> list[float]:
    """A tiny deterministic stand-in for real embeddings: shared words mean similar vectors."""
    vector = [0.0] * dimensions
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % dimensions
        vector[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]
