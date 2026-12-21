"""Check the API key and the exact request types the app makes, against the live API.

Usage:  python scripts/check_connection.py
"""

from __future__ import annotations

import sys

from support_assistant.config import Settings
from support_assistant.llm import ChatResult, LLMError, MistralLLM

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": ["faq", "account", "other"]}},
    "required": ["intent"],
    "additionalProperties": False,
}

PING_TOOL = {
    "type": "function",
    "function": {
        "name": "get_balances",
        "description": "Get the balance of each of the customer's accounts.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def report(label: str, result: ChatResult, detail: str) -> None:
    stats = result.stats
    print(f"[ok]   {label:<10} {stats.model:<22} {stats.latency_ms:>5} ms  {detail}")
    if stats.used_fallback:
        print(f"       ^ used FALLBACK model. Reason: {stats.fallback_reason}")


def main() -> int:
    settings = Settings.from_env()
    llm = MistralLLM(settings)
    ok = True

    try:
        result = llm.chat(
            [{"role": "user", "content": "What is my balance?"}],
            model=settings.router_model,
            purpose="router_check",
            json_schema=ROUTER_SCHEMA,
            reasoning_effort=settings.router_reasoning_effort,
        )
        report("router", result, f"structured output -> {result.content.strip()}")
    except LLMError as error:
        ok = False
        print(f"[fail] router     {error}")

    try:
        result = llm.chat(
            [{"role": "user", "content": "What is my balance?"}],
            model=settings.agent_model,
            purpose="agent_check",
            tools=[PING_TOOL],
            reasoning_effort=settings.agent_reasoning_effort,
        )
        called = [call.name for call in result.tool_calls] or "no tool call"
        report("agent", result, f"tool use -> {called}")
    except LLMError as error:
        ok = False
        print(f"[fail] agent      {error}")

    try:
        moderation = llm.moderate("What time does my branch open?")
        print(f"[ok]   moderation {settings.moderation_model:<22} flagged={moderation.flagged}")
    except Exception as error:  # report any failure, this is a diagnostic script
        ok = False
        print(f"[fail] moderation {error}")

    try:
        vectors = llm.embed(["opening hours"])
        print(f"[ok]   embeddings {settings.embedding_model:<22} dimensions={len(vectors[0])}")
    except Exception as error:
        ok = False
        print(f"[fail] embeddings {error}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
