"""Settings, read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# List prices in USD per million tokens (input, output), from mistral.ai/news/mistral-5
# (December 2026). Used only to show an estimated cost per message in the demo.
# Models without a listed price show no cost rather than a guess.
PRICES_PER_MILLION_TOKENS: dict[str, tuple[float, float]] = {
    "mistral-5-nano": (0.105, 0.30),
    "mistral-5-flash": (0.21, 0.60),
}


@dataclass(frozen=True)
class Settings:
    api_key: str
    router_model: str = "mistral-5-nano"
    agent_model: str = "mistral-5-flash"
    fallback_model: str = "mistral-small-latest"
    embedding_model: str = "mistral-embed"
    moderation_model: str = "mistral-moderation-2603"
    # Mistral 5 models reason before answering. Routing and tool calls are simple steps,
    # so both use "low", the smallest setting the models accept (checked on the live API).
    router_reasoning_effort: str = "low"
    agent_reasoning_effort: str = "low"
    request_timeout_ms: int = 30_000

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings, failing early with a clear message if the API key is missing."""
        load_dotenv()
        api_key = os.getenv("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set. Copy .env.example to .env and add it.")
        defaults = cls(api_key=api_key)
        return cls(
            api_key=api_key,
            router_model=os.getenv("ROUTER_MODEL", defaults.router_model),
            agent_model=os.getenv("AGENT_MODEL", defaults.agent_model),
            fallback_model=os.getenv("FALLBACK_MODEL", defaults.fallback_model),
            router_reasoning_effort=os.getenv(
                "ROUTER_REASONING_EFFORT", defaults.router_reasoning_effort
            ),
            agent_reasoning_effort=os.getenv(
                "AGENT_REASONING_EFFORT", defaults.agent_reasoning_effort
            ),
        )
