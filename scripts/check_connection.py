"""Check the API key and each configured model against the live Mistral API.

Usage:  python scripts/check_connection.py
"""

from __future__ import annotations

import sys

from support_assistant.config import Settings
from support_assistant.llm import LLMError, MistralLLM


def main() -> int:
    settings = Settings.from_env()
    llm = MistralLLM(settings)
    ok = True

    for label, model in [("router", settings.router_model), ("agent", settings.agent_model)]:
        try:
            result = llm.chat(
                [{"role": "user", "content": "Reply with the single word: ready"}],
                model=model,
                purpose="connection_check",
            )
            fallback = " (used FALLBACK model)" if result.stats.used_fallback else ""
            print(
                f"[ok]   {label:<10} {result.stats.model:<22} "
                f"{result.stats.latency_ms} ms  -> {result.content.strip()!r}{fallback}"
            )
        except LLMError as error:
            ok = False
            print(f"[fail] {label:<10} {model:<22} {error}")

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
