"""Thin wrapper around the Mistral SDK.

Gives the rest of the app one small interface (chat, moderate, embed) and adds what a
production integration needs: a fallback model, timing, token and cost tracking, and
tolerant parsing of tool calls. Tests use a scripted stand-in with the same interface.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from mistralai.client import Mistral
from mistralai.client.errors import NoResponseError
from mistralai.client.errors.mistralerror import MistralError

from support_assistant.config import PRICES_PER_MILLION_TOKENS, Settings

Message = dict[str, Any]


class LLMError(Exception):
    """The model could not be reached, even after falling back."""


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass(frozen=True)
class CallStats:
    """One model call, as shown in the demo's details panel."""

    purpose: str
    model: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    used_fallback: bool = False
    fallback_reason: str | None = None


@dataclass(frozen=True)
class ChatResult:
    content: str
    tool_calls: list[ToolCallRequest]
    stats: CallStats

    def as_assistant_message(self) -> Message:
        """The reply in the format needed to append it to the conversation history."""
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.raw_arguments},
                }
                for call in self.tool_calls
            ]
        return message


@dataclass(frozen=True)
class ModerationResult:
    flagged_categories: list[str]
    scores: dict[str, float] = field(default_factory=dict)
    latency_ms: int = 0

    @property
    def flagged(self) -> bool:
        return bool(self.flagged_categories)


class LLMClient(Protocol):
    """What the agents need from a language model provider."""

    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        purpose: str,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> ChatResult: ...

    def moderate(self, text: str) -> ModerationResult: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class MistralLLM:
    """LLMClient backed by the Mistral API."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client or Mistral(
            api_key=settings.api_key, timeout_ms=settings.request_timeout_ms
        )

    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        purpose: str,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        """Call the model, falling back once to the fallback model if the call fails.

        reasoning_effort controls how much a reasoning model thinks before answering
        (Mistral 5 models think by default). Low effort keeps simple steps fast and cheap.
        """
        request: dict[str, Any] = {"messages": messages}
        if temperature is not None:
            request["temperature"] = temperature
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if json_schema:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": purpose, "schema": json_schema, "strict": True},
            }
        primary_request = dict(request)
        if reasoning_effort:
            primary_request["reasoning_effort"] = reasoning_effort

        try:
            return self._chat_once(primary_request, model, purpose)
        except (MistralError, NoResponseError) as error:
            fallback = self.settings.fallback_model
            if fallback == model or not _should_fall_back(error):
                raise LLMError(str(error)) from error
            reason = _short_reason(error)
        try:
            # The fallback model may not support reasoning settings, so they are not sent.
            return self._chat_once(request, fallback, purpose, fallback_reason=reason)
        except (MistralError, NoResponseError) as error:
            raise LLMError(str(error)) from error

    def moderate(self, text: str) -> ModerationResult:
        started = time.perf_counter()
        response = self._client.classifiers.moderate(
            model=self.settings.moderation_model, inputs=[text]
        )
        result = response.results[0]
        flagged = sorted(name for name, is_flagged in result.categories.items() if is_flagged)
        return ModerationResult(
            flagged_categories=flagged,
            scores=dict(result.category_scores),
            latency_ms=_elapsed_ms(started),
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self.settings.embedding_model, inputs=texts)
        return [item.embedding for item in response.data]

    def _chat_once(
        self,
        request: dict[str, Any],
        model: str,
        purpose: str,
        fallback_reason: str | None = None,
    ) -> ChatResult:
        started = time.perf_counter()
        response = self._client.chat.complete(model=model, **request)
        message = response.choices[0].message
        usage = response.usage
        prompt_tokens = usage.prompt_tokens or 0
        completion_tokens = usage.completion_tokens or 0
        return ChatResult(
            content=_text_content(message.content),
            tool_calls=[_parse_tool_call(call) for call in (message.tool_calls or [])],
            stats=CallStats(
                purpose=purpose,
                model=model,
                latency_ms=_elapsed_ms(started),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=estimate_cost(model, prompt_tokens, completion_tokens),
                used_fallback=fallback_reason is not None,
                fallback_reason=fallback_reason,
            ),
        )


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """Estimated cost in USD from list prices, or None if the model has no listed price."""
    prices = PRICES_PER_MILLION_TOKENS.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    return (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000


def _should_fall_back(error: Exception) -> bool:
    """Fall back on outages, rate limits and unknown models; not on auth or bad requests."""
    if isinstance(error, NoResponseError):
        return True
    status = getattr(error, "status_code", 0)
    if status in (404, 429) or status >= 500:
        return True
    return status == 400 and "model" in str(getattr(error, "body", "")).lower()


def _short_reason(error: Exception) -> str:
    """A one-line reason for the details panel, e.g. '400: temperature not supported'."""
    status = getattr(error, "status_code", None)
    detail = str(getattr(error, "body", "") or error).replace("\n", " ").strip()
    prefix = f"{status}: " if status else ""
    return (prefix + detail)[:200]


def _parse_tool_call(call: Any) -> ToolCallRequest:
    raw = call.function.arguments
    if isinstance(raw, dict):
        arguments, raw_text = raw, json.dumps(raw)
    else:
        raw_text = raw or "{}"
        try:
            arguments = json.loads(raw_text)
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return ToolCallRequest(
        id=call.id or "", name=call.function.name, arguments=arguments, raw_arguments=raw_text
    )


def _text_content(content: Any) -> str:
    """Message content can be a string or a list of chunks; return the text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(getattr(chunk, "text", "") or "" for chunk in content)


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
