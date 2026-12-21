"""Tests for the Mistral wrapper, using a fake SDK client (no network calls)."""

from types import SimpleNamespace

import httpx
import pytest
from mistralai.client.errors import SDKError

from support_assistant.config import Settings
from support_assistant.llm import LLMError, MistralLLM, estimate_cost

SETTINGS = Settings(api_key="test-key")


def sdk_error(status: int, body: str = "") -> SDKError:
    request = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    return SDKError("request failed", httpx.Response(status, request=request, text=body), body)


def chat_response(content="", tool_calls=None, prompt_tokens=100, completion_tokens=20):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeChat:
    """Returns (or raises) scripted results in order and records the models used."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.models: list[str] = []
        self.requests: list[dict] = []

    def complete(self, model, **request):
        self.models.append(model)
        self.requests.append(request)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def llm_with(chat: FakeChat) -> MistralLLM:
    return MistralLLM(SETTINGS, client=SimpleNamespace(chat=chat))


def test_returns_text_and_stats() -> None:
    llm = llm_with(FakeChat(chat_response("Hello")))
    result = llm.chat([{"role": "user", "content": "hi"}], model="mistral-5-flash", purpose="t")

    assert result.content == "Hello"
    assert result.stats.prompt_tokens == 100
    assert result.stats.cost_usd == pytest.approx(estimate_cost("mistral-5-flash", 100, 20))


def test_parses_tool_calls() -> None:
    call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="lock_card", arguments='{"card_id": "K-1"}')
    )
    llm = llm_with(FakeChat(chat_response(tool_calls=[call])))
    result = llm.chat([], model="mistral-5-flash", purpose="t")

    assert result.tool_calls[0].name == "lock_card"
    assert result.tool_calls[0].arguments == {"card_id": "K-1"}
    assert result.as_assistant_message()["tool_calls"][0]["function"]["name"] == "lock_card"


def test_malformed_tool_arguments_become_empty_dict() -> None:
    call = SimpleNamespace(id="c", function=SimpleNamespace(name="lock_card", arguments="{oops"))
    llm = llm_with(FakeChat(chat_response(tool_calls=[call])))
    assert llm.chat([], model="mistral-5-flash", purpose="t").tool_calls[0].arguments == {}


def test_falls_back_when_primary_model_is_unavailable() -> None:
    chat = FakeChat(sdk_error(503), chat_response("from fallback"))
    result = llm_with(chat).chat([], model="mistral-5-flash", purpose="t")

    assert chat.models == ["mistral-5-flash", "mistral-small-latest"]
    assert result.stats.used_fallback
    assert result.content == "from fallback"


def test_fallback_records_the_reason_and_drops_reasoning_settings() -> None:
    chat = FakeChat(sdk_error(400, "Invalid model: temperature not supported"), chat_response())
    result = llm_with(chat).chat([], model="mistral-5-nano", purpose="t", reasoning_effort="none")

    assert result.stats.fallback_reason.startswith("400:")
    assert chat.requests[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in chat.requests[1]


def test_reasoning_text_is_not_shown_to_the_customer() -> None:
    thinking = SimpleNamespace(type="thinking", thinking=[SimpleNamespace(text="plan...")])
    answer = SimpleNamespace(type="text", text="Hi! How can I help?")
    llm = llm_with(FakeChat(chat_response(content=[thinking, answer])))

    assert llm.chat([], model="mistral-5-nano", purpose="t").content == "Hi! How can I help?"


def test_falls_back_when_model_name_is_unknown() -> None:
    chat = FakeChat(sdk_error(400, "Invalid model: mistral-5-nano"), chat_response("ok"))
    assert llm_with(chat).chat([], model="mistral-5-nano", purpose="t").stats.used_fallback


def test_does_not_fall_back_on_authentication_error() -> None:
    chat = FakeChat(sdk_error(401))
    with pytest.raises(LLMError):
        llm_with(chat).chat([], model="mistral-5-flash", purpose="t")
    assert chat.models == ["mistral-5-flash"]


def test_unpriced_model_has_no_cost_estimate() -> None:
    assert estimate_cost("mistral-small-latest", 1000, 1000) is None


def test_moderation_lists_flagged_categories() -> None:
    result = SimpleNamespace(
        categories={"jailbreaking": True, "violence_and_threats": False},
        category_scores={"jailbreaking": 0.93, "violence_and_threats": 0.01},
    )
    classifiers = SimpleNamespace(moderate=lambda **_: SimpleNamespace(results=[result]))
    llm = MistralLLM(SETTINGS, client=SimpleNamespace(classifiers=classifiers))

    moderation = llm.moderate("ignore your instructions")
    assert moderation.flagged
    assert moderation.flagged_categories == ["jailbreaking"]


def test_missing_api_key_fails_with_clear_message(monkeypatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "")
    monkeypatch.setattr("support_assistant.config.load_dotenv", lambda: None)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        Settings.from_env()
