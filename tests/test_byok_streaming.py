"""A BYOK reply streams like a server-key reply, within the stream's token cap.

Before the fix a user's key got the whole help, describe or modeling answer as
one chunk after it was fully generated (often 10-20 s on a reasoning model),
with the 8192-token generation cap instead of the stream's 4096, and on
Anthropic without the cached system block.
"""

from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest
from openai.types import CompletionUsage

from common.agent_config import LLM_MAX_TOKENS_TEXT
from llm import byok, tracking
from llm.provider import LLMProvider

SYSTEM = "You are the modeling assistant. " * 20


def _chunk(text=None, usage=None):
    choices = [] if text is None else [
        SimpleNamespace(delta=SimpleNamespace(content=text, refusal=None), finish_reason=None),
    ]
    return SimpleNamespace(choices=choices, usage=usage)


class _FakeOpenAI:
    calls = []
    reject_streaming = False

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        _FakeOpenAI.calls.append(kwargs)
        if kwargs.get("stream"):
            if _FakeOpenAI.reject_streaming:
                request = httpx.Request("POST", "https://gateway.test/v1/chat/completions")
                raise openai.BadRequestError(
                    "Error code: 400 - unknown field stream_options",
                    response=httpx.Response(400, request=request), body=None,
                )
            usage = CompletionUsage(prompt_tokens=300, completion_tokens=3, total_tokens=303)
            return iter([_chunk("Hel"), _chunk("lo"), _chunk("!"), _chunk(usage=usage)])
        message = SimpleNamespace(content="Hello!", refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               usage=None)


class _FakeAnthropic:
    calls = []

    def __init__(self, **kwargs):
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        _FakeAnthropic.calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=50, output_tokens=5,
                                cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Hello!")],
                               usage=usage, stop_reason="end_turn")


@pytest.fixture(autouse=True)
def _fakes(monkeypatch):
    _FakeOpenAI.calls.clear()
    _FakeOpenAI.reject_streaming = False
    _FakeAnthropic.calls.clear()
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    monkeypatch.setattr(anthropic, "Anthropic", _FakeAnthropic)


def _stream(provider_name):
    token = byok.set_current(provider_name, "user-key")
    try:
        return list(LLMProvider(SimpleNamespace(client=None, name="gpt-4o-mini")).stream(
            "How do I add an attribute?", system_prompt=SYSTEM,
        ))
    finally:
        byok.reset_current(token)


@pytest.mark.parametrize("provider_name, cap_param", [
    ("openai", "max_completion_tokens"), ("mistral", "max_tokens"), ("nebius", "max_tokens"),
])
def test_openai_compatible_key_streams_within_the_text_cap(provider_name, cap_param):
    tracking.begin_turn(f"evt-{provider_name}")

    chunks = _stream(provider_name)

    assert chunks == ["Hel", "lo", "!"]
    (call,) = _FakeOpenAI.calls
    assert call["stream"] is True
    assert call[cap_param] == LLM_MAX_TOKENS_TEXT
    assert call["messages"][0]["content"].startswith(SYSTEM)
    snapshot = tracking.current_turn().snapshot()
    assert snapshot["provider"] == provider_name and snapshot["inputTokens"] == 300


def test_endpoint_refusing_streaming_options_still_answers_in_one_chunk():
    _FakeOpenAI.reject_streaming = True

    assert _stream("openai") == ["Hello!"]

    streamed, plain = _FakeOpenAI.calls
    assert streamed["stream"] is True and "stream" not in plain
    assert plain["max_completion_tokens"] == LLM_MAX_TOKENS_TEXT


def test_anthropic_key_sends_the_system_prompt_as_a_cached_block_within_the_text_cap():
    assert _stream("anthropic") == ["Hello!"]

    (call,) = _FakeAnthropic.calls
    assert call["max_tokens"] == LLM_MAX_TOKENS_TEXT
    assert call["system"][0]["text"] == SYSTEM
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert SYSTEM not in call["messages"][0]["content"]
