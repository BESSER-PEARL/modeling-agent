"""One usage log line per LLM call.

Only ``LLMProvider.parse`` logged usage at INFO ("Structured call usage", with
no cached tokens and no duration); free-text calls, streams and user-key calls
recorded theirs at DEBUG. So the reasoning pre-pass, the memory summarizer,
reply translation and every streamed answer were invisible in the logs, and
the 2026-12-09 audit estimated them from character counts. Every call now
logs one ``[LLM call]`` line: call site, model, key, input / cached / output
tokens, seconds and finish reason, never the prompt or the reply.
"""

import functools
import json
import logging
from types import SimpleNamespace

import anthropic
import pytest
from pydantic import BaseModel

from app.state_bodies import _text_reply
from conversation import reply_language
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from llm import byok
from llm.provider import LLMProvider
from memory.conversation_memory import ConversationMemory

SECRET = "the-users-private-words"


def _usage(prompt=1200, cached=800, completion=300):
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class _Out(BaseModel):
    name: str


class _FakeOpenAI:
    """An OpenAI-shaped shared client: create (text, JSON, stream) and parse."""

    def __init__(self, text="analysis"):
        self.text = text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse)))

    def _create(self, **kwargs):
        if kwargs.get("stream"):
            return iter([
                SimpleNamespace(usage=None, choices=[SimpleNamespace(
                    finish_reason=None, delta=SimpleNamespace(content="Hello", refusal=None))]),
                SimpleNamespace(usage=None, choices=[SimpleNamespace(
                    finish_reason="stop", delta=SimpleNamespace(content=" there", refusal=None))]),
                SimpleNamespace(usage=_usage(500, 0, 40), choices=[]),
            ])
        message = SimpleNamespace(content=self.text, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=_usage())

    def _parse(self, **kwargs):
        message = SimpleNamespace(parsed=kwargs["response_format"](name="Book"), refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               usage=_usage(2000, 0, 150))


def _llm(text="analysis"):
    return SimpleNamespace(name="gpt-6-luna", client=_FakeOpenAI(text))


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("[LLM call]")]


@pytest.fixture(autouse=True)
def _info(caplog):
    caplog.set_level(logging.INFO)


def test_a_server_text_call_logs_one_line_with_cached_tokens_and_seconds(caplog):
    LLMProvider(_llm()).complete(f"Summarize: {SECRET}")

    [line] = _lines(caplog)
    assert "model=gpt-6-luna" in line and "key=server" in line
    assert "in=1200" in line and "cached=800" in line and "out=300" in line
    assert "seconds=" in line and "finish=stop" in line
    assert SECRET not in " ".join(r.getMessage() for r in caplog.records)


def test_a_structured_call_logs_exactly_one_line(caplog):
    LLMProvider(_llm()).parse([{"role": "user", "content": SECRET}], _Out)

    [line] = _lines(caplog)
    assert "in=2000" in line and "out=150" in line
    assert not [r for r in caplog.records if "Structured call usage" in r.getMessage()]


def test_the_reasoning_pre_pass_and_the_structured_pass_are_named(caplog):
    handler = ClassDiagramHandler(_llm())
    long_request = "A library lends books to members. " * 10

    handler.predict_two_pass_structured(long_request, "rules", "Think about: " + long_request, _Out)

    sites = [line.split("site=", 1)[1].split()[0] for line in _lines(caplog)]
    assert sites == ["ClassDiagram.reasoning", "ClassDiagram.structured"]


def test_the_memory_summarizer_is_logged(caplog):
    memory = ConversationMemory("s-log", summarizer=functools.partial(_text_reply, _llm("short summary")))
    for i in range(20):
        memory.add_user(f"{SECRET} {i}")

    lines = _lines(caplog)
    assert lines and all("site=memory.summary" in line for line in lines)


def test_a_reply_translation_is_logged(caplog, monkeypatch):
    provider = LLMProvider(_llm(json.dumps({"texts": ["Hola"]})))
    monkeypatch.setattr(reply_language, "_predict_json", lambda prompt: provider.complete(prompt, json_mode=True))
    reply_language._reset_state()

    assert reply_language.translate_texts(["Hello"], "es") == ["Hola"]

    [line] = _lines(caplog)
    assert "site=translation" in line


def test_a_streamed_answer_is_logged_when_it_ends(caplog):
    chunks = list(LLMProvider(_llm()).stream(SECRET, system_prompt="be brief"))

    assert chunks == ["Hello", " there"]
    [line] = _lines(caplog)
    assert "site=stream" in line and "in=500" in line and "out=40" in line and "finish=stop" in line


def test_a_user_anthropic_key_logs_its_cache_reads(caplog, monkeypatch):
    class _FakeAnthropic:
        def __init__(self, **kwargs):
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **kwargs):
            usage = SimpleNamespace(input_tokens=50, output_tokens=5,
                                    cache_read_input_tokens=900, cache_creation_input_tokens=0)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")],
                                   usage=usage, stop_reason="end_turn")

    monkeypatch.setattr(anthropic, "Anthropic", _FakeAnthropic)
    token = byok.set_current("anthropic", "test-key")
    try:
        LLMProvider(SimpleNamespace(client=None)).complete(SECRET)
    finally:
        byok.reset_current(token)

    [line] = _lines(caplog)
    assert "key=user:anthropic" in line
    assert "in=950" in line and "cached=900" in line and "out=5" in line and "finish=end_turn" in line


def test_a_call_whose_provider_reports_no_usage_still_logs_its_line(caplog):
    # Some OpenAI-compatible gateways and local servers send no usage block.
    llm = _llm()
    original = llm.client._create

    def no_usage(**kwargs):
        completion = original(**kwargs)
        completion.usage = None
        return completion

    llm.client.chat.completions.create = no_usage
    LLMProvider(llm).complete(SECRET)

    [line] = _lines(caplog)
    assert "in=? cached=? out=?" in line and "finish=stop" in line
