"""A provider that accepts the connection and never answers must cost one wait.

Before the fix the shared client waited the SDK's default 600 s read timeout,
the retry wrapper repeated it 4 times and the handler loops repeated that
again: a hung upstream held the user's turn for up to 80 minutes (15 per call
on a BYOK key, whose clients kept the SDK's 2 retries).
"""

from types import SimpleNamespace

import httpx
import openai
import pytest

from app import agent_setup
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from llm import byok
from llm import retry as llm_retry
from llm.byok_config import BYOKConfig, current_byok
from schemas import SystemClassSpec


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)


class _FakeLLMOpenAI:
    """Mimics BAF's LLMOpenAI: the client only exists after initialize()."""

    name = "gpt-4o-mini"

    def __init__(self, http_client):
        self.client = None
        self._http_client = http_client

    def initialize(self):
        self.client = openai.OpenAI(api_key="test-key", http_client=self._http_client)


def _shared_client(exc_type):
    requests = []

    def handler(request):
        requests.append(request)
        raise exc_type("upstream did not answer", request=request)

    llm = _FakeLLMOpenAI(httpx.Client(transport=httpx.MockTransport(handler)))
    agent_setup._enable_shared_llm_retry(llm, label="test")
    llm.initialize()
    return llm, requests


def _create(client):
    return client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}],
    )


def test_read_timeout_on_shared_client_is_not_retried():
    llm, requests = _shared_client(httpx.ReadTimeout)

    with pytest.raises(openai.APITimeoutError):
        _create(llm.client)

    assert len(requests) == 1


def test_connect_timeout_on_shared_client_is_still_retried():
    llm, requests = _shared_client(httpx.ConnectTimeout)

    with pytest.raises(openai.APITimeoutError):
        _create(llm.client)

    assert len(requests) == llm_retry.MAX_ATTEMPTS


def test_shared_client_read_wait_is_bounded():
    llm, _ = _shared_client(httpx.ReadTimeout)

    assert llm.client.timeout.read <= 300
    assert llm.client.timeout.connect == 5


def test_byok_openai_client_waits_out_a_hung_call_at_most_twice(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        raise httpx.ReadTimeout("upstream did not answer", request=request)

    real_openai = openai.OpenAI

    def _openai(**kwargs):
        return real_openai(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)

    monkeypatch.setattr(openai, "OpenAI", _openai)
    token = current_byok.set(BYOKConfig(provider="openai", api_key="sk-user"))
    try:
        with pytest.raises(openai.APITimeoutError):
            byok.get_active_client().predict_raw("hi", model="gpt-4o-mini")
    finally:
        current_byok.reset(token)

    assert len(requests) == 2


def test_byok_anthropic_client_retries_once():
    pytest.importorskip("anthropic")
    client = byok.BYOKClient("anthropic", "sk-ant-user")

    assert client._client.max_retries == 1


def _timeout_error():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.APITimeoutError(request=request)


class _TimingOutLLM:
    """An LLM whose every call times out; counts the calls."""

    name = "gpt-4o-mini"

    def __init__(self, with_parse):
        self.calls = 0

        def call(**kwargs):
            self.calls += 1
            raise _timeout_error()

        completions = SimpleNamespace(create=call, parse=call)
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        if with_parse:
            self.client.beta = SimpleNamespace(chat=SimpleNamespace(completions=completions))


@pytest.mark.parametrize("with_parse", [True, False], ids=["parse", "json_fallback"])
def test_handler_does_not_repeat_a_timed_out_call(with_parse):
    llm = _TimingOutLLM(with_parse)
    handler = ClassDiagramHandler(llm)

    with pytest.raises(Exception) as info:
        handler.predict_structured("Create a library", SystemClassSpec, model="gpt-4o-mini")

    assert isinstance(info.value.__cause__, openai.APITimeoutError)
    assert llm.calls == 1
