"""Structured generation must run on the user's own key when they saved one.

``predict_structured`` (most element and modification paths of every diagram
type) used the server client unconditionally, so a user with their own key
still spent the server's quota, and modeling failed when that quota ran out.
"""
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from llm import byok
from llm import byok_config
from diagram_handlers.types.agent_diagram_handler import AgentDiagramHandler


class _Answer(BaseModel):
    name: str


def _completion(parsed):
    message = SimpleNamespace(parsed=parsed, content=parsed.model_dump_json(), refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None,
    )


class _ParseClient:
    """An OpenAI-shaped client that records ``beta.chat.completions.parse`` calls."""

    def __init__(self, answer="from-parse"):
        self.calls = []
        answer_model = _Answer(name=answer)

        def parse(**kwargs):
            self.calls.append(kwargs)
            return _completion(answer_model)

        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))


class _ServerLLM:
    name = "gpt-5.5"

    def __init__(self):
        self.client = _ParseClient(answer="server")
        self.predict_calls = 0

    def predict(self, prompt, parameters=None):
        self.predict_calls += 1
        return '{"name": "server"}'


@pytest.fixture
def server():
    return _ServerLLM()


@pytest.fixture
def handler(server):
    return AgentDiagramHandler(server)


def _with_key(monkeypatch, provider, client):
    token = byok.set_current(provider, "sk-user", None)
    monkeypatch.setattr(byok, "get_active_client", lambda: client)
    return token


def test_without_a_user_key_the_server_client_is_used(handler, server):
    result = handler.predict_structured("make it", _Answer, max_retries=0)

    assert result.name == "server"
    assert len(server.client.calls) == 1


def test_an_openai_key_runs_the_structured_call_on_the_users_client(monkeypatch, handler, server):
    user_client = _ParseClient(answer="user")
    stub = SimpleNamespace(provider="openai", openai_client=user_client)
    token = _with_key(monkeypatch, "openai", stub)
    try:
        result = handler.predict_structured("make it", _Answer, max_retries=0, model="gpt-5.5")
    finally:
        byok.reset_current(token)

    assert result.name == "user"
    assert server.client.calls == [], "the server key must not be used"
    assert len(user_client.calls) == 1


def test_the_structured_call_logs_the_model_it_calls(monkeypatch, caplog, handler):
    """On a user's key the log names their model, not the server tier."""
    user_client = _ParseClient(answer="user")
    stub = SimpleNamespace(provider="openai", openai_client=user_client)
    monkeypatch.setattr(byok, "get_active_client", lambda: stub)
    token = byok.set_current("openai", "sk-user", "gpt-4.1")
    try:
        with caplog.at_level("INFO"):
            handler.predict_structured("make it", _Answer, max_retries=0, model="gpt-5.5")
    finally:
        byok.reset_current(token)

    started = [r.getMessage() for r in caplog.records if "Structured LLM call started" in r.getMessage()]
    assert user_client.calls[0]["model"] == "gpt-4.1"
    assert started and "model=gpt-4.1" in started[0]


@pytest.mark.parametrize("provider", ["anthropic", "mistral"])
def test_other_providers_use_the_users_key_through_json_mode(monkeypatch, handler, server, provider):
    seen = []

    def predict_raw(prompt, **kwargs):
        seen.append(prompt)
        return '{"name": "user"}'

    stub = SimpleNamespace(provider=provider, openai_client=None, predict_raw=predict_raw)
    token = _with_key(monkeypatch, provider, stub)
    try:
        result = handler.predict_structured("make it", _Answer, max_retries=0)
    finally:
        byok.reset_current(token)

    assert result.name == "user"
    assert server.client.calls == [] and server.predict_calls == 0
    assert seen, "the call must go through the user's client"


# ---------------------------------------------------------------------------
# The intent classifier goes through LLMProvider.parse
# ---------------------------------------------------------------------------

def _provider(server):
    from llm.provider import LLMProvider
    return LLMProvider(server, model_name="gpt-4o-mini")


def test_classifier_parse_uses_the_users_openai_client(monkeypatch, server):
    user_client = _ParseClient(answer="user")
    token = _with_key(monkeypatch, "openai", SimpleNamespace(provider="openai", openai_client=user_client))
    try:
        result = _provider(server).parse([{"role": "user", "content": "hi"}], schema=_Answer)
    finally:
        byok.reset_current(token)

    assert result.name == "user"
    assert server.client.calls == []
    assert len(user_client.calls) == 1


def test_classifier_parse_uses_json_mode_for_other_providers(monkeypatch, server):
    seen = {}

    def predict_raw(prompt, **kwargs):
        seen.update(kwargs)
        return '{"name": "user"}'

    stub = SimpleNamespace(provider="anthropic", openai_client=None, predict_raw=predict_raw)
    token = _with_key(monkeypatch, "anthropic", stub)
    try:
        result = _provider(server).parse([{"role": "user", "content": "hi"}], schema=_Answer)
    finally:
        byok.reset_current(token)

    assert result.name == "user"
    assert server.client.calls == [] and server.predict_calls == 0
    assert seen.get("json_mode") is True


# ---------------------------------------------------------------------------
# File / image attachments -> diagram
# ---------------------------------------------------------------------------

def test_json_prediction_runs_on_the_users_key(monkeypatch, server):
    from llm.provider import LLMProvider

    seen = {}

    def predict_raw(prompt, **kwargs):
        seen.update(kwargs)
        return '{"ok": true}'

    token = _with_key(monkeypatch, "mistral", SimpleNamespace(provider="mistral", predict_raw=predict_raw))
    try:
        result = LLMProvider(server).complete("convert this", model="gpt-4o", json_mode=True)
    finally:
        byok.reset_current(token)
    assert result == '{"ok": true}'
    assert (seen["model"], seen["json_mode"]) == ("gpt-4o", True)
    assert server.predict_calls == 0


def test_json_prediction_without_a_user_key_runs_on_the_server(server):
    from llm.provider import LLMProvider

    LLMProvider(server).complete("convert this", json_mode=True)
    assert server.predict_calls == 1


# ---------------------------------------------------------------------------
# Nebius keys (OpenAI-compatible Token Factory endpoint)
# ---------------------------------------------------------------------------

def test_a_nebius_key_is_accepted_and_calls_the_nebius_endpoint(monkeypatch):
    import openai

    created = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            created.update(kwargs)
            completions = SimpleNamespace(create=self._create)
            self.chat = SimpleNamespace(completions=completions)

        def _create(self, **kwargs):
            created["call"] = kwargs
            message = SimpleNamespace(content='{"ok": true}')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    token = byok.set_current("nebius", "neb-key", None)
    try:
        assert byok_config.get_current() is not None, "nebius must not fall back to the server key"
        client = byok.get_active_client()
        assert client.openai_client is None  # structured calls use JSON mode
        assert client.predict_raw("hi", json_mode=True) == '{"ok": true}'
    finally:
        byok.reset_current(token)

    assert created["base_url"] == byok.NEBIUS_BASE_URL
    assert created["api_key"] == "neb-key"
    assert created["call"]["model"].startswith("Qwen/")
    assert "max_tokens" in created["call"] and "max_completion_tokens" not in created["call"]


def test_the_per_call_timeout_outlasts_a_long_reasoning_pass():
    """A long spec's reasoning pass on Nebius Qwen was cut at exactly 120 s and
    redone, costing ~2 minutes; the retry took ~110 s."""
    assert byok._SDK_TIMEOUT_SECONDS >= 300


# ---------------------------------------------------------------------------
# The model the user picked is used for every call
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("requested", [None, "gpt-4o-mini", "gpt-4o", "gpt-5.5"])
def test_the_users_chosen_model_is_used_for_every_call(requested):
    """A user who picks Sonnet 5 gets Sonnet 5 everywhere. The cheap sibling
    for "small" calls also broke gateways: PIA refuses the undated
    claude-haiku-4-5 alias (403), so small calls failed outright."""
    assert byok.resolve_model("anthropic", requested, "claude-sonnet-5") == "claude-sonnet-5"


def test_without_a_chosen_model_the_provider_defaults_apply():
    assert byok.resolve_model("anthropic", "gpt-5.5", None) == "claude-sonnet-5-5"
    assert byok.resolve_model("anthropic", None, None) == "claude-haiku-5-5"


def test_a_caller_effort_is_not_sent_to_a_model_that_rejects_it(monkeypatch):
    """A gateway (openai provider + base_url) serving claude-sonnet-5 got the
    OpenAI tier's reasoning_effort, which that model may reject."""
    import openai

    created = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            created.update(kwargs)
            message = SimpleNamespace(content='{"ok": true}')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    monkeypatch.setenv("BESSER_AGENT_ALLOW_CUSTOM_BASE_URL", "true")
    token = byok.set_current("openai", "gw-key", "claude-sonnet-5", "https://gateway.example/v1")
    try:
        client = byok.get_active_client()
        assert client is not None
        client.predict_raw("hi", json_mode=True, reasoning_effort="low")
    finally:
        byok.reset_current(token)
    assert created["model"] == "claude-sonnet-5"
    assert "reasoning_effort" not in created
    assert "temperature" not in created


# ---------------------------------------------------------------------------
# Structured calls on an Anthropic / Mistral key keep budget, JSON mode and cache
# ---------------------------------------------------------------------------

class _Stop(Exception):
    """Ends the call once the request was seen."""


def _recording_stub(provider, seen, vision_model="claude-sonnet-5"):
    def predict_raw(prompt, **kwargs):
        seen.append({"prompt": prompt, **kwargs})
        raise _Stop()

    return SimpleNamespace(
        provider=provider, openai_client=None, predict_raw=predict_raw, vision_model=vision_model,
    )


def test_a_gui_on_an_anthropic_key_keeps_its_budget_json_mode_and_cached_system(monkeypatch, server):
    """A 5-page GUI on the user's Anthropic key was cut at 8192 tokens (not the
    GUI's 16384), sent without JSON mode, and with the system prompt inlined
    into the user text, so the provider never cached it."""
    from common.errors import LLMPredictionError
    from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler
    from schemas import AuthoredSystemGUISpec

    seen = []
    token = _with_key(monkeypatch, "anthropic", _recording_stub("anthropic", seen))
    try:
        with pytest.raises(LLMPredictionError):
            GUINoCodeDiagramHandler(server).predict_structured(
                "make a shop app", AuthoredSystemGUISpec, system_prompt="SYSTEM-PROMPT", max_retries=0,
            )
    finally:
        byok.reset_current(token)

    call = seen[0]
    assert call["max_tokens"] == 16384
    assert call["json_mode"] is True
    assert call["system"].startswith("SYSTEM-PROMPT")
    assert "SYSTEM-PROMPT" not in call["prompt"]


def test_an_image_request_on_an_anthropic_key_still_reaches_the_model(monkeypatch, server):
    """A mockup sent on an Anthropic key must keep its image (the JSON-mode
    parse path cannot carry one) and the schema's budget."""
    from common.errors import LLMPredictionError

    seen = []
    token = _with_key(monkeypatch, "anthropic", _recording_stub("anthropic", seen))
    try:
        with pytest.raises(LLMPredictionError):
            AgentDiagramHandler(server).predict_structured(
                "build this", _Answer, max_retries=0, images=["data:image/png;base64,AAAA"],
            )
    finally:
        byok.reset_current(token)

    assert seen[0]["images"] == ["data:image/png;base64,AAAA"]
    assert seen[0]["max_tokens"] == 8192
