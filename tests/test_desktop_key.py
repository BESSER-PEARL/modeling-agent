"""The desktop app's LLM key as a supported agent input (``app.desktop_key``)."""

import logging
import os

import pytest

from app import desktop_key
from llm import byok
from llm.byok_config import current_byok

KEY = "test-key-not-real-0123456789"


class _Agent:
    def __init__(self):
        self.properties = {}

    def set_property(self, prop, value):
        self.properties[getattr(prop, "name", prop)] = value


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(desktop_key.KEY_VARIABLE, raising=False)
    monkeypatch.delenv(desktop_key.PROVIDER_VARIABLE, raising=False)
    yield
    byok.set_process_default(None, None)


def test_unset_does_nothing():
    agent = _Agent()
    assert desktop_key.install(agent) is None
    assert agent.properties == {}
    token = byok.set_current(None, None)
    try:
        assert current_byok.get() is None
    finally:
        byok.reset_current(token)


@pytest.mark.parametrize("provider", ["", "openai", " OpenAI "])
def test_an_openai_key_becomes_the_server_key(monkeypatch, provider, caplog):
    monkeypatch.setenv(desktop_key.KEY_VARIABLE, KEY)
    monkeypatch.setenv(desktop_key.PROVIDER_VARIABLE, provider)
    agent = _Agent()
    with caplog.at_level(logging.DEBUG):
        assert desktop_key.install(agent) == "openai"
    assert KEY in agent.properties.values()
    assert desktop_key.KEY_VARIABLE not in os.environ and desktop_key.PROVIDER_VARIABLE not in os.environ
    assert KEY not in caplog.text
    token = byok.set_current(None, None)
    try:
        assert current_byok.get() is None  # the server key path, not BYOK
    finally:
        byok.reset_current(token)


def test_another_provider_becomes_the_default_request_key(monkeypatch, caplog):
    monkeypatch.setenv(desktop_key.KEY_VARIABLE, KEY)
    monkeypatch.setenv(desktop_key.PROVIDER_VARIABLE, "anthropic")
    agent = _Agent()
    with caplog.at_level(logging.DEBUG):
        assert desktop_key.install(agent) == "anthropic"
    assert agent.properties == {}
    assert KEY not in caplog.text
    # A request without its own key uses it (with the model it names, never a base URL) ...
    token = byok.set_current("openai", "", "a-model", "http://127.0.0.1:1/v1")
    try:
        cfg = current_byok.get()
        assert (cfg.provider, cfg.api_key, cfg.model, cfg.base_url) == ("anthropic", KEY, "a-model", None)
        assert KEY not in cfg.redacted()
    finally:
        byok.reset_current(token)
    # ... and the key typed in the assistant's dialog still wins.
    token = byok.set_current("mistral", "dialog-key")
    try:
        assert (current_byok.get().provider, current_byok.get().api_key) == ("mistral", "dialog-key")
    finally:
        byok.reset_current(token)


def test_an_unsupported_provider_is_ignored(monkeypatch):
    monkeypatch.setenv(desktop_key.KEY_VARIABLE, KEY)
    monkeypatch.setenv(desktop_key.PROVIDER_VARIABLE, "not-a-provider")
    assert desktop_key.install(_Agent()) is None
    assert desktop_key.KEY_VARIABLE not in os.environ
    token = byok.set_current(None, None)
    try:
        assert current_byok.get() is None
    finally:
        byok.reset_current(token)


def test_set_process_default_rules():
    assert byok.set_process_default("anthropic", KEY) is True
    assert byok.set_process_default("anthropic", "") is False
    assert byok.set_process_default("nope", KEY) is False
    assert byok.set_process_default(None, None) is True
    token = byok.set_current(None, None)
    try:
        assert current_byok.get() is None
    finally:
        byok.reset_current(token)


def test_the_entrypoint_installs_it_after_loading_config():
    source = open(os.path.join(os.path.dirname(__file__), "..", "modeling_agent.py"), encoding="utf-8").read()
    load = source.index('agent.load_properties("config.yaml")')
    assert source.index("desktop_key.install(agent)") > load
