"""A gateway may need one session id per conversation.

One answers 400 ``session_id_required`` to a completion without it, and a turn
on a user's gateway key carried none.
"""
import json

import httpx
import openai
import pytest

from llm import byok

HEADER = "X-Session-Id"


@pytest.fixture
def wire(monkeypatch):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

    real = openai.OpenAI
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: real(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    monkeypatch.setenv("BESSER_AGENT_ALLOW_CUSTOM_BASE_URL", "1")
    return sent


def _two_calls(base_url, **kwargs):
    token = byok.set_current("openai", "sk-test", "vendor/model", base_url, **kwargs)
    try:
        for _ in range(2):
            byok.get_active_client().predict_raw("hi")
    finally:
        byok.reset_current(token)


def test_the_calls_of_a_conversation_carry_its_session_id(wire):
    _two_calls("https://gateway.example/v1", session_id="conversation-1")
    assert [request.headers.get(HEADER) for request in wire] == ["conversation-1"] * 2


def test_a_turn_without_a_conversation_id_still_has_one(wire):
    _two_calls("https://gateway.example/v1")
    ids = {request.headers.get(HEADER) for request in wire}
    assert len(ids) == 1 and ids.pop()


def test_a_vendors_own_api_gets_no_session_header(wire):
    _two_calls(None, session_id="conversation-1")
    assert [request.headers.get(HEADER) for request in wire] == [None, None]


def test_a_catalog_gateway_key_carries_the_session_id(wire, tmp_path, monkeypatch):
    """The hosted editors reach the gateway through a provider of the model catalog."""
    from llm.model_catalog import load_model_catalog

    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"providers": {"gateway": {
        "label": "Gateway", "base_url": "https://gateway.example/v1",
        "models": [{"id": "vendor/model", "default": True}]}}}), encoding="utf-8")
    monkeypatch.setenv("BESSER_MODEL_CATALOG", str(catalog))
    load_model_catalog.cache_clear()
    token = byok.set_current("gateway", "sk-test", "vendor/model", session_id="conversation-1")
    try:
        byok.get_active_client().predict_raw("hi")
    finally:
        byok.reset_current(token)
        load_model_catalog.cache_clear()
    assert [request.headers.get(HEADER) for request in wire] == ["conversation-1"]
