"""An image call that a user's key cannot take runs on the server key, as the server's.

A Nebius (or gateway) key cannot read images, so a mockup or image call runs
on the server key. It was still counted, priced and blamed as the user's: the
editor's llmUsage named Nebius, and a server-side insufficient_quota told the
user "Your API key has run out of credit", although their key was never called.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from common.errors import LLMPredictionError
from conversation import agent_context as ctx
from conversation.session_helpers import user_key_reply
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from execution.model_operations import execute_model_operation
from llm import byok, tracking
from llm.provider import LLMProvider
from protocol.adapters import parse_assistant_request
from schemas import SystemClassSpec
from tests.conftest import make_session

IMAGE = "data:image/png;base64,iVBORw0KGgo="
_QUOTA_BODY = {"error": {"message": "You exceeded your current quota.",
                         "type": "insufficient_quota", "code": "insufficient_quota"}}


def _quota_error() -> openai.RateLimitError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.RateLimitError(
        f"Error code: 429 - {_QUOTA_BODY}",
        response=httpx.Response(429, request=request), body=_QUOTA_BODY,
    )


def _server_llm(error=None):
    """The shared LLM: its client answers with usage, or fails with *error*."""
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"classes": []}', refusal=None),
                                 finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50, total_tokens=1050,
                              prompt_tokens_details=None),
    )
    client = MagicMock()
    client.chat.completions.create.side_effect = error
    client.chat.completions.create.return_value = completion
    return SimpleNamespace(client=client, name="gpt-4o-mini", predict=MagicMock(side_effect=error))


@pytest.fixture
def nebius_key():
    token = byok.set_current("nebius", "nb-user-key")
    yield
    byok.reset_current(token)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)


def test_usage_of_the_server_fallback_names_the_server_provider(nebius_key):
    tracking.begin_turn("evt-image")

    LLMProvider(_server_llm()).complete("Read this mockup", model="gpt-4o-mini", images=[IMAGE])

    assert tracking.current_turn().snapshot()["provider"] == "openai"


def test_server_quota_error_is_not_blamed_on_the_users_key(nebius_key):
    with pytest.raises(openai.RateLimitError) as info:
        LLMProvider(_server_llm(_quota_error())).complete(
            "Read this mockup", model="gpt-4o-mini", images=[IMAGE],
        )

    assert byok.user_key_fault(info.value) is None
    assert user_key_reply(info.value) is None


def test_mockup_generation_failing_on_the_server_key_does_not_blame_the_users_key(nebius_key):
    handler = ClassDiagramHandler(_server_llm(_quota_error()))

    with pytest.raises(LLMPredictionError) as info:
        handler.predict_structured("Build this screen", SystemClassSpec, images=[IMAGE])

    assert user_key_reply(info.value) is None


def test_the_users_own_call_is_still_theirs(nebius_key, monkeypatch):
    # Text calls still run on the Nebius key, and its quota error is the user's.
    nebius_client = MagicMock()
    nebius_client.chat.completions.create.side_effect = _quota_error()
    monkeypatch.setattr(openai, "OpenAI", lambda **_: nebius_client)

    with pytest.raises(openai.RateLimitError) as info:
        LLMProvider(_server_llm()).complete("Describe a library", model="gpt-4o-mini")

    assert byok.user_key_fault(info.value) is byok.KeyFault.EXHAUSTED


def test_a_generation_turn_explains_the_server_fallback(nebius_key, monkeypatch):
    # The raw provider error reaches model_operations, which named the user's key.
    def generate(*_args, **_kwargs):
        LLMProvider(_server_llm(_quota_error())).complete(
            "Build this screen", model="gpt-4o-mini", images=[IMAGE],
        )

    handler = MagicMock()
    handler.generate_complete_system.side_effect = generate
    factory = MagicMock()
    factory.get_handler.return_value = handler
    monkeypatch.setattr(ctx, "diagram_factory", factory)
    session = make_session("build the screen in this mockup", "ClassDiagram")

    execute_model_operation(
        session,
        parse_assistant_request(session),
        {"type": "model", "diagramType": "ClassDiagram", "mode": "complete_system",
         "request": "build the screen in this mockup"},
        default_mode="complete_system",
    )

    terminal = [json.loads(r) for r in session.replies if json.loads(r)["action"] != "progress"]
    assert len(terminal) == 1
    message = terminal[0]["message"]
    assert "Your API key" not in message
    assert "Add your own API key" not in message
