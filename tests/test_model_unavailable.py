"""A model the provider no longer serves is reported as that, not as "rephrase".

Live on all four hosts, 2026-12-11: OpenAI retired ``gpt-5-mini``, the default
of the large-generation and reasoning tiers, and every complete-system call got
``404 model_not_found``. The user read "I couldn't generate that diagram.
Please try again or rephrase your request.": a retry that can never work, and
nothing saying the server was at fault.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from common.errors import ErrorCode, LLMPredictionError, classify_error
from conversation import agent_context as ctx
from conversation.session_helpers import stream_llm_response
from diagram_handlers.registry.factory import DiagramHandlerFactory, HANDLER_CLASSES
from execution.model_operations import FAILED, execute_model_operation
from ingestion import file_conversion_handler
from llm import byok
from protocol.adapters import parse_assistant_request
from tests.conftest import FakeSession, make_session

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
# The provider's answer on 2026-12-11, verbatim.
RETIRED_MODEL = openai.NotFoundError(
    "Error code: 404 - {'error': {'message': 'The model `gpt-5-mini` has been deprecated, "
    "learn more here: https://platform.openai.com/docs/deprecations', "
    "'type': 'invalid_request_error', 'param': None, 'code': 'model_not_found'}}",
    response=httpx.Response(404, request=_REQUEST),
    body={"error": {"code": "model_not_found", "type": "invalid_request_error"}},
)
_BUILD = "a library system with books and members"
_ENTRY_POINTS = [
    ("complete_system", lambda handler: handler.generate_complete_system(_BUILD, raw_request=_BUILD)),
    ("modify", lambda handler: handler.generate_modification("rename it", {"elements": {}})),
]


def _server_llm(error: Exception = None):
    client = MagicMock()
    client.chat.completions.create.side_effect = error
    client.beta.chat.completions.parse.side_effect = error
    return SimpleNamespace(client=client, name="gpt-6-luna", predict=MagicMock(side_effect=error))


def _replies(session: FakeSession) -> list:
    return [json.loads(reply) for reply in session.replies]


def _generation_turn(monkeypatch, llm, mode: str) -> list:
    monkeypatch.setattr(ctx, "diagram_factory", DiagramHandlerFactory(llm))
    session = make_session("create a library system", "StateMachineDiagram")
    result = execute_model_operation(
        session,
        parse_assistant_request(session),
        {"type": "model", "diagramType": "StateMachineDiagram", "mode": mode, "request": _BUILD},
        default_mode=mode,
    )
    assert result is FAILED
    return [r for r in _replies(session) if r["action"] != "progress"]


def _assert_model_unavailable(reply: dict) -> None:
    assert reply["action"] == "agent_error"
    assert reply["errorCode"] == "model_unavailable"
    assert "rephrase" not in reply["message"].lower()
    # The same model is missing on the next try: no "Try again" chip.
    assert reply["retryable"] is False
    # Provider text stays in the log.
    assert "deprecated" not in reply["message"]


def test_a_wrapped_404_is_model_unavailable():
    try:
        try:
            raise RETIRED_MODEL
        except openai.NotFoundError as exc:
            raise LLMPredictionError(f"Structured parse failed: {exc}") from exc
    except LLMPredictionError as wrapped:
        assert classify_error(wrapped) == ErrorCode.MODEL_UNAVAILABLE


@pytest.mark.parametrize("handler_class", HANDLER_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("entry", _ENTRY_POINTS, ids=[e[0] for e in _ENTRY_POINTS])
def test_handlers_hand_a_missing_model_up_instead_of_replying(handler_class, entry):
    # Not "Please try again or rephrase", and no per-class fallback repeating the call.
    with pytest.raises(openai.NotFoundError):
        entry[1](handler_class(_server_llm(RETIRED_MODEL)))


@pytest.mark.parametrize("mode", ["complete_system", "modify_model"])
def test_a_retired_server_model_says_the_server_must_be_updated(monkeypatch, mode):
    terminal = _generation_turn(monkeypatch, _server_llm(RETIRED_MODEL), mode)

    assert len(terminal) == 1
    _assert_model_unavailable(terminal[0])
    assert "administrator" in terminal[0]["message"]
    assert "your API key" not in terminal[0]["message"]


@pytest.mark.parametrize("mode", ["complete_system", "modify_model"])
def test_a_missing_model_on_the_users_key_says_pick_another(monkeypatch, mode):
    client = MagicMock()
    client.chat.completions.create.side_effect = RETIRED_MODEL
    client.chat.completions.parse.side_effect = RETIRED_MODEL
    client.beta.chat.completions.parse.side_effect = RETIRED_MODEL
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)
    token = byok.set_current("openai", "sk-test-not-a-real-key", "gpt-5-mini")
    try:
        terminal = _generation_turn(monkeypatch, _server_llm(), mode)
    finally:
        byok.reset_current(token)

    assert len(terminal) == 1
    _assert_model_unavailable(terminal[0])
    assert "key icon" in terminal[0]["message"]


def test_a_streamed_reply_names_the_missing_model_as_the_cause():
    text = stream_llm_response(FakeSession(), _server_llm(RETIRED_MODEL), "what can you do?")

    assert "no longer available" in text
    assert "rephras" not in text.lower()


def test_a_text_file_conversion_on_a_retired_server_model_is_model_unavailable():
    def retired(prompt):
        raise RETIRED_MODEL

    reply = file_conversion_handler._run_llm_conversion("p", "a.puml", "PlantUML", "ClassDiagram", retired)

    _assert_model_unavailable(reply)
    assert "administrator" in reply["message"]


def test_an_image_conversion_on_a_retired_server_model_is_model_unavailable():
    reply = file_conversion_handler._vision_error_reply(RETIRED_MODEL, "Failed to process the image.")

    _assert_model_unavailable(reply)
    assert "administrator" in reply["message"]


def test_another_failed_conversion_keeps_its_retryable_reply():
    reply = file_conversion_handler._vision_error_reply(ValueError("boom"), "Failed to process the image.")

    assert (reply["message"], reply["retryable"]) == ("Failed to process the image.", True)
    assert "errorCode" not in reply
