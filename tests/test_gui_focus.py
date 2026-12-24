"""``context.guiFocus``: the page and element the user has open reach the GUI edit,
and a refusal reaches the user with its suggestion."""

import json
from unittest.mock import MagicMock

import pytest

import execution.model_operations as modeling
from protocol.adapters import parse_v2_payload

from tests.conftest import FakeSession


def _request(**context):
    inner = {
        "action": "user_message", "protocolVersion": "2.0", "message": "make this blue",
        "context": {"activeDiagramType": "GUINoCodeDiagram", **context},
    }
    return parse_v2_payload({"action": "user_message", "message": json.dumps(inner)})


@pytest.mark.parametrize("sent, read", [
    ({"pageName": "Orders", "path": [1, 0]}, {"pageName": "Orders", "path": [1, 0]}),
    ({"pageName": "Orders"}, {"pageName": "Orders", "path": []}),
    ({"pageName": "Orders", "path": [1, "x"]}, {"pageName": "Orders", "path": []}),
    ({"pageName": " "}, None), ({"path": [1]}, None), ("Orders", None), (None, None),
])
def test_the_focus_is_validated(sent, read):
    assert _request(guiFocus=sent).context.gui_focus == read


def _run(monkeypatch, reply):
    """What the user is sent for a GUI edit the handler answers with *reply*."""
    handler = MagicMock()
    handler.generate_modification.return_value = reply
    factory = MagicMock()
    factory.get_handler.return_value = handler
    monkeypatch.setattr(modeling.ctx, "diagram_factory", factory)
    sent = []
    monkeypatch.setattr(modeling, "reply_payload", lambda _s, payload: sent.append(payload))
    for name in ("reply_progress", "reply_message"):
        monkeypatch.setattr(modeling, name, lambda *args, **kwargs: None)
    gui = {"pages": [{"name": "Orders", "frames": [{"component": {"type": "wrapper", "components": [{"tagName": "p"}]}}]}]}
    monkeypatch.setattr(modeling, "resolve_target_model", lambda *args: gui)
    monkeypatch.setattr(modeling, "resolve_class_diagram", lambda request: None)
    monkeypatch.setattr(modeling, "build_workspace_context_block", lambda *args, **kwargs: "")
    operation = {"diagramType": "GUINoCodeDiagram", "mode": "modify_model", "request": "make this blue"}
    result = modeling.execute_model_operation(
        FakeSession(), _request(guiFocus={"pageName": "Orders", "path": [0]}), operation, "modify_model")
    return result, sent, handler


def test_the_edit_gets_the_focus_and_its_refusal_keeps_the_suggestion(monkeypatch):
    reply = {"action": "assistant_message", "message": "No class.", "suggestedActions": [{"label": "Add", "prompt": "Add it"}]}
    result, sent, handler = _run(monkeypatch, reply)
    assert result is modeling.FAILED and sent == [reply]
    assert handler.generate_modification.call_args.kwargs["gui_focus"] == {"pageName": "Orders", "path": [0]}


def test_the_class_an_edit_offers_comes_before_the_general_suggestions(monkeypatch):
    offer = {"label": "Add an Invoice class", "prompt": "Add it"}
    reply = {"action": "modify_model", "message": "Done.", "model": {"pages": []}, "suggestedActions": [offer]}
    _result, sent, _handler = _run(monkeypatch, reply)
    assert sent[-1]["suggestedActions"][0] == offer and 1 < len(sent[-1]["suggestedActions"]) <= 4
