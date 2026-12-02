"""A spoken turn belongs to the conversation of the tab that recorded it.

The editor's ``_voice_context`` is the workspace context only, without the
tab's ``sessionId``. Voice turns then fell back to the BAF session id: a
separate memory shared by every project of the browser, no prompt telemetry,
and a replay after a reconnect re-sent the previous typed reply. The frame's
``user_id`` is that tab's conversation id.
"""
import json
import types

import pytest

wp = pytest.importorskip("patches.websocket_platform")

from baf.platforms.payload import PayloadAction  # noqa: E402
from common.session_keys import VOICE_CONTEXT  # noqa: E402
from protocol.adapters import parse_assistant_request  # noqa: E402
from tests.conftest import FakeSession  # noqa: E402


class _Session(FakeSession):
    id = "browser-1"


class _Agent:
    def __init__(self):
        self.session = _Session()

    def get_or_create_session(self, session_id, platform, username=None, session_name=None):
        return self.session

    def receive_event(self, event):
        pass


class _Conn:
    def __init__(self, messages):
        self.id = object()
        self.request = types.SimpleNamespace(path="/?user_id=browser-1", headers={})
        self._messages = [json.dumps(message) for message in messages]

    def send(self, data):
        pass

    def __iter__(self):
        return iter(self._messages)


def _voice_turn(voice_context):
    platform = wp.WebSocketPlatform(_Agent(), use_ui=False)
    platform.running = True
    platform._message_handler(_Conn([{
        "action": PayloadAction.USER_SET_VARIABLE.value,
        "user_id": "tab-session-123",
        "message": {VOICE_CONTEXT: voice_context},
    }]))
    session = platform._agent.session
    # The transcript arrives as a plain-text event after the context.
    session.event = types.SimpleNamespace(message="add a Loan class")
    return parse_assistant_request(session)


def test_a_voice_turn_gets_the_sending_tabs_conversation_id():
    request = _voice_turn({"activeDiagramType": "ClassDiagram"})

    assert request.message == "add a Loan class"
    assert request.session_id == "tab-session-123"


def test_a_session_id_the_editor_sends_is_kept():
    request = _voice_turn({"activeDiagramType": "ClassDiagram", "sessionId": "conv-from-editor"})

    assert request.session_id == "conv-from-editor"
