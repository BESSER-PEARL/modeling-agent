"""What a client may write with ``user_set_variable``, and what reaches the log.

Every key used to go to ``session.set`` and its value to the INFO log: the
editor's ``_voice_context`` put the user's whole project into the agent log on
every voice message, and a client could overwrite internal session records such
as the open dialogs. These drive the real ``message_handler`` with fake sockets.
"""
import json
import logging
import types

import pytest

wp = pytest.importorskip("patches.websocket_platform")

from baf.platforms.payload import PayloadAction  # noqa: E402
from common import pending_dialogs  # noqa: E402
from common.session_keys import PENDING_DIALOGS, VOICE_CONTEXT  # noqa: E402
from tests.conftest import FakeSession  # noqa: E402


class _Session(FakeSession):
    id = "browser-1"


class _Agent:
    def __init__(self):
        self.session = _Session()
        self.events = []

    def get_or_create_session(self, session_id, platform, username=None, session_name=None):
        return self.session

    def receive_event(self, event):
        self.events.append(event)


class _Conn:
    def __init__(self, messages):
        self.id = object()
        self.request = types.SimpleNamespace(path="/?user_id=browser-1", headers={})
        self._messages = [json.dumps(message) for message in messages]

    def send(self, data):
        pass

    def __iter__(self):
        return iter(self._messages)


def _set_variables(values):
    platform = wp.WebSocketPlatform(_Agent(), use_ui=False)
    platform.running = True
    platform._message_handler(_Conn([{
        "action": PayloadAction.USER_SET_VARIABLE.value,
        "user_id": "tab-1",
        "message": values,
    }]))
    return platform._agent.session


def test_a_client_cannot_overwrite_internal_session_records():
    """A non-dict ``_pending_dialogs`` broke every later turn of the session."""
    session = _set_variables({PENDING_DIALOGS: "forged", "_smart_gen_armed_project_id": "p1"})

    assert session.get(PENDING_DIALOGS) is None
    assert session.get("_smart_gen_armed_project_id") is None
    assert pending_dialogs.get(session, "confirmation") is None


def test_the_voice_context_is_kept_only_as_a_dict():
    session = _set_variables({VOICE_CONTEXT: "not a context"})

    assert session.get(VOICE_CONTEXT) is None


def test_the_voice_context_is_stored():
    session = _set_variables({VOICE_CONTEXT: {"activeDiagramType": "ClassDiagram"}})

    assert session.get(VOICE_CONTEXT)["activeDiagramType"] == "ClassDiagram"


def test_the_project_snapshot_does_not_reach_the_log(caplog):
    """Each voice message logged the user's complete model at INFO."""
    context = {"projectSnapshot": {"name": "SECRET-PROJECT-CONTENT"}}
    with caplog.at_level(logging.INFO, logger=wp.logger.name):
        _set_variables({VOICE_CONTEXT: context, "user_api_provider": "openai"})

    assert VOICE_CONTEXT in caplog.text
    assert "SECRET-PROJECT-CONTENT" not in caplog.text


@pytest.mark.parametrize("action, message", [
    ("agent_reply_str", "run the plan"),
    ("user_file", json.dumps({"name": "a.txt", "type": "text/plain", "base64": "aGk="})),
    ("user_gui_event", {"messageId": "m1"}),
])
def test_actions_the_editor_never_sends_start_no_turn(action, message, monkeypatch):
    """These reached the agent as events from any client: ``agent_reply_str``
    ran a turn without the socket's BYOK key or the reply slot."""
    monkeypatch.setattr(wp.ReceiveMessageEvent, "create_event_from", lambda **_: object())
    platform = wp.WebSocketPlatform(_Agent(), use_ui=False)
    platform.running = True
    platform._message_handler(_Conn([{"action": action, "message": message}]))

    assert platform._agent.events == []
