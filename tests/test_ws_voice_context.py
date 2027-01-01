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


@pytest.mark.parametrize("transcript", ["", "\n", None])
def test_a_voice_message_with_no_words_starts_no_turn(transcript):
    """BAF turns every transcription error (too short, quota, network) into "".
    The blank turn then ran on the previous message's verdict: a second
    generator run, or a diagram replaced without the user's answer."""
    platform = wp.WebSocketPlatform(_Agent(), use_ui=False)
    platform.running = True
    turns, frames = [], []
    platform._agent.nlp_engine = types.SimpleNamespace(speech2text=lambda session, audio: transcript)
    platform._agent.receive_event = turns.append
    platform._agent.process = lambda session, message, is_user_message: message
    platform._agent.session._agent = platform._agent
    conn = _Conn([{"action": PayloadAction.USER_VOICE.value, "user_id": "tab-session-123", "message": ""}])
    conn.send = lambda data: frames.append(json.loads(data))

    platform._message_handler(conn)

    assert turns == []
    [frame] = frames  # no echo: the editor removes its "Transcribing" bubble on an agent_error
    assert frame["action"] == PayloadAction.AGENT_REPLY_STR.value
    reply = json.loads(frame["message"])
    assert reply["action"] == "agent_error"
    assert "try again" in reply["message"]
