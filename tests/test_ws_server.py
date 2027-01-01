"""The patched platform's real WebSocket server, on a free local port."""
import errno
import json
import socket
import threading
import types

import pytest

wp = pytest.importorskip("patches.websocket_platform")

from websockets.exceptions import ConnectionClosed  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

from tests.conftest import FakeSession  # noqa: E402


class _Session(FakeSession):
    id = "u1"  # the session key: the ?user_id= below


class _Agent:
    name = "test-agent"

    def __init__(self):
        self._config = {"platforms.websocket.host": "localhost", "platforms.websocket.port": 0}
        self.session = _Session()
        self.session._agent = self  # BAF builds each event through it
        self.transcript = "add a phone to Member"
        self.nlp_engine = types.SimpleNamespace(speech2text=lambda session, audio: self.transcript)
        self.events = []

    def get_property(self, prop):
        value = self._config.get(prop.name)
        return prop.default_value if value is None else value

    def get_or_create_session(self, session_id, platform, username=None, session_name=None):
        return self.session

    def process(self, session, message, is_user_message):
        return message

    def receive_event(self, event):
        self.events.append(event)


@pytest.fixture
def serve():
    started = []

    def _serve(wrap_socket=None):
        platform = wp.WebSocketPlatform(_Agent(), use_ui=False)
        platform.initialize()
        if wrap_socket:
            platform._websocket_server.socket = wrap_socket(platform._websocket_server.socket)
        thread = threading.Thread(target=platform.start, daemon=True)
        thread.start()
        started.append((platform, thread))
        port = platform._websocket_server.socket.getsockname()[1]
        return types.SimpleNamespace(
            url=f"ws://localhost:{port}/?user_id=u1", address=("localhost", port), agent=platform._agent)

    yield _serve
    for platform, thread in started:
        platform.stop()
        thread.join(timeout=5)
        assert not thread.is_alive(), "stop() must end the serving loop"


def test_a_frame_over_the_default_size_cap_is_refused(serve, monkeypatch):
    """BAF's max_size default is None, which turns off the websockets limit: one
    multi-gigabyte frame was buffered and parsed several times, enough to OOM-kill
    the container for every user."""
    monkeypatch.setattr(wp, "_DEFAULT_MAX_SIZE", 1024)
    server = serve()

    with connect(server.url, open_timeout=5) as client:
        client.send("x" * 2048)
        with pytest.raises(ConnectionClosed) as closed:
            client.recv(timeout=5)

    assert closed.value.rcvd.code == 1009  # message too big


class _OneEmfile:
    """The listening socket, whose second accept() fails with EMFILE."""

    def __init__(self, inner):
        self._inner = inner
        self._accepts = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def accept(self):
        self._accepts += 1
        if self._accepts == 2:
            raise OSError(errno.EMFILE, "Too many open files")
        return self._inner.accept()


def test_the_server_keeps_accepting_after_an_accept_error(serve):
    """websockets' serve_forever returns on any OSError from accept(): after one
    EMFILE no handshake ever completed while the process and its port stayed up."""
    server = serve(wrap_socket=_OneEmfile)
    with connect(server.url, open_timeout=5):
        pass
    socket.create_connection(server.address, timeout=5).close()  # the failing accept

    with connect(server.url, open_timeout=5) as client:
        assert client.protocol.state.name == "OPEN"


def test_the_server_keeps_accepting_after_a_thread_start_failure(serve, monkeypatch):
    """At the OS thread limit, starting a connection's handler thread raises
    RuntimeError out of serve_forever, which ended the server for good too."""
    import websockets.sync.server as ws_server

    starts = []

    def thread(*args, **kwargs):
        starts.append(1)
        if len(starts) == 1:
            raise RuntimeError("can't start new thread")
        return threading.Thread(*args, **kwargs)

    monkeypatch.setattr(ws_server, "threading", types.SimpleNamespace(Thread=thread, Event=threading.Event))
    server = serve()
    socket.create_connection(server.address, timeout=5).close()  # its thread cannot start

    with connect(server.url, open_timeout=5) as client:
        assert client.protocol.state.name == "OPEN"


def _send(client, action, message, tab):
    client.send(json.dumps({"action": action, "user_id": tab, "message": message}))


def test_a_voice_message_is_answered_in_the_tab_that_sent_it(serve):
    """Two tabs of one browser share the session key. A voice message did not claim
    the reply slot: after a typed message in tab A, the transcript of tab B's voice
    message and the model edit it asked for went to tab A."""
    server = serve()
    with connect(server.url, open_timeout=5) as tab_a, connect(server.url, open_timeout=5) as tab_b:
        _send(tab_a, "user_message", "hi", "tab-A")
        _send(tab_a, "user_voice", "", "tab-A")
        tab_a.recv(timeout=5)  # tab A's messages are handled: it holds the slot

        _send(tab_b, "user_voice", "", "tab-B")

        echo = json.loads(tab_b.recv(timeout=5))
        assert (echo["action"], echo["message"]) == ("user_message", "add a phone to Member")
        with pytest.raises(TimeoutError):
            tab_a.recv(timeout=0.2)
