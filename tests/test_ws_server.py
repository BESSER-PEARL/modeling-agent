"""The patched platform's real WebSocket server, on a free local port."""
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

    def __init__(self, config):
        self._config = {"platforms.websocket.host": "localhost", "platforms.websocket.port": 0, **config}
        self.session = _Session()

    def get_property(self, prop):
        value = self._config.get(prop.name)
        return prop.default_value if value is None else value

    def get_or_create_session(self, session_id, platform, username=None, session_name=None):
        return self.session

    def receive_event(self, event):
        pass


@pytest.fixture
def serve():
    started = []

    def _serve(config=None):
        platform = wp.WebSocketPlatform(_Agent(config or {}), use_ui=False)
        platform.initialize()
        thread = threading.Thread(target=platform.start, daemon=True)
        thread.start()
        started.append(platform)
        port = platform._websocket_server.socket.getsockname()[1]
        return types.SimpleNamespace(platform=platform, thread=thread, url=f"ws://localhost:{port}/?user_id=u1")

    yield _serve
    for platform in started:
        platform.stop()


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
