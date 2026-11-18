"""The desktop app's local-service token and the /health readiness check.

``BESSER_LOCAL_TOKEN`` (``common.local_token``) gates the WebSocket handshake
(``app.handshake``, passed to the server by ``patches/websocket_platform.py``)
and is sent to the backend; ``GET /health`` answers without an LLM. These tests
run a real ``websockets`` server on an ephemeral port with the agent's hook.
"""

import json
import sys
import threading
import types
import urllib.error
import urllib.request

import pytest
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect
from websockets.sync.server import serve

from app import handshake
from common import local_token
from protocol.wire import PROTOCOL_VERSION

TOKEN = "ab" * 32


@pytest.fixture
def server(monkeypatch):
    """An echo WebSocket server with the agent's handshake hook; yields its port."""
    monkeypatch.delenv("BESSER_LOCAL_TOKEN", raising=False)
    monkeypatch.delenv("BESSER_LLM_PROVIDER", raising=False)
    ready = {"value": True}

    def echo(conn):
        for message in conn:
            conn.send(message)

    srv = serve(echo, "127.0.0.1", 0, process_request=handshake.make_process_request(lambda: ready["value"]),
                origins=["app://besser"])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.socket.getsockname()[1]
    yield types.SimpleNamespace(port=port, ready=ready)
    srv.shutdown()
    thread.join(5)


def _ws(port, query=""):
    return connect(f"ws://127.0.0.1:{port}/{query}", origin="app://besser", open_timeout=5)


def _get(port, path, headers=None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=5) as response:
            return response.status, response.headers, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read().decode()


# -- the module --------------------------------------------------------------

def test_no_token_configured(monkeypatch):
    monkeypatch.delenv("BESSER_LOCAL_TOKEN", raising=False)
    assert local_token.expected_token() is None
    assert local_token.token_matches(None) and local_token.token_matches("anything")
    assert local_token.backend_headers() == {}


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_token_is_no_token(monkeypatch, value):
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", value)
    assert local_token.expected_token() is None
    assert local_token.backend_headers() == {}


def test_token_configured(monkeypatch):
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", TOKEN)
    assert local_token.token_matches(TOKEN)
    for wrong in (None, "", TOKEN[:-1], TOKEN + "0", TOKEN.upper(), 42):
        assert not local_token.token_matches(wrong)
    assert local_token.backend_headers() == {"X-BESSER-Local-Token": TOKEN}


def test_comparison_is_constant_time(monkeypatch):
    calls = []
    real = local_token.hmac.compare_digest
    monkeypatch.setattr(local_token.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", TOKEN)
    assert local_token.token_matches(TOKEN) and not local_token.token_matches("x")
    assert len(calls) == 2


# -- WebSocket handshake ------------------------------------------------------

def test_unset_token_keeps_the_handshake_as_before(server):
    with _ws(server.port, "?user_id=u1") as ws:
        ws.send("ping")
        assert ws.recv(timeout=5) == "ping"


def test_token_required_when_set(server, monkeypatch):
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", TOKEN)
    for query in ("?user_id=u1", "?user_id=u1&token=", f"?user_id=u1&token={TOKEN[:-1]}x", f"?Token={TOKEN}"):
        with pytest.raises(InvalidStatus) as info:
            _ws(server.port, query)
        assert info.value.response.status_code == 401
    with _ws(server.port, f"?user_id=u1&token={TOKEN}") as ws:
        ws.send("ping")
        assert ws.recv(timeout=5) == "ping"


def test_the_origin_check_still_applies_with_a_token(server, monkeypatch):
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", TOKEN)
    with pytest.raises(InvalidStatus) as info:
        connect(f"ws://127.0.0.1:{server.port}/?token={TOKEN}", origin="https://evil.example", open_timeout=5)
    assert info.value.response.status_code == 403


# -- /health ------------------------------------------------------------------

def test_health_without_token(server):
    status, headers, body = _get(server.port, "/health")
    assert status == 200 and headers["Content-Type"] == "application/json"
    assert json.loads(body) == {"status": "ok", "service": "modeling-agent", "protocolVersion": PROTOCOL_VERSION}
    assert _get(server.port, "/healthz")[0] == 200


def test_health_reports_starting(server):
    server.ready["value"] = False
    status, _, body = _get(server.port, "/health")
    assert status == 503 and json.loads(body)["status"] == "starting"


def test_health_needs_the_token_when_set(server, monkeypatch):
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", TOKEN)
    status, _, body = _get(server.port, "/health")
    assert status == 401 and json.loads(body) == {"detail": "missing or invalid local token"}
    assert _get(server.port, "/health", {"X-BESSER-Local-Token": "nope"})[0] == 401
    assert _get(server.port, "/health", {"X-BESSER-Local-Token": TOKEN})[0] == 200
    status, _, body = _get(server.port, f"/health?token={TOKEN}")
    assert status == 200 and TOKEN not in body


def test_health_names_the_engine_but_no_model(server, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_PROVIDER", "codex")
    monkeypatch.setenv("BESSER_ENABLE_CODEX_PROVIDER", "1")
    monkeypatch.setenv("BESSER_LLM_MODEL", "some-model")
    body = json.loads(_get(server.port, "/health")[2])
    assert body["engine"] == "codex" and "some-model" not in json.dumps(body)


def test_any_other_plain_http_request_is_not_a_websocket(server):
    # Not /health and no upgrade: the normal handshake refuses it (as before).
    assert _get(server.port, "/")[0] >= 400


# -- wiring -------------------------------------------------------------------

def test_the_patched_platform_passes_the_hook():
    wp = pytest.importorskip("patches.websocket_platform")
    hook = wp._process_request_hook(types.SimpleNamespace(_trained=True))
    assert callable(hook)
    import inspect

    assert "process_request=_process_request_hook(self._agent)" in inspect.getsource(wp.WebSocketPlatform.initialize)


def test_telemetry_sends_the_token(monkeypatch):
    from conversation import telemetry

    sent = {}
    fake_requests = types.SimpleNamespace(post=lambda url, **kwargs: sent.update(url=url, **kwargs))
    monkeypatch.setitem(sys.modules, "requests", fake_requests)
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", TOKEN)
    telemetry._post_event("http://127.0.0.1:1/besser_api/telemetry/event", {"k": "v"})
    assert sent["headers"] == {"X-BESSER-Local-Token": TOKEN}
    monkeypatch.delenv("BESSER_LOCAL_TOKEN")
    telemetry._post_event("http://127.0.0.1:1/besser_api/telemetry/event", {"k": "v"})
    assert sent["headers"] == {}
