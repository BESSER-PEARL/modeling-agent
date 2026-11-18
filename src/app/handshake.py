"""The WebSocket server's opening-handshake hook: health check and local token.

``patches/websocket_platform.py`` passes :func:`make_process_request` to the
``websockets`` server as ``process_request``, which runs on every incoming
HTTP request before the WebSocket upgrade (and before the ``Origin`` check):

* ``GET /health`` (or ``/healthz``) answers ``200`` with a small JSON body and
  never opens a WebSocket. The socket only listens once BAF has trained the
  agent, so a ``200`` means the agent is ready for messages; nothing here calls
  an LLM. It is the readiness signal for the desktop sidecar and the Docker
  ``HEALTHCHECK``.
* When ``BESSER_LOCAL_TOKEN`` is set (``common.local_token``), a request
  without the matching ``?token=`` query parameter (``/health`` also accepts the
  ``X-BESSER-Local-Token`` header) is refused with HTTP ``401`` before the
  upgrade. Unset: every request goes on to the normal handshake, as before.

The response body never contains the token or any credential.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

from common import local_token
from protocol.wire import PROTOCOL_VERSION

logger = logging.getLogger(__name__)

HEALTH_PATHS = frozenset({"/health", "/healthz"})
UNAUTHORIZED_BODY = '{"detail": "missing or invalid local token"}\n'


def _path_and_query(request: Any) -> tuple[str, dict[str, list[str]]]:
    raw = getattr(request, "path", "") or ""
    if isinstance(raw, bytes):
        raw = raw.decode("latin-1", errors="replace")
    parts = urlsplit(raw)
    return parts.path or "/", parse_qs(parts.query)


def _header(request: Any, name: str) -> str | None:
    headers = getattr(request, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    value = headers.get(name)
    return value if isinstance(value, str) else None


def _respond(connection: Any, status: HTTPStatus, body: str, content_type: str) -> Any:
    # websockets 11 (BAF's pin): the sync connection's protocol builds the
    # rejection; later releases also offer connection.respond().
    respond = getattr(connection, "respond", None) or connection.protocol.reject
    response = respond(status, body)
    headers = response.headers
    if "Content-Type" in headers:
        del headers["Content-Type"]
    headers["Content-Type"] = content_type
    headers["Cache-Control"] = "no-store"
    return response


def health_body(ready: bool, engine: str | None = None) -> dict[str, Any]:
    """The ``/health`` JSON: no credential, no model name."""
    body: dict[str, Any] = {
        "status": "ok" if ready else "starting",
        "service": "modeling-agent",
        "protocolVersion": PROTOCOL_VERSION,
    }
    if engine:
        body["engine"] = engine
    return body


def _engine_name() -> str | None:
    try:
        from llm import cli_engine

        config = cli_engine.load_config()
    except Exception:  # pragma: no cover - the health check never fails on this
        return None
    return None if config is None else config.engine


def make_process_request(is_ready: Callable[[], bool]) -> Callable[[Any, Any], Any]:
    """The ``process_request`` hook for ``websockets.sync.server.serve``.

    *is_ready* says whether the agent finished starting (BAF's ``_trained``).
    The hook returns a response to answer the request itself, or None to go on
    with the WebSocket handshake.
    """

    def process_request(connection: Any, request: Any) -> Any:
        path, query = _path_and_query(request)
        expected = local_token.expected_token()
        query_token = (query.get(local_token.QUERY_PARAMETER) or [None])[0]
        if path in HEALTH_PATHS:
            candidate = query_token or _header(request, local_token.HEADER)
            if not local_token.token_matches(candidate, expected):
                return _respond(connection, HTTPStatus.UNAUTHORIZED, UNAUTHORIZED_BODY, "application/json")
            ready = bool(is_ready())
            status = HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE
            body = json.dumps(health_body(ready, _engine_name())) + "\n"
            return _respond(connection, status, body, "application/json")
        if not local_token.token_matches(query_token, expected):
            logger.warning("WebSocket handshake refused: missing or invalid local token")
            return _respond(connection, HTTPStatus.UNAUTHORIZED, UNAUTHORIZED_BODY, "application/json")
        return None

    return process_request
