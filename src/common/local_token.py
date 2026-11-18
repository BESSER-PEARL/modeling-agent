"""The desktop app's per-launch local-service token (``BESSER_LOCAL_TOKEN``).

The BESSER desktop app runs the backend and this agent as sidecars on
127.0.0.1. It generates a random token at every launch and hands it to both
in ``BESSER_LOCAL_TOKEN``; any local process could otherwise use the
assistant (and the user's key) by connecting to the port. When the variable
is set and non-empty:

* the agent's WebSocket handshake must carry ``?token=<token>``
  (``app.handshake``; HTTP 401 otherwise), and so must its ``/health`` check
  (or the ``X-BESSER-Local-Token`` header);
* every HTTP call the agent makes to the BESSER backend sends the header
  ``X-BESSER-Local-Token: <token>`` (:func:`backend_headers`).

Unset or empty (the hosted deployment): nothing changes. Comparisons run in
constant time. The token is never logged.
"""

from __future__ import annotations

import hmac

from common.settings import AgentSettings

HEADER = "X-BESSER-Local-Token"
QUERY_PARAMETER = "token"


def expected_token() -> str | None:
    """The token this process requires, or None when none is configured."""
    token = AgentSettings().local_token.get_secret_value().strip()
    return token or None


def token_matches(candidate: str | None, expected: str | None = None) -> bool:
    """True when no token is configured, or *candidate* equals it (constant time)."""
    expected = expected_token() if expected is None else expected
    if not expected:
        return True
    if not isinstance(candidate, str):
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def backend_headers() -> dict[str, str]:
    """Headers for an HTTP call to the BESSER backend: the token when set."""
    token = expected_token()
    return {HEADER: token} if token else {}
