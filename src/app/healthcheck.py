"""The Docker health check: ``GET /health`` answers 200 and the agent has descriptors left.

Run as ``python -m app.healthcheck`` inside the container. ``/health`` on the
WebSocket port (``app.handshake``) answers only once the agent is ready, and
carries the local token when ``BESSER_LOCAL_TOKEN`` is set. Readiness is not
enough: on 2026-11-23 the agent ran out of file descriptors, new
WebSocket handshakes hung, and the old port check stayed "healthy". This also
fails once the agent process (PID 1) holds more than ``FD_LIMIT_SHARE`` of its
soft ``RLIMIT_NOFILE``. Exit 0 is healthy, 1 unhealthy (Docker's contract).
"""

from __future__ import annotations

import os
import socket
import sys
import urllib.error
import urllib.request

PORT = 8765
FD_LIMIT_SHARE = 0.9


def open_fd_count(pid: int = 1) -> int | None:
    """Open descriptors of ``pid``, or None where /proc is not readable."""
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return None


def soft_fd_limit(pid: int = 1) -> int | None:
    """The soft "Max open files" limit of ``pid`` from /proc, or None."""
    try:
        with open(f"/proc/{pid}/limits") as fh:
            for line in fh:
                if line.startswith("Max open files"):
                    value = line.split()[3]
                    return None if value == "unlimited" else int(value)
    except (OSError, ValueError, IndexError):
        return None
    return None


def fd_verdict(open_fds: int | None, limit: int | None, share: float = FD_LIMIT_SHARE) -> tuple[bool, str]:
    """Whether the descriptor count is healthy, and why. Unknown counts pass."""
    if open_fds is None or not limit:
        return True, "descriptor count unknown"
    if open_fds > limit * share:
        return False, f"{open_fds} of {limit} file descriptors open"
    return True, f"{open_fds} of {limit} file descriptors open"


def port_accepts(port: int = PORT, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection(("localhost", port), timeout=timeout):
            return True
    except OSError:
        return False


def health_status(port: int = PORT, timeout: float = 5.0) -> int | None:
    """The HTTP status of ``GET /health`` (no proxy), or None when it cannot be read."""
    from common.local_token import backend_headers

    request = urllib.request.Request(f"http://localhost:{port}/health", headers=backend_headers())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except (OSError, ValueError):
        return None


def main() -> int:
    if not port_accepts():
        print(f"unhealthy: port {PORT} does not accept connections")
        return 1
    status = health_status()
    if status != 200:
        print(f"unhealthy: GET /health answered {status}")
        return 1
    ok, detail = fd_verdict(open_fd_count(), soft_fd_limit())
    print(("healthy: " if ok else "unhealthy: ") + detail)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
