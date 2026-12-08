"""Per-connection and per-address caps on the chat's spend on the server key.

The editor's chat runs on the server's API key unless the user armed their
own. The WebSocket platform (``patches/websocket_platform.py``) asks
:func:`refusal` before a message starts a turn, and before a voice message is
transcribed. A connection or address past a cap gets a typed ``agent_error``
(``usage_cap``) instead, and no provider call is made. While an admitted turn
runs, :func:`charge_to` names its accounts in the context (the turn's thread
and the plan's worker threads copy it, as they copy the BYOK key), and
``TokenTracker.record`` adds every server-key call to them (:func:`charge`).

- A connection is the platform's session key, the editor's stable
  ``?user_id=``, so it holds across reconnects.
- An address is the socket's peer or, when the peer is in
  ``BESSER_TRUSTED_PROXIES``, the rightmost ``X-Forwarded-For`` hop that is not
  a trusted proxy (IPv6 by /64). Without trusted proxies the per-address cap
  is off: behind the deployment's proxy every user shares its address.
- Calls and estimated USD (the tracker's price) are summed over a rolling
  window. The caps are checked when a message arrives and again when its turn
  starts (:func:`turn_refusal`): BAF queues turns, so a burst sent before the
  first turn charged anything passes the first check. A turn that has started
  may finish above a cap; the next one is refused. Calls on the user's own key are not counted; neither are Whisper
  and the RAG query embedding, which record no usage.
- A turn on the user's own key is not refused (:func:`on_server_key` decides,
  as it decides what is charged). The server-key calls inside such a turn (an
  image the user's provider cannot read, the RAG answer) are charged, so each
  asks :func:`fallback_refusal` first.

The caps are read per message and the trusted proxies per connection, so a
change applies without a restart. Defaults and variables: ``common.settings``.
"""

from __future__ import annotations

import contextvars
import ipaddress
import json
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Iterable

from common.errors import ErrorCode
from common.settings import AgentSettings
from llm.byok_config import get_current
from llm.tracking.turn_usage import SERVER_PROVIDER
from protocol.actions import Action

logger = logging.getLogger(__name__)

_now = time.monotonic

# One IPv6 user usually holds a whole /64, so a cap per address would not hold them.
_IPV6_CLIENT_PREFIX = 64

# The accounts the current turn's server-key calls are charged to.
_accounts: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("usage_cap_accounts", default=())


class _Ledger:
    """``account -> deque of (time, cost USD)``, one entry per server-key call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: dict[str, deque[tuple[float, float]]] = {}
        self._last_sweep = 0.0

    def charge(self, accounts: Iterable[str], cost: float, now: float) -> None:
        with self._lock:
            for account in accounts:
                self._calls.setdefault(account, deque()).append((now, cost))

    def entries(self, account: str, window: float, now: float) -> tuple[tuple[float, float], ...]:
        """The account's calls inside the window, oldest first; older ones are dropped."""
        with self._lock:
            if now - self._last_sweep >= 60:
                self._last_sweep = now
                for key in list(self._calls):
                    self._expire(key, window, now)
            self._expire(account, window, now)
            return tuple(self._calls.get(account, ()))

    def _expire(self, account: str, window: float, now: float) -> None:
        calls = self._calls.get(account)
        while calls and calls[0][0] <= now - window:
            calls.popleft()
        if calls is not None and not calls:
            del self._calls[account]


_LEDGER = _Ledger()


def _trusted_networks(text: str) -> tuple:
    """The networks of ``BESSER_TRUSTED_PROXIES``; none when any entry is not an address."""
    entries = [entry.strip() for entry in text.split(",") if entry.strip()]
    try:
        return tuple(ipaddress.ip_network(entry, strict=False) for entry in entries)
    except ValueError:
        logger.warning(
            "BESSER_TRUSTED_PROXIES holds an entry that is not an IP address or network; "
            "no proxy is trusted and the per-address chat cap is off"
        )
        return ()


def _parse_ip(text: str | None):
    try:
        address = ipaddress.ip_address((text or "").strip())
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def client_address(peer: str | None, forwarded_for: str | None, trusted: tuple) -> str | None:
    """The client a socket counts against, or None when the peer is not an IP address."""
    address = _parse_ip(peer)
    if address is None:
        return None
    if any(address in network for network in trusted):
        # Each proxy appends the address it saw: walk back while the hop is a trusted proxy.
        for hop_text in reversed((forwarded_for or "").split(",")):
            hop = _parse_ip(hop_text)
            if hop is None:
                break
            address = hop
            if not any(hop in network for network in trusted):
                break
    if isinstance(address, ipaddress.IPv6Address):
        return str(ipaddress.ip_network(f"{address}/{_IPV6_CLIENT_PREFIX}", strict=False))
    return str(address)


def accounts_of(connection: str, peer: str | None, forwarded_for: str | None) -> tuple[str, ...]:
    """The accounts of a socket: its connection, and its address when proxies are trusted."""
    accounts = [f"connection:{connection}"]
    trusted = _trusted_networks(AgentSettings().trusted_proxies)
    if trusted:
        address = client_address(peer, forwarded_for, trusted)
        if address is None:
            logger.warning("A chat socket's peer is not an IP address; the per-address chat cap does not count it")
        else:
            accounts.append(f"address:{address}")
    return tuple(accounts)


def _caps(settings: AgentSettings, account: str) -> tuple[float, float]:
    if account.startswith("address:"):
        return settings.chat_cap_calls_per_address, settings.chat_cap_usd_per_address
    return settings.chat_cap_calls_per_connection, settings.chat_cap_usd_per_connection


def _under(count: float, usd: float, calls_cap: float, usd_cap: float) -> bool:
    return (not calls_cap or count < calls_cap) and (not usd_cap or usd < usd_cap)


def _seconds_until_under(entries, calls_cap: float, usd_cap: float, window: float, now: float) -> float | None:
    """None while the account is under its caps, else when enough of its calls leave the window."""
    count, usd = len(entries), sum(cost for _, cost in entries)
    if _under(count, usd, calls_cap, usd_cap):
        return None
    for at, cost in entries:
        count, usd = count - 1, usd - cost
        if _under(count, usd, calls_cap, usd_cap):
            return max(at + window - now, 0.0)
    return window  # pragma: no cover - an empty account is under any cap


def _inner(message) -> dict:
    """The v2 payload a ``user_message`` carries as a JSON string, or {}."""
    try:
        inner = json.loads(message) if isinstance(message, str) else message
    except ValueError:
        return {}
    return inner if isinstance(inner, dict) else {}


def on_server_key(provider: str | None = None) -> bool:
    """Whether a call in this context runs on the server key, so the caps count
    it: an explicit *provider* is the server's (a server-key call during a BYOK
    request), else no BYOK key is active."""
    return (provider == SERVER_PROVIDER) if provider else get_current() is None


def _envelope(accounts: tuple[str, ...]) -> dict | None:
    """The ``agent_error`` for *accounts* when one is past a cap, else None."""
    settings = AgentSettings()
    window = settings.chat_cap_window_seconds
    if not window:
        return None
    now = _now()
    for account in accounts:
        calls_cap, usd_cap = _caps(settings, account)
        wait = _seconds_until_under(_LEDGER.entries(account, window, now), calls_cap, usd_cap, window, now)
        if wait is None:
            continue
        scope = account.split(":", 1)[0]
        logger.warning(
            "[usage-cap] refused a chat message: the per-%s cap of %g calls / $%g per %g s is reached",
            scope,
            calls_cap,
            usd_cap,
            window,
        )
        who = "Chats from your network have" if scope == "address" else "This chat has"
        minutes = max(math.ceil(wait / 60), 1)
        return {
            "action": Action.AGENT_ERROR,
            "errorCode": ErrorCode.USAGE_CAP.value,
            "message": (
                f"{who} reached the usage limit of the shared AI service for now. "
                f"Nothing was sent to the AI model. Try again in about {minutes} minute"
                f"{'s' if minutes != 1 else ''}."
            ),
            "retryable": True,
            "retryAfterSeconds": math.ceil(wait),
        }
    return None


def refusal(accounts: tuple[str, ...], message=None) -> dict | None:
    """The ``agent_error`` for a message from *accounts* past a cap, or None to admit it.

    *message* is the frame's ``message`` field: replay requests and
    ``frontend_event`` callbacks (e.g. generator completion) are always
    admitted (they call no model), and the refusal carries the request's
    ``turnId``. So is a message whose turn runs on the user's own key (the
    context's, set by the platform before it asks).
    """
    inner = _inner(message)
    if inner.get("action") in (Action.REPLAY_LAST_RESPONSE, Action.FRONTEND_EVENT) or not on_server_key():
        return None
    payload = _envelope(accounts)
    if payload is not None and inner.get("turnId"):
        payload.update(turnId=inner["turnId"], replySeq=1)
    return payload


def turn_refusal() -> dict | None:
    """The refusal for the turn starting in this context, or None to run it.

    The platform checks a message when it arrives, but BAF runs the turn later
    on the session's thread: messages sent while earlier turns are queued or
    running all arrive before those turns charge anything. So the turn checks
    its accounts again when it starts. Unstamped: the reply helpers add the
    ``turnId``. A turn on the user's own key runs. A failing check runs the
    turn, logged, so the chat keeps working.
    """
    try:
        return _envelope(_accounts.get()) if on_server_key() else None
    except Exception as exc:
        logger.error("[usage-cap] the turn check failed and the turn runs: %s", exc)
        return None


def fallback_refusal() -> dict | None:
    """The refusal for a server-key call inside a turn on the user's own key, or
    None to make it. Such a turn started unchecked, and this call is charged.
    None in a server-key turn, which was checked when it started and may finish."""
    try:
        return None if on_server_key() else _envelope(_accounts.get())
    except Exception as exc:
        logger.error("[usage-cap] the fallback check failed and the call runs: %s", exc)
        return None


class RateLimitError(RuntimeError):
    """A server-key call inside a BYOK turn was not made: its accounts are past
    a cap. Named as the SDKs name an HTTP 429, which the error handling reads by
    class name (``common.errors``): not retried, and reported as a rate limit."""


def charge_to(accounts: tuple[str, ...]) -> contextvars.Token:
    """Charge the server-key calls of the turn started in this context to *accounts*
    (none while the caps are off, so nothing is kept that no check reads)."""
    return _accounts.set(accounts if AgentSettings().chat_cap_window_seconds else ())


def stop_charging(token: contextvars.Token) -> None:
    _accounts.reset(token)


def charge(cost: float) -> None:
    """Add one server-key call costing *cost* USD to the current turn's accounts, if any."""
    accounts = _accounts.get()
    if accounts:
        _LEDGER.charge(accounts, cost, _now())
