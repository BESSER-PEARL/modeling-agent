"""Conversation memory for multi-turn context."""

import logging
from typing import Any

from .conversation_memory import (
    MAX_ASSISTANT_MEMORY_CHARS,
    ConversationMemory,
    get_memory,
    touch_memory,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_ASSISTANT_MEMORY_CHARS",
    "ConversationMemory",
    "conversation_key",
    "get_memory",
    "memory_session_key",
    "touch_memory",
]


def conversation_key(baf_session_id: Any, tab_session_id: str) -> str:
    """A tab's conversation key: its ``sessionId`` under the BAF session it arrives
    on, so a ``sessionId`` sent on another user's socket reaches another conversation."""
    return f"{baf_session_id}:{tab_session_id}" if baf_session_id else str(tab_session_id)


def memory_session_key(session: Any, request: Any | None = None) -> str:
    """Return the stable key to use for :func:`get_memory`.

    Prefers the v2 payload's ``sessionId`` (``AssistantRequest.session_id``),
    one per editor tab and stable across WebSocket reconnects, namespaced by
    the BAF session (:func:`conversation_key`). Falls back to the BAF session
    id when no parsed request / sessionId is available.

    Args:
        session: The BAF session object.
        request: An already-parsed ``AssistantRequest`` when the caller has
            one handy; otherwise the cached parse is attempted here.
    """
    sid = getattr(request, "session_id", None) if request is not None else None
    if not sid:
        try:
            # Deferred import: memory must stay importable without the
            # protocol/BAF stack (pure unit tests).
            from protocol.adapters import parse_assistant_request

            parsed = parse_assistant_request(session)
            sid = getattr(parsed, "session_id", None)
        except Exception as exc:
            logger.debug(f"memory_session_key: request parse failed (best-effort): {exc}")
            sid = None
    baf_id = getattr(session, "id", None)
    if sid:
        return conversation_key(baf_id, str(sid))
    return str(baf_id) if baf_id else str(id(session))
