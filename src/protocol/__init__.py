"""Protocol utilities: re-export the assistant-request dataclasses and the
wire contract's version (``protocol.wire``).

Callers import ``parse_assistant_request`` directly from ``protocol.adapters``;
this package only re-exports the lightweight dataclasses.
"""

from __future__ import annotations

from .types import AssistantRequest, WorkspaceContext
from .wire import PROTOCOL_VERSION

__all__ = [
    "PROTOCOL_VERSION",
    "AssistantRequest",
    "WorkspaceContext",
]
