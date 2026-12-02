"""GUI No-Code: the data-URI assets of a generated GUI."""

from __future__ import annotations

import logging
from typing import Any

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("diagram_handlers.types.gui_nocode_diagram_handler")


def _collect_data_uri_assets(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect any embedded ``data:`` image sources as GrapesJS asset entries.

    LLM markup may embed inline images as data-URIs (external URLs are stripped
    by the converter). Surfacing them in ``model['assets']`` lets the editor's
    asset manager list them. Returns ``[]`` when there is no inline imagery.
    """
    found: list[dict[str, Any]] = []
    seen: set = set()

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return
        if node.get("tagName") == "img":
            attrs = node.get("attributes")
            src = attrs.get("src", "") if isinstance(attrs, dict) else ""
            if isinstance(src, str) and src.startswith("data:") and src not in seen:
                seen.add(src)
                found.append({"type": "image", "src": src})
        _walk(node.get("components"))
        _walk(node.get("frames"))
        comp = node.get("component")
        if isinstance(comp, dict):
            _walk(comp)

    _walk(pages)
    return found
