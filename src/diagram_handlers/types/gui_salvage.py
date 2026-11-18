"""GUI No-Code: data-URI assets and salvaging a truncated structured answer."""

from __future__ import annotations

import json
import logging
import re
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


def _extract_balanced_objects(text: str, start: int) -> list[str]:
    """Return each brace-balanced ``{...}`` object found in an array body.

    Scans from ``start`` (the index just after the array's opening ``[``),
    respecting string literals and escapes so braces/brackets inside string
    values never corrupt the depth count. Stops at the array's closing ``]``
    or when the text ends (truncation). A final, unbalanced object — the one
    the LLM was mid-way through when it was cut off — is dropped.
    """
    objects: list[str] = []
    depth = 0
    obj_start = -1
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start != -1:
                    objects.append(text[obj_start : i + 1])
                    obj_start = -1
        elif ch == "]" and depth == 0:
            break
    return objects


def _salvage_truncated_system(text: str) -> dict[str, Any] | None:
    """Best-effort recovery of a truncated complete-system JSON.

    When the LLM's multi-page JSON is cut off mid-stream (finish_reason ==
    'length'), ``json.loads`` fails and the whole system would otherwise
    collapse to the Welcome stub. This keeps every page that was *fully*
    emitted before the truncation point by scanning the ``pages`` array and
    extracting the balanced page objects, discarding only the final partial
    page. Returns a ``{"projectName", "pages"}`` dict when at least one
    complete page survives, else ``None`` (nothing recoverable → let the
    caller fall back to the stub).
    """
    if not text or '"pages"' not in text:
        return None
    key_idx = text.find('"pages"')
    bracket_idx = text.find("[", key_idx)
    if bracket_idx == -1:
        return None

    parsed_pages: list[dict[str, Any]] = []
    for obj_str in _extract_balanced_objects(text, bracket_idx + 1):
        try:
            obj = json.loads(obj_str)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            parsed_pages.append(obj)

    if not parsed_pages:
        return None

    project_name = "App"
    m = re.search(r'"projectName"\s*:\s*"([^"]*)"', text)
    if m:
        project_name = m.group(1)

    logger.warning(
        "[GUINoCode] Salvaged %d complete page(s) from truncated system JSON "
        "(kept them instead of collapsing to the Welcome stub).",
        len(parsed_pages),
    )
    return {"projectName": project_name, "pages": parsed_pages}
