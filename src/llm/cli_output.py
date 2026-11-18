"""Reading what the AI command-line tools print (``llm.cli_engine``).

Pure functions over the CLIs' documented machine-readable output, so they are
unit-tested on captured samples:

* Claude Code ``-p --output-format stream-json``: one JSON object per line;
  the last ``{"type": "result", ...}`` line carries ``result`` (the text),
  ``is_error``, ``usage`` and ``modelUsage``; an ``assistant`` line may carry
  ``"error": "authentication_failed"`` / ``"rate_limit"``.
* Codex ``exec --json``: JSONL events; the answer is the last
  ``item.completed`` whose item is an ``agent_message``, usage comes with
  ``turn.completed``, a failure is ``turn.failed`` / ``error``.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
}


@dataclass
class Outcome:
    """What one CLI run answered: the text, or an error, plus usage when given."""

    text: str | None = None
    error: str | None = None
    error_kind: str | None = None
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


def _json_lines(stdout: str) -> list[dict[str, Any]]:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def parse_claude(stdout: str) -> Outcome:
    """Claude Code's stream-json (or a single ``--output-format json`` object)."""
    outcome = Outcome()
    result: dict[str, Any] | None = None
    for event in _json_lines(stdout):
        kind = event.get("type")
        if kind == "result":
            result = event
        elif kind == "assistant" and isinstance(event.get("error"), str):
            outcome.error_kind = event["error"]
    if result is None:
        outcome.error = "no result from Claude Code"
        return outcome
    text = result.get("result")
    if result.get("is_error") or result.get("subtype", "success") != "success":
        outcome.error = str(text or result.get("subtype") or "error")
        status = result.get("api_error_status")
        if status:
            outcome.error += f" (status {status})"
        return outcome
    outcome.text = text if isinstance(text, str) else ""
    usage = result.get("usage") or {}
    read, write = _int(usage.get("cache_read_input_tokens")), _int(usage.get("cache_creation_input_tokens"))
    outcome.usage = {
        "prompt": _int(usage.get("input_tokens")) + read + write,
        "completion": _int(usage.get("output_tokens")),
        "cached": read,
        "cache_write": write,
    }
    models = result.get("modelUsage")
    if isinstance(models, dict) and models:
        outcome.model = next(iter(models))
    return outcome


def parse_codex(stdout: str) -> Outcome:
    """Codex's ``exec --json`` events."""
    outcome = Outcome()
    errors: list[str] = []
    failed = False
    for event in _json_lines(stdout):
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                outcome.text = item["text"]
        elif kind == "turn.completed":
            usage = event.get("usage") or {}
            cached = _int(usage.get("cached_input_tokens"))
            outcome.usage = {
                "prompt": _int(usage.get("input_tokens")),
                "completion": _int(usage.get("output_tokens")),
                "cached": cached,
            }
        elif kind == "turn.failed":
            failed = True
            errors.append(str((event.get("error") or {}).get("message") or "turn failed"))
        elif kind == "error":
            errors.append(str(event.get("message") or "error"))
    if failed or (outcome.text is None and errors):
        outcome.error = errors[-1] if errors else "Codex failed"
        outcome.error_kind = " ".join(errors[-3:])
        outcome.text = None
    elif outcome.text is None:
        outcome.error = "no answer from Codex"
    return outcome


_AUTH = re.compile(
    r"authentication_failed|not logged in|please run /login|run `?(?:claude auth|codex) login|"
    r"invalid api key|invalid x-api-key|oauth token (?:has )?expired|\b401\b|unauthorized|"
    r"missing bearer|not authenticated|login required",
    re.IGNORECASE,
)
_RATE = re.compile(
    r"rate_limit|rate limit|usage limit|limit reached|\b429\b|too many requests|quota|"
    r"credit balance is too low",
    re.IGNORECASE,
)
_MISSING = re.compile(r"command not found|no such file or directory|is not recognized as", re.IGNORECASE)


def classify(text: str) -> str | None:
    """``auth``, ``rate`` or ``missing`` for a CLI's error text, else None."""
    if _AUTH.search(text):
        return "auth"
    if _RATE.search(text):
        return "rate"
    if _MISSING.search(text):
        return "missing"
    return None


def strip_code_fences(text: str) -> str:
    """Strip the ```json / ``` fences a model may wrap JSON in."""
    t = (text or "").strip()
    if t.startswith("```json"):
        t = t[7:]
    elif t.startswith("```"):
        t = t[3:]
    if t.endswith("```"):
        t = t[:-3]
    return t.strip()


# Bounds the scan of a pathological answer (each try parses from that point).
_MAX_JSON_STARTS = 64
_FENCED_JSON = re.compile(r"```(?:json)?\s*\n(.*?)\n?```", re.DOTALL)


def extract_json(text: str) -> str:
    """The JSON a JSON-mode answer carries. A CLI may wrap it in prose ("Here
    is the JSON: ```json {...} ```") even when told not to: the text itself
    when it already starts with an object or array, else the first fenced
    block, else the first complete object or array in it, else the text."""
    t = strip_code_fences(text)
    if t.startswith(("{", "[")):
        return t
    fenced = _FENCED_JSON.search(t)
    if fenced and fenced.group(1).strip().startswith(("{", "[")):
        return fenced.group(1).strip()
    decoder = json.JSONDecoder()
    starts = (i for i, char in enumerate(t) if char in "{[")
    for _, start in zip(range(_MAX_JSON_STARTS), starts):
        try:
            _, end = decoder.raw_decode(t, start)
        except ValueError:
            continue
        return t[start:end]
    return t


def write_images(images: list[str] | tuple[str, ...] | Any, directory: str) -> list[str]:
    """Write ``data:`` URL images into *directory* (for ``codex --image``);
    returns their paths. A URL that is not base64 ``data:`` (an https URL, an
    empty payload) is skipped."""
    paths = []
    for index, url in enumerate(images or ()):
        header, _, b64 = str(url).partition(",")
        if not header.lower().startswith("data:") or not header.lower().endswith(";base64"):
            continue
        media_type = header[len("data:") : -len(";base64")].lower()
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            continue
        if not data:
            continue
        path = Path(directory) / f"image-{index}{_EXTENSIONS.get(media_type, '.png')}"
        path.write_bytes(data)
        paths.append(str(path))
    return paths
