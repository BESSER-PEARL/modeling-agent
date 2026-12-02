"""Deterministic checks on the unified classifier's verdict: post-validation, target normalization and the safe fallback."""

from __future__ import annotations

import logging
import re

from routing.classification import (
    UnifiedClassification,
)

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("routing.unified_classifier")


def _post_validate(result: UnifiedClassification, message: str = "") -> UnifiedClassification:
    """Complete a verdict the model left half-filled.

    Shape only: this never re-reads the user's words to send the message
    somewhere else. The verdict is final.
    """
    result = _normalize_target_fields(result)
    if result.intent != "generation_intent":
        return result
    if result.generation_route is None:
        # The route follows from the fields the model did fill in.
        result.generation_route = (
            "smart" if (result.refined_instructions or "").strip() and not result.generator_type else "deterministic"
        )
    if result.generation_route == "smart" and not (result.refined_instructions or "").strip():
        # The user's own words are the brief.
        result.refined_instructions = (message or "").strip() or "Build a custom application from the current model."
    return result


# ISO 639-1, optionally with a region ("es", "pt-BR").
_LANGUAGE_CODE_RE = re.compile(r"^([a-z]{2})(?:[-_][a-z]{2})?$")


def _normalize_target_fields(result: UnifiedClassification) -> UnifiedClassification:
    """Drop malformed target / language values (shape checks only)."""
    match = _LANGUAGE_CODE_RE.match((result.reply_language or "").strip().lower())
    result.reply_language = match.group(1) if match else None
    desc = (result.target_description or "").strip()
    result.target_description = desc[:120] if result.target_kind and desc else None
    arch = (result.architecture or "").strip()
    result.architecture = arch[:60] or None
    return result


def _safe_fallback(reason: str) -> UnifiedClassification:
    """Safe default when the LLM is unavailable.

    Returns ``fallback_intent`` so the agent runs its existing
    fallback state body. This is the pre-LLM-classifier behaviour —
    user gets a helpful message asking them to rephrase.
    """
    # The "[classifier-error]" tag lets downstream adapters distinguish an
    # ERROR fallback (this function) from the LLM's deliberate
    # none-of-the-above verdict — see routing.guards.generation_route.
    return UnifiedClassification(intent="fallback_intent", reason=f"[classifier-error] {reason}")
