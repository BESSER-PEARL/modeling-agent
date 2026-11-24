"""Unified message classifier — ONE LLM call replaces BAF's intent
classification + the smart-gen sub-router.

Before this module:
  * BAF's ``predict_intent`` fired on every message (LLM call #1),
    picking which *state* to transition to based on long ``description=``
    keyword blobs embedded in each intent declaration.
  * Inside ``generation_state``, a second sub-router prompt (since
    retired) fired another LLM call to pick smart vs deterministic and
    extract generator_type / refined_instructions.

This module collapses both into a single structured-output call that
returns EVERY field any downstream state body needs, cached per-message
so repeat transition conditions don't re-classify.

Architecture:

  1. ``classify_message(request, llm_provider)`` → ``UnifiedClassification``.
     One OpenAI call with a clean rule-based system prompt, forced
     structured output via Pydantic. Never raises — on any failure,
     returns a safe ``fallback_intent`` classification so the agent
     gracefully degrades to its own fallback body.

  2. ``get_or_classify(session, request, llm_provider)`` wraps that
     with a per-message cache. A BAF event's id is used as the cache
     key, so the first transition condition / state body to ask
     triggers the classification and everyone else reads the cached
     answer.

The schema is deliberately wide: it carries fields for generation
sub-routing AND diagram-creation targets in one object, so every state
body can read from the same source of truth.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from common import pending_dialogs
from common.pending_dialogs import PENDING_GENERATOR_CONFIG, PLAN_GENERATION_CONFIRM_FLAG
from common.session_keys import (
    LAST_SUGGESTED_PROMPTS,
    REPLY_LANGUAGE,
    UNIFIED_CLASSIFICATION,
    UNIFIED_CLASSIFICATION_EVENT_ID,
)
from llm.byok_config import get_current
from prompts.classifier import SYSTEM_PROMPT
from protocol.types import AssistantRequest
from routing.generation_signals import (
    _GITHUB_CONTINUE_VERB_RE,
    _extract_github_reference,
    recent_smart_gen_for_project,
    repo_holds_app,
)
from routing.guards import auto_fix_verdict, frontend_event_verdict
from utilities.original_request import (
    remember_target,
    request_project_id,
    target_for_project,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------


from routing.classification import (
    _BARE_LANG_RE,
    _DETERMINISTIC_GENERATOR_TYPES,
    _INTENT_NAMES,
    _TARGET_DIAGRAM_TYPES,
    _UNSUPPORTED_STACK_LITERALS,
    _UNSUPPORTED_STACK_RE,
    EXPLICIT_SCREEN_VOCAB_RE,
    UnifiedClassification,
    _names_unsupported_stack,
)
from routing.classifier_context import (
    _HISTORY_MAX_CHARS,
    _HISTORY_MAX_TURNS,
    _NAME_SKIP_TYPES,
    _RELEVANT_DIAGRAM_TYPES,
    _build_user_block,
    _diagram_element_names,
    _extract_class_names,
    _history_lines,
    _recent_history,
    _workspace_summary_lines,
)
from routing.classifier_postprocess import (
    _DEPLOY_WORDS,
    _EXPORT_WORDS,
    _LANGUAGE_CODE_RE,
    _looks_like_unambiguous_deploy,
    _normalize_target_fields,
    _post_validate,
    _rebuilt,
    _safe_fallback,
)


def classify_message(
    request: AssistantRequest,
    llm_provider: Any,
    history: list | None = None,
    recent_smart_gen: bool = False,
    pending_flow: dict | None = None,
    remembered_target: dict | None = None,
    conversation_language: str | None = None,
) -> UnifiedClassification:
    """Classify a user message into a state-level intent + sub-routing fields.

    ONE classifier-tier structured-output call (see ``model_config``).
    Returns a safe
    ``fallback_intent`` classification if the provider is unavailable
    or the call fails — the caller should trust the returned object
    and dispatch based on ``intent``.

    ``history`` is an optional list of prior ``{"role", "content"}`` turns
    (most recent last) so the classifier can resolve referents like "the
    same", "continue", "it", or "do that for all" against what was just
    asked/done — this is what makes the agent feel like it remembers the
    session instead of treating every message cold.

    Never raises — the classifier must never crash the agent.
    """
    if llm_provider is None:
        return _safe_fallback("LLM provider unavailable")
    message = (request.message or "").strip()
    if not message:
        return _safe_fallback("empty message")

    auto_fix = auto_fix_verdict(message)
    if auto_fix is not None:
        return UnifiedClassification(**auto_fix)

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_user_block(
                    request,
                    history,
                    recent_smart_gen,
                    pending_flow,
                    remembered_target,
                    conversation_language,
                ),
            },
        ]
        # Reasoning models (gpt-5* / o-series) burn hidden reasoning tokens
        # from the SAME completion budget. With only 800 tokens the visible
        # structured output is starved → parsed=None → _safe_fallback on
        # EVERY message. Give reasoning models headroom; keep the tight
        # budget for fast non-reasoning models like gpt-4o-mini.
        from llm import byok
        from llm.model_config import supports_custom_temperature

        classifier_model = getattr(llm_provider, "model_name", "") or ""
        cfg = get_current()
        if cfg is not None:
            # A user key sends this call to the user's model; size for that one.
            classifier_model = byok.resolve_model(cfg.provider, classifier_model, cfg.model)
        max_tokens = 800 if supports_custom_temperature(classifier_model) else 4000
        result: UnifiedClassification = llm_provider.parse(
            messages=messages,
            schema=UnifiedClassification,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        if result is None:
            return _safe_fallback("LLM returned no result")
        # The generated app keeps its target: a follow-up such as "add a
        # settings screen" edits that app's code, not the web GUI diagram.
        follow_up_kind = (remembered_target or {}).get("kind") if recent_smart_gen else None
        ctx = getattr(request, "context", None)
        return _post_validate(
            result,
            message,
            follow_up_target_kind=follow_up_kind,
            has_class_model=ctx is None or bool(_extract_class_names(ctx)),
            linked_repo_has_app=(getattr(ctx, "github_repo", None) or {}).get("has_code") is True,
            generated_app=bool(recent_smart_gen),
        )
    except Exception:
        logger.exception("classify_message failed; falling back to fallback_intent")
        return _safe_fallback("LLM classifier failed")


def _pending_flow_context(session: Any) -> dict | None:
    """Describe the question the assistant is currently awaiting an answer
    to: the first open dialog in ``pending_dialogs.PRECEDENCE``, the same
    order ``resume_pending`` hands it the message in. Returns
    ``{kind, question, valid_answers}`` or ``None``.
    """
    try:
        dialog = pending_dialogs.current(session)
        if dialog is None:
            return None
        if dialog.kind == pending_dialogs.GUI_CHOICE:
            return {
                "kind": "gui_choice",
                "question": (
                    "How should I create your screens — 1 basic CRUD pages "
                    "(one page per class), or 2 experimental AI design? "
                    "Answer 'auto' = option 1, basic CRUD pages; 'llm' = "
                    "option 2, experimental AI design (custom AI-designed "
                    "screens); 'cancel' = neither."
                ),
                "valid_answers": ["auto", "llm", "cancel"],
            }
        if dialog.kind == pending_dialogs.SYSTEM_CONFIRMATION:
            pending_cs = dialog.payload
            if isinstance(pending_cs, dict) and pending_cs.get("destructive_modify"):
                return {
                    "kind": "destructive_confirm",
                    "question": (
                        "This modification would delete most or all of the existing model — do you want to proceed?"
                    ),
                    # 'confirm' maps to proceeding; 'replace' tolerated as a
                    # synonym by the handler.
                    "valid_answers": ["confirm", "cancel"],
                }
            _can_tab = bool(isinstance(pending_cs, dict) and pending_cs.get("can_add_tab"))
            return {
                "kind": "replace_confirm",
                "question": (
                    "A model already exists for this diagram — should I "
                    "replace it, keep it and add alongside"
                    + (", create it in a new diagram tab" if _can_tab else "")
                    + ", or cancel?"
                ),
                "valid_answers": (
                    ["replace", "keep", "new_tab", "cancel"] if _can_tab else ["replace", "keep", "cancel"]
                ),
            }
        if dialog.kind == pending_dialogs.SMART_GEN:
            return {
                "kind": "smart_confirm",
                "question": ("Do you want me to continue and run the Spec-Driven generator on your model?"),
                "valid_answers": ["confirm", "cancel"],
            }
        if dialog.kind != pending_dialogs.GENERATOR:
            return None
        pending_gen = dialog.payload
        if pending_gen == "_awaiting_selection":
            return {
                "kind": "generator_menu",
                "question": ("Which code generator should I run? (I listed the available options.)"),
                "valid_answers": ["other_answer", "cancel"],
            }
        _gen_cfg = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
        if isinstance(_gen_cfg, dict) and _gen_cfg.get(PLAN_GENERATION_CONFIRM_FLAG):
            # Mixed-plan pause: the model was just built and the user was
            # asked whether to review/refine it or continue with the
            # planned code generation (see execution/planning.py).
            return {
                "kind": "generate_confirm",
                "question": (
                    f"The model is ready — I asked whether to continue "
                    f"with {pending_gen} code generation or keep refining "
                    "the model. A bare acknowledgment ('ok', 'sure', "
                    "'go ahead') means continue with generation."
                ),
                "valid_answers": ["confirm", "cancel"],
            }
        return {
            "kind": "generator_config",
            "question": (
                f"I asked for the {pending_gen} generator's remaining "
                "configuration (e.g. project name / dialect / options)."
            ),
            "valid_answers": ["other_answer", "cancel"],
        }
    except Exception:  # pragma: no cover — a session stub without .get
        return None


def get_or_classify(
    session: Any,
    request: AssistantRequest,
    llm_provider: Any,
    answer_verdict: dict[str, Any] | None = None,
) -> UnifiedClassification:
    """Per-message cache wrapper around :func:`classify_message`.

    Uses the BAF event's id as the cache key. The first caller on a
    given message triggers the classification; subsequent callers on
    the SAME message read the cached result without an extra LLM call.

    Every transition condition and state body on a single incoming
    WebSocket message should go through this helper so the whole
    request consumes exactly ONE classification call. ``answer_verdict``
    (the open dialog's own reading of the message) replaces that call.
    """
    event_id = _current_event_id(session)
    cached_event_id = session.get(UNIFIED_CLASSIFICATION_EVENT_ID)
    cached_classification = session.get(UNIFIED_CLASSIFICATION)
    if event_id is not None and cached_event_id == event_id and cached_classification is not None:
        return cached_classification

    frontend_event = frontend_event_verdict(request)
    if frontend_event is not None:
        result = UnifiedClassification(**frontend_event)
    elif answer_verdict is not None:
        result = UnifiedClassification(**answer_verdict)
    else:
        _pending_flow = _pending_flow_context(session)
        # Project-scoped: the SMART-GEN FOLLOW-UP rule is about the app in the
        # project the user is looking at. LAST_SMART_GEN_AT alone survives a
        # project switch (the BAF session is keyed on the per-browser user_id),
        # so using it raw would tell the classifier "you just generated an app" in
        # a brand-new project.
        # A linked repo holding the app counts too: "add auth to it" days later is the same follow-up.
        _recent_smart = recent_smart_gen_for_project(session, 15 * 60) or repo_holds_app(session)
        _project_id = request_project_id(request)
        result = classify_message(
            request,
            llm_provider,
            _recent_history(session, request),
            recent_smart_gen=_recent_smart,
            pending_flow=_pending_flow,
            remembered_target=target_for_project(session, _project_id),
            conversation_language=session.get(REPLY_LANGUAGE),
        )
        result = _generate_button_guard(result, request, session)
        _log_classification(request, result)
        _remember_stated_target_and_language(session, request, result, _project_id)
    if event_id is not None:
        session.set(UNIFIED_CLASSIFICATION, result)
        session.set(UNIFIED_CLASSIFICATION_EVENT_ID, event_id)
    return result


def _remember_stated_target_and_language(
    session: Any,
    request: AssistantRequest,
    result: UnifiedClassification,
    project_id: str | None,
) -> None:
    """Keep the target the user stated for this project and the language they
    write in. Never raises."""
    try:
        remember_target(
            session,
            project_id,
            kind=result.target_kind,
            description=result.target_description,
            architecture=result.architecture,
        )
        # A quick-action click sends the button's English prompt: it says
        # nothing about the language the user writes in.
        clicked = (request.message or "").strip() in (session.get(LAST_SUGGESTED_PROMPTS) or ())
        if result.reply_language and not clicked:
            session.set(REPLY_LANGUAGE, result.reply_language)
    except Exception:  # pragma: no cover - best effort
        logger.debug("Remembering target/language failed", exc_info=True)


def _log_classification(request: AssistantRequest, result: UnifiedClassification) -> None:
    """One concise INFO line per real classification — the agent's routing
    decision. Makes "why did it route there?" answerable from the logs. Never raises."""
    try:
        msg = (request.message or "").strip().replace("\n", " ")
        if len(msg) > 80:
            msg = msg[:77] + "..."
        bits = [f"intent={result.intent}"]
        if result.generation_route:
            bits.append(f"route={result.generation_route}")
        if result.generator_type:
            bits.append(f"gen={result.generator_type}")
        if result.target_diagram_type:
            bits.append(f"target={result.target_diagram_type}")
        if result.model_disposition:
            bits.append(f"disp={result.model_disposition}")
        if result.domain_mismatch:
            bits.append("domain_mismatch=True")
        if result.needs_clarification:
            bits.append("clarify=True")
        if result.target_kind:
            bits.append(f"app_target={result.target_kind}:{result.target_description!r}")
        if result.architecture:
            bits.append(f"arch={result.architecture!r}")
        if result.reply_language:
            bits.append(f"lang={result.reply_language}")
        logger.info("[classify] %s | %s", " ".join(bits), msg)
    except Exception:  # pragma: no cover - logging must never break routing
        pass


# The words users type to build the app from the model, and the prompt of the
# "Generate application" button offered when their own request asked to
# generate (suggestions.get_post_spec_suggestions; a plain modeling reply
# offers no generation button, BESSER-PEARL/BESSER#747). gpt-6-luna sent it to the generator menu
# (deterministic, generator_type=None) in 4 of 12 live runs; a rulebook rule
# scoped to "right after a build" also moved the hand-drawn and no-model
# readings of the same words, so the scope is checked here instead.
_GENERATE_BUTTON_PROMPT = "generate the application"


def _generate_button_guard(
    result: UnifiedClassification, request: AssistantRequest, session: Any
) -> UnifiedClassification:
    """Route the post-build button prompt to the Spec-Driven confirmation when
    the agent built this project's class diagram from the user's own request.
    Any other context keeps the classifier's verdict."""
    message = re.sub(r"[\s.!]+$", "", (request.message or "").strip().lower())
    if message != _GENERATE_BUTTON_PROMPT or result.intent != "generation_intent" or result.generation_route == "smart":
        return result
    from utilities.original_request import (
        original_request_for_project,
        request_project_id,
    )

    if not original_request_for_project(session, request_project_id(request)):
        return result
    logger.warning(
        "Generate-button guard: %s/%s -> smart (agent-built model in this project)",
        result.generation_route,
        result.generator_type,
    )
    return result.model_copy(
        update={
            "generation_route": "smart",
            "generator_type": None,
            "model_disposition": "reuse_for_generation",
            # The user's original request rides along separately
            # (generation_handler._original_for_smart_generation).
            "refined_instructions": (result.refined_instructions or "").strip()
            or "Build the application from the current class diagram.",
            "reason": "Generate-button guard: post-build 'generate the application' -> smart",
        }
    )


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def _current_event_id(session: Any) -> str | None:
    """Best-effort event id used as the per-message cache key.

    BAF exposes the current event on ``session.event``; we try a few
    common attribute names and fall back to ``None`` (which disables
    caching — safe, just costs an extra LLM call if multiple callers
    on the same message ask independently).
    """
    event = getattr(session, "event", None)
    if event is None:
        return None
    for attr in ("id", "event_id", "uid"):
        value = getattr(event, attr, None)
        if value:
            return str(value)
    # Fall back to the raw event's id() — stable for the lifetime of
    # the event object, which is exactly one message dispatch.
    try:
        return f"obj:{id(event)}"
    except Exception:
        return None
