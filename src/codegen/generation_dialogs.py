"""Generation requests: the Spec-Driven confirmation and mismatch dialogs (their wording, phrase sets, follow-up detection and the project checks they rely on)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from baf.core.session import Session

from codegen.generator_config import _clear_pending_state
from codegen.smart_generation_handler import build_trigger_smart_generator_payload
from common import pending_dialogs
from common.pending_dialogs import (
    MISMATCH_REGEN_PENDING,
    PENDING_SMART_GEN_INSTRUCTIONS,
    PENDING_SMART_GEN_MODE,
    PENDING_SMART_GEN_ORIGINAL_REQUEST,
    PENDING_SMART_GEN_PROVIDER,
    PENDING_SMART_GEN_REMEMBER_NEWEST,
    PENDING_SMART_GEN_REPLACED_REQUEST,
    PENDING_SMART_GEN_TIMESTAMP,
)
from common.session_keys import (
    LAST_SMART_GEN_AT,
    ORIGINAL_APP_REQUEST,
    ORIGINAL_APP_REQUEST_PROJECT_ID,
    RUNNING_SMART_GEN_PROJECT_ID,
    SMART_GEN_ARMED_PROJECT_ID,
    UNIFIED_CLASSIFICATION,
)
from llm import byok_config
from llm.byok import PROVIDER_NAMES
from prompts import spec_driven as spec_prompts
from protocol.actions import Action
from routing.generation_signals import (
    GENERATOR_PREREQUISITES,
    _active_project_id,
    _smart_gen_project_has_app,
    linked_repo_name,
    repo_holds_app,
)
from routing.guards import generation_route
from routing.unified_classifier import UnifiedClassification
from utilities.model_context import is_diagram_nontrivial
from utilities.original_request import (
    current_target,
    original_request_for_project,
    remember_original_request,
)

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("codegen.generation_handler")


def _classification_to_legacy(cls_obj: UnifiedClassification):
    """Adapt a :class:`UnifiedClassification` to the
    :class:`GenerationClassification` shape the dispatch code below
    expects (attributes ``route / generator_type / refined_instructions /
    provider / reason``). The route is :func:`routing.guards.generation_route`.
    """
    from codegen.smart_generation_handler import GenerationClassification

    return GenerationClassification(
        route=generation_route(cls_obj),
        generator_type=cls_obj.generator_type,
        refined_instructions=cls_obj.refined_instructions,
        provider=cls_obj.provider,
        reason=cls_obj.reason,
    )


def _read_unified_mismatch_info(session: Session) -> tuple[bool, str | None]:
    """Read domain_mismatch / suggested_new_domain from the cached
    unified classification. Returns ``(False, None)`` when the cache is
    empty or the fields are not populated. Never raises.
    """
    cached: UnifiedClassification | None = session.get(UNIFIED_CLASSIFICATION)
    if cached is None:
        return False, None
    is_mismatch = bool(getattr(cached, "domain_mismatch", False))
    suggested = getattr(cached, "suggested_new_domain", None)
    return is_mismatch, suggested


# Stashed smart-gen payloads expire after this long. The confirm handler
# rejects anything older so an abandoned dialog can never trigger a
# BYOK-spending run days later.
_SMART_GEN_STASH_TTL_SECONDS = 30 * 60


def _smart_gen_stash_is_fresh(timestamp: Any) -> bool:
    """True when the stash timestamp exists and is within the TTL.

    Stashes written before the timestamp key existed return False — they
    are by definition of unknown age and must not fire.
    """
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
        return False
    return (time.time() - timestamp) <= _SMART_GEN_STASH_TTL_SECONDS


def _stash_smart_gen(
    session: Session,
    instructions: str,
    provider: str,
    *,
    original_request: str = "",
    mode: str | None = None,
    remember_newest: bool = True,
) -> None:
    """Stash a smart-gen payload with a fresh timestamp (see TTL above).

    Also records the project the run is being armed in. A run can ONLY start
    from a confirmation built on top of this stash, so this is the single
    choke point where the project behind a future run is observable — the
    completion callback (``_handle_smart_generator_result``) arrives as a
    context-free ``frontend_event``; the confirm that emits the run records
    this id for it.
    """
    pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, instructions)
    pending_dialogs.put(session, PENDING_SMART_GEN_PROVIDER, provider)
    pending_dialogs.put(session, PENDING_SMART_GEN_TIMESTAMP, time.time())
    pending_dialogs.put(session, PENDING_SMART_GEN_ORIGINAL_REQUEST, original_request)
    pending_dialogs.put(session, PENDING_SMART_GEN_MODE, mode)
    pending_dialogs.put(session, PENDING_SMART_GEN_REMEMBER_NEWEST, remember_newest)
    session.set(SMART_GEN_ARMED_PROJECT_ID, _active_project_id(session))


# Vocabulary of the matchers below, which read a lowercased message with
# punctuation dropped.
_POLITE_PREFIX = r"(?:(?:can|could) you )?(?:please )?"
_POLITE_SUFFIX = r"(?: now)?(?: please)?"
_APP_OBJECT = r"(?:it|(?:(?:the|my|this|a|an) )?(?:web ?)?(?:app|application|code))"

# A bare "generate the app" command: it names nothing to build, so it is not
# a requirement of the run.
_BARE_GENERATE_RE = re.compile(_POLITE_PREFIX + r"(?:generate|build|create) " + _APP_OBJECT + _POLITE_SUFFIX)

# A content-free follow-up about the previous generation ("regenerate with
# fixes", "try again", "fix the errors"): it re-runs the earlier request and
# names nothing new to build.
# Only the whole app: a single part ("regenerate the backend") names what to rebuild.
_WHOLE_APP = r"(?:(?:web ?)?(?:app|application)|code|project|generation|build|run|result|output)"
_APP_SIDE = r"(?:frontend|front[- ]end|backend|back[- ]end)"
_FOLLOW_UP_OBJECT = (
    rf"(?:{_APP_OBJECT}|that|them|everything|(?:(?:the|my|this|that) )?{_WHOLE_APP}"
    rf"|(?:both )?(?:the )?(?:(?:app|application)'s )?{_APP_SIDE} and (?:the )?{_APP_SIDE})"
)
_FIX_OBJECT = (
    rf"(?:{_APP_OBJECT}|that|them|everything|(?:the |all (?:the )?)?(?:(?:remaining|reported|open|same) )?"
    r"(?:errors?|issues?|problems?|bugs?|blockers?|failures?))"
)
_AGAIN = r"(?:again|once more|one more time)"
_REDO = (
    rf"(?:(?:re-?generate|re-?build|re-?do|re-?run|re-?try)(?: {_FOLLOW_UP_OBJECT})?(?: {_AGAIN})?"
    rf"|(?:try|run|generate|build|do) (?:{_FOLLOW_UP_OBJECT} )?{_AGAIN})"
)
_FIX = rf"fix {_FIX_OBJECT}(?: {_AGAIN})?"
_CONTENT_FREE_FOLLOW_UP_RE = re.compile(
    r"(?:(?:ok|okay|yes|so) )?"
    + _POLITE_PREFIX
    + rf"(?:{_REDO}(?: (?:with|including) (?:the )?fix(?:es)?| and fix {_FIX_OBJECT})?"
    + rf"|{_FIX}(?: and {_REDO})?)"
    + _POLITE_SUFFIX
)
_NO_EARLIER_REQUEST_MESSAGE = (
    "I no longer have your earlier request here, so I can't tell what to generate again. "
    "Please describe again what the application should do."
)


def _normalized_message(message: str) -> str:
    return _norm_prompt(re.sub(r"[,.!?]+", " ", message or ""))


def _original_for_smart_generation(session, user_message, *, replace=False):
    """The user's own request for the run, or None for a content-free
    follow-up with no earlier request to re-run (see :func:`_request_for_run`)."""
    return _request_for_run(session, user_message, replace=replace)[0]


def _request_for_run(session, user_message, *, replace=False) -> tuple[str | None, bool]:
    """``(request, states_nothing_new)``: the user's own request for the run, or
    None for a content-free follow-up with no earlier request to re-run, and
    whether it ends with this message without remembering it (a content-free
    follow-up, or one the verdict says states nothing new).

    The earlier request is the one remembered for the project, else the one the
    editor's last run was started with (unless this message replaces it). A
    content-free follow-up is sent as the newest message but not remembered."""
    project_id = _active_project_id(session)
    previous = original_request_for_project(session, project_id)
    if not previous and not replace:
        last_generation = getattr(_request_context(session), "last_generation", None) or {}
        previous = last_generation.get("request") or ""
    message = (user_message or "").strip()
    normalized = _normalized_message(message)
    generic = _SMART_GEN_CONFIRM_PHRASES | _PLAN_GEN_CONFIRM_PHRASES
    states_nothing_new = getattr(session.get(UNIFIED_CLASSIFICATION), "states_requirements", True) is False
    if not message or normalized in generic or _BARE_GENERATE_RE.fullmatch(normalized):
        return previous, False
    if _CONTENT_FREE_FOLLOW_UP_RE.fullmatch(normalized):
        return (spec_prompts.with_later_request(previous, message), True) if previous else (None, False)
    if previous and not replace and (message == previous or previous.endswith("\n" + message)):
        return previous, False
    if previous and not replace:
        message = spec_prompts.with_later_request(previous, message)
        if states_nothing_new:
            return message, True
    replaced = {
        "request": session.get(ORIGINAL_APP_REQUEST),
        "project": session.get(ORIGINAL_APP_REQUEST_PROJECT_ID),
    }
    remember_original_request(session, message, project_id)
    # Only once remembered: a too-long request opens no card to clear the slot.
    pending_dialogs.put(session, PENDING_SMART_GEN_REPLACED_REQUEST, replaced)
    return message, False


def _pending_smart_gen_project_changed(session):
    armed = session.get(SMART_GEN_ARMED_PROJECT_ID)
    current = _active_project_id(session)
    return bool(armed or current) and armed != current


_SMART_GEN_CONFIRM_PHRASES = {
    "yes",
    "yes please",
    "confirm",
    "confirm it",
    "run it",
    "run it now",
    "please run it",
    "go ahead",
    "proceed",
    "start it",
    "start the generation",
    "generate anyway",
    "generate anyway with my current model",
    "continue with the generation",
    "continue",
    "please continue",
    "yes continue",
    "ok",
    "ok go ahead",
    "sure",
    "sure go ahead",
    "continue please",
}
# Whole-message phrases that EXIT a pending config-collection flow. Bare "no"
# is deliberately absent: mid-config it is usually a field answer ("Docker?"
# -> "no"); classifier decline verdicts cover the novel opt-out phrasings.
_CONFIG_CANCEL_PHRASES = {
    "cancel",
    "cancel it",
    "cancel that",
    "cancel generation",
    "cancel the generation",
    "stop",
    "stop it",
    "abort",
    "quit",
    "never mind",
    "nevermind",
    "forget it",
    "don't generate",
    "do not generate",
}
_SMART_GEN_CANCEL_PHRASES = {
    "no",
    "no thanks",
    "cancel",
    "cancel it",
    "cancel generation",
    "cancel the generation",
    "stop",
    "stop it",
    "abort",
    "never mind",
    "do not run it",
    "don't run it",
}

# Extra whole-message affirmatives accepted ONLY for a plan-paused built-in
# generator (see PLAN_GENERATION_CONFIRM_FLAG). Deliberately NOT merged into
# _SMART_GEN_CONFIRM_PHRASES: a bare "generate" must never auto-confirm a
# smart-gen run (which spends the user's own API key), but it is an
# unambiguous answer to "continue with generating your <artifact>?" for the
# free built-in generators.
_PLAN_GEN_CONFIRM_PHRASES = {
    "generate",
    "generate it",
    "generate now",
    "generate the code",
    "yes generate",
    "yes generate it",
    "do it",
    "go for it",
}


def _smart_gen_confirmation_decision(message: str) -> str | None:
    """Return ``confirm``/``cancel`` only for an unambiguous whole reply."""
    normalized = re.sub(r"[,.!?]+", " ", (message or "").strip().lower())
    normalized = " ".join(normalized.split())
    if normalized in _SMART_GEN_CONFIRM_PHRASES:
        return "confirm"
    if normalized in _SMART_GEN_CANCEL_PHRASES:
        return "cancel"
    return None


# At the three-choice mismatch card only its own "Generate anyway" confirms.
# Normalized spellings of the mismatch quick-action label a user might TYPE
# instead of clicking. Matched only while a mismatch rebuild is stashed.
_MISMATCH_LABEL_ALIASES = {
    "update model + generate",
    "update model and generate",
    "update the model + generate",
    "update the model and generate",
    "update model plus generate",
    "update model generate",
}


_MISMATCH_CONFIRM_PHRASES = {"generate anyway", "generate anyway with my current model"}


_MISMATCH_WHICH_ONE = (
    "Which one should I do: **Update model + generate**, **Generate anyway** with your current model, or **Cancel**?"
)


def _pending_smart_gen_decision(session: Session, message: str) -> str | None:
    """The answer to the open Spec-Driven card: ``confirm``, ``cancel``, None, or
    ``ask`` for a bare yes at the mismatch card, which offers three choices."""
    decision = _smart_gen_confirmation_decision(message)
    if decision == "confirm" and pending_dialogs.get(session, MISMATCH_REGEN_PENDING):
        normalized = " ".join(re.sub(r"[,.!?]+", " ", (message or "").strip().lower()).split())
        if normalized not in _MISMATCH_CONFIRM_PHRASES:
            return "ask"
    return decision


def _plan_pause_exact_decision(message: str) -> str | None:
    """Deterministic whole-message answer to the plan-pause question.

    Exact confirm phrases (the shared smart-gen list plus the plan-only
    extras) return ``confirm``; exact cancel phrases return ``cancel``;
    anything else returns ``None``. This list takes PRECEDENCE over any
    classifier verdict: the classifier stamps short acknowledgments
    like a literal "ok" as ``decline_intent`` (a known short-answer misread
    — see ``decline_body``), and that verdict must never override a
    deterministic affirmative.
    """
    decision = _smart_gen_confirmation_decision(message)
    if decision is not None:
        return decision
    normalized = re.sub(r"[,.!?]+", " ", (message or "").strip().lower())
    normalized = " ".join(normalized.split())
    if normalized in _PLAN_GEN_CONFIRM_PHRASES:
        return "confirm"
    return None


def _norm_prompt(message: str) -> str:
    """Normalize a message for exact-prompt matching (mismatch-regen chain)."""
    return " ".join((message or "").strip().lower().split())


def _iter_models_of_type(context: Any, diagram_type: str):
    """Yield active and snapshot models for one diagram type."""
    seen: set[int] = set()
    if getattr(context, "active_diagram_type", None) == diagram_type:
        active_model = getattr(context, "active_model", None)
        if isinstance(active_model, dict):
            seen.add(id(active_model))
            yield active_model

    snapshot = getattr(context, "project_snapshot", None)
    diagrams = snapshot.get("diagrams") if isinstance(snapshot, dict) else None
    target = diagrams.get(diagram_type) if isinstance(diagrams, dict) else None
    entries = target if isinstance(target, list) else ([target] if target is not None else [])
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = entry.get("model")
        if not isinstance(model, dict) and ("elements" in entry or "pages" in entry or "cols" in entry):
            model = entry
        if isinstance(model, dict) and id(model) not in seen:
            seen.add(id(model))
            yield model


def _project_has_diagram_model(context: Any, diagram_type: str) -> bool:
    if context is None:
        return True
    return any(is_diagram_nontrivial(model, diagram_type) for model in _iter_models_of_type(context, diagram_type))


def _project_has_any_model(context: Any) -> bool:
    """True if any canonical diagram model has meaningful content."""
    if context is None:
        return True
    diagram_types = {dtype for required in GENERATOR_PREREQUISITES.values() for dtype in required}
    snapshot = getattr(context, "project_snapshot", None)
    diagrams = snapshot.get("diagrams") if isinstance(snapshot, dict) else None
    if isinstance(diagrams, dict):
        diagram_types.update(key for key in diagrams if isinstance(key, str))
    active_type = getattr(context, "active_diagram_type", None)
    if isinstance(active_type, str):
        diagram_types.add(active_type)
    return any(_project_has_diagram_model(context, dtype) for dtype in diagram_types)


def _missing_generator_prerequisites(context: Any, generator_type: str) -> list[str]:
    """Return required diagram types that are absent or only seed content."""
    if context is None:
        return []
    return [
        dtype
        for dtype in GENERATOR_PREREQUISITES.get(generator_type, [])
        if not _project_has_diagram_model(context, dtype)
    ]


# Fix/error vocabulary in the USER'S OWN words. Used only to frame the
# confirmation copy honestly (from-scratch wording reads wrong when the user
# just pasted a traceback / asked for a fix). Strong, unambiguous
# fix/error vocabulary only — plus HTTP 4xx/5xx status codes.
#
# NOT matched against the classifier's refined instructions: those are
# machine-written feature prose, and a perfectly ordinary first build ("I want
# a todo app") refines into sentences like "show clear error messages on
# invalid input" or "return 404 for unknown tasks" — both of which match here
# and would flip a from-scratch build to the fix copy.
_FIX_INTENT_RE = re.compile(
    r"\b(?:fix|fixes|fixed|fixing|"
    r"error|errors|traceback|stack\s?trace|exception|"
    r"bug|bugs|broken|crash(?:es|ed|ing)?|"
    r"fails?|failing|failed|"
    r"not\s+working|does(?:n['’]?t| not)\s+work|"
    r"update\s+the\s+code|re-?generate|re-?run)\b"
    r"|\b[45]\d{2}\b",
    re.IGNORECASE,
)


# The verdicts that say the request does not build on what exists. Only
# ``replace_existing`` is the user asking to discard it: ``new_from_scratch`` also
# means "the editor's model is empty", which says nothing about the repo's code.
_STARTING_OVER_DISPOSITIONS = frozenset({"replace_existing", "new_from_scratch"})


def _looks_like_fix_request(
    session: Session,
    user_message: str | None,
    project_id: str | None,
) -> bool:
    """True when the pending smart-gen run edits an app that ALREADY exists
    (a fix / modify) rather than building one from scratch.

    INVARIANT: this can only return True when the project the user is looking
    at right now has an app: its linked GitHub repo holds one, or a smart-gen
    run has SUCCEEDED for ``project_id``. There is no path to the fix copy for
    a project that has never produced an app.

    Without the project gate, a first message in a brand-new project would get
    the fix copy ("I'll update your existing app") because a run in a PREVIOUS
    project of the same session was still within the 30-min window.

    With the project gate necessary, the two signals only choose WHICH
    flavour of fix framing applies:

    * **Fresh run for this project** (within 30 min) — the next smart-gen
      request edits that app in place, mirroring the frontend's incremental
      modify (which reuses the last run as its base), whether or not the
      user used fix words.
    * **Older run for this project** — only fix/error vocabulary in the
      user's OWN message still reads as a fix; anything else gets the
      neutral from-scratch copy.
    """
    # The editor continues from the repo's code, however old the last run is.
    if repo_holds_app(session):
        return True
    if not _smart_gen_project_has_app(session, project_id):
        return False
    if _FIX_INTENT_RE.search(user_message or ""):
        return True
    ts = session.get(LAST_SMART_GEN_AT)
    return isinstance(ts, (int, float)) and not isinstance(ts, bool) and (time.time() - ts) <= 30 * 60


def _asks_to_start_over(session: Session) -> bool:
    """True when the verdict asks to rebuild the generated app from scratch."""
    return getattr(session.get(UNIFIED_CLASSIFICATION), "start_over", False) is True


def _starting_over_on_linked_repo(session: Session) -> str | None:
    """The verdict's starting-over disposition when the linked repo holds an app, else None."""
    disposition = getattr(session.get(UNIFIED_CLASSIFICATION), "model_disposition", None)
    return disposition if disposition in _STARTING_OVER_DISPOSITIONS and repo_holds_app(session) else None


def _build_smart_gen_confirmation(
    session: Session,
    instructions: str,
    provider: str,
    *,
    reason_prefix: str = "",
    user_message: str | None = None,
) -> dict[str, Any]:
    """Stash the smart-gen payload and ask for explicit confirmation.

    The Spec-Driven Agent runs on the USER'S OWN API key, so it must
    never start without an explicit confirmation — with a stored key the
    run would otherwise begin silently. The confirm/cancel phrases
    are handled at the top of :func:`handle_generation_request`.

    The copy is CONTEXT-AWARE: a first build gets from-scratch wording +
    a "Continue" button; a fix / modify of an already-generated app gets
    fix-framing + a "Fix it" button (from-scratch wording reads wrong when
    the user only wants a fix). Both branches keep the
    same confirm token so the confirm gate fires identically, and each says
    which key the run will use (``_key_note``). The fix branch is taken when the
    editor reports it still holds the project's last run (it then edits that
    app, also after a mismatch/rebuild resume). Otherwise it is gated to the
    direct path (no ``reason_prefix``) and, per ``_looks_like_fix_request``, to
    projects that have actually produced an app before.
    """
    provider = provider or "anthropic"
    target = _request_target(session)
    refined = _instructions_naming_target((instructions or "").strip(), target)
    # Resolve the open project BEFORE stashing: _stash_smart_gen records the
    # armed project too, and the fix decision must never read state this very
    # call wrote.
    project_id = _active_project_id(session)
    original, states_nothing_new = _request_for_run(session, user_message)
    if original is None:
        if not reason_prefix:
            _clear_pending_smart_gen(session)
            return {"action": Action.ASSISTANT_MESSAGE, "message": _NO_EARLIER_REQUEST_MESSAGE}
        original = ""
    if reason_prefix:
        # A resume: the request that armed it decided the mode. The user went on
        # with that request (the model was rebuilt for it), so a cancel keeps it.
        starting_over, mode = None, pending_dialogs.get(session, PENDING_SMART_GEN_MODE)
        pending_dialogs.put(session, PENDING_SMART_GEN_REPLACED_REQUEST, None)
    else:
        starting_over = _starting_over_on_linked_repo(session)
        mode = "generate" if starting_over == "replace_existing" or _asks_to_start_over(session) else None
    replaces_repo_app = mode == "generate" and repo_holds_app(session)
    rebuilds_app = mode == "generate" and not replaces_repo_app and _editor_edits_last_result(session)
    _stash_smart_gen(
        session, refined, provider, original_request=original, mode=mode, remember_newest=not states_nothing_new
    )

    # Without the previous result the run is not an update of the existing app.
    result_expired = _run_starts_from_the_model(session)
    prefix = f"{reason_prefix}\n\n" if reason_prefix else ""
    if result_expired:
        sources = "your model and your original request" if original else "your model"
        prefix += (
            f"Your previous result is no longer available, so I'll build the application again from {sources}.\n\n"
        )

    is_fix = (
        (not starting_over)
        and (not mode)
        and (not result_expired)
        and (
            _editor_edits_last_result(session)
            or (not reason_prefix and _looks_like_fix_request(session, user_message, project_id))
        )
    )

    # The instructions are NOT echoed back to the user: showing the LLM's
    # refined instructions read as fabricated requirements the user never
    # wrote. The run still uses the stashed ``refined`` instructions above.
    # "set up your own API key" is a clickable markdown link
    # (``[...](wme:add-key)``) that the frontend markdown renderer intercepts
    # to open the BYOK key dialog (see markdown-renderer.tsx — it dispatches
    # ``wme:specdriven-open-byok``); it never navigates anywhere.
    if replaces_repo_app:
        message = (
            f"{prefix}I'll rebuild the app from scratch instead of changing the code in "
            f"**{linked_repo_name(session)}**. Pushing the result will replace that code. "
            f"{_key_note(session, short=True)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Rebuild"
    elif rebuilds_app:
        message = (
            f"{prefix}I'll rebuild the app from scratch instead of updating it. Changes made to "
            f"it in earlier runs will be dropped. {_key_note(session, short=True)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Rebuild"
    elif is_fix:
        message = (
            f"{prefix}I'll update your existing app to make that change. "
            f"{_key_note(session, short=True)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Fix it"
    elif target.get("kind") == "other" and target.get("description"):
        message = (
            f"{prefix}I'll build a **{target['description']}** from your "
            f"designed specs. BESSER has no built-in generator for it, so the "
            f"AI writes the code; our build server can't compile it, so it "
            f"isn't test-run before you get it.{_architecture_note(target)}\n\n"
            f"{_key_note(session, short=False)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Continue"
    else:
        message = (
            f"{prefix}BESSER will generate your application from the "
            f"designed specs using its built-in generators. If some of your "
            f"requirements are not supported by these generators, BESSER can "
            f"use an LLM to handle them.{_architecture_note(target)}\n\n"
            f"{_key_note(session, short=False)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Continue"

    return {
        "action": Action.ASSISTANT_MESSAGE,
        "message": message,
        # No Cancel action — the proposition offers
        # only Run; the user can simply not click it (or type another request)
        # to not proceed. The confirm PROMPT is identical in both branches so
        # the existing confirm gate (``_SMART_GEN_CONFIRM_PHRASES``) fires the
        # same way whether the button says "Continue" or "Fix it".
        "suggestedActions": [
            {
                "label": confirm_label,
                "prompt": "continue with the generation",
            },
        ],
    }


def _request_target(session: Session) -> dict[str, Any]:
    """The target of the request being handled (see ``current_target``)."""
    from protocol.adapters import parse_assistant_request

    try:
        return current_target(session, parse_assistant_request(session)) or {}
    except Exception:  # pragma: no cover — copy must never crash
        logger.debug("Could not resolve the request target", exc_info=True)
        return {}


def _request_context(session: Session):
    """The workspace context of the request being handled, or None."""
    from protocol.adapters import parse_assistant_request

    try:
        return parse_assistant_request(session).context
    except Exception:  # pragma: no cover — an unreadable request has no context
        logger.debug("Could not read the request context", exc_info=True)
        return None


def _previous_result_gone(session: Session) -> bool:
    """True when the editor says its last run's result has expired and no
    linked repo holds the app: the run builds the app again."""
    last_generation = getattr(_request_context(session), "last_generation", None) or {}
    return last_generation.get("expired") is True and not repo_holds_app(session)


def _editor_edits_last_result(session: Session) -> bool:
    """True when the editor still holds the project's last run: without an
    explicit mode it edits that app instead of rebuilding it."""
    last_generation = getattr(_request_context(session), "last_generation", None) or {}
    return last_generation.get("editable") is True


def _run_starts_from_the_model(session: Session) -> bool:
    """True when the run has no earlier code to build on: the previous result
    is gone and no repo is linked (the editor may continue from a linked repo
    whose code it has not reported)."""
    return _previous_result_gone(session) and not linked_repo_name(session)


def _run_plan(session: Session) -> tuple[str | None, str | None]:
    """The primary model kind and the BESSER generator of the run, where facts
    settle them; None leaves the choice to BESSER.

    The run is driven by the class diagram when the project has one. BESSER's
    web-app generator is named only for a web-app target (stated or remembered)
    with no architecture asked for, in a project holding the class and GUI
    models it needs: BESSER then skips its own generator choice.
    """
    context = _request_context(session)
    if context is None or not _project_has_diagram_model(context, "ClassDiagram"):
        return None, None
    target = _request_target(session)
    web_app = (
        target.get("kind") == "web_app"
        and not target.get("architecture")
        and not _missing_generator_prerequisites(context, "web_app")
    )
    return "class", "generate_web_app" if web_app else None


# A model value that is not shown: markup, a URL, or what looks like a key.
_HIDDEN_MODEL_RE = re.compile(r"[`\s]|://|^(?:sk|rk|gsk|xai|hf)[-_]|^AIza", re.IGNORECASE)
_MAX_SHOWN_MODEL_CHARS = 80


def _shown_model(model: str | None) -> str:
    """`` (`model`)`` for a model id, empty for anything else."""
    if not model or len(model) > _MAX_SHOWN_MODEL_CHARS or _HIDDEN_MODEL_RE.search(model):
        return ""
    return f" (`{model}`)"


def _generation_key(session: Session) -> dict[str, Any]:
    """What the run will use: the editor's ``generationKey``, else the key
    armed on this socket, else the free tier."""
    key = getattr(_request_context(session), "generation_key", None)
    if key:
        return key
    cfg = byok_config.get_current()
    if cfg is None:
        return {"tier": "free"}
    # An endpoint of its own (a gateway or a local server) is not the vendor.
    return {"tier": "own", "provider": None if cfg.base_url else cfg.provider, "model": cfg.model}


# Names of the local engines a server may run on (the backend's ``local_engine.provider``).
_LOCAL_ENGINE_NAMES = {"claude-code": "Claude Code (your installed CLI)"}
_SHOWN_LABEL_RE = re.compile(r"^[\w .,()'-]{1,60}$")


def _local_engine_name(key: dict[str, Any]) -> str:
    """The engine's name: a known provider's, else the editor's label when it is plain text."""
    known = _LOCAL_ENGINE_NAMES.get(key.get("provider") or "")
    if known:
        return known
    label = key.get("label") or ""
    return label if _SHOWN_LABEL_RE.match(label) else "your installed AI tool"


def _key_note(session: Session, *, short: bool) -> str:
    """The confirmation's sentence about the key the run will use."""
    key = _generation_key(session)
    if key["tier"] == "local":
        sentence = f"It will run on {_local_engine_name(key)} on this computer"
        if short:
            return f"{sentence}."
        return f"{sentence}, with your own account and its usage limits; no API key is needed."
    if key["tier"] == "own":
        name = PROVIDER_NAMES.get(key.get("provider") or "", "API")
        return f"It will use your own {name} key{_shown_model(key.get('model'))}."
    if key["tier"] == "none":
        return "You need an API key to generate: [set up your own API key](wme:add-key) first."
    if short:
        return "It uses the free model by default — [set up your own API key](wme:add-key) for higher quality."
    return (
        "BESSER includes a free model by default, so you can generate at no cost. "
        "For higher-quality results, you can [set up your own API key](wme:add-key) "
        "and use a stronger provider or model."
    )


def _architecture_note(target: dict[str, Any]) -> str:
    architecture = target.get("architecture")
    return f" It will follow the **{architecture}** architecture you asked for." if architecture else ""


def _instructions_naming_target(instructions: str, target: dict[str, Any]) -> str:
    """Make sure the run's instructions name a non-web target and a requested
    architecture, whatever the classifier's summary kept."""
    lines = []
    description = target.get("description")
    if target.get("kind") == "other" and description and description.lower() not in instructions.lower():
        lines.append(f"Target: {description} (not a web app).")
    architecture = target.get("architecture")
    if architecture and architecture.lower() not in instructions.lower():
        lines.append(f"Architecture: {architecture}.")
    return "\n".join(lines + [instructions]).strip() if lines else instructions


def _build_mismatch_confirmation(
    session: Session,
    classification,
    suggested: str,
    *,
    user_message: str | None = None,
) -> dict[str, Any]:
    """Stash the smart-gen instructions and ask the user how to proceed.

    Triggered when the user's request describes a different domain than
    their existing class diagram. The user picks one of three quick
    actions and the agent reroutes accordingly:

    * "Update model + generate" → the create choke point in
      execution.model_operations picks up the stashed
      instructions and runs smart-gen after the new model is built.
    * "Generate anyway"         → :func:`handle_pending_smart_gen_confirmation`
      runs the stash against the current model.
    * "Cancel"                  → clears all stashed state and stops.
    """
    refined = (classification.refined_instructions or "").strip()
    provider = classification.provider or "anthropic"
    rebuild_prompt = f"create a class diagram for {suggested}"
    original = _original_for_smart_generation(session, user_message, replace=True)
    if original is None:
        _clear_pending_smart_gen(session)
        return {"action": Action.ASSISTANT_MESSAGE, "message": _NO_EARLIER_REQUEST_MESSAGE}
    mode = "generate" if _asks_to_start_over(session) else None
    _stash_smart_gen(session, refined, provider, original_request=original, mode=mode)
    # "Generate anyway" fires the run at once: this card is a rebuild's only confirmation.
    dropped = ""
    if mode and repo_holds_app(session):
        dropped = f" Pushing the result will replace the code in **{linked_repo_name(session)}**."
    elif mode and _editor_edits_last_result(session):
        dropped = " Changes made to the app in earlier runs will be dropped."
    # Arm the one-shot resume with the EXACT rebuild prompt the button sends.
    # The guard below and the create choke point
    # (execution.model_operations.execute_model_operation) only keep the stash
    # / fire the resume when the incoming message equals this prompt — so a
    # DIFFERENT create typed right after a mismatch abandons normally instead
    # of spuriously resuming the old domain's smart-gen.
    pending_dialogs.put(session, MISMATCH_REGEN_PENDING, rebuild_prompt)

    return {
        "action": Action.ASSISTANT_MESSAGE,
        "message": (
            f"Your existing class diagram doesn't match **{suggested}**. "
            f"Pick one:\n\n"
            f"• **Update model + generate** — I'll redesign the class "
            f"diagram for {suggested} first, then run the Spec-Driven "
            f"Generator. Your current classes will be replaced.\n"
            f"• **Generate anyway** — keep your current model; the "
            f"generator will produce {suggested} code, but your diagram "
            f"won't match the generated code.{dropped}\n"
            f"• **Cancel** — do nothing; you can edit the model yourself "
            f"first."
        ),
        "suggestedActions": [
            {
                "label": "Update model + generate",
                # Route this to a pure CREATE (not the smart/generation route,
                # which would re-run this very mismatch check and loop). The
                # create rebuilds the new domain model; because this exact prompt
                # was stashed in MISMATCH_REGEN_PENDING above, the create choke
                # point recognizes it and resumes the stashed smart-gen right
                # after the rebuild, so "+ generate" actually runs.
                "prompt": rebuild_prompt,
            },
            {
                "label": "Generate anyway",
                "prompt": "generate anyway with my current model",
            },
            {
                "label": "Cancel",
                "prompt": "cancel the generation",
            },
        ],
    }


def _clear_pending_smart_gen(session: Session) -> None:
    """Clear stashed smart-gen instructions and the mismatch-regen marker.

    Called after the user resolves a mismatch confirmation (via Generate
    Anyway, Cancel, or after a chained mismatch-regen run completes)
    so a stale stash doesn't leak into a future unrelated request.
    A run the user did not go ahead with goes through
    :func:`_drop_pending_smart_gen`, which also puts back the request it replaced.
    """
    pending_dialogs.clear(
        session,
        PENDING_SMART_GEN_INSTRUCTIONS,
        PENDING_SMART_GEN_PROVIDER,
        PENDING_SMART_GEN_TIMESTAMP,
        PENDING_SMART_GEN_ORIGINAL_REQUEST,
        PENDING_SMART_GEN_MODE,
        PENDING_SMART_GEN_REMEMBER_NEWEST,
        PENDING_SMART_GEN_REPLACED_REQUEST,
        MISMATCH_REGEN_PENDING,
    )


def _drop_pending_smart_gen(session: Session) -> None:
    """Clear a run the user did not go ahead with (cancelled, declined, expired,
    or armed in another project) and put back the request its card replaced."""
    replaced = pending_dialogs.get(session, PENDING_SMART_GEN_REPLACED_REQUEST)
    if isinstance(replaced, dict):
        remember_original_request(session, replaced.get("request") or "", replaced.get("project"))
    _clear_pending_smart_gen(session)


def _abandons_prepared_run(session: Session, message: str | None) -> bool:
    """True when the verdict calls the message a new request, other than an
    off-topic interjection or the mismatch card's "Update model + generate"
    (its rebuild prompt or typed label), which keep the prepared run."""
    verdict = session.get(UNIFIED_CLASSIFICATION)
    if (
        getattr(verdict, "pending_flow_action", None) != "new_request"
        or getattr(verdict, "intent", None) == "out_of_scope_intent"
    ):
        return False
    rebuild_prompt = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    if not (isinstance(rebuild_prompt, str) and rebuild_prompt.strip()):
        return True
    normalized = _norm_prompt(message or "")
    return normalized != _norm_prompt(rebuild_prompt) and normalized not in _MISMATCH_LABEL_ALIASES


def _answer_pending_smart_gen(session: Session, message: str | None) -> Any:
    """Answer the open Spec-Driven card: a reply text, the run's trigger payload,
    or None when the message is neither a yes nor a no to it."""
    decision = _pending_smart_gen_decision(session, (message or "").strip().lower())
    if decision == "ask":
        return _MISMATCH_WHICH_ONE

    if decision is None:
        # The classifier may cancel on the user's behalf ("rather not") but
        # NEVER confirm: a run spends the user's API key, so confirmation comes
        # from the exact-phrase list (or the button) only.
        _uc = session.get(UNIFIED_CLASSIFICATION)
        if (
            getattr(_uc, "pending_flow_action", None) == "answer"
            and getattr(_uc, "pending_flow_answer", None) == "cancel"
        ):
            decision = "cancel"

    if decision == "cancel":
        _drop_pending_smart_gen(session)
        _clear_pending_state(session)
        return "Cancelled. Your model is unchanged."

    if decision != "confirm":
        return None

    # The only place a trigger_smart_generator payload is built: every other
    # path stashes the run and asks first.
    from codegen.smart_generation_handler import GenerationClassification

    stashed_instructions = pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) or ""
    stashed_provider = pending_dialogs.get(session, PENDING_SMART_GEN_PROVIDER) or "anthropic"
    stashed_ts = pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)
    stashed_original = pending_dialogs.get(session, PENDING_SMART_GEN_ORIGINAL_REQUEST) or ""
    stashed_mode = pending_dialogs.get(session, PENDING_SMART_GEN_MODE)
    stashed_remember_newest = pending_dialogs.get(session, PENDING_SMART_GEN_REMEMBER_NEWEST) is not False
    if _pending_smart_gen_project_changed(session):
        _drop_pending_smart_gen(session)
        _clear_pending_state(session)
        return "The open project changed. Please prepare generation for this project again."
    if not _smart_gen_stash_is_fresh(stashed_ts):
        # A stash older than the TTL may belong to a dialog the user no longer means.
        _drop_pending_smart_gen(session)
        _clear_pending_state(session)
        return "That generation request expired — please ask again and I'll prepare a fresh run."
    _clear_pending_smart_gen(session)
    if not stashed_instructions.strip():
        return None
    session.set(RUNNING_SMART_GEN_PROJECT_ID, session.get(SMART_GEN_ARMED_PROJECT_ID))
    primary_kind, target_generator = _run_plan(session)
    return build_trigger_smart_generator_payload(
        GenerationClassification(
            route="smart",
            refined_instructions=stashed_instructions,
            provider=stashed_provider,
            reason="user confirmed the run",
        ),
        original_request=stashed_original,
        mode=stashed_mode,
        previous_result_gone=_run_starts_from_the_model(session),
        remember_newest=stashed_remember_newest,
        primary_kind=primary_kind,
        target_generator=target_generator,
    )
