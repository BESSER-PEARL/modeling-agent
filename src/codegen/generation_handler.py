import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple  # noqa: F401

from baf.core.session import Session

from diagram_handlers.types.gui_sign_in import LOGIN_TYPE
from codegen.smart_generation_handler import (
    build_trigger_smart_generator_payload,
)
from llm import byok_config
from llm.byok import PROVIDER_NAMES
from prompts import spec_driven as spec_prompts
from protocol.types import AssistantRequest
from utilities.model_context import is_diagram_nontrivial
from utilities.original_request import (
    clear_original_request, current_target, original_request_for_project,
    remember_original_request, stated_target,
)
from common.session_keys import (
    ORIGINAL_APP_REQUEST,
    ORIGINAL_APP_REQUEST_PROJECT_ID,
    LAST_SMART_GEN_AT,
    LAST_SMART_GEN_PROJECT_ID,
    LAST_SMART_GEN_SUMMARY,
    RUNNING_SMART_GEN_PROJECT_ID,
    SMART_GEN_ARMED_PROJECT_ID,
    UNIFIED_CLASSIFICATION,
)
from common import pending_dialogs
from common.flow_answers import is_bare_yes
from common.pending_dialogs import (
    CONFIG_PROMPT_ATTEMPTS,
    MISMATCH_REGEN_PENDING,
    PENDING_GENERATOR_CONFIG,
    PENDING_GENERATOR_TYPE,
    PENDING_SMART_GEN_INSTRUCTIONS,
    PENDING_SMART_GEN_MODE,
    PENDING_SMART_GEN_UPDATES_APP,
    PENDING_SMART_GEN_ORIGINAL_REQUEST,
    PENDING_SMART_GEN_PROVIDER,
    PENDING_SMART_GEN_REMEMBER_NEWEST,
    PENDING_SMART_GEN_REPLACED_REQUEST,
    PENDING_SMART_GEN_TIMESTAMP,
    PLAN_GENERATION_CONFIRM_FLAG,
)
from conversation.reply_copy import OUT_OF_SCOPE_REDIRECT, SPEC_DRIVEN_NAME
from routing.generation_signals import (
    EXPORT_FORMATS,
    GENERATOR_PREREQUISITES,
    _active_project_id,
    _extract_github_reference,
    _smart_gen_project_has_app,
    linked_repo_name,
    linked_repo_recap,
    repo_holds_app,
)
from conversation.session_helpers import reply_message, reply_payload
from routing.guards import generation_route
from routing.unified_classifier import (
    UnifiedClassification,
    classify_message as _unified_classify_message,
)
from protocol.actions import Action

from llm.provider import get_provider as _get_llm_provider


def _classification_to_legacy(cls_obj: UnifiedClassification):
    """Adapt a :class:`UnifiedClassification` to the
    :class:`GenerationClassification` shape the dispatch code below
    expects (attributes ``route / generator_type / refined_instructions /
    reason``). The route is :func:`routing.guards.generation_route`.
    """
    from codegen.smart_generation_handler import GenerationClassification
    return GenerationClassification(
        route=generation_route(cls_obj),
        generator_type=cls_obj.generator_type,
        refined_instructions=cls_obj.refined_instructions,
        reason=cls_obj.reason,
    )


def _read_unified_mismatch_info(session: Session) -> Tuple[bool, Optional[str]]:
    """Read domain_mismatch / suggested_new_domain from the cached
    unified classification. Returns ``(False, None)`` when the cache is
    empty or the fields are not populated. Never raises.
    """
    cached: Optional[UnifiedClassification] = session.get(UNIFIED_CLASSIFICATION)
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
    session: Session, instructions: str, provider: str, *, original_request: str = "", mode: Optional[str] = None,
    remember_newest: bool = True, updates_app: bool = False,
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
    pending_dialogs.put(session, PENDING_SMART_GEN_UPDATES_APP, updates_app)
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
    r"(?:(?:ok|okay|yes|so) )?" + _POLITE_PREFIX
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


def _request_for_run(session, user_message, *, replace=False) -> Tuple[Optional[str], bool]:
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
    if not message or normalized in generic or is_bare_yes(message) or _BARE_GENERATE_RE.fullmatch(normalized):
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
        "request": session.get(ORIGINAL_APP_REQUEST), "project": session.get(ORIGINAL_APP_REQUEST_PROJECT_ID),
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
    "yes", "yes please", "confirm", "confirm it", "run it", "run it now",
    "please run it", "go ahead", "proceed", "start it", "start the generation",
    "generate anyway", "generate anyway with my current model",
    "continue with the generation",
    "continue", "please continue", "yes continue", "ok", "ok go ahead",
    "sure", "sure go ahead", "continue please",
}
# Whole-message phrases that EXIT a pending config-collection flow. Bare "no"
# is deliberately absent: mid-config it is usually a field answer ("Docker?"
# -> "no"); classifier decline verdicts cover the novel opt-out phrasings.
_CONFIG_CANCEL_PHRASES = {
    "cancel", "cancel it", "cancel that", "cancel generation",
    "cancel the generation", "stop", "stop it", "abort", "quit",
    "never mind", "nevermind", "forget it", "don't generate",
    "do not generate",
}
_SMART_GEN_CANCEL_PHRASES = {
    "no", "no thanks", "cancel", "cancel it", "cancel generation",
    "cancel the generation", "stop", "stop it", "abort", "never mind",
    "do not run it", "don't run it",
}

# Extra whole-message affirmatives accepted ONLY for a plan-paused built-in
# generator (see PLAN_GENERATION_CONFIRM_FLAG). Deliberately NOT merged into
# _SMART_GEN_CONFIRM_PHRASES: a bare "generate" must never auto-confirm a
# smart-gen run (which spends the user's own API key), but it is an
# unambiguous answer to "continue with generating your <artifact>?" for the
# free built-in generators.
_PLAN_GEN_CONFIRM_PHRASES = {
    "generate", "generate it", "generate now", "generate the code",
    "yes generate", "yes generate it", "do it", "go for it",
}


def _smart_gen_confirmation_decision(message: str) -> Optional[str]:
    """Return ``confirm``/``cancel`` only for an unambiguous whole reply."""
    normalized = re.sub(r"[,.!?]+", " ", (message or "").strip().lower())
    normalized = " ".join(normalized.split())
    if normalized in _SMART_GEN_CONFIRM_PHRASES or is_bare_yes(normalized):
        return "confirm"
    if normalized in _SMART_GEN_CANCEL_PHRASES:
        return "cancel"
    return None


# At the three-choice mismatch card only its own "Generate anyway" confirms.
_MISMATCH_CONFIRM_PHRASES = {"generate anyway", "generate anyway with my current model"}
_MISMATCH_WHICH_ONE = (
    "Which one should I do: **Update model + generate**, **Generate anyway** "
    "with your current model, or **Cancel**?"
)


def _pending_smart_gen_decision(session: Session, message: str) -> Optional[str]:
    """The answer to the open Spec-Driven card: ``confirm``, ``cancel``, None, or
    ``ask`` for a bare yes at the mismatch card, which offers three choices."""
    decision = _smart_gen_confirmation_decision(message)
    if decision == "confirm" and pending_dialogs.get(session, MISMATCH_REGEN_PENDING):
        normalized = " ".join(re.sub(r"[,.!?]+", " ", (message or "").strip().lower()).split())
        if normalized not in _MISMATCH_CONFIRM_PHRASES:
            return "ask"
    return decision


def _plan_pause_exact_decision(message: str) -> Optional[str]:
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
    entries = (
        target
        if isinstance(target, list)
        else ([target] if target is not None else [])
    )
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = entry.get("model")
        if not isinstance(model, dict) and (
            "elements" in entry or "pages" in entry or "cols" in entry
        ):
            model = entry
        if isinstance(model, dict) and id(model) not in seen:
            seen.add(id(model))
            yield model


def _project_has_diagram_model(context: Any, diagram_type: str) -> bool:
    if context is None:
        return True
    return any(
        is_diagram_nontrivial(model, diagram_type)
        for model in _iter_models_of_type(context, diagram_type)
    )


def _project_has_any_model(context: Any) -> bool:
    """True if any canonical diagram model has meaningful content."""
    if context is None:
        return True
    diagram_types = {
        dtype
        for required in GENERATOR_PREREQUISITES.values()
        for dtype in required
    }
    snapshot = getattr(context, "project_snapshot", None)
    diagrams = snapshot.get("diagrams") if isinstance(snapshot, dict) else None
    if isinstance(diagrams, dict):
        diagram_types.update(key for key in diagrams if isinstance(key, str))
    active_type = getattr(context, "active_diagram_type", None)
    if isinstance(active_type, str):
        diagram_types.add(active_type)
    return any(_project_has_diagram_model(context, dtype) for dtype in diagram_types)


def _missing_generator_prerequisites(context: Any, generator_type: str) -> List[str]:
    """Return required diagram types that are absent or only seed content."""
    if context is None:
        return []
    return [
        dtype
        for dtype in GENERATOR_PREREQUISITES.get(generator_type, [])
        if not _project_has_diagram_model(context, dtype)
    ]


def _agent_diagram_not_open(context: Any) -> bool:
    """Whether the editor would generate the agent from something else than an
    agent diagram with content: it sends the diagram that is open."""
    if context is None or getattr(context, "generates_stored_agent", False):
        return False
    return getattr(context, "active_diagram_type", None) != "AgentDiagram" or not is_diagram_nontrivial(
        getattr(context, "active_model", None), "AgentDiagram",
    )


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
    user_message: Optional[str],
    project_id: Optional[str],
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
    return (
        isinstance(ts, (int, float))
        and not isinstance(ts, bool)
        and (time.time() - ts) <= 30 * 60
    )


def _updates_the_app(
    session: Session, user_message: Optional[str], project_id: Optional[str], *, resumed: bool = False,
) -> bool:
    """True when a run that does not start over edits the project's existing app."""
    return not _run_starts_from_the_model(session) and (
        _editor_edits_last_result(session)
        or (not resumed and _looks_like_fix_request(session, user_message, project_id))
    )


def _asks_to_start_over(session: Session) -> bool:
    """True when the verdict asks to rebuild the generated app from scratch."""
    return getattr(session.get(UNIFIED_CLASSIFICATION), "start_over", False) is True


def _starting_over_on_linked_repo(session: Session) -> Optional[str]:
    """The verdict's starting-over disposition when the linked repo holds an app, else None."""
    disposition = getattr(session.get(UNIFIED_CLASSIFICATION), "model_disposition", None)
    return disposition if disposition in _STARTING_OVER_DISPOSITIONS and repo_holds_app(session) else None


def _build_smart_gen_confirmation(
    session: Session,
    instructions: str,
    provider: str,
    *,
    reason_prefix: str = "",
    user_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Stash the smart-gen payload and ask for explicit confirmation.

    The Spec-Driven Agent runs on the USER'S OWN API key, so it must
    never start without an explicit confirmation — with a stored key the
    run would otherwise begin silently. The confirm/cancel phrases
    are handled at the top of :func:`handle_generation_request`.

    The copy is CONTEXT-AWARE: a first build gets from-scratch wording +
    a "Continue" button; a fix / modify of an already-generated app gets
    fix-framing + an "Update the app" button (from-scratch wording reads wrong when
    the user only wants a fix). Both branches keep the
    same confirm token so the confirm gate fires identically, and each says
    which key the run will use (``_key_note``). The fix branch is taken when the
    editor reports it still holds the project's last run (it then edits that
    app, also after a mismatch/rebuild resume). Otherwise it is gated to the
    direct path (no ``reason_prefix``) and, per ``_looks_like_fix_request``, to
    projects that have actually produced an app before.
    """
    provider = provider or "anthropic"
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
        # A resume: the request that armed it decided the mode and whether it is an update. The user went on
        # with that request (the model was rebuilt for it), so a cancel keeps it.
        starting_over, mode = None, pending_dialogs.get(session, PENDING_SMART_GEN_MODE)
        pending_dialogs.put(session, PENDING_SMART_GEN_REPLACED_REQUEST, None)
    else:
        starting_over = _starting_over_on_linked_repo(session)
        mode = "generate" if starting_over == "replace_existing" or _asks_to_start_over(session) else None
    replaces_repo_app = mode == "generate" and repo_holds_app(session)
    rebuilds_app = mode == "generate" and not replaces_repo_app and _editor_edits_last_result(session)
    # Without the previous result the run is not an update of the existing app.
    result_expired = _run_starts_from_the_model(session)
    prefix = f"{reason_prefix}\n\n" if reason_prefix else ""
    if result_expired:
        sources = "your model and your original request" if original else "your model"
        prefix += (
            f"Your previous result is no longer available, so I'll build the application again "
            f"from {sources}.\n\n"
        )

    decided = pending_dialogs.get(session, PENDING_SMART_GEN_UPDATES_APP) if reason_prefix else None
    is_fix = (not starting_over) and (not mode) and decided is not False and _updates_the_app(
        session, user_message, project_id, resumed=bool(reason_prefix))
    product, architecture_note, refined = _agreed_target(
        session, instructions, updates_app=is_fix, resumed=bool(reason_prefix))
    _stash_smart_gen(session, refined, provider, original_request=original, mode=mode,
                     remember_newest=not states_nothing_new, updates_app=is_fix)

    # The instructions are NOT echoed back to the user: showing the LLM's
    # refined instructions read as fabricated requirements the user never
    # wrote. The run still uses the stashed ``refined`` instructions above.
    # "set up your own API key" is a clickable markdown link
    # (``[...](wme:add-key)``) that the frontend markdown renderer intercepts
    # to open the BYOK key dialog (see markdown-renderer.tsx — it dispatches
    # ``wme:specdriven-open-byok``); it never navigates anywhere.
    if replaces_repo_app:
        message = (
            f"{prefix}I'll rebuild {product or 'the app'} from scratch instead of changing the code in "
            f"**{linked_repo_name(session)}**. Pushing the result will replace that code.{architecture_note} "
            f"{_key_note(session, short=True)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Rebuild"
    elif rebuilds_app:
        message = (
            f"{prefix}I'll rebuild {product or 'the app'} from scratch instead of updating it. Changes made to "
            f"it in earlier runs will be dropped.{architecture_note} {_key_note(session, short=True)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Rebuild"
    elif is_fix:
        message = (
            f"{prefix}I'll update your existing app to make that change. "
            f"{_key_note(session, short=True)}\n\n"
            f"Do you want to continue?"
        )
        confirm_label = "Update the app"
    else:
        message = (
            f"{prefix}BESSER will build {product or 'your application'} from the designed specs. It starts "
            f"from one of its own generators where one fits, and an AI model writes the rest. The result says what "
            f"was checked and what was not.{architecture_note}\n\n"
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
        # same way whether the button says "Continue" or "Update the app".
        "suggestedActions": [
            {
                "label": confirm_label,
                "prompt": "continue with the generation",
            },
        ],
    }


def _request_target(session: Session) -> Dict[str, Any]:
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


def _primary_kind(session: Session) -> Optional[str]:
    """The model that drives the run: the class diagram when the project has
    one, else None. BESSER chooses the generator itself: it reads which stack
    the user asked for, which no fact known here settles."""
    context = _request_context(session)
    return "class" if context is not None and _project_has_diagram_model(context, "ClassDiagram") else None


# A model value that is not shown: markup, a URL, or what looks like a key.
_HIDDEN_MODEL_RE = re.compile(r"[`\s]|://|^(?:sk|rk|gsk|xai|hf)[-_]|^AIza", re.IGNORECASE)
_MAX_SHOWN_MODEL_CHARS = 80


def _shown_model(model: Optional[str]) -> str:
    """`` (`model`)`` for a model id, empty for anything else."""
    if not model or len(model) > _MAX_SHOWN_MODEL_CHARS or _HIDDEN_MODEL_RE.search(model):
        return ""
    return f" (`{model}`)"


def _generation_key(session: Session) -> Dict[str, Any]:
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


# The providers a run's trigger may suggest; the editor's stored key wins over it.
_SUGGESTED_PROVIDERS = ("anthropic", "openai")


def _suggested_provider(session: Session) -> str:
    """The provider the run's trigger suggests: the user's own key's when the
    run takes it, else anthropic. Read from the session, never from the
    classifier's verdict."""
    key = _generation_key(session)
    provider = key.get("provider") if key.get("tier") == "own" else None
    return provider if provider in _SUGGESTED_PROVIDERS else "anthropic"


def _key_note(session: Session, *, short: bool) -> str:
    """The confirmation's sentence about the key the run will use."""
    key = _generation_key(session)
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


_NOT_WEB = " (not a web app)"


def _agreed_target(
    session: Session, instructions: str, *, updates_app: bool, resumed: bool = False,
) -> Tuple[str, str, str]:
    """The card's words for what will be built ("" when no target is described),
    its sentence on the architecture, and the run's instructions with a line for
    each. Made together, so that BESSER is told whatever the card promises.

    An update sends only what this message states: the app keeps what it was
    built as, whatever was remembered since. A *resumed* run keeps the lines its
    instructions begin with: the click that resumes it may read as another target.
    """
    target = (stated_target(session) if updates_app else _request_target(session)) or {}
    instructions = (instructions or "").strip()
    told = {"Target": target.get("description"), "Architecture": target.get("architecture")}
    if told["Target"] and target.get("kind") == "other":
        told["Target"] += _NOT_WEB
    decided = dict(line.removesuffix(".").split(": ", 1) for line in instructions.splitlines()[:2]
                   if resumed and line.startswith(("Target: ", "Architecture: ")))
    # Whole lines only: a summary can hold the same words for something else ("the supplier's REST API").
    lines = [line for label, words in told.items() if words and label not in decided
             and (line := f"{label}: {words}.") not in instructions.splitlines()]
    told.update(decided)
    product = f"your **{told['Target'].removesuffix(_NOT_WEB)}**" if told["Target"] else ""
    architecture_note = (
        f" It will follow the **{told['Architecture']}** architecture you asked for." if told["Architecture"] else "")
    return product, architecture_note, "\n".join([*lines, instructions]).strip()


def _build_mismatch_confirmation(
    session: Session, classification, suggested: str, *, user_message: Optional[str] = None,
) -> Dict[str, Any]:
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
    provider = _suggested_provider(session)
    rebuild_prompt = f"create a class diagram for {suggested}"
    original = _original_for_smart_generation(session, user_message, replace=True)
    if original is None:
        _clear_pending_smart_gen(session)
        return {"action": Action.ASSISTANT_MESSAGE, "message": _NO_EARLIER_REQUEST_MESSAGE}
    mode = "generate" if _asks_to_start_over(session) else None
    updates_app = not mode and not _starting_over_on_linked_repo(session) and _updates_the_app(
        session, user_message, _active_project_id(session))
    _, _, refined = _agreed_target(session, classification.refined_instructions, updates_app=updates_app)
    _stash_smart_gen(session, refined, provider, original_request=original, mode=mode, updates_app=updates_app)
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


def _get_classification_from_cache_or_classify(session, request):
    """The cached verdict of this message, adapted for generation dispatch
    (``routing.guards.generation_route`` maps a non-generation verdict to
    ``modeling`` or ``other``). Classifies only when nothing is cached.
    """
    cached: Optional[UnifiedClassification] = session.get(UNIFIED_CLASSIFICATION)
    if cached is not None:
        return _classification_to_legacy(cached)
    llm_provider = _get_llm_provider()
    return _classification_to_legacy(
        _unified_classify_message(request, llm_provider))

logger = logging.getLogger(__name__)

# Sentinel value for pending_generator when the user has been shown the
# generator selection menu and we're waiting for their choice.
_AWAITING_SELECTION = "_awaiting_selection"

GENERATOR_REQUIRED_FIELDS: Dict[str, List[str]] = {
    "django": [],
    "backend": [],
    "sql": ["dialect"],
    "sqlalchemy": ["dbms"],
    "jsonschema": ["mode"],
    "smartdata": [],
    "qiskit": ["backend", "shots"],
    "rest_api": [],
    "rdf": [],
    "export": ["format"],
    "deploy": [],
    "github": [],
}

DIALECT_VALUES = ["sqlite", "postgresql", "mysql", "mssql", "mariadb", "oracle"]
MODE_VALUES = ["regular", "smart_data"]
QISKIT_BACKENDS = ["aer_simulator", "fake_backend", "ibm_quantum"]

# Common ways users actually spell a dialect/DBMS that don't match a
# DIALECT_VALUES entry verbatim (e.g. "postgres" instead of "postgresql").
# Without this, a message that clearly names a dialect ("postgres SQL")
# would still trigger the "which dialect?" config prompt.
_DIALECT_ALIASES: Dict[str, str] = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "sql server": "mssql",
    "sqlserver": "mssql",
    "maria db": "mariadb",
}


# "design a <few words> and generate <name>", and nothing else. In any longer description the
# users of the app may be the ones who generate ("where users sketch tables and generate a
# PostgreSQL schema"), so a message that does not fit is asked for its database.
_THING_WORD = (
    r"(?!(?:to|that|which|who|whose|where|when|while|how|so|if|with|for|of|in|on|by|via|as|and|or"
    r"|can|could|should|must|may|will)\b)[\w'’-]+"
)
_DESIGN_THEN_GENERATE = re.compile(
    rf"(?:please\s+)?(?:design|create|build|model|draw)\s+(?:me\s+)?an?(?:[ \t]+{_THING_WORD}){{1,3}}"
    rf"(?:[ \t]+(?:of|for)[ \t]+(?:an?|my|our|the)(?:[ \t]+{_THING_WORD}){{1,2}})?"
    r"(?:\s*[.,;!\n]\s*|\s+(?=(?:and|then)\b))(?:(?:and|then|please)\s+)*"
    r"generate\s+(?:me\s+)?(?:(?:an?|the)\s+)?(?:new\s+)?"
    rf"({'|'.join(map(re.escape, [*DIALECT_VALUES, *_DIALECT_ALIASES]))})"
    r"(?:\s+(?:database|db|schema|script|ddl|code|tables))?(?:\s+for\s+it)?(?:,?\s+please)?\s*[.!]*"
)


def _names(word: str, lower_message: str) -> bool:
    """Whether *lower_message* contains *word* as a whole word."""
    return bool(re.search(rf"\b{re.escape(word)}\b", lower_message))


def _resolve_dialect(lower_message: str, answering: bool, describes_app: bool) -> Optional[str]:
    """Return the one DIALECT_VALUES name *lower_message* asks for, or ``None``.

    A database next to the generator word ("postgres sql", "sqlalchemy for mysql")
    is the one asked for. Any other name counts only when it is the only one, and
    not in a message that describes the app ("imports from our oracle database"):
    there it also counts when the whole message is "design a shop and generate a
    PostgreSQL database" (see ``_DESIGN_THEN_GENERATE``).
    "maria" alone is also a first name, so it counts only in an answer to the
    dialect question.
    """
    names = {**{dialect: dialect for dialect in DIALECT_VALUES}, **_DIALECT_ALIASES}
    if answering:
        names["maria"] = "mariadb"
    named = {name: dialect for name, dialect in names.items() if _names(name, lower_message)}
    generator = r"\b(?:sql(?:alchemy)?|dialect|dbms)\b"
    asked_for = {
        dialect for name, dialect in named.items()
        if re.search(
            rf"\b{name}\s+{generator}"
            rf"|{generator}(?:\s+(?:code|schema|script|ddl|database|models?|tables))?\s*[:=(-]?\s*"
            rf"(?:(?:for|in|using|with|is|as)\s+)?(?:an?\s+)?{name}\b",
            lower_message,
        )
    }
    if describes_app and not asked_for:
        order = _DESIGN_THEN_GENERATE.fullmatch(lower_message.strip())
        asked_for = {names[order.group(1)]} if order else set()
    candidates = asked_for or (set() if describes_app else set(named.values()))
    return candidates.pop() if len(candidates) == 1 else None


def _resolve_schema_mode(lower_message: str, answering: bool, describes_app: bool) -> Optional[str]:
    """Return the MODE_VALUES name *lower_message* asks for, or ``None``.

    "smart" and "regular" are also words of the user's domain ("smart home",
    "regular customers"): alone they count only in an answer to the mode question.
    So are "smart data" and "smart mode" in a message that describes the app.
    """
    if re.search(r"\bsmart_data\b" if describes_app else r"\bsmart[\s_-]?data\b", lower_message):
        return "smart_data"
    schema = r"json[\s_-]?schema"
    # "mode: smart", "smart mode"; in a description only the assignment.
    mode_word = r"\bmode\s*[:=]\s*{0}\b" if describes_app else r"\b{0}[\s-]mode\b|\bmode\s*(?:[:=]|is\s)?\s*{0}\b"
    for word, mode in ((r"smart(?:[\s-]?data)?", "smart_data"), ("regular", "regular")):
        if answering and re.search(rf"\b{word}\b", lower_message):
            return mode
        if re.search(
            rf"{mode_word.format(word)}|\b{word}\s+{schema}\b"
            rf"|\b{schema}\s*[,:=(-]?\s*(?:(?:in|with)\s+)?{word}(?:[\s-]mode)?(?:\s+please)?\s*(?:$|[.,;!?)])",
            lower_message,
        ):
            return mode
    return None


def _sanitize_identifier(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", (value or "").strip()).strip("_").lower()
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned


def _extract_project_name_from_context(request: AssistantRequest) -> str:
    snapshot = request.context.project_snapshot
    if isinstance(snapshot, dict) and isinstance(snapshot.get("name"), str):
        return _sanitize_identifier(snapshot["name"], "besser_project")
    return "besser_project"


def _extract_app_name_from_context(request: AssistantRequest) -> str:
    snapshot = request.context.project_snapshot
    if not isinstance(snapshot, dict):
        return "core_app"

    diagrams = snapshot.get("diagrams")
    active_type = request.context.active_diagram_type
    if isinstance(diagrams, dict):
        active = diagrams.get(active_type)
        if isinstance(active, dict) and isinstance(active.get("title"), str):
            return _sanitize_identifier(active["title"], "core_app")
    return "core_app"


def parse_inline_generator_config(
    generator_type: str,
    message: str,
    request: AssistantRequest,
    existing_config: Optional[Dict[str, Any]] = None,
    *,
    answering: bool = False,
    describes_app: bool = False,
) -> Dict[str, Any]:
    """*existing_config* completed with the settings *message* names.

    ``answering``: the message answers this generator's open settings question,
    so a bare "smart" is the setting and not a word of the user's domain.
    ``describes_app``: the message also describes the app to design, so "an app:
    orders and customers" is no app name."""
    config = dict(existing_config or {})
    lower = (message or "").lower()

    if generator_type == "django":
        # "project_name: x", "project = x"; "project: x" only outside a description.
        assigned = r"(?:[_\s]?name\s*[:=]|\s*=)" if describes_app else r"(?:[_\s]?name)?\s*[:=]"
        match_project = re.search(rf"project{assigned}\s*([a-zA-Z0-9_\-]+)", lower)
        if match_project:
            config["project_name"] = _sanitize_identifier(match_project.group(1), "besser_project")

        match_app = re.search(rf"app{assigned}\s*([a-zA-Z0-9_\-]+)", lower)
        if match_app:
            config["app_name"] = _sanitize_identifier(match_app.group(1), "core_app")

        # In a description "no container leaves the port" is about the domain.
        container = r"containers?\s*(?:$|[.,;!?])" if describes_app else "container"
        match_container = re.search(r"containerization\s*[:=]\s*(true|false|yes|no)\b", lower)
        if match_container:
            config["containerization"] = match_container.group(1) in ("true", "yes")
        elif re.search(rf"(?:\b(?:no|without|not use)|n't use)\s+(?:docker|containeri[sz]|{container})", lower):
            config["containerization"] = False
        elif re.search(r"\b(?:in|with|use)\s+(?:docker|(?:a\s+)?containers?)\b", lower):
            config["containerization"] = True
        elif re.search(r"\bdocker|\bcontaineri[sz]", lower):
            # Only a mention ("docker is not needed"): it does not reverse a setting already stated.
            config.setdefault("containerization", True)

    elif generator_type == "sql":
        dialect = _resolve_dialect(lower, answering, describes_app)
        if dialect:
            config["dialect"] = dialect

    elif generator_type == "sqlalchemy":
        dbms = _resolve_dialect(lower, answering, describes_app)
        if dbms:
            config["dbms"] = dbms

    elif generator_type == "jsonschema":
        mode = _resolve_schema_mode(lower, answering, describes_app)
        if mode:
            config["mode"] = mode

    elif generator_type == "backend":
        # Backend generator: optional framework preference
        for fw in ["fastapi", "flask", "django"]:
            if _names(fw, lower):
                config["framework"] = fw
                break

    elif generator_type == "smartdata":
        # SmartData generator: optional output format
        if _names("json", lower):
            config["output_format"] = "json"
        elif _names("rdf", lower):
            config["output_format"] = "rdf"

    elif generator_type == "qiskit":
        for backend in QISKIT_BACKENDS:
            if _names(backend, lower):
                config["backend"] = backend
                break
        shots_match = re.search(r"shots?\s*[:=]?\s*(\d+)", lower)
        if shots_match:
            config["shots"] = int(shots_match.group(1))

    elif generator_type == "export":
        for fmt in EXPORT_FORMATS:
            if _names(fmt, lower):
                config["format"] = fmt
                break

    # Deploy: no inline config needed — the frontend dialog handles everything.

    return config


# What each option of the verdict sets, by the generators' own names (BESSER's generators/registry.py).
_BACKEND_OPTIONS: Dict[str, Dict[str, Any]] = {
    "sign_in": {"accounts": True},
    "docker": {"docker": True},
    "no_docker": {"docker": False},
    "read_only": {"http_methods": ["GET"]},
    "no_read_only": {"http_methods": ["GET", "POST", "PUT", "DELETE"]},
    "tests": {"tests": True},
    "no_tests": {"tests": False},
    "extra_routes": {"extra_routes": ["bulk", "paginated", "links"]},
    "no_extra_routes": {"extra_routes": ["none"]},
    "list_search": {"list_search": True},
    "no_list_search": {"list_search": False},
}
_GENERATOR_OPTIONS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "backend": _BACKEND_OPTIONS,
    # "auto" keeps the extra routes that a page calls: with "none" BESSER refuses such an app.
    "web_app": {**_BACKEND_OPTIONS, "no_extra_routes": {"extra_routes": ["auto"]}},
    "django": {"docker": {"containerization": True}, "no_docker": {"containerization": False}},
    "rest_api": {
        "read_only": {"http_methods": ["GET"]},
        "no_read_only": {"http_methods": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
    },
}
# How the reply names an option that the generator does not have.
_OPTION_LABELS = {
    "sign_in": "sign-in", "docker": "Docker files", "read_only": "a read-only API", "tests": "API tests",
    "extra_routes": "extra routes", "list_search": "search in lists",
}
# Key in a generator's config: the options asked for that it does not have. It waits there
# with the settings of a paused generator and never leaves in a reply's config.
_NOT_AVAILABLE = "_not_available"


def with_asked_options(generator_type: str, config: Dict[str, Any], verdict: Any) -> Dict[str, Any]:
    """*config* with the options *verdict* read in the message, which win over the ones it already has.

    Those the generator does not have are listed under ``_NOT_AVAILABLE``."""
    known = _GENERATOR_OPTIONS.get(generator_type, {})
    # Settings of another generator stay behind when the user switches ("generate django instead").
    foreign = {name for options in _GENERATOR_OPTIONS.values() for setting in options.values() for name in setting}
    foreign -= {name for setting in known.values() for name in setting}
    config = {name: value for name, value in config.items() if name not in foreign}
    options = [*config.pop(_NOT_AVAILABLE, []), *(getattr(verdict, "generator_options", None) or [])]
    asked: Dict[str, Any] = {}
    for option in options:
        asked.update(known.get(option, {}))
    # Without the option, "no Docker" is what the generator does anyway.
    missing = [option for option in dict.fromkeys(options) if option in _OPTION_LABELS and option not in known]
    if missing:
        asked[_NOT_AVAILABLE] = missing
    if config.get("containerization") is False:
        # Django's own reading of the message found "no docker" in it.
        asked.pop("containerization", None)
    return {**config, **asked}


def _changes_records(component: Any) -> bool:
    """Whether a component of a page, or one inside it, adds, changes or deletes records."""
    if isinstance(component, list):
        return any(map(_changes_records, component))
    if not isinstance(component, dict):
        return False
    attributes = component.get("attributes") if isinstance(component.get("attributes"), dict) else {}
    kind = component.get("type")
    actions = {holder.get(name) for holder in (component, attributes) for name in ("action-type", "data-action-type")
               if isinstance(holder.get(name), str)}
    return (
        kind in ("form", "gui-form") or component.get("tagName") == "form" or attributes.get("data-gui-type") == "Form"
        or (kind == "table" and str(attributes.get("action-buttons")).strip().lower() == "true")
        or bool(actions & {"create", "update", "delete", "run-method"})
        or _changes_records(component.get("components"))
    )


def _page_components(request: AssistantRequest) -> List[Any]:
    """The component of each frame of the screens."""
    model = (request.context.get_diagram_from_snapshot("GUINoCodeDiagram") or {}).get("model")
    pages = model.get("pages") if isinstance(model, dict) else None
    return [
        frame.get("component")
        for page in (pages if isinstance(pages, list) else []) if isinstance(page, dict)
        for frame in page.get("frames") or [] if isinstance(frame, dict)
    ]


def _pages_change_records(request: AssistantRequest) -> bool:
    """Whether the web app has a page that needs more than reading: BESSER refuses a read-only API for it."""
    return _changes_records(_page_components(request))


def _holds_login(component: Any) -> bool:
    """Whether a component of a page, or one inside it, is a login."""
    if isinstance(component, list):
        return any(map(_holds_login, component))
    return isinstance(component, dict) and (
        component.get("type") == LOGIN_TYPE or _holds_login(component.get("components")))


def _sign_in_note(generator_type: str, config: Dict[str, Any], request: AssistantRequest) -> str:
    """What to do first when people sign in to the generated app, else ``""``."""
    if generator_type not in ("web_app", "backend"):
        return ""
    # The editor adds the kept options to an empty config; a login on a page is enough for a web app.
    asked = {**_kept_options(generator_type, request), **config}.get("accounts") is True
    if not (asked or (generator_type == "web_app" and _holds_login(_page_components(request)))):
        return ""
    code = ("`start.py` fills in the setup code it needs; otherwise it is in the backend's log."
            if generator_type == "web_app" else "It needs the setup code in the backend's log.")
    return f" People sign in to use it: make the first account, the administrator, yourself. {code}"


def _required_missing(generator_type: str, config: Dict[str, Any]) -> List[str]:
    required_fields = GENERATOR_REQUIRED_FIELDS.get(generator_type, [])
    return [field for field in required_fields if field not in config or config[field] in (None, "", [])]


def _validate_config(generator_type: str, config: Dict[str, Any]) -> List[str]:
    """Return list of validation error messages for invalid config values."""
    errors = []
    if generator_type in ("sql",) and "dialect" in config:
        if config["dialect"] not in DIALECT_VALUES:
            errors.append(f"Invalid SQL dialect '{config['dialect']}'. Valid: {', '.join(DIALECT_VALUES)}")
    if generator_type in ("sqlalchemy",) and "dbms" in config:
        if config["dbms"] not in DIALECT_VALUES:
            errors.append(f"Invalid DBMS '{config['dbms']}'. Valid: {', '.join(DIALECT_VALUES)}")
    if generator_type == "jsonschema" and "mode" in config:
        if config["mode"] not in MODE_VALUES:
            errors.append(f"Invalid mode '{config['mode']}'. Valid: {', '.join(MODE_VALUES)}")
    if generator_type == "qiskit" and "backend" in config:
        if config["backend"] not in QISKIT_BACKENDS:
            errors.append(f"Invalid backend '{config['backend']}'. Valid: {', '.join(QISKIT_BACKENDS)}")
    return errors


def _build_config_prompt(generator_type: str, missing_fields: List[str]) -> str:
    """The question for a generator's missing ``GENERATOR_REQUIRED_FIELDS``."""
    if generator_type == "sql":
        return (
            "Which **SQL dialect** should I target?\n\n"
            f"Options: {', '.join(f'`{d}`' for d in DIALECT_VALUES)}"
        )
    if generator_type == "sqlalchemy":
        return (
            "Which **database management system** should the SQLAlchemy code target?\n\n"
            f"Options: {', '.join(f'`{d}`' for d in DIALECT_VALUES)}"
        )
    if generator_type == "jsonschema":
        return (
            "Which **JSON Schema mode** would you like?\n\n"
            f"Options: {', '.join(f'`{m}`' for m in MODE_VALUES)}"
        )
    if generator_type == "qiskit":
        return (
            "I need a couple of settings for the **Qiskit** generator:\n\n"
            f"- **Backend**: {', '.join(f'`{b}`' for b in QISKIT_BACKENDS)}\n"
            "- **Shots**: number of measurement repetitions (e.g. `1024`)\n\n"
            "Example: `backend=aer_simulator shots=1024`"
        )
    if generator_type == "export":
        return (
            "Which **format** would you like to export your project in?\n\n"
            "- `json` \u2014 full project snapshot as a JSON file\n"
            "- `buml` \u2014 B-UML textual notation\n\n"
            "Just type `json` or `buml`."
        )
    return f"I still need these settings: {', '.join(f'`{f}`' for f in missing_fields)}."


def _get_pending_state(session: Session) -> Tuple[Optional[str], Dict[str, Any]]:
    pending_generator = pending_dialogs.get(session, PENDING_GENERATOR_TYPE)
    pending_config = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) or {}
    return pending_generator, pending_config if isinstance(pending_config, dict) else {}


def _set_pending_state(session: Session, generator_type: str, config: Dict[str, Any]) -> None:
    pending_dialogs.put(session, PENDING_GENERATOR_TYPE, generator_type)
    pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, config)


def _clear_pending_state(session: Session) -> None:
    """Clear pending generation state, with the count of its unanswered prompts."""
    pending_dialogs.clear(session, PENDING_GENERATOR_TYPE, PENDING_GENERATOR_CONFIG, CONFIG_PROMPT_ATTEMPTS)


def _clear_pending_smart_gen(session: Session) -> None:
    """Clear stashed smart-gen instructions and the mismatch-regen marker.

    Called after the user resolves a mismatch confirmation (via Generate
    Anyway, Cancel, or after a chained mismatch-regen run completes)
    so a stale stash doesn't leak into a future unrelated request.
    """
    pending_dialogs.clear(
        session,
        PENDING_SMART_GEN_INSTRUCTIONS,
        PENDING_SMART_GEN_PROVIDER,
        PENDING_SMART_GEN_TIMESTAMP,
        PENDING_SMART_GEN_ORIGINAL_REQUEST,
        PENDING_SMART_GEN_MODE,
        PENDING_SMART_GEN_REMEMBER_NEWEST,
        PENDING_SMART_GEN_UPDATES_APP,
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


_MODEL_CHANGING_INTENTS = frozenset({"create_complete_system_intent", "modify_model_intent"})
# Answered in the chat, off-topic asides included: the user has not moved on to other work.
_CHAT_ANSWER_INTENTS = frozenset({
    "modeling_help_intent", "describe_model_intent", "uml_spec_intent", "meta_question_intent",
    "traceability_question_intent", "out_of_scope_intent",
})


def _is_mismatch_rebuild(session: Session, message: Optional[str]) -> bool:
    """True for the mismatch card's "Update model + generate" (its rebuild prompt or typed label)."""
    rebuild_prompt = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    if not (isinstance(rebuild_prompt, str) and rebuild_prompt.strip()):
        return False
    normalized = _norm_prompt(message)
    return normalized == _norm_prompt(rebuild_prompt) or normalized in _MISMATCH_LABEL_ALIASES


def _abandons_prepared_run(session: Session, message: Optional[str]) -> bool:
    """True when the verdict calls the message a new request, other than an
    off-topic interjection or the mismatch card's "Update model + generate",
    which keep the prepared run."""
    verdict = session.get(UNIFIED_CLASSIFICATION)
    if (getattr(verdict, "pending_flow_action", None) != "new_request"
            or getattr(verdict, "intent", None) == "out_of_scope_intent"):
        return False
    return not _is_mismatch_rebuild(session, message)


def _adds_to_prepared_run(verdict: Any) -> bool:
    """True when the verdict on a yes also carries work for the Spec-Driven Agent ("yes, and add a login")."""
    return (getattr(verdict, "intent", None) == "generation_intent"
            and generation_route(verdict) == "smart"
            and verdict.states_requirements is not False
            and bool((verdict.refined_instructions or "").strip()))


def _answer_pending_smart_gen(session: Session, message: Optional[str]) -> Any:
    """Answer the open Spec-Driven card: a reply text, a reply payload (the run's
    trigger, or the question again), or None when the message is neither a yes
    nor a no to it, or a yes that adds a requirement (the card is then rebuilt)."""
    decision = _pending_smart_gen_decision(session, (message or "").strip().lower())
    if decision == "ask":
        return _MISMATCH_WHICH_ONE

    if decision is None:
        # The classifier may cancel on the user's behalf ("rather not") but
        # NEVER confirm: a run spends the user's API key, so confirmation comes
        # from the exact-phrase list (or the button) only. A confirm it reads
        # in other words keeps the run and asks for a clear yes.
        _uc = session.get(UNIFIED_CLASSIFICATION)
        if getattr(_uc, "pending_flow_action", None) == "answer":
            flow_answer = getattr(_uc, "pending_flow_answer", None)
            if flow_answer == "cancel":
                decision = "cancel"
            elif flow_answer == "confirm" and not _is_mismatch_rebuild(session, message):
                decision = "unclear_yes"

    if decision == "cancel":
        _drop_pending_smart_gen(session)
        _clear_pending_state(session)
        return "Cancelled. Your model is unchanged."

    if decision is None:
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
    if decision == "unclear_yes":
        if _adds_to_prepared_run(_uc):
            return None
        if pending_dialogs.get(session, MISMATCH_REGEN_PENDING):
            return _MISMATCH_WHICH_ONE
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": (
                f"I start the {SPEC_DRIVEN_NAME} only on a clear yes. Press **Continue** or reply "
                "**yes** to start it, or reply **cancel** to stop."
            ),
            "suggestedActions": [{"label": "Continue", "prompt": "continue with the generation"}],
        }
    _clear_pending_smart_gen(session)
    if not stashed_instructions.strip():
        return None
    session.set(RUNNING_SMART_GEN_PROJECT_ID, session.get(SMART_GEN_ARMED_PROJECT_ID))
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
        primary_kind=_primary_kind(session),
    )


def handle_pending_smart_gen_confirmation(session: Session) -> bool:
    """Intercept a pending smart-gen confirm/cancel before intent routing.

    Called from _common_preamble (before any state body runs) so that a plain
    "yes" / "continue" typed at the "Do you want to continue?" prompt is caught
    regardless of which intent the classifier picks for the message.

    Returns True when the confirmation was handled (caller must return).
    Returns False when no pending confirmation exists or the message is not an
    unambiguous answer (the normal routing pipeline should handle it).
    """
    if not pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS):
        return False

    from protocol.adapters import parse_assistant_request

    request = parse_assistant_request(session)
    answer = _answer_pending_smart_gen(session, request.message)
    if isinstance(answer, str):
        reply_message(session, answer)
        return True
    if answer is not None:
        reply_payload(session, answer)
        return True

    # Closed so a later bare "ok" cannot start it and the classifier stops being asked about it.
    if not _smart_gen_stash_is_fresh(pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)):
        _drop_pending_smart_gen(session)
        return False
    if _abandons_prepared_run(session, request.message):
        # A model edit or rebuild leaves the run unused: its request must not
        # resurface on a later "continue" (an injected one included).
        if getattr(session.get(UNIFIED_CLASSIFICATION), "intent", None) in _MODEL_CHANGING_INTENTS:
            _drop_pending_smart_gen(session)
        else:
            _clear_pending_smart_gen(session)
    return False


def handle_pending_plan_generation_confirmation(session: Session) -> bool:
    """The generator dialog before intent routing (mirrors
    :func:`handle_pending_smart_gen_confirmation`): consume an exact answer to
    the plan-pause question, and close the dialog when the message is another
    request (at the menu and settings, not for a question or an aside).

    A mixed "design X and generate Y" plan pauses with the generator stashed
    under ``PLAN_GENERATION_CONFIRM_FLAG``. The intent classifier misreads
    short answers — a literal "ok" can be stamped ``decline_intent`` —
    so an EXACT yes/ok/generate/no is consumed here, from ``_common_preamble``,
    before intent routing can carry it into a state that never reaches the
    generation handler. Non-exact messages return ``False`` and route
    normally; the plan-pause gate inside :func:`handle_generation_request`
    then judges them with the classifier verdict.

    Returns ``True`` when the answer was handled (caller must return).
    """
    pending_generator, pending_config = _get_pending_state(session)
    if not pending_generator:
        return False
    plan_paused = pending_generator != _AWAITING_SELECTION and pending_config.get(PLAN_GENERATION_CONFIRM_FLAG)

    from protocol.adapters import parse_assistant_request

    request = parse_assistant_request(session)
    if getattr(request, "action", None) == Action.FRONTEND_EVENT:
        return False
    if not plan_paused or _plan_pause_exact_decision((request.message or "").strip().lower()) is None:
        verdict = session.get(UNIFIED_CLASSIFICATION)
        intent = getattr(verdict, "intent", None)
        if (getattr(verdict, "pending_flow_action", None) == "new_request"
                and intent not in ("generation_intent", "decline_intent")):
            # Routed elsewhere, it never reaches handle_generation_request.
            if plan_paused or intent not in _CHAT_ANSWER_INTENTS:
                _clear_pending_state(session)
            else:
                # A question or an aside keeps the menu and settings open, but is no
                # failed answer. Not at the pause, where the next bare "ok" runs the generator.
                pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
        return False

    # Delegate to the generation handler: its plan-pause gate resolves the
    # exact answer deterministically (one decision point, no duplication) and
    # dispatches or cancels accordingly.
    payload = handle_generation_request(session, request)
    if isinstance(payload, dict):
        reply_payload(session, payload)
    elif isinstance(payload, str):
        reply_message(session, payload)
    return True


def should_route_to_generation(session: Session, request: AssistantRequest) -> bool:
    """State-transition gatekeeper for ``generation_state``.

    Runs on every ``ReceiveJSONEvent``. We deliberately keep it cheap
    (NO LLM call, NO text heuristics) and defer all intent
    classification to the two places that already do that job:

      1. The unified classifier (one classifier-tier call per message)
         decides whether this is a generation request. Its ``json_intent_matches``
         transition routes to ``generation_state`` on its own.
      2. Inside ``generation_state``, ``handle_generation_request`` calls
         the unified classifier's cached verdict (no extra LLM
         call) for the smart-vs-deterministic sub-routing.

    The only jobs of this function are the two non-intent signals the
    classifier's intent does not carry:

      * ``frontend_event`` callbacks (``generator_result``, etc.) —
        ``raw_payload`` events, not conversational messages.
      * pending generator/config or smart-generation confirmation state —
        the next message belongs to the in-progress flow, not a new intent.
    """
    if request.action == Action.FRONTEND_EVENT:
        return True
    return (
        pending_dialogs.is_open(session, pending_dialogs.GENERATOR)
        or pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)
    )


def _kept_options(generator_type: str, request: AssistantRequest) -> Dict[str, Any]:
    """What the user chose for the generator in the editor's Generate dialog, which the project keeps."""
    snapshot = request.context.project_snapshot
    for key in ("settings", "generatorOptions", generator_type):
        snapshot = snapshot.get(key) if isinstance(snapshot, dict) else None
    return dict(snapshot) if isinstance(snapshot, dict) else {}


def _normalize_defaults(generator_type: str, request: AssistantRequest, config: Dict[str, Any]) -> Dict[str, Any]:
    """*config* completed with what the generator needs.

    The editor adds the options the project keeps only to an empty config, so a
    config that is not empty carries them too; what the message states wins.
    """
    if generator_type == "django":
        kept = _kept_options(generator_type, request)
        # Without it the project has no Docker files; a user who made choices in the dialog decided on it there.
        if not kept:
            config.setdefault("containerization", True)
        # BESSER's own names are "myproject" and "myapp".
        app_name = kept.pop("app_name", None) or _extract_app_name_from_context(request)
        config = {"project_name": _extract_project_name_from_context(request), **kept, **config}
        if config["project_name"] == app_name:
            app_name = f"{app_name}_app"
        config.setdefault("app_name", app_name)
    elif generator_type == "sql":
        config.setdefault("dialect", "sqlite")
    elif generator_type == "sqlalchemy":
        config.setdefault("dbms", "sqlite")
    elif generator_type == "jsonschema":
        config.setdefault("mode", "regular")
    elif generator_type in ("backend", "web_app") and config:
        kept = _kept_options(generator_type, request)
        if "docker_image" in kept:  # its name in projects saved before BESSER 9.1
            kept.setdefault("docker", kept.pop("docker_image"))
        config = {**kept, **config}
    elif generator_type == "qiskit":
        config.setdefault("backend", "aer_simulator")
        config.setdefault("shots", 1024)
    return config


# Friendly, generator-specific completion lines for a deterministic run. The
# browser already shows a result card (generator, "0 tokens", Download), so the
# agent's reply is just one confirming sentence under it — worded for what was
# actually built rather than a generic "generation completed".
# Keyed by the generator token of the ``trigger_generator`` reply, which the
# editor echoes back as ``metadata.generatorType``.
_GENERATOR_DONE_MESSAGES: Dict[str, str] = {
    "sql": "Your database schema is generated and ready to download.",
    "sqlalchemy": "Your SQLAlchemy models are generated and ready to download.",
    "django": "Your Django project is generated and ready to download.",
    "backend": "Your backend is generated and ready to download.",
    "web_app": "Your web app is generated and ready to download.",
    "python": "Your Python classes are generated and ready to download.",
    "java": "Your Java classes are generated and ready to download.",
    "pydantic": "Your Pydantic models are generated and ready to download.",
    "jsonobject": "Your JSON objects are generated and ready to download.",
    "jsonschema": "Your JSON Schema is generated and ready to download.",
    "pytorch": "Your PyTorch model is generated and ready to download.",
    "tensorflow": "Your TensorFlow model is generated and ready to download.",
    "bpmn": "Your BPMN process is generated and ready to download.",
    "qiskit": "Your quantum circuit code is generated and ready to download.",
    "supabase": "Your Supabase schema is generated and ready to download.",
}


def _handle_frontend_event(request: AssistantRequest, session=None) -> Dict[str, Any]:
    event_type = request.raw_payload.get("eventType")
    if event_type == "generator_result":
        ok = bool(request.raw_payload.get("ok"))
        message = request.raw_payload.get("message")
        metadata = request.raw_payload.get("metadata")
        if isinstance(metadata, dict) and metadata.get("smart"):
            return _handle_smart_generator_result(ok, message, metadata, session)
        if ok:
            # One generator-appropriate confirmation under the card. Do NOT
            # re-echo the "Generating…" trigger text (it reads as "starting"
            # AFTER completion) or append the filename (the card already has it).
            gen = metadata.get("generatorType") if isinstance(metadata, dict) else None
            result_message = _GENERATOR_DONE_MESSAGES.get(
                gen, "Your code is generated and ready to download."
            )
        else:
            result_message = message if isinstance(message, str) and message.strip() else "Generation failed."
        return {"action": Action.ASSISTANT_MESSAGE, "message": result_message}
    return {
        "action": Action.ASSISTANT_MESSAGE,
        "message": "Received frontend event update.",
    }


def _handle_smart_generator_result(
    ok: bool,
    message: Any,
    metadata: Dict[str, Any],
    session,
) -> Dict[str, Any]:
    """Outcome report for a smart-generation run the agent triggered.

    Records the outcome (success, cost, failure reason) in conversation
    memory so the agent can follow up ("why did it fail?"), and replies with
    an outcome-aware message + suggested next steps.
    """
    error_code = metadata.get("errorCode")
    # Cost is intentionally NOT surfaced to the user (kept out of chat).
    cost_text = ""

    if ok:
        blocker_count = metadata.get("blockerCount")
        blocker_count = blocker_count if isinstance(blocker_count, int) and blocker_count > 0 else 0
        unverified = metadata.get("unverified") is True
        # Real blockers of a run that was not cut short; None from an older
        # backend, whose blockerCount mixes them with unverified checks.
        # A newer backend pads blockerCount, so it is only read for incomplete runs.
        real = metadata.get("unresolvedBlockerCount")
        not_confirmed = metadata.get("notConfirmedCount")
        if isinstance(real, int):
            real = max(0, real)
        elif isinstance(not_confirmed, int) and not unverified:
            real = max(0, blocker_count - not_confirmed)
        else:
            real = None
        # The editor's flag wins; only an older event without it falls back to the blocker count.
        flag = metadata.get("incomplete")
        incomplete = flag if isinstance(flag, bool) else (real is None and not unverified and blocker_count > 0)
        incomplete_reason = metadata.get("incompleteReason")
        # "modify" when the run edited an existing app; absent from older editors.
        edited = metadata.get("mode") == "modify"
        verification = metadata.get("verification")
        failed = verification.get("failed") if isinstance(verification, dict) else None
        failed = failed if isinstance(failed, int) and failed > 0 else 0
        # Rules the user asked for that the delivered code does not enforce.
        unenforced = verification.get("shippedUnenforced") if isinstance(verification, dict) else None
        unenforced = unenforced if isinstance(unenforced, int) and unenforced > 0 else 0
        unenforced_text = (
            f"{unenforced} rule{'s' if unenforced != 1 else ''} you asked for "
            f"{'are' if unenforced != 1 else 'is'} not enforced in the delivered code "
            "(the run card lists them)"
        )
        if incomplete:
            if blocker_count:
                head = (
                    f"The {SPEC_DRIVEN_NAME} finished with {blocker_count} unresolved "
                    f"blocker{'s' if blocker_count != 1 else ''}; the result is incomplete"
                )
            else:
                head = (
                    f"The {SPEC_DRIVEN_NAME} produced output, but the run stopped early "
                    "so it may be incomplete"
                )
            if incomplete_reason:
                head += f": {incomplete_reason}"
            parts = [head + cost_text + "."]
        elif unverified:
            # Some class of checks left no evidence: never a success.
            what = (
                "finished updating your application, but the update is not verified"
                if edited else "generated your application, but it is not verified"
            )
            parts = [f"{SPEC_DRIVEN_NAME} {what}" + cost_text + "."]
            reason = metadata.get("unverifiedReason")
            if isinstance(reason, str) and reason.strip():
                parts.append(reason.strip())
            if real:
                parts.append(f"{real} unresolved blocker{'s remain' if real != 1 else ' remains'}.")
        elif real:
            done = "finished updating your application with" if edited else "finished with"
            parts = [
                f"The {SPEC_DRIVEN_NAME} {done} {real} unresolved blocker{'s' if real != 1 else ''}"
                + cost_text + "."
            ]
        else:
            if unenforced:
                done = "finished updating your application" if edited else "generation finished"
                done += f", but {unenforced_text}"
            else:
                done = "finished updating your application" if edited else "generation finished successfully"
            parts = [f"{SPEC_DRIVEN_NAME} {done}" + cost_text + "."]
            if real is None and blocker_count:
                parts.append(f"{blocker_count} check{'s' if blocker_count != 1 else ''} could not be verified.")
        if unenforced and not incomplete and (unverified or real):
            parts.append(unenforced_text[0].upper() + unenforced_text[1:] + ".")
        if not incomplete and not unverified:
            if isinstance(not_confirmed, int) and not_confirmed > 0:
                parts.append(f"{not_confirmed} check{'s' if not_confirmed != 1 else ''} could not be confirmed.")
            if failed:
                parts.append(f"{failed} test{'s' if failed != 1 else ''} the agent wrote ran against the app and failed.")
        if metadata.get("filename") or metadata.get("fileName"):
            parts.append(f"File: {metadata.get('filename') or metadata.get('fileName')}")
        if incomplete:
            again = "start another run" if edited else "run the generation again"
            parts.append(f"You can {again} to finish the remaining changes.")
        elif unverified:
            parts.append("You can download the application to inspect it as-is.")
        result_message = " ".join(parts)
    elif error_code == "COST_CAP":
        result_message = (
            f"The {SPEC_DRIVEN_NAME} run hit its cost cap before finishing"
            + cost_text
            + ". You can retry with a larger budget, or narrow the "
            "instructions so less code needs to be generated."
        )
    elif error_code == "CANCELLED":
        result_message = f"The {SPEC_DRIVEN_NAME} run was stopped" + cost_text + "."
    elif error_code == "INVALID_KEY":
        result_message = (
            f"{SPEC_DRIVEN_NAME} generation failed: the provider rejected the API key. "
            "Check the key in the AI settings and try again."
        )
    else:
        detail = message if isinstance(message, str) and message.strip() else None
        result_message = (
            f"{SPEC_DRIVEN_NAME} generation failed"
            + (f" ({error_code})" if error_code else "")
            + cost_text
            + ("." if not detail else f": {detail}")
        )

    # Record the outcome so follow-up turns ("why did it fail?",
    # "run it again") have context. Best-effort — memory failures must
    # never break the reply.
    if session is not None:
        if ok:
            # Structured recency signal for the classifier's SMART-GEN
            # FOLLOW-UP rule. Outside the memory try/except on purpose: it
            # must survive memory failures, and only SUCCESSFUL runs count —
            # "add auth to it" after a FAILED run is not a follow-up to
            # reuse-for-generation.
            session.set(LAST_SMART_GEN_AT, time.time())
            # Attribute the run to its project. This callback is a
            # ``frontend_event`` and carries NO workspace context, so the id
            # is the one recorded when the run was emitted.
            session.set(
                LAST_SMART_GEN_PROJECT_ID,
                session.get(RUNNING_SMART_GEN_PROJECT_ID),
            )
        # Stash the outcome (success OR failure) so a follow-up QUESTION
        # about the finished run ("what we generated?") can be answered
        # from here instead of re-arming a new generation confirmation.
        session.set(LAST_SMART_GEN_SUMMARY, result_message)
        try:
            from memory import get_memory, memory_session_key

            # Stable payload sessionId so memory survives reconnects.
            session_id = memory_session_key(session)
            mem = get_memory(session_id)
            mem.add_assistant(f"[smart-generation outcome] {result_message}"[:500])
        except Exception:  # pragma: no cover - defensive
            logger.debug("Could not record smart-gen outcome in memory", exc_info=True)

    return {"action": Action.ASSISTANT_MESSAGE, "message": result_message}


def _build_github_import_payload(
    owner: str, repo: str, branch: Optional[str],
) -> Dict[str, Any]:
    """Build the ``trigger_github_import`` action payload.

    The frontend handles the action: it calls the backend's GitHub import
    endpoint, loads the returned project into the editor, and arms the
    incremental-modify machinery. ``branch`` is ``None`` when the user
    named none (the backend then uses the repo's default branch).
    """
    branch_part = f" on branch {branch}" if branch else ""
    return {
        "action": Action.TRIGGER_GITHUB_IMPORT,
        "owner": owner,
        "repo": repo,
        "branch": branch,
        "message": (
            f"Importing **{owner}/{repo}**{branch_part} from GitHub — I'll "
            "load the project and you can continue modifying it from here. "
            "If the repo wasn't created by BESSER (no model inside), I'll "
            "ask you to open it in the editor first."
        ),
    }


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


def handle_generation_request(session: Session, request: AssistantRequest) -> Dict[str, Any]:
    """Route a generation-state request to smart-gen, deterministic, or menu.

    BAF's intent classifier has already decided this is a generation
    request. Our job here is the SUB-routing: Spec-Driven Agent (for any
    custom stack / language BESSER doesn't have built-in) vs one of
    BESSER's deterministic generators (django / pydantic / sql / …) vs
    redirect-to-modeling (if BAF misclassified).

    The sub-routing verdict (route + generator_type +
    refined_instructions) comes from the unified classifier's cached
    per-message classification — one rulebook, zero extra LLM calls.
    """
    if request.action == Action.FRONTEND_EVENT:
        return _handle_frontend_event(request, session)

    # A question about the last run ("what did you generate?") is answered
    # from its outcome, never re-arms a new run.
    _msg = (request.message or "").strip()
    if getattr(session.get(UNIFIED_CLASSIFICATION), "about_last_run", False) is True:
        _summary = session.get(LAST_SMART_GEN_SUMMARY)
        _at = session.get(LAST_SMART_GEN_AT) or 0
        _same_project = session.get(LAST_SMART_GEN_PROJECT_ID) == _active_project_id(session)
        if _summary and _same_project and (time.time() - float(_at)) < 1800:
            logger.info(
                "Past-generation question answered from stashed outcome "
                "(no new run armed): %r", _msg[:80],
            )
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    f"{_summary} Use the **Download** button on the run card "
                    "to save the files, or tell me what to change and I'll "
                    "modify the generated app."
                ),
            }
        _recap = linked_repo_recap(session)
        if _recap:
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": f"{_recap}\n\nTell me what to change and I'll update the app.",
            }

    # Continue from GitHub: the verdict (generation_intent, route other) asks
    # to import; the message only supplies owner/repo/branch. A save, a
    # generate-and-push or a repo cited as an example keeps its own verdict.
    _uc_gh = session.get(UNIFIED_CLASSIFICATION)
    _gh_ref = (
        _extract_github_reference(_msg)
        if getattr(_uc_gh, "intent", None) == "generation_intent"
        and getattr(_uc_gh, "generation_route", None) == "other"
        else None
    )
    if _gh_ref is not None:
        _gh_owner, _gh_repo, _gh_branch = _gh_ref
        # An import loads a DIFFERENT project: abandon any pending generator
        # config / smart-gen confirmation, exactly as the "different request
        # abandons this confirmation" path below would — so a later generic
        # "yes" can never spend against a stale pre-import run.
        _clear_pending_smart_gen(session)
        _clear_pending_state(session)
        clear_original_request(session)
        logger.info(
            "Continue-from-GitHub: importing %s/%s (branch=%s)",
            _gh_owner, _gh_repo, _gh_branch,
        )
        return _build_github_import_payload(_gh_owner, _gh_repo, _gh_branch)

    # Pending smart-generation confirmation: only an unambiguous whole
    # yes/no/cancel reply (or the classifier's cancel) answers it.
    msg_lower = (request.message or "").strip().lower()
    has_pending_smart_gen = bool(pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS))
    if has_pending_smart_gen:
        answer = _answer_pending_smart_gen(session, request.message)
        if isinstance(answer, str):
            return {"action": Action.ASSISTANT_MESSAGE, "message": answer}
        if answer is not None:
            return answer

    # Typed "Update model + generate": users sometimes TYPE the mismatch
    # button's label instead of clicking it. The raw label would re-classify as
    # a fresh smart-gen request and re-show the mismatch question in a loop
    # (and, below, clear the stashed run as a "different request"). Treat any
    # label alias as the button press: dispatch the stashed rebuild prompt to
    # the modeling path — the create choke point
    # then resumes the stashed smart-gen exactly like the real button.
    _regen_stash_alias = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    if (
        isinstance(_regen_stash_alias, str) and _regen_stash_alias.strip()
        and _norm_prompt(request.message) in _MISMATCH_LABEL_ALIASES
    ):
        logger.info(
            "[Generation] Typed mismatch-button label — dispatching the "
            "stashed rebuild prompt"
        )
        request.message = _regen_stash_alias
        try:
            from execution import execute_planned_operations
            execute_planned_operations(
                session=session,
                request=request,
                default_mode="complete_system",
                use_verdict=False,  # the verdict classified the button label
            )
            return None
        except Exception:
            logger.exception("[Generation] mismatch label dispatch failed")

    _regen_prompt = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    _is_regen_rebuild = (
        isinstance(_regen_prompt, str)
        and _norm_prompt(request.message) == _norm_prompt(_regen_prompt)
    )
    if has_pending_smart_gen and not _is_regen_rebuild:
        _stash_intent = getattr(
            session.get(UNIFIED_CLASSIFICATION), "intent", None)
        if _stash_intent == "out_of_scope_intent":
            # Off-topic interjection ("draw me a cat") at the confirmation:
            # answer it and KEEP the prepared run so "Continue" still works.
            # (out_of_scope_state is unreachable here — the pending stash
            # suppresses intent routing.)
            return {"action": Action.ASSISTANT_MESSAGE,
                    "message": OUT_OF_SCOPE_REDIRECT}
        if _stash_intent == "decline_intent":
            # A decline at the confirmation IS the answer: cancel cleanly.
            _drop_pending_smart_gen(session)
            _clear_pending_state(session)
            return {"action": Action.ASSISTANT_MESSAGE,
                    "message": "Cancelled. Your model is unchanged."}
        # A different request abandons this confirmation. Clearing the stash
        # prevents a later generic "yes" from spending against an old run.
        # EXCEPTION: the domain-mismatch "Update model + generate" chain only
        # keeps the stash alive when THIS message is exactly the stashed rebuild
        # prompt — the intended continuation. A different create typed after a
        # mismatch falls through here and abandons normally (no spurious resume).
        _clear_pending_smart_gen(session)

    pending_generator, pending_config = _get_pending_state(session)
    _use_pending = bool(pending_generator and pending_generator != _AWAITING_SELECTION)

    # ── Plan-paused generation confirmation ──────────────────────────────
    # A mixed "design X and generate Y" plan paused after the model step
    # (execution/planning.py) and stashed the generator here, marked with
    # PLAN_GENERATION_CONFIRM_FLAG. Unlike a mid-config flow, the stashed
    # generator must ONLY fire on an affirmative answer to the "review or
    # continue with generating?" question — any other message abandons the
    # pause and is routed on its own merits (mirroring how a different
    # request abandons a smart-gen confirmation).
    _plan_confirm_pending = (
        _use_pending
        and isinstance(pending_config, dict)
        and bool(pending_config.get(PLAN_GENERATION_CONFIRM_FLAG))
    )
    # Set when the gate below resolves this message as a CONFIRM. The
    # mid-config opt-out and pivot checks further down re-consult the
    # classifier verdict for the SAME message; a resolved confirmation must
    # never be re-litigated there (the classifier can stamp a literal "ok" as
    # decline_intent, and the opt-out would cancel a confirmed run).
    _plan_pause_confirmed = False
    _plan_pause_exact_confirm = False
    if _plan_confirm_pending:
        # The internal marker must never leak into a generator config payload.
        pending_config = {
            k: v for k, v in pending_config.items()
            if k != PLAN_GENERATION_CONFIRM_FLAG
        }
        _uc_pause = session.get(UNIFIED_CLASSIFICATION)
        _pause_intent = getattr(_uc_pause, "intent", None)
        # PRECEDENCE: exact affirmative phrases confirm deterministically
        # FIRST, exact declines cancel; the classifier verdict is consulted
        # only for novel phrasings.
        _decision = _plan_pause_exact_decision(msg_lower)
        _plan_pause_exact_confirm = _decision == "confirm"
        if _decision is None:
            _flow_act = getattr(_uc_pause, "pending_flow_action", None)
            _flow_ans = getattr(_uc_pause, "pending_flow_answer", None)
            if _flow_act == "answer" and _flow_ans == "confirm":
                _decision = "confirm"
            elif (
                (_flow_act == "answer" and _flow_ans == "cancel")
                or _pause_intent == "decline_intent"
            ):
                _decision = "cancel"

        if _decision == "cancel":
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    "Understood — I won't run code generation. Your model is "
                    "ready whenever you'd like to continue."
                ),
            }
        if _decision == "confirm" or _pause_intent == "generation_intent":
            # Continue with the paused generator: persist the stash without
            # the marker and fall through to the normal pending-flow handling
            # below (config parsing, pivot detection, dispatch).
            _plan_pause_confirmed = True
            _set_pending_state(session, pending_generator, pending_config)
            logger.info(
                "▶️ [Generation] Plan-paused '%s' generation confirmed by the user",
                pending_generator,
            )
        else:
            # Not an answer to the pause question — abandon the paused
            # generation and let this message classify normally.
            logger.info(
                "[Generation] Plan-paused '%s' generation abandoned — message "
                "is not a confirmation", pending_generator,
            )
            _clear_pending_state(session)
            _use_pending = False

    # When a config-collection flow is pending (e.g. we asked for the Django
    # project name), the user may PIVOT instead of answering — "generate the
    # database" while mid-Django-config, or escalating to the Spec-Driven Agent.
    # Trust the fresh classification: if it's a clear request for a DIFFERENT
    # built-in generator, or the smart route, abandon the pending flow and
    # re-route — otherwise we'd re-prompt for the old generator's config
    # forever.
    # Consult the CACHED classification (populated by state_bodies' priority-0
    # hook — read directly so there is NO extra LLM call here). If the cache is
    # empty we simply don't pivot and continue the pending flow.
    classification = None
    if _use_pending:
        # Opt-out FIRST: an explicit cancel or a decline verdict mid-config
        # must EXIT the flow. Without this, the reply looped the config
        # prompt and the CONFIG_PROMPT_ATTEMPTS >= 3 branch auto-filled
        # defaults and generated the very thing the user was refusing.
        # SKIPPED for a message the plan-pause gate above already resolved as
        # a confirmation: the classifier's decline/cancel misread of a bare
        # "ok"/"yes" must not override the deterministic answer.
        _uc_cfg = session.get(UNIFIED_CLASSIFICATION)
        if (
            not _plan_pause_confirmed
            and (
                _norm_prompt(request.message) in _CONFIG_CANCEL_PHRASES
                or getattr(_uc_cfg, "intent", None) == "decline_intent"
                or (getattr(_uc_cfg, "pending_flow_action", None) == "answer"
                    and getattr(_uc_cfg, "pending_flow_answer", None) == "cancel")
            )
        ):
            logger.info(
                "[Generation] Pending '%s' config flow cancelled by the user",
                pending_generator,
            )
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": "Cancelled — no code was generated. Your model is unchanged.",
            }
        _cached = session.get(UNIFIED_CLASSIFICATION)
        # The pivot check is likewise skipped after an EXACT-phrase confirm:
        # "ok" / "generate" means the STASHED generator, whatever generator
        # the classifier happened to guess for the bare acknowledgment.
        # Classifier-driven confirms keep the pivot so "generate sql
        # instead" typed at the pause still reroutes.
        if (
            not _plan_pause_exact_confirm
            and _cached is not None
            and getattr(_cached, "intent", None) == "generation_intent"
        ):
            _fresh = _classification_to_legacy(_cached)
            pivoted = _fresh.route == "smart" or (
                _fresh.route == "deterministic"
                and _fresh.generator_type
                and _fresh.generator_type != pending_generator
            )
            if pivoted:
                logger.info(
                    "generation pivot: abandoning pending '%s' config flow for "
                    "route=%s generator_type=%s",
                    pending_generator, _fresh.route, _fresh.generator_type,
                )
                _clear_pending_state(session)
                _use_pending = False
                classification = _fresh  # reuse below; avoids a second lookup

    if _use_pending:
        # Multi-turn continuation: user is answering the pending generator's
        # config prompt (e.g. "what's your Django project name?"). Use the
        # already-picked generator and fall through to the config parsing /
        # dispatch path below without re-routing.
        generator_type: Optional[str] = pending_generator
    else:
        # First-time-through (or just-pivoted): read the unified classifier's
        # verdict from the per-message cache (populated by state_bodies'
        # priority-0 hook). Falls back to a fresh call only when the cache is
        # empty — typically in tests that bypass the state machine. Net result
        # in production: ZERO extra LLM calls — the classification was already
        # done before this state body ran (and reused above when pending).
        if classification is None:
            classification = _get_classification_from_cache_or_classify(session, request)
        logger.info(
            "generation sub-route: route=%s generator_type=%s reason=%s",
            classification.route, classification.generator_type, classification.reason,
        )

        if classification.route == "smart":
            _clear_pending_state(session)

            # Domain-mismatch guard: when the user's request describes a
            # different domain than their existing class diagram, refuse
            # to silently rewrite generated code that won't match their
            # model. Surface the choice to the user via quick actions.
            is_mismatch, suggested = _read_unified_mismatch_info(session)
            if is_mismatch and suggested:
                return _build_mismatch_confirmation(
                    session, classification, suggested, user_message=getattr(request, "message", None),
                )

            # Never fire directly: the Spec-Driven Agent spends the user's
            # own API key, so stash + ask for explicit confirmation.
            # Pass the user's own message so the confirmation copy can tell a
            # fix/modify apart from a first build.
            return _build_smart_gen_confirmation(
                session,
                classification.refined_instructions or "",
                _suggested_provider(session),
                user_message=getattr(request, "message", None),
            )

        if classification.route == "modeling":
            _clear_pending_state(session)
            # The request is really a modeling request (create OR modify),
            # not code-gen. Build/edit the model directly instead of bouncing
            # the user with a "rephrase" message — classification is
            # non-deterministic, so this makes the outcome CONSISTENT
            # regardless of which path the message took. The MODE comes from
            # the unified verdict: a modify-shaped message ("add a Payment
            # class and regenerate") must MODIFY, not rebuild from scratch.
            # execute_planned_operations sends the reply itself; return None
            # so the caller adds nothing more (deferred import avoids a
            # module-load cycle).
            _uc = session.get(UNIFIED_CLASSIFICATION)
            if getattr(_uc, "intent", None) == "modify_model_intent":
                _mode = "modify_model"
            else:
                _mode = "complete_system"
            try:
                from execution import execute_planned_operations
                execute_planned_operations(
                    session=session,
                    request=request,
                    default_mode=_mode,
                )
                return None
            except Exception as exc:
                logger.error(f"[GenRedirect] modeling build failed: {exc}", exc_info=True)
                return {
                    "action": Action.ASSISTANT_MESSAGE,
                    "message": (
                        "It looks like you want to design a system. Try "
                        '**"create a class diagram for a library"**.'
                    ),
                }

        if classification.route == "other":
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    "I didn't catch a clear code-generation request. If you want code, "
                    'try something like **"generate django"** for a built-in generator '
                    'or **"build me a rails api"** / **"generate code in rust"** for a '
                    "custom stack. If you want a diagram, try "
                    '**"create a class diagram for a library"**.'
                ),
            }

        # route == "deterministic" — fall through to the config-parse
        # / dispatch path with the classifier's picked generator type.
        # If ``_AWAITING_SELECTION`` was set, clear it; the classifier
        # has effectively answered which generator the user picked.
        if pending_generator == _AWAITING_SELECTION:
            _clear_pending_state(session)
        generator_type = classification.generator_type

    if not generator_type:
        _set_pending_state(session, _AWAITING_SELECTION, {})
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": (
                "What would you like me to generate? Here are the available options:\n\n"
                "**Web & Backend**: `django`, `backend`, `web_app`\n"
                "**Database**: `sql`, `sqlalchemy`\n"
                "**Code**: `python`, `java`, `pydantic`\n"
                "**Data formats**: `jsonschema`, `smartdata`\n"
                "**APIs & semantics**: `rest_api`, `rdf`\n"
                "**Other**: `agent`, `qiskit`\n\n"
                "**Export**: `export json` or `export buml`\n"
                "**Deploy**: `deploy to render`\n\n"
                "Just say something like *'generate sqlalchemy'* or *'export to json'*."
            ),
        }

    # Validate the diagrams this specific generator consumes, before asking
    # for its settings. An unrelated model must not satisfy a ClassDiagram
    # prerequisite, and canonical GUI models carry ``pages``, not ``elements``.
    request_context = getattr(request, "context", None)
    missing_prerequisites = _missing_generator_prerequisites(
        request_context, generator_type,
    )
    if missing_prerequisites:
        _clear_pending_state(session)
        labels = {
            "ClassDiagram": "Class Diagram",
            "GUINoCodeDiagram": "GUI Diagram",
            "AgentDiagram": "Agent Diagram",
            "QuantumCircuitDiagram": "Quantum Circuit Diagram",
        }
        examples = {
            "GUINoCodeDiagram": "create the screens for my app",
            "AgentDiagram": "create an agent that answers customer questions",
            "QuantumCircuitDiagram": "create a quantum circuit for Grover's search",
        }
        if "sign_in" in (getattr(session.get(UNIFIED_CLASSIFICATION), "generator_options", None) or []):
            # An app whose screens have a page to sign in on has accounts.
            examples["GUINoCodeDiagram"] = "create the screens for my app, with a sign-in page"
        example = examples.get(
            missing_prerequisites[0], "create a library management system",
        )
        missing_text = " and ".join(
            f"**{labels.get(dtype, dtype)}**" for dtype in missing_prerequisites
        )
        if not _project_has_any_model(request_context):
            lead = "Your workspace looks empty"
        else:
            lead = f"Your workspace is missing a usable {missing_text}"
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": (
                f"{lead} — **{generator_type}** generation requires {missing_text}. "
                f"Describe what you want first "
                f"(e.g. *\"{example}\"*), then ask me to "
                f"generate the code."
            ),
        }

    if generator_type == "agent" and _agent_diagram_not_open(request_context):
        _clear_pending_state(session)
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": (
                "The agent is generated from the diagram that is open, and that is not your agent. "
                "Open your **Agent Diagram**, then ask me again."
            ),
            "suggestedActions": [{"label": "Generate the agent", "prompt": "generate the agent"}],
        }

    config = parse_inline_generator_config(
        generator_type=generator_type,
        message=request.message,
        request=request,
        existing_config=pending_config,
        # A request repeated or changed at the open question is no answer to it.
        answering=_use_pending and not _plan_confirm_pending and getattr(
            session.get(UNIFIED_CLASSIFICATION), "pending_flow_action", None) != "new_request",
    )
    config = with_asked_options(generator_type, config, session.get(UNIFIED_CLASSIFICATION))
    pages_need_writing = (
        generator_type == "web_app" and config.get("http_methods") == ["GET"] and _pages_change_records(request))
    if pages_need_writing:
        config.update(_BACKEND_OPTIONS["no_read_only"])

    # Validate config enum values early
    config_errors = _validate_config(generator_type, config)
    if config_errors:
        _set_pending_state(session, generator_type, {})
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": "\n".join(config_errors) + "\n\nPlease provide a valid value.",
        }

    # "use defaults" shortcut — accept suggested values immediately
    _lower_msg = (request.message or "").lower()
    if "use default" in _lower_msg or "defaults" == _lower_msg.strip():
        config = _normalize_defaults(generator_type, request, config)

    missing_fields = _required_missing(generator_type, config)
    if missing_fields:
        # Track how many times we've prompted for config to avoid infinite loops
        config_attempts = (pending_dialogs.get(session, CONFIG_PROMPT_ATTEMPTS) or 0) + 1
        pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, config_attempts)

        if config_attempts >= 3:
            # After 2 failed attempts, auto-fill with defaults and proceed
            config = _normalize_defaults(generator_type, request, config)
            pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
        else:
            _set_pending_state(session, generator_type, config)
            prompt = _build_config_prompt(generator_type, missing_fields)
            if config_attempts >= 2:
                prompt += "\n\n*Or just say **use defaults** to proceed with suggested values.*"
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": prompt,
            }

    # Only apply defaults AFTER confirming none are required-but-missing,
    # so users are always asked for parameters the generator needs.
    config = _normalize_defaults(generator_type, request, config)
    not_available = config.pop(_NOT_AVAILABLE, [])

    _clear_pending_state(session)
    # ------------------------------------------------------------------
    # Special actions: export & deploy
    # ------------------------------------------------------------------
    if generator_type == "export":
        fmt = config.get("format", "json")
        return {
            "action": Action.TRIGGER_EXPORT,
            "format": fmt,
            "message": f"Exporting your project as **{fmt.upper()}** \u2014 the download should start shortly.",
        }

    if generator_type == "github":
        # The editor picks what to save: the last generated app, else the model.
        return {
            "action": Action.TRIGGER_GITHUB_SAVE,
            "message": (
                "Opening **Save to GitHub** — connect GitHub if asked, "
                "then choose the repository."
            ),
        }

    if generator_type == "deploy":
        return {
            "action": Action.TRIGGER_DEPLOY,
            "platform": "render",
            "config": {},
            "message": (
                "Opening the **Deploy to Render** dialog \u2014 "
                "please connect to GitHub if you haven\u2019t already, "
                "then fill in the repository details and hit **Publish**."
            ),
        }
    return {
        "action": Action.TRIGGER_GENERATOR,
        "generatorType": generator_type,
        "config": config,
        "message": f"Starting **{generator_type}** code generation — this may take a moment."
        + _sign_in_note(generator_type, config, request) + (
            " It is not read-only, because its pages add, change or delete records: ask me to take the forms and the "
            "add, edit and delete buttons off the pages, then generate it again."
            if pages_need_writing else "") + (
            f" This generator has no setting for {' or '.join(_OPTION_LABELS[option] for option in not_available)}, "
            "so I left that out."
            if not_available else ""),
    }
