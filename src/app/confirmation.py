"""
Confirmation Flow
-----------------
Resuming pending dialogs (``common.pending_dialogs``).

When the user asks to create a new complete system but a non-trivial model
already exists for that diagram type, we store the pending creation and ask
whether to replace or keep the existing one; a GUI build first asks for the
generation mode. The answer may be routed to ANY state by the intent
classifier ("yes", "replace", "keep" …), so :func:`resume_pending` runs at the
top of every state body and hands the message to the open dialog's handler.
"""

import logging
import re
from dataclasses import replace
from typing import Any, List, Optional

from baf.core.session import Session

from protocol.adapters import parse_assistant_request
from conversation.session_helpers import reply_message, reply_payload, emit_webapp_generate_prompt
from common.session_keys import LAST_SUGGESTED_PROMPTS, UNIFIED_CLASSIFICATION
from common.flow_answers import FLOW_ANSWER_TOKENS as _FLOW_ANSWER_TOKENS
from common.flow_answers import normalize_flow_token as _normalize_flow_token
from common import pending_dialogs
from common.pending_dialogs import (
    AI_DESIGN_FAILED,
    PENDING_COMPLETE_SYSTEM,
    PENDING_GUI_CHOICE,
    PENDING_SMART_GEN_REPLACED_REQUEST,
    PENDING_WEBAPP_GENERATE,
)
from execution import execute_model_operation
from execution.model_operations import (
    FAILED,
    destructive_confirm_actions,
    existing_model_actions,
    gui_choice_actions,
    gui_choice_from_label,
    reoffer_gui_choice,
)
from execution.planning import _DIAGRAM_DEPENDENCIES, _clear_paused_plan_generation
from codegen.generation_handler import (
    _smart_gen_confirmation_decision,
    handle_pending_plan_generation_confirmation,
    handle_pending_smart_gen_confirmation,
)
from protocol.actions import Action, assistant_message
from utilities.original_request import remember_original_request

logger = logging.getLogger(__name__)


# The dialogs a quick-action click answers by its exact words, the reader of
# those words, and the intent recorded for the click.
_EXACT_ANSWERS = {
    pending_dialogs.GUI_CHOICE: (gui_choice_from_label, "create_complete_system_intent"),
    pending_dialogs.SMART_GEN: (_smart_gen_confirmation_decision, "generation_intent"),
}


def dialog_answer_verdict(session: Session, message: str) -> Optional[dict]:
    """Verdict fields for a click on a quick action that answers the open dialog
    by its exact words: the dialog decides it, so no classifier call is needed.
    None for anything else, a typed message included."""
    message = (message or "").strip()
    dialog = pending_dialogs.current(session)
    exact = _EXACT_ANSWERS.get(getattr(dialog, "kind", None))
    if exact is None or message not in (session.get(LAST_SUGGESTED_PROMPTS) or ()):
        return None
    read_answer, intent = exact
    answer = read_answer(message)
    if answer is None:
        return None
    return {
        "intent": intent,
        "pending_flow_action": "answer",
        "pending_flow_answer": answer,
        "reason": "Quick-action answer to the open question — decided by the dialog, no LLM call",
    }


# ------------------------------------------------------------------
# Keyword lists
# ------------------------------------------------------------------

# NOTE: 'delete'/'remove'/'clear'/'erase' were deliberately removed from the
# REPLACE list — they are ordinary edit verbs, so a brand-new request like
# "delete the Author class" was being consumed as a "replace" confirmation and
# silently wiping the model. Replace now requires explicit replace intent.
REPLACE_KEYWORDS = [
    'replace', 'yes', 'overwrite', 'new one', 'start fresh', 'fresh', 'confirm',
]
# NOTE: 'add' was removed for the same reason as 'delete'/'remove' above — it
# is an ordinary edit verb, so a pivot like "no, just add an email attribute to
# Customer" was consumed as a KEEP answer and the user's actual instruction
# discarded. 'no' moved to the WEAK tier: it only counts as a keep answer when
# the whole message is short and confirmation-shaped ("no", "no thanks") — in a
# longer message it is treated as a new request instead.
KEEP_KEYWORDS = [
    'keep', 'both', 'alongside', 'merge',
    "don't remove", 'do not remove',
]
_WEAK_KEEP_KEYWORDS = ['no']
_WEAK_KEEP_MAX_WORDS = 4
CANCEL_KEYWORDS = ['cancel', 'never mind', 'forget', 'stop', 'abort']
NEW_TAB_KEYWORDS = [
    'new tab', 'new diagram', 'another tab', 'separate', 'own tab',
    'different tab', 'create new', 'add tab', 'fresh tab',
]

# Negation markers — if the user negates a replace ("do not replace",
# "don't overwrite"), it must NOT be read as a replace answer.
_NEGATION_RE = re.compile(r"\b(?:no|not|never|none|cannot)\b|n['’]?t\b", re.IGNORECASE)


def keyword_matches(keyword: str, text: str) -> bool:
    """Whole-word / whole-phrase match of *keyword* in *text*.

    Substring matching caused silent data loss: 'replace' matched inside
    'do not replace', 'add' inside 'address', etc. Always match on word
    boundaries so a keyword only counts when it stands as its own token(s).
    """
    return bool(re.search(rf'\b{re.escape(keyword)}\b', text))


# ------------------------------------------------------------------
# GUI generation-mode choice
# ------------------------------------------------------------------

_AUTO_KEYWORDS = ['auto', '1', 'deterministic', 'fast', 'standard', 'default', 'basic', 'crud']
# The classifier verdict (valid_answers auto/llm/cancel) is the primary router;
# these keywords are the LLM-outage fallback. Older labels stay matched.
_LLM_KEYWORDS = ['ai-generated', 'llm', '2', 'personali', 'ai', 'experimental', 'custom', 'design']


def _build_auto_gui_message(
    request: Any, detected_gen: Optional[str] = None, offer_generation: bool = True,
) -> str:
    """Build the auto-generate GUI success message, naming the pages created.

    The deterministic ("auto") path builds one page per class on the frontend.
    We resolve the class diagram here so the assistant can CONFIRM completion
    and name the pages rather than only saying "Generating GUI…".

    Falls back to a generic completion message if the class diagram can't be
    resolved (the frontend still generates the GUI; we just can't name pages).
    """
    from routing.generation_signals import detect_generator_type
    from conversation.suggestions import get_artifact_label

    if detected_gen is None:
        detected_gen = detect_generator_type(getattr(request, "message", "") or "")
    from conversation.reply_copy import REFINE_SCREENS_PROMPT, continue_generating_prompt
    # Offer generation only when the user's own request asked for the app (a
    # web-app plan, PENDING_WEBAPP_GENERATE); screens laid out on their own get
    # a modeling follow-up (BESSER-PEARL/BESSER#747).
    if offer_generation:
        _follow_up = "\n\n" + continue_generating_prompt(get_artifact_label(detected_gen))
    else:
        _follow_up = "\n\n" + REFINE_SCREENS_PROMPT

    try:
        from utilities.model_resolution import resolve_class_diagram
        from utilities.class_metadata import extract_class_metadata

        class_diagram = resolve_class_diagram(request)
        class_metadata = extract_class_metadata(class_diagram) if class_diagram else []
        page_names = [
            c["name"] for c in class_metadata
            if isinstance(c, dict) and c.get("name")
        ]
    except Exception:  # pragma: no cover — defensive; never block on the message
        logger.debug("[GUIChoice] Could not resolve class names for auto-GUI message", exc_info=True)
        page_names = []

    if not page_names:
        return (
            "Every part of your app now has its own screen with a data view and "
            "quick action buttons." + _follow_up
        )

    shown = page_names[:6]
    names_str = ", ".join(f"**{n}**" for n in shown)
    if len(page_names) > 6:
        names_str += f" (+{len(page_names) - 6} more)"
    return (
        f"I built **{len(page_names)}** screen(s) for your app — {names_str}. "
        "Each one shows its data with quick action buttons." + _follow_up
    )


def _maybe_emit_webapp_prompt(session: Session) -> None:
    """Show the "generate the web app?" nudge if a web-app plan is awaiting it.

    A "create a web app" plan builds the model + GUI, then has its generation op
    STRIPPED at the plan source (planning.execute_planned_operations), which sets
    PENDING_WEBAPP_GENERATE. Because the generation op is gone, the GUI-choice's
    stored ``remaining_operations`` is empty and ``_resume_remaining_ops`` never
    runs — so whichever path finishes the GUI must consume the flag here and emit
    the prompt. Idempotent: the flag is cleared on the first emit, so calling this
    from both the resume tail and the GUI-choice tail is safe.
    """
    if pending_dialogs.get(session, PENDING_WEBAPP_GENERATE):
        pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
        emit_webapp_generate_prompt(session)


_RETRY_KEYWORDS = ['try again', 'try it again', 'retry', 'again']

# The keywords also occur in ordinary requests ("set the default currency ...",
# "design a Payment class"), so without a verdict they answer the screen
# question only in a short message that does not start like a request.
_GUI_ANSWER_KEYWORDS = _AUTO_KEYWORDS + _LLM_KEYWORDS + CANCEL_KEYWORDS
_GUI_KEYWORD_ANSWER_MAX_WORDS = 6
_REQUEST_START_RE = re.compile(
    r"(?:add|create|design|build|make|generate|model|draw|set|rename|delete|remove|change|update)\s+"
    r"(?!(?:it|them|these|those)\b)"
)


def _is_gui_answer(user_msg: str, keywords: List[str], max_words: int) -> bool:
    """True when *user_msg* is shaped like an answer that uses one of *keywords*."""
    token = _normalize_flow_token(user_msg)
    return (
        len(token.split()) <= max_words
        and not _REQUEST_START_RE.match(token)
        and any(keyword_matches(w, user_msg) for w in keywords)
    )


def _gui_keyword_answer(user_msg: str, pending: dict) -> Optional[str]:
    """"auto" / "llm" / "cancel" read from keywords, or None: only for a message
    the classifier gave no verdict on."""
    if pending.get(AI_DESIGN_FAILED) and _is_gui_answer(user_msg, _RETRY_KEYWORDS, _GUI_KEYWORD_ANSWER_MAX_WORDS):
        return "llm"
    if not _is_gui_answer(user_msg, _GUI_ANSWER_KEYWORDS, _GUI_KEYWORD_ANSWER_MAX_WORDS):
        return None
    for keywords, answer in ((CANCEL_KEYWORDS, "cancel"), (_AUTO_KEYWORDS, "auto"), (_LLM_KEYWORDS, "llm")):
        if any(keyword_matches(w, user_msg) for w in keywords):
            return answer
    return None


def handle_pending_gui_choice(session: Session) -> bool:
    """Process a pending GUI generation-mode choice, if one exists.

    Returns ``True`` when a pending choice was found **and** handled
    (caller should ``return``).  Returns ``False`` otherwise.
    """
    pending = pending_dialogs.get(session, PENDING_GUI_CHOICE)
    if not pending:
        return False

    request = parse_assistant_request(session)
    user_msg = (request.message or '').lower().strip()
    _uc = session.get(UNIFIED_CLASSIFICATION)

    # The choice buttons send their exact label, and a message that starts with
    # one ("Basic CRUD pages, thanks") is that answer. An exact label is
    # unambiguous, so it decides before the classifier, which on 2026-10-12
    # mapped "Experimental AI design" to the basic CRUD answer. Otherwise the
    # verdict decides; the keywords are only the outage fallback.
    answer = gui_choice_from_label(user_msg)
    if answer is None and not _no_verdict(_uc):
        if getattr(_uc, "pending_flow_action", None) == "new_request":
            logger.info("[GUIChoice] Classifier: message is a NEW REQUEST — abandoning the screen question")
            pending_dialogs.put(session, PENDING_GUI_CHOICE, None)
            pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
            return False
        if getattr(_uc, "pending_flow_action", None) == "answer":
            answer = getattr(_uc, "pending_flow_answer", None)
        if answer not in ("auto", "llm", "cancel"):
            reply_payload(session, assistant_message(
                "How should I create your screens: **Basic CRUD pages** or **Experimental AI design**?",
                suggestedActions=gui_choice_actions(),
            ))
            return True
    if answer is None:
        answer = _gui_keyword_answer(user_msg, pending)

    if answer == "cancel":
        pending_dialogs.put(session, PENDING_GUI_CHOICE, None)
        # No screens: the web-app plan that asked for them ends here too.
        pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
        reply_message(session, "Cancelled. No GUI was generated.")
        return True

    if answer is None:
        # No verdict, and the message doesn't look like a GUI choice answer.
        # Treat it as a brand-new request: clear the pending state and let
        # the normal processing pipeline handle it.
        logger.info(
            "[GUIChoice] Message doesn't match auto/llm/cancel — "
            "treating as new request, clearing pending state"
        )
        pending_dialogs.put(session, PENDING_GUI_CHOICE, None)
        # Also drop the web-app pause flag: the user broke out of the GUI flow
        # (e.g. a modify), so the next execute_planned_operations must NOT fire
        # the "Your screens are ready" prompt — the screens were never generated.
        pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
        return False  # Let normal state body handle the new request

    if answer == "auto":
        from routing.generation_signals import detect_generator_type
        from conversation.suggestions import get_post_spec_suggestions, get_suggested_actions

        remaining_ops = pending.get('remaining_operations')
        pending_dialogs.put(session, PENDING_GUI_CHOICE, None)
        logger.info("🔄 [GUIChoice] User chose AUTO-GENERATE (deterministic)")
        # Use the original request text (not the GUI-choice reply "1"/"auto") so
        # detect_generator_type can see keywords like "web application" or "database".
        _original_msg = pending.get('operation_request', '') or getattr(request, "message", "") or ""
        _detected_gen = detect_generator_type(_original_msg)
        # Generation is offered only for a web-app plan (the user asked for
        # the app); the flag is consumed here because this message carries
        # the prompt, so no later path repeats it.
        _offer_generation = bool(pending_dialogs.get(session, PENDING_WEBAPP_GENERATE))
        if _offer_generation:
            pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
            _suggestions = get_post_spec_suggestions(_detected_gen or "web_app")
        else:
            _suggestions = get_suggested_actions(
                diagram_type="GUINoCodeDiagram",
                operation_mode="complete_system",
                available_diagrams=["ClassDiagram"],
            )
        reply_payload(session, {
            "action": Action.AUTO_GENERATE_GUI,
            "diagramType": "GUINoCodeDiagram",
            # Frontend builds one page per class via autoGenerateGUIFromClassDiagram.
            # The message CONFIRMS completion naming the pages that were created.
            # suggestedActions give the user their next step.
            "message": _build_auto_gui_message(
                request, detected_gen=_detected_gen or "web_app",
                offer_generation=_offer_generation,
            ),
            "suggestedActions": _suggestions,
        })
        # Resume any remaining operations from the original plan
        if isinstance(remaining_ops, list) and remaining_ops:
            logger.info(f"[GUIChoice] Resuming {len(remaining_ops)} remaining op(s) after auto-generate")
            _resume_remaining_ops(
                session, remaining_ops, request,
                'GUINoCodeDiagram', 'complete_system',
                pending.get('operation_request', ''), pending,
            )
        # Note: _maybe_emit_webapp_prompt is intentionally NOT called here.
        # The artifact-aware follow-up is already embedded in the auto_generate_gui
        # message above, so a separate prompt would be premature and redundant.
        return True

    # LLM-driven path
    logger.info("🔄 [GUIChoice] User chose LLM-GENERATED (experimental)")
    stored_operation = pending.get('operation', {})
    stored_default_mode = pending.get('default_mode', 'complete_system')
    stored_replace = pending.get('_replace_existing')
    remaining_ops = pending.get('remaining_operations')

    # Restore the original request message for the operation. Use a copy:
    # ``request`` is the session-cached AssistantRequest, so mutating it in
    # place would corrupt the cached object for any later read this turn.
    working_request = replace(request, message=pending.get('operation_request', request.message))

    try:
        built = execute_model_operation(
            session=session,
            request=working_request,
            operation=stored_operation,
            default_mode=stored_default_mode,
            _skip_existing_check=True,
            _replace_existing=stored_replace,
            _skip_gui_choice=True,
        )
    except Exception as exc:
        logger.error(f"❌ [GUIChoice] Error executing LLM GUI generation: {exc}", exc_info=True)
        reoffer_gui_choice(session, pending, "Something went wrong while creating your screens. ")
        return True
    if not isinstance(built, str):
        # No screens came back and the failure text is already sent.
        reoffer_gui_choice(session, pending)
        return True
    pending_dialogs.put(session, PENDING_GUI_CHOICE, None)  # Clear only on success

    # Resume any remaining operations from the original plan
    if isinstance(remaining_ops, list) and remaining_ops:
        logger.info(f"[GUIChoice] Resuming {len(remaining_ops)} remaining op(s) after LLM generation")
        _resume_remaining_ops(
            session, remaining_ops, working_request,
            'GUINoCodeDiagram', stored_default_mode,
            pending.get('operation_request', ''), pending,
        )

    # Same web-app nudge as the auto path: the stripped generation leaves
    # remaining_ops empty, so emit the "generate the web app?" prompt here.
    _maybe_emit_webapp_prompt(session)
    return True


# ------------------------------------------------------------------
# Pending complete-system confirmation
# ------------------------------------------------------------------


# The replace/keep question stays open after a crash, so the answer can be given again.
_APPLY_ANSWER_FAILED = (
    "Something went wrong. You can try again by saying **replace**, **keep**, or **new tab**, "
    "or **cancel** to abort."
)


def handle_pending_system_confirmation(session: Session) -> bool:
    """Process a pending complete-system confirmation, if one exists.

    Returns ``True`` when a pending confirmation was found **and** handled
    (the caller should ``return`` immediately).  Returns ``False`` otherwise
    so the normal body logic can proceed.
    """
    pending = pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
    if not pending:
        return False

    request = parse_assistant_request(session)
    user_msg = (request.message or '').lower().strip()

    # ActiveFlow: the classifier judged this message WITH the pending question
    # in its context. Its verdict is PRIMARY; the keyword parsing below is the
    # LLM-outage fallback (verdict missing or unusable).
    _uc = session.get(UNIFIED_CLASSIFICATION)
    _flow_action = getattr(_uc, "pending_flow_action", None)
    _flow_answer = getattr(_uc, "pending_flow_answer", None)
    if _flow_action == "new_request":
        logger.info(
            "[PendingConfirm] Classifier: message is a NEW REQUEST — "
            "abandoning the confirmation")
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
        return False  # Let normal routing handle the new request

    if pending.get('destructive_modify'):
        return _answer_destructive_modify(session, pending, request, _uc, user_msg)

    # PIVOT GUARD: an edit instruction typed at the replace/keep prompt
    # ("add a Member class") can be labelled answer='keep' while the intent
    # verdict says modify_model_intent; honoring 'keep' would resume the
    # stashed create and bury the edit. The intent verdict wins: abandon the
    # confirmation and let the modify route normally.
    #
    # EXCEPT for bare flow-control tokens: the classifier also labels the
    # literal answers "replace"/"confirm" as modify_model_intent, and treating
    # them as a pivot loops forever. An answer token is never a pivot.
    _bare_answer = _normalize_flow_token(user_msg) in _FLOW_ANSWER_TOKENS
    if (
        _flow_action == "answer"
        and getattr(_uc, "intent", None) == "modify_model_intent"
        and not _bare_answer
    ):
        logger.info(
            "[PendingConfirm] Modify-intent verdict at the replace/keep "
            "prompt — treating as a PIVOT, abandoning the confirmation")
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
        return False
    # With a verdict its answer decides; one that is no answer to this question
    # asks it again. The keywords below are only the outage fallback.
    _verdict_usable = not _no_verdict(_uc)
    _can_add_tab = bool(pending.get('can_add_tab'))
    if _verdict_usable and (
        _flow_action != "answer"
        or _flow_answer not in ("replace", "keep", "cancel") + (("new_tab",) if _can_add_tab else ())
    ):
        reply_payload(session, assistant_message(
            "A model already exists here. Should I **replace** it, **keep** it and add alongside"
            + (", create it in a **new diagram tab**" if _can_add_tab else "")
            + ", or **cancel**?",
            suggestedActions=existing_model_actions(_can_add_tab),
        ))
        return True

    if _verdict_usable:
        wants_cancel = _flow_answer == "cancel"
    else:
        wants_cancel = any(keyword_matches(w, user_msg) for w in CANCEL_KEYWORDS)
    if wants_cancel:
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
        reply_message(session, "Cancelled. Your existing model is unchanged.")
        return True

    if _verdict_usable:
        wants_new_tab = _flow_answer == "new_tab"
        wants_replace = _flow_answer == "replace"
        wants_keep = _flow_answer == "keep"
    else:
        wants_new_tab = pending.get('can_add_tab', False) and any(keyword_matches(w, user_msg) for w in NEW_TAB_KEYWORDS)
        wants_replace = any(keyword_matches(w, user_msg) for w in REPLACE_KEYWORDS)
        wants_keep = any(keyword_matches(w, user_msg) for w in KEEP_KEYWORDS)
        if not wants_keep and len(user_msg.split()) <= _WEAK_KEEP_MAX_WORDS:
            # Short, confirmation-shaped replies ("no", "no thanks") count as
            # keep; a long message containing 'no' is a new request.
            wants_keep = any(keyword_matches(w, user_msg) for w in _WEAK_KEEP_KEYWORDS)

        # BLOCKER safety guard (keyword path only — the classifier reads
        # negation natively): replacing DESTROYS the user's existing model, so
        # only do it on an UNAMBIGUOUS replace. Any keep signal, or any
        # negation ("no, keep my model, do not replace it"), downgrades to
        # keep.
        if wants_replace and (wants_keep or _NEGATION_RE.search(user_msg)):
            wants_replace = False
            wants_keep = True

    if not wants_replace and not wants_keep and not wants_new_tab:
        # The user's message doesn't look like a confirmation answer.
        # Treat it as a brand-new request: clear the pending state and let
        # the normal processing pipeline handle it.
        logger.info(
            "[PendingConfirm] Message doesn't match replace/keep/new-tab/cancel — "
            "treating as new request, clearing pending state"
        )
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
        return False  # Let normal state body handle the new request

    # --- User answered: execute the stored creation -----------------------

    # ── Pre-computed payload path (file uploads) ──────────────────────
    # File conversions (PDF, PlantUML, images) produce a ready-to-send
    # payload.  We just need to stamp replaceExisting / create_new_tab.
    precomputed = pending.get('precomputed_payload')
    if precomputed is not None:
        precomputed = dict(precomputed)  # Shallow copy to avoid mutating stored state
        stored_diagram_type = pending.get('diagram_type', 'ClassDiagram')
        if wants_new_tab:
            logger.info(f"🔄 [PendingConfirm] File upload: user chose NEW TAB for {stored_diagram_type}")
            reply_payload(session, {
                "action": Action.CREATE_DIAGRAM_TAB,
                "diagramType": stored_diagram_type,
            })
            precomputed["replaceExisting"] = True
        elif wants_replace:
            logger.info(f"🔄 [PendingConfirm] File upload: user chose REPLACE for {stored_diagram_type}")
            precomputed["replaceExisting"] = True
        else:
            logger.info(f"🔄 [PendingConfirm] File upload: user chose KEEP for {stored_diagram_type}")
            precomputed["replaceExisting"] = False

        reply_payload(session, precomputed)
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
        return True

    # Re-execute the stored operation with the original parameters.
    stored_message = pending.get('message', '')
    stored_diagram_type = pending.get('diagram_type', 'ClassDiagram')
    stored_operation = pending.get('operation', {})
    stored_default_mode = pending.get('default_mode', 'complete_system')

    # Rebuild a minimal request that carries the stored message. Use a copy:
    # ``request`` is the session-cached AssistantRequest, so mutating it in
    # place would corrupt the cached object for any later read this turn.
    working_request = replace(request, message=stored_message)

    # ── New tab path ──────────────────────────────────────────────────
    if wants_new_tab:
        logger.info(f"🔄 [PendingConfirm] User chose NEW TAB for {stored_diagram_type}")
        try:
            result = execute_model_operation(
                session=session,
                request=working_request,
                operation=stored_operation,
                default_mode=stored_default_mode,
                _skip_existing_check=True,
                _replace_existing=True,  # New tab is empty, replace is fine
                _create_new_tab=True,
            )
            pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
        except Exception as exc:
            logger.error(f"❌ [PendingConfirm] Error after new tab creation: {exc}", exc_info=True)
            reply_message(session, _APPLY_ANSWER_FAILED)
            return True

        # Resume remaining operations same as replace/keep path
        failed_types = _failed_types(session, result, stored_diagram_type)
        remaining_ops = pending.get('remaining_operations')
        if isinstance(remaining_ops, list) and remaining_ops:
            logger.info(
                f"[PendingConfirm] Resuming {len(remaining_ops)} remaining operation(s) "
                f"after new tab creation"
            )
            _resume_remaining_ops(
                session, remaining_ops, working_request,
                stored_diagram_type, stored_default_mode, stored_message, pending,
                failed_types=failed_types,
            )

        return True

    # ── Replace / Keep path ───────────────────────────────────────────
    replace_existing = wants_replace

    if replace_existing:
        logger.info(f"🔄 [PendingConfirm] User chose REPLACE for {stored_diagram_type}")
    else:
        logger.info(f"🔄 [PendingConfirm] User chose KEEP for {stored_diagram_type}")

    try:
        result = execute_model_operation(
            session=session,
            request=working_request,
            operation=stored_operation,
            default_mode=stored_default_mode,
            _skip_existing_check=True,
            _replace_existing=replace_existing,
        )
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)  # Clear only on success
    except Exception as exc:
        logger.error(f"❌ [PendingConfirm] Error executing stored operation: {exc}", exc_info=True)
        reply_message(session, _APPLY_ANSWER_FAILED)
        return True

    # ── Resume remaining operations from the original plan ───────────
    failed_types = _failed_types(session, result, stored_diagram_type)
    remaining_ops = pending.get('remaining_operations')
    if isinstance(remaining_ops, list) and remaining_ops:
        logger.info(
            f"[PendingConfirm] Resuming {len(remaining_ops)} remaining operation(s) "
            f"from original plan"
        )
        _resume_remaining_ops(
            session, remaining_ops, working_request,
            stored_diagram_type, stored_default_mode, stored_message, pending,
            failed_types=failed_types,
        )

    return True


def _failed_types(session: Session, result: Any, diagram_type: str) -> set:
    """The stored build's type when it failed, as the planned path counts it:
    a failure disarms the plan-paused generator."""
    if result is not FAILED:
        return set()
    _clear_paused_plan_generation(session)
    return {diagram_type}


# The replies that apply a destructive edit: the Confirm button (it sends
# "confirm") or a bare yes of at most two words. Anything longer may hide a
# refusal the classifier misread, so it is asked again once.
_DESTRUCTIVE_AFFIRMATIVES = {"yes", "ok", "confirm", "oui", "ja", "sí", "si", "sim"}
_DESTRUCTIVE_REASKED = "reasked"


def _is_bare_affirmative(message: str) -> bool:
    words = _normalize_flow_token(message).split()
    return 0 < len(words) <= 2 and all(w in _DESTRUCTIVE_AFFIRMATIVES for w in words)


def _answer_destructive_modify(session: Session, pending: dict, request: Any, uc: Any, user_msg: str) -> bool:
    """Answer the question stored by model_operations._build_destructive_modify_confirmation
    ("that change would remove most of your model"): apply the stored payload,
    ask again with the buttons, or discard it so the model stays untouched."""
    if _no_verdict(uc):
        wants_cancel = any(keyword_matches(w, user_msg) for w in CANCEL_KEYWORDS)
    else:
        wants_cancel = (getattr(uc, "pending_flow_action", None) == "answer"
                        and getattr(uc, "pending_flow_answer", None) == "cancel")

    if not wants_cancel and _is_bare_affirmative(user_msg):
        stored_payload = pending.get('precomputed_payload')
        if isinstance(stored_payload, dict):
            logger.info("🔄 [PendingConfirm] User confirmed destructive modify_model — applying stored plan")
            reply_payload(session, stored_payload)
        else:
            reply_message(
                session,
                "Something went wrong — the pending change is no longer available. "
                "Please try again.",
            )
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)

        # One step of a larger plan (execution/planning.py stashes
        # 'remaining_operations' on the pending dict): resume the rest.
        remaining_ops = pending.get('remaining_operations')
        if isinstance(remaining_ops, list) and remaining_ops:
            stored_diagram_type = pending.get('diagram_type', 'ClassDiagram')
            stored_message = pending.get('original_message', request.message)
            working_request = replace(request, message=stored_message)
            logger.info(
                f"[PendingConfirm] Resuming {len(remaining_ops)} remaining operation(s) "
                "after destructive-modify confirmation"
            )
            _resume_remaining_ops(
                session, remaining_ops, working_request,
                stored_diagram_type, 'modify_model', stored_message, pending,
            )
        return True

    if not wants_cancel and not pending.get(_DESTRUCTIVE_REASKED):
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {**pending, _DESTRUCTIVE_REASKED: True})
        reply_payload(session, assistant_message(
            "This change removes most of your model, so I apply it only on a clear yes. "
            "**Confirm** to go ahead, or **cancel** to keep your model as is.",
            suggestedActions=destructive_confirm_actions(),
        ))
        return True

    logger.info("[PendingConfirm] User declined destructive modify_model — discarding plan")
    reply_message(session, "Cancelled — no changes were made. Your model is unchanged.")
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, None)
    return True


def _no_verdict(uc: Any) -> bool:
    """True when the classifier gave no verdict on this message: none was
    cached, or its call failed (the error fallback)."""
    return uc is None or (
        getattr(uc, "intent", None) == "fallback_intent"
        and (getattr(uc, "reason", None) or "").startswith("[classifier-error]")
    )


def _resume_remaining_ops(
    session: Session,
    remaining_ops: list,
    working_request: Any,
    stored_diagram_type: str,
    stored_default_mode: str,
    stored_message: str,
    pending: dict,
    failed_types: frozenset = frozenset(),
) -> None:
    """Execute remaining operations that were queued behind a pending confirmation.
    A step built from a diagram in ``failed_types`` (or one that fails here) is skipped."""
    from orchestrator.request_builders import build_request_for_target

    # Rebuild the working request so subsequent operations see the
    # just-created diagram in context.
    resume_request = working_request
    if stored_diagram_type:
        resume_request = build_request_for_target(working_request, stored_diagram_type)

    failed = set(failed_types)
    all_built = not failed  # no step stopped for a question, failed or raised
    for op_idx, remaining_op in enumerate(remaining_ops):
        if not isinstance(remaining_op, dict):
            continue
        op_type = remaining_op.get('type')
        if op_type == 'model':
            op_diagram = remaining_op.get('diagramType')
            if _DIAGRAM_DEPENDENCIES.get(op_diagram, set()) & failed:
                logger.info("[PendingConfirm] Skipping %s: the diagram it is built from failed", op_diagram)
                all_built = False
                failed.add(op_diagram)
                _clear_paused_plan_generation(session)
                continue
            try:
                result = execute_model_operation(
                    session=session,
                    request=resume_request,
                    operation=remaining_op,
                    default_mode=stored_default_mode,
                )
                if result is FAILED:
                    # Its failure is already said; the steps after it still run.
                    all_built = False
                    failed.add(op_diagram)
                    _clear_paused_plan_generation(session)
                    continue
                if result is None:
                    all_built = False
                    # This operation stored a new pending confirmation.
                    # Save the rest of the remaining ops so they can be
                    # resumed after the user responds to the new prompt.
                    leftover = [
                        op for op in remaining_ops[op_idx + 1:]
                        if isinstance(op, dict)
                    ]
                    if leftover:
                        # Check both pending types — the operation may have
                        # stored either a system confirmation or a GUI choice.
                        for key in (PENDING_COMPLETE_SYSTEM, PENDING_GUI_CHOICE):
                            new_pending = pending_dialogs.get(session, key)
                            if isinstance(new_pending, dict):
                                new_pending['remaining_operations'] = leftover
                                new_pending['original_message'] = (
                                    pending.get('original_message', stored_message)
                                )
                                pending_dialogs.put(session, key, new_pending)
                                logger.info(
                                    f"[PendingConfirm] Nested pending stored in {key} with "
                                    f"{len(leftover)} remaining op(s)"
                                )
                                break
                    break
                if isinstance(result, str) and result:
                    resume_request = build_request_for_target(resume_request, result)
            except Exception as exc:
                all_built = False
                failed.add(op_diagram)
                _clear_paused_plan_generation(session)
                logger.error(
                    f"[PendingConfirm] Error executing remaining operation "
                    f"{remaining_op}: {exc}",
                    exc_info=True,
                )
                reply_message(
                    session,
                    "Something went wrong while processing a follow-up operation. "
                    "Please try again.",
                )
        elif op_type == 'generation':
            from codegen.generation_handler import handle_generation_request
            from orchestrator.request_builders import build_generation_request
            from conversation.session_helpers import reply_payload

            # Defensive net: a web-app plan's generation is normally STRIPPED at
            # the source (planning.execute_planned_operations), so a generation op
            # rarely survives into a post-GUI resume. But if one ever does, defer
            # it — never auto-run generation right after a GUI build.
            if stored_diagram_type == 'GUINoCodeDiagram':
                logger.info("[GUIChoice] Deferring web-app generation — asking the user to generate")
                pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
                emit_webapp_generate_prompt(session)
                break  # Stop here; the user drives generation explicitly.

            gen_type = remaining_op.get('generatorType')
            if isinstance(gen_type, str) and gen_type:
                gen_req = build_generation_request(
                    resume_request,
                    generator_type=gen_type,
                    config=remaining_op.get('config') if isinstance(remaining_op.get('config'), dict) else {},
                )
                try:
                    gen_response = handle_generation_request(session, gen_req)
                    if isinstance(gen_response, dict):
                        reply_payload(session, gen_response)
                except Exception as exc:
                    logger.error(
                        f"[PendingConfirm] Error executing remaining generation: {exc}",
                        exc_info=True,
                    )
                    reply_message(
                        session,
                        "Something went wrong while running code generation. "
                        "Please try again.",
                    )

    # Web-app pause (GUI-choice path): the GUI was just built and its generation
    # was stripped at the plan source, so show the "generate the web app?" prompt
    # here. Non-web-app resumes leave the flag unset and skip this. A screen
    # step that asked its question or failed has built no screens yet.
    if all_built:
        _maybe_emit_webapp_prompt(session)


# ------------------------------------------------------------------
# Resume handlers
# ------------------------------------------------------------------

# One handler per pending dialog, tried in pending_dialogs.PRECEDENCE order.
# A handler returns True when it consumed the message (the turn ends there) and
# False when the message is not an answer to it; it has then either left its
# dialog open or abandoned it, and the next open dialog is tried.
#
# The generator dialog's handler takes only an EXACT yes/ok/generate/no to the
# plan-pause question, so it fires (or cancels) the stashed generator whichever
# state the classifier routed it to (a bare "ok" is often stamped
# decline_intent). Menu and settings answers, and every other reply while a
# generator or Spec-Driven run is pending, reach handle_generation_request
# through routing instead: the pending gate in json_intent_matches,
# should_route_to_generation and decline_body's handoff.
RESUME_HANDLERS = {
    pending_dialogs.GUI_CHOICE: handle_pending_gui_choice,
    pending_dialogs.SYSTEM_CONFIRMATION: handle_pending_system_confirmation,
    pending_dialogs.SMART_GEN: handle_pending_smart_gen_confirmation,
    pending_dialogs.GENERATOR: handle_pending_plan_generation_confirmation,
}


def follow_conversation(session: Session, request: Any) -> None:
    """A message from another editor conversation (a project switch, a new chat)
    closes the dialogs the previous one opened, and their quick actions. An open
    Spec-Driven card gives back the request it replaced, as a cancel does."""
    replaced = pending_dialogs.get(session, PENDING_SMART_GEN_REPLACED_REQUEST)
    if pending_dialogs.follow_conversation(session, getattr(request, "session_id", None)):
        session.set(LAST_SUGGESTED_PROMPTS, None)
        if isinstance(replaced, dict):
            remember_original_request(session, replaced.get("request") or "", replaced.get("project"))


def resume_pending(session: Session) -> bool:
    """Hand the message to the open dialogs in precedence order.

    Returns ``True`` when one consumed it (the caller should ``return``).
    A frontend_event callback answers no dialog and leaves them all open.
    """
    if parse_assistant_request(session).action == Action.FRONTEND_EVENT:
        return False
    for kind in pending_dialogs.PRECEDENCE:
        if pending_dialogs.is_open(session, kind) and RESUME_HANDLERS[kind](session):
            return True
    return False
