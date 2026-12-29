"""
State Bodies & Transition Wiring
---------------------------------
All BESSER agent state-body functions and the helper that wires
intent → state transitions.

Call :func:`register_all` from ``modeling_agent.py`` after the states
have been created.
"""

import functools
import json
import logging
from contextlib import nullcontext
from typing import Any, Optional

from baf.core.session import Session
from baf.library.transition.events.base_events import ReceiveMessageEvent
from baf.nlp.rag.rag import RAGMessage

from common.agent_config import LLM_MAX_TOKENS_TEXT, LLM_TEXT_TEMPERATURE, TRACE_QA_PROJECT_SUMMARY_MAX_CHARS
from common.errors import ModelRefusal, classify_error, get_recovery_hint
from conversation import agent_context as ctx
from llm.model_config import MODEL_GENERATION_SMALL
from llm.provider import LLMProvider
from llm.tracking import call_site, get_tracker, usage_caps
from llm.tracking.turn_usage import SERVER_PROVIDER
from protocol.adapters import parse_assistant_request
from protocol.types import AssistantRequest
from protocol.message_limits import UserMessageTooLong
from protocol.v4_to_v3 import ModelConversionError
from memory import get_memory, memory_session_key
from routing.generation_signals import remember_repo_recap
from conversation.session_helpers import (
    begin_turn_usage,
    reply_message,
    reply_payload,
    replay_last_reply,
    reply_show_trace,
    reply_undo_last_change,
    stream_llm_reply,
    stream_llm_response,
    user_key_reply,
    json_intent_matches,
    json_no_intent_matched,
)
from app.confirmation import (
    dialog_answer_verdict, follow_conversation, handle_pending_gui_choice, resume_pending,
)
from execution import execute_planned_operations
from execution.model_operations import GUI_CHOICE_IN_REQUEST
from ingestion.file_handling import handle_file_attachments
from diagram_handlers.registry.metadata import get_diagram_type_info
from codegen.generation_handler import (
    handle_generation_request,
    should_route_to_generation,
)
from orchestrator import default_diagram_type
from prompts import describe_model as describe_prompts
from prompts import fallback as fallback_prompts
from prompts import modeling_help as help_prompts
from prompts import traceability as trace_prompts
from prompts import uml_rag as uml_prompts
from prompts.gui import UNDO_GUI_REPLY
from utilities.model_context import detailed_model_summary, is_diagram_nontrivial
from utilities.trace_digest import pick_focus_artifact, render_trace_digest
from utilities.user_metamodel import format_user_metamodel_guide
from routing import guards
from routing.intents import GENERATION_INTENT_NAME
from common.session_keys import (
    HAS_GREETED,
    UNIFIED_CLASSIFICATION,
)
from common import pending_dialogs
from common.pending_dialogs import PENDING_COMPLETE_SYSTEM
from conversation.reply_copy import (
    DECLINE_ACK as _DECLINE_ACK,
    META_ANSWER as _META_ANSWER,
    OUT_OF_SCOPE_REDIRECT as _OUT_OF_SCOPE_REDIRECT,
    unsupported_editor_reply,
    TRACE_NOT_AVAILABLE as _TRACE_NOT_AVAILABLE,
    TRACE_NOTHING_RECORDED as _TRACE_NOTHING_RECORDED,
    TRACE_QUESTION_EMPTY as _TRACE_QUESTION_EMPTY,
)
from routing.unified_classifier import get_or_classify
from protocol.actions import Action

try:
    from llm.provider import get_provider as _get_llm_provider
except ImportError:  # pragma: no cover — test env without BAF stack
    _get_llm_provider = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _text_reply(llm: Any, prompt: str) -> str:
    """One free-text call on the text LLM *llm*, on the user's key when one
    is active (the token cap and temperature mirror ``gpt_text``'s own)."""
    return LLMProvider(llm).complete(
        prompt, temperature=LLM_TEXT_TEMPERATURE, max_tokens=LLM_MAX_TOKENS_TEXT,
    )


def _conversation_memory(session: Session, request: AssistantRequest):
    """This conversation's memory (created with the summarizer), rebuilt from
    the client's ``recentHistory`` when the server no longer holds it.

    The client sends its latest turns on the first message after a
    (re)connect. They seed only an EMPTY memory (a restart, a conversation
    reaped while the tab was gone), before the new message is recorded and
    before the classifier reads the history; a memory that already holds the
    conversation keeps what the server recorded and ignores them.
    """
    key = memory_session_key(session, request)
    summarizer = getattr(ctx, 'gpt_text', None)
    summarize_fn = functools.partial(_text_reply, summarizer) if summarizer else None
    mem = get_memory(key, summarizer=summarize_fn)
    if request.recent_history:
        seeded = mem.seed(request.recent_history)
        if seeded:
            logger.info(
                "[Memory:%s] Rebuilt the conversation from the client's recent history (%d turn(s))",
                key, seeded,
            )
    return mem


# ------------------------------------------------------------------
# Common preamble helper
# ------------------------------------------------------------------

def _ensure_unified_classification(session: Session) -> bool:
    """Priority-0 transition hook: populates the per-message classifier cache.

    Normally returns False. Oversized messages, and messages whose turn starts
    past a chat cap on the server key, return True to enter the current
    state's preamble, which reports the rejection without an LLM call.
    The normal purpose is the side effect: one LLM call
    per message that sets ``session[UNIFIED_CLASSIFICATION]``, so the
    subsequent ``json_intent_matches`` transitions read our classifier's
    verdict.

    Runs for pending-flow replies TOO (ActiveFlow): the classifier sees
    the pending question in its context and judges answer-vs-new-request
    — that verdict is what lets ``json_intent_matches`` route a pivot
    normally instead of trapping it in the asking state. Skips only when
    the session already has a cached classification for this event id.

    It also opens the event's LLM-usage totals (``llmUsage``) before the
    classifier call, the turn's first.
    """
    begin_turn_usage(session)
    try:
        request = parse_assistant_request(session)
        follow_conversation(session, request)
        if request.recent_history:
            # Before the classifier reads the conversation history.
            try:
                _conversation_memory(session, request)
            except Exception as exc:
                logger.warning("Rebuilding conversation memory from the client failed: %s", exc)
        if guards.skips_classification(request):
            # The previous message's verdict must not answer an open question.
            session.set(UNIFIED_CLASSIFICATION, None)
            return False
        if getattr(request, "action", None) != Action.FRONTEND_EVENT and usage_caps.turn_refusal() is not None:
            return True
        provider = _get_llm_provider() if _get_llm_provider else None
        classification = get_or_classify(
            session, request, provider, dialog_answer_verdict(session, request.message))
        logger.info(
            "unified classifier: intent=%s generation_route=%s generator_type=%s reason=%s",
            classification.intent,
            classification.generation_route,
            classification.generator_type,
            classification.reason,
        )
    except (UserMessageTooLong, ModelConversionError):
        return True
    except Exception:
        logger.exception("unified classifier hook failed; this message has no verdict")
        # The previous message's verdict must not route or plan this one.
        session.set(UNIFIED_CLASSIFICATION, None)
    return False


def _common_preamble(session: Session) -> Optional[AssistantRequest]:
    """Run the shared preamble checks for every state body.

    Returns the parsed :class:`AssistantRequest` if the message should be
    handled normally, or ``None`` if a pending flow or file attachment
    already consumed it.
    """
    # The same totals the transition hook opened; a voice or plain-text event,
    # which never passes that hook, opens them here.
    begin_turn_usage(session)
    # Reconnect recovery: the frontend re-requests its last completed reply after
    # a mid-generation WebSocket reconnect dropped it. Re-send the buffered reply
    # and stop — never re-run generation or consume a pending flow.
    try:
        _replay_req = parse_assistant_request(session)
    except (UserMessageTooLong, ModelConversionError) as error:
        # reply_message parses the request again; use the wire envelope here
        # so rejection itself cannot recurse into the same parsing error.
        session.reply(json.dumps({"action": Action.ASSISTANT_MESSAGE, "message": str(error), "isError": True}))
        return None
    if getattr(_replay_req, "action", None) == Action.REPLAY_LAST_RESPONSE:
        replay_last_reply(session, _replay_req)
        return None
    # The platform checked the chat caps when the message arrived; a turn that
    # waited behind others is checked again now, before its body calls a model.
    # Frontend-event callbacks make no model call and must not be dropped.
    if getattr(_replay_req, "action", None) != Action.FRONTEND_EVENT:
        cap_refusal = usage_caps.turn_refusal()
        if cap_refusal is not None:
            reply_payload(session, cap_refusal)
            return None
    follow_conversation(session, _replay_req)
    remember_repo_recap(session)

    # The answer to an open question (replace/keep, GUI mode, a run
    # confirmation, the plan-pause go-ahead) is consumed here, whichever state
    # the classifier routed it to.
    replace_question_open = bool(pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM))
    if resume_pending(session):
        return None
    # A new request dropped the replace/keep question. A clarifying question
    # now would store nothing; a create asks replace/keep again itself.
    replace_question_dropped = (
        replace_question_open
        and not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
    )

    request = parse_assistant_request(session)

    if getattr(request, "action", None) != Action.FRONTEND_EVENT and handle_file_attachments(session, request):
        return None

    # Record user message in conversation memory. Keyed on the stable
    # payload sessionId so memory survives WebSocket reconnects. A
    # frontend_event's message is the editor's text, not the user's.
    if request.message and getattr(request, "action", None) != Action.FRONTEND_EVENT:
        try:
            _conversation_memory(session, request).add_user(request.message)
        except Exception as exc:
            logger.debug(f"Recording user message in memory failed (best-effort): {exc}")

    # Ask-instead-of-guess: when the classifier judges the request genuinely
    # ambiguous (no resolvable referent, two readings, missing target the
    # workspace can't supply), stream its clarifying question and stop rather
    # than guessing a destructive mutation. Conservative by design — the
    # classifier is told to bias toward acting. Cached classification, so no
    # extra LLM call. Never fires on frontend_event callbacks; pending flows
    # were already handled above.
    if request.message and getattr(request, "action", None) != Action.FRONTEND_EVENT:
        try:
            _uc = get_or_classify(
                session, request,
                _get_llm_provider() if _get_llm_provider else None,
            )
            if getattr(_uc, "needs_clarification", False) and not (
                replace_question_dropped
                and getattr(_uc, "intent", None) == "create_complete_system_intent"
            ):
                _q = (getattr(_uc, "clarifying_question", None) or "").strip()
                if _q:
                    reply_message(session, _q)
                    return None
        except Exception as _clarify_err:
            logger.debug(f"clarify check skipped (best-effort): {_clarify_err}")

    return request


# ------------------------------------------------------------------
# "What's next" suggestions (powered by the suggestion engine)
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# Quick info responses (no LLM call needed)
# ------------------------------------------------------------------

_QUICK_RESPONSES = {
    "what_is_besser": (
        "**BESSER** (Better Smart Software Engineering Research) is an open-source "
        "low-code platform for building software through model-driven engineering.\n\n"
        "It lets you:\n"
        "- Design domain models visually (class diagrams, state machines, GUIs, agents, quantum circuits, "
        "BPMN processes, component and deployment diagrams)\n"
        "- Generate production code automatically (Django, FastAPI, React, SQL, and more), "
        "or any other kind of app, such as a mobile or desktop app, written by AI from your model\n"
        "- Deploy full-stack web applications from your models\n\n"
        "Learn more at [besser.readthedocs.io](https://besser.readthedocs.io/) "
        "or try the online editor at [editor.besser-pearl.org](https://editor.besser-pearl.org/)."
    ),
    "what_can_you_do": (
        "Here's everything I can help you with:\n\n"
        "**Create diagrams:**\n"
        "- **Class Diagrams** — *\"Create an e-commerce system with customers, orders, and products\"*\n"
        "- **State Machines** — *\"Create an order processing workflow\"*\n"
        "- **Object Diagrams** — *\"Create instances of my classes\"*\n"
        "- **GUI / Web UI** — *\"Design a dashboard for my Product class\"*\n"
        "- **Agent Diagrams** — *\"Create a pizza-ordering chatbot agent\"*\n"
        "- **Quantum Circuits** — *\"Create Grover's search algorithm\"*\n"
        "- **BPMN Diagrams** — *\"Model an order fulfillment process\"*\n"
        "- **User Profiles** — *\"Create a target user profile for elderly users with sight issues\"*\n"
        "- **Component Diagrams** — *\"Create a component diagram for a RAG agent swarm\"*\n"
        "- **Deployment Diagrams** — *\"Create a deployment diagram for agent services\"*\n\n"
        "**Modify diagrams:**\n"
        "- *\"Add email attribute to User\"*, *\"Rename Order to Purchase\"*, *\"Add a transition from Idle to Active\"*\n\n"
        "**Generate code:**\n"
        "- *\"Generate Django\"*, *\"Generate SQLAlchemy\"*, *\"Generate a web app\"*\n"
        "- Any other kind of app from your model: *\"Generate a mobile app\"*, "
        "*\"a Windows desktop app\"*, *\"a Python CLI\"*, a game…\n\n"
        "**Other:**\n"
        "- *\"Describe my diagram\"* — I'll analyze what you've built\n"
        "- *\"What is an association class?\"* — I can explain UML concepts\n"
        "- *\"Which code was generated from Book?\"*, *\"What is out of date?\"* — I answer "
        "questions about your project's history when trace recording is on\n"
        "- Attach a **PlantUML file** or **diagram image** and I'll convert it\n"
        "- Attach a **screenshot or mockup** of a page and I'll build it as a GUI\n"
        "- I reply in the language you write in\n\n"
        "What would you like to do?"
    ),
    "help": (
        "**Quick Start Guide:**\n\n"
        "1. **Describe your system** in plain language — I'll create the diagram\n"
        "   *Example: \"Create a library system with books, authors, and members\"*\n\n"
        "2. **Refine it** by asking for changes\n"
        "   *Example: \"Add a phone attribute to Member\"* or *\"Add inheritance between DigitalBook and Book\"*\n\n"
        "3. **Generate code** when you're ready\n"
        "   *Example: \"Generate a web app\"*, *\"Generate a mobile app\"* or *\"Generate a desktop app\"*\n\n"
        "**Tips:**\n"
        "- Be specific about what you want — more detail = better results\n"
        "- I support 10 diagram types: Class, State Machine, Object, GUI, Agent, "
        "Quantum Circuit, BPMN, User Profile, Component, and Deployment\n"
        "- You can switch between diagram types anytime\n"
        "- Ask *\"What can you do?\"* for a full list of capabilities"
    ),
    "how_to_run": (
        "**Running what you generated:**\n\n"
        "If the download is a zip file, **unzip** it first. Then:\n\n"
        "- If it has a **README**, follow it: it has the exact commands.\n"
        "- If it has a **`start.py`**, `python3 start.py` (`python start.py` on Windows) starts the app.\n"
        "- If it has a **`docker-compose.yml`**, `docker compose up --build` starts the app.\n\n"
        "None of these? Tell me what you generated, and I'll give you the commands for it."
    ),
}

def _check_quick_response(session: Session, message: str) -> Optional[str]:
    """The canned reply for a message with no verdict (the classifier failed
    or found no fit) that matches a quick-response pattern, else None. A
    verdict is final: its state answers it."""
    if getattr(session.get(UNIFIED_CLASSIFICATION), "intent", None) not in (None, "fallback_intent"):
        return None
    key = guards.quick_response_key(message)
    return _QUICK_RESPONSES[key] if key else None


# ------------------------------------------------------------------
# Global fallback
# ------------------------------------------------------------------

def _fallback_llm_reply(session: Session, user_message: str) -> None:
    """LLM answer for an unclassifiable message. Shared by the global fallback
    and by greetings_body when it receives another state's fallback traffic."""
    try:
        prompt = fallback_prompts.fallback_prompt(user_message)
        stream_llm_response(session, ctx.gpt_text, prompt)
    except Exception as e:
        logger.error(f"❌ Error in fallback LLM reply: {e}")
        reply_message(
            session,
            "I'm not sure how to help with that. Try asking me to create a class, "
            "design a system, build a quantum circuit, or modify your diagram.",
        )


def global_fallback_body(session: Session):
    """Handle unrecognized messages."""
    request = _common_preamble(session)
    if request is None:
        return

    user_message = request.message or "your message"

    # Check for quick info responses first (no LLM needed)
    quick = _check_quick_response(session, user_message)
    if quick:
        reply_message(session, quick)
        return

    _fallback_llm_reply(session, user_message)


# ------------------------------------------------------------------
# Greetings
# ------------------------------------------------------------------

GREETING_MESSAGE = (
    "Hi! I'm your BESSER modeling assistant. Describe your domain in plain "
    "words and I'll build the model with you, then refine it as you go.\n\n"
    "Try something like:\n"
    "- *\"a library with books, members and loans\"*\n"
    "- *\"add a due date to Loan\"*\n"
    "- *\"a state machine for an order's lifecycle\"*\n"
    "- *\"a pizza-ordering chatbot\"*\n\n"
    "I can also describe or review a model, design a quantum circuit, import a "
    "PlantUML / diagram image, or build a GUI from a screenshot or mockup. When "
    "you ask for it, I generate code too (SQL, Django, FastAPI, SQLAlchemy…) or "
    "a whole web, mobile or desktop app. I reply in the language you write in.\n\n"
    "What would you like to model today?"
)


def greetings_body(session: Session):
    """Send a greeting message when the user first connects or says hello."""

    if session.event is None:
        return

    request = _common_preamble(session)
    if request is None:
        return

    # Without a verdict, "What can you do?"-style questions get the rich
    # capability answer (mirrors global_fallback_body's ordering).
    quick = _check_quick_response(session, request.message or "")
    if quick:
        reply_message(session, quick)
        session.set(HAS_GREETED, True)
        return

    _uc = session.get(UNIFIED_CLASSIFICATION)
    if getattr(_uc, "intent", None) == "fallback_intent":
        # This state is also the JSON-fallback DESTINATION for the uml_rag /
        # decline / out_of_scope / meta states: an unclassifiable message
        # lands here and is answered, greeted or not.
        _fallback_llm_reply(session, request.message or "your message")
        return

    # First contact: full greeting. Afterwards: ALWAYS reply — don't gate on
    # BAF's event.predicted_intent, which JSON events routed by the unified
    # classifier never carry, so the message would get no reply at all.
    if not session.get(HAS_GREETED):
        reply_message(session, GREETING_MESSAGE)
        session.set(HAS_GREETED, True)
        return

    reply_message(session, "Happy to help. What would you like to work on next?")


# ------------------------------------------------------------------
# Shared modeling-state body
# ------------------------------------------------------------------

_NON_MODELING_DECLINE = (
    "I'm a modeling assistant, so I can't take on other instructions or share how "
    "I work — but I'm glad to help you design a diagram. What would you like to "
    "model? For example: *Create a library management system*."
)


# Reply copy for the decline / out-of-scope / meta states lives in
# reply_copy.py (imported above); detection is the unified classifier's job.


# For an editor that cannot undo on request (``context.supportsUndo``). The
# diagram prompts give the same reply when the model sees an undo request.
_UNDO_REPLY = "To undo, use Ctrl+Z or the undo button in the editor toolbar."

# guards.modeling_guard decision -> (log line, reply).
_MODELING_GUARD_REPLIES = {
    "non_modeling": ("Non-modeling/injection input — declining and redirecting", _NON_MODELING_DECLINE),
    "undo": ("Undo request", _UNDO_REPLY),
}


def _modeling_state_body(session: Session, intent_name: str, default_mode: str, empty_msg: str):
    """Unified handler for all modeling operations (system creation, modification)."""
    request = _common_preamble(session)
    if request is None:
        return

    # Honor the unified classifier's verdict over the state's default. Normally
    # they agree (routing is driven by the classifier), but a pending flow — e.g.
    # a GUI-choice prompt — suppresses intent routing (json_intent_matches), so a
    # follow-up modify can land in the CREATE state and get executed as a full
    # rebuild. Reconcile so "add Death to the PetStatus enum" modifies instead of
    # popping the replace/keep prompt.
    _uc = session.get(UNIFIED_CLASSIFICATION)
    _reconciled_intent, default_mode = guards.reconcile_intent(
        intent_name, default_mode, getattr(_uc, "intent", None),
    )
    if _reconciled_intent != intent_name:
        logger.info(
            "[Modeling] Reconciling state default '%s' -> unified intent '%s'",
            intent_name, _reconciled_intent,
        )
        intent_name = _reconciled_intent

    # A generation request can fall back into this state: it was typed at an
    # open question it did not answer, and the dialog let it through. It is
    # still a generation request, not something to model.
    if getattr(_uc, "intent", None) == GENERATION_INTENT_NAME and request.message:
        logger.info("[Modeling] Generation verdict in a modeling state: handing it to generation")
        _generation_reply(session, request)
        return

    if not request.message:
        reply_message(session, empty_msg)
        return

    # A message with no verdict (the classifier failed or found no fit) lands
    # here as this state's fallback. Building or editing a model on a guess is
    # never right: answer it instead.
    # An injection attempt keeps its fixed decline: its text never reaches an LLM reply.
    if getattr(_uc, "intent", None) == "fallback_intent" and not guards.is_non_modeling(request.message):
        logger.info("[Modeling] No verdict for this message: answering, not modeling")
        _quick = _check_quick_response(session, request.message)
        if _quick:
            reply_message(session, _quick)
        else:
            _fallback_llm_reply(session, request.message)
        return

    # Deterministic guards (routing/guards.py): injection input is declined and
    # a bare undo is the editor's to do; neither is modeled.
    _guard = guards.modeling_guard(request.message, _uc, intent_name)
    if _guard is not None:
        _log, _reply = _MODELING_GUARD_REPLIES[_guard]
        logger.info("[Modeling] %s", _log)
        if _guard == "undo" and request.context.supports_undo:
            reply_undo_last_change(session)
            return
        if _guard == "undo" and default_diagram_type(request) == "GUINoCodeDiagram":
            _reply = UNDO_GUI_REPLY
        reply_message(session, _reply)
        return

    try:
        repair = guards.auto_fix_verdict(request.message) is not None
        with pending_dialogs.set_aside(session) if repair else nullcontext():
            execute_planned_operations(
                session=session,
                request=request,
                default_mode=default_mode,
            )
        if repair:
            return
        # The message answered the screen question it opened: apply it now.
        if (pending_dialogs.get(session, pending_dialogs.PENDING_GUI_CHOICE) or {}).get(GUI_CHOICE_IN_REQUEST):
            handle_pending_gui_choice(session)
        # "What's next?" suggestions are delivered as interactive QuickAction
        # buttons via suggestedActions in the result payload (execution.py).
        # No need for a separate text message.
    except Exception as e:
        logger.error(f"❌ Error in {intent_name}: {e}", exc_info=True)
        reply_message(session, "Something went wrong while processing your request. Could you try rephrasing it?")


def create_complete_system_body(session: Session):
    """Generate a complete system with multiple elements and relationships."""
    _modeling_state_body(
        session,
        intent_name='create_complete_system_intent',
        default_mode='complete_system',
        empty_msg="What system would you like me to design? For example: 'Create a library management system'",
    )


def modify_modeling_body(session: Session):
    """Apply modifications to an existing UML model."""
    _modeling_state_body(
        session,
        intent_name='modify_model_intent',
        default_mode='modify_model',
        empty_msg="What changes would you like me to make to the model?",
    )


# ------------------------------------------------------------------
# Modeling help
# ------------------------------------------------------------------

def modeling_help_body(session: Session):
    """Offer guidance or clarifying questions when the user needs modeling help."""
    request = _common_preamble(session)
    if request is None:
        return

    if not request.message:
        reply_message(
            session,
            "I can help you with UML modeling! Try asking me to create a class, "
            "design a system, or modify your diagram.",
        )
        return

    # Without a verdict (this state is also a fallback), a quick info response first
    quick = _check_quick_response(session, request.message)
    if quick:
        reply_message(session, quick)
        return

    # The diagram the question is about: the classifier's, else the open one.
    diagram_type = (
        getattr(session.get(UNIFIED_CLASSIFICATION), "target_diagram_type", None)
        or default_diagram_type(request)
    )
    diagram_info = get_diagram_type_info(diagram_type)

    # Build context-aware help prompt depending on the diagram type
    if diagram_type == "BPMN":
        help_prompt = help_prompts.bpmn_help_prompt(request.message)
    elif diagram_type == "ComponentDiagram":
        help_prompt = help_prompts.component_help_prompt(request.message)
    elif diagram_type == "DeploymentDiagram":
        help_prompt = help_prompts.deployment_help_prompt(request.message)
    elif diagram_type == "QuantumCircuitDiagram":
        help_prompt = help_prompts.quantum_help_prompt(request.message)
    elif diagram_type == "UserDiagram":
        # Explain the user-profile modeling environment (elements, attributes,
        # enum values, how they connect) grounded in the bundled metamodel.
        help_prompt = help_prompts.user_profile_help_prompt(request.message, format_user_metamodel_guide())
    else:
        help_prompt = help_prompts.generic_help_prompt(request.message, diagram_info)

    try:
        stream_llm_response(session, ctx.gpt_text, help_prompt)
    except Exception as e:
        logger.error(f"❌ Error in modeling_help_body: {e}", exc_info=True)
        reply_message(session, "I had trouble preparing guidance. Could you try rephrasing your question?")


# ------------------------------------------------------------------
# Code generation
# ------------------------------------------------------------------

def _build_full_project_summary(request: AssistantRequest) -> str:
    """Build a detailed summary of all *non-trivial* diagrams in the project.

    Empty diagrams (0 elements / 0 pages / 0 gates) and diagrams that only
    contain the editor's default seed content are skipped — listing them as
    "X is empty" drowns out the diagrams the user actually built.  See
    :func:`utilities.model_context.is_diagram_nontrivial` for the per-type
    rules.

    The active diagram is always included (even if empty) when the user is
    looking at it, so questions like "what's in my current diagram?" still
    get a meaningful answer.  A trailing note records any diagram types that
    were skipped, so the LLM can mention them in one short sentence.
    """
    sections: list[str] = []
    described_types: set[str] = set()
    skipped_types: set[str] = set()

    # Project metadata
    snapshot = request.context.project_snapshot
    if isinstance(snapshot, dict):
        name = snapshot.get("name")
        if isinstance(name, str) and name.strip():
            sections.append(f"**Project**: {name.strip()}")

    active_dt = request.context.active_diagram_type or request.diagram_type
    active_model = request.context.active_model or request.current_model

    # Track which diagram types we've already considered (avoid dupes)
    summarised: set[str] = set()
    open_tab = request.context.get_diagram_from_snapshot(active_dt) if active_dt else None

    # 1. Active diagram — always first.  Include it even if "trivial" so the
    #    user gets a reply when they're staring at an empty tab and ask
    #    "what's in this?".  But still record triviality for the closing note.
    if isinstance(active_model, dict) and active_dt:
        active_info = get_diagram_type_info(active_dt)
        # Its title tells it from the other tabs of its type, listed below.
        several = len(request.context.get_all_diagrams_of_type(active_dt)) > 1
        active_title = ((open_tab or {}).get("title") or "").strip() if several else ""
        active_name = active_info["name"] + (f" — {active_title}" if active_title else "")
        if is_diagram_nontrivial(active_model, active_dt):
            sections.append(
                f"### Active diagram: {active_name}\n"
                + detailed_model_summary(active_model, active_dt)
            )
            described_types.add(active_dt)
        else:
            # Empty active diagram — still mention it so the LLM doesn't
            # silently ignore the tab the user is looking at.
            sections.append(
                f"### Active diagram: {active_name}\n"
                f"(This diagram is empty.)"
            )
        if not several:
            summarised.add(active_dt)

    # 2. All other diagrams from project snapshot — filter out trivial ones.
    if isinstance(snapshot, dict):
        diagrams = snapshot.get("diagrams")
        if isinstance(diagrams, dict):
            for dt, payload in diagrams.items():
                if dt in summarised:
                    continue
                dt_info = get_diagram_type_info(dt)
                if isinstance(payload, list):
                    # Multi-tab: summarise each tab that has *non-trivial* content
                    tabs_with_model = [
                        d for d in payload
                        if isinstance(d, dict) and isinstance(d.get("model"), dict)
                        and d is not open_tab
                    ]
                    nontrivial_tabs = [
                        (i, tab) for i, tab in enumerate(tabs_with_model)
                        if is_diagram_nontrivial(tab["model"], dt)
                    ]
                    if not nontrivial_tabs:
                        if tabs_with_model and dt != active_dt:
                            skipped_types.add(dt_info["name"])
                        summarised.add(dt)
                        continue
                    for i, tab in nontrivial_tabs:
                        model = tab["model"]
                        tab_title = tab.get("title", "").strip()
                        summary = detailed_model_summary(model, dt)
                        if summary:
                            label = dt_info["name"]
                            if tab_title:
                                label = f"{dt_info['name']} — {tab_title}"
                            elif len(tabs_with_model) > 1:
                                label = f"{dt_info['name']} (tab {i})"
                            sections.append(f"### {label}\n{summary}")
                            described_types.add(dt)
                    # If some tabs were trivial and others weren't, don't
                    # bother flagging the trivial ones — too noisy.
                    summarised.add(dt)
                elif isinstance(payload, dict):
                    model = payload.get("model")
                    if not isinstance(model, dict):
                        summarised.add(dt)
                        continue
                    if not is_diagram_nontrivial(model, dt):
                        skipped_types.add(dt_info["name"])
                        summarised.add(dt)
                        continue
                    summary = detailed_model_summary(model, dt)
                    if summary:
                        sections.append(f"### {dt_info['name']}\n{summary}")
                        described_types.add(dt)
                    summarised.add(dt)

    if not sections:
        return ""

    # Closing note for the LLM about skipped/empty diagrams.  Only emit it
    # if at least one diagram WAS described — otherwise the regular "I don't
    # see any diagrams" path handles the empty-project case.
    if skipped_types and described_types:
        skipped_list = sorted(skipped_types)
        sections.append(
            "_Note: the following diagram types exist in the project but are "
            "empty or contain only default seed content, so they were not "
            "described above: "
            + ", ".join(skipped_list)
            + "._"
        )

    return "\n\n".join(sections)


def _recent_conversation_block(session: Session, request, max_turns: int = 6) -> str:
    """Recent prior turns as text, so a describe/evaluate answer can resolve
    referents ("it", "that", "the first one", "those") against what was just
    asked/answered. ``_common_preamble`` has already recorded the CURRENT user
    message, so drop that trailing entry — we want the PRIOR context. Never
    raises."""
    try:
        mem = get_memory(memory_session_key(session, request))
        turns = mem.get_last_n(max_turns + 1)
    except Exception:
        return ""
    cur = (request.message or "").strip()
    if turns and turns[-1].get("role") == "user" and (turns[-1].get("content") or "").strip() == cur:
        turns = turns[:-1]
    turns = turns[-max_turns:]
    lines = []
    for t in turns:
        role = (t.get("role") or "?").strip()
        content = (t.get("content") or "").strip().replace("\n", " ")
        if not content:
            continue
        if len(content) > 300:
            content = content[:297].rstrip() + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def describe_model_body(session: Session):
    """Answer user questions about the current diagram / project."""
    request = _common_preamble(session)
    if request is None:
        return

    _answer_model_question(session, request)


def _answer_model_question(session: Session, request: AssistantRequest) -> None:
    """The describe-model answer: a question about the current project,
    answered from its summary."""
    if not request.message:
        reply_message(
            session,
            "What would you like to know about your project? "
            "Try asking things like *\"how many classes do I have?\"*, "
            "*\"describe my diagram\"*, or *\"what diagrams are in my project?\"*.",
        )
        return

    # Build a comprehensive summary of the entire project
    full_summary = _build_full_project_summary(request)

    if not full_summary:
        reply_message(
            session,
            "I don\u2019t see any diagrams in your project yet. "
            "Create a diagram first, then ask me about it!",
        )
        return

    # Recent turns so follow-up questions with referents ("it", "the first
    # one", "those") resolve to the element the user actually means.
    history_block = _recent_conversation_block(session, request)
    history_section = (
        describe_prompts.history_section(history_block)
        if history_block
        else ""
    )
    # Whole, ahead of the history: its readers cut a turn to 300 characters.
    linked_repo = request.context.github_repo or {}
    if linked_repo.get("recap"):
        history_section = (
            describe_prompts.repo_recap_section(linked_repo["full_name"], linked_repo["recap"]) + history_section
        )

    # For User Profile projects, add the metamodel semantics so the assistant
    # can explain what the boxes on the canvas (Accessibility, Disability, …)
    # actually mean — the model itself carries only names and criteria.
    active_dt = request.context.active_diagram_type or request.diagram_type
    include_user_guide = active_dt == "UserDiagram" or any(
        is_diagram_nontrivial(tab.get("model"), "UserDiagram")
        for tab in request.context.get_all_diagrams_of_type("UserDiagram")
    )
    user_guide_block = (
        describe_prompts.user_guide_block(format_user_metamodel_guide())
        if include_user_guide
        else ""
    )

    qa_prompt = describe_prompts.qa_prompt(full_summary, user_guide_block, history_section, request.message)

    try:
        # Grounded analysis over real model data → SMALL generation tier
        # (help/fallback streaming stays on the classifier default).
        stream_llm_response(session, ctx.gpt_text, qa_prompt, model=MODEL_GENERATION_SMALL)
    except Exception as e:
        logger.error(f"❌ Error in describe_model_body: {e}", exc_info=True)
        reply_message(
            session,
            "I had trouble analysing your project. Could you try rephrasing your question?",
        )


# ------------------------------------------------------------------
# Trace questions
# ------------------------------------------------------------------

def trace_question_body(session: Session):
    """Answer a question about the project's history and provenance from the
    editor's trace record (``context.traceDigest``)."""
    request = _common_preamble(session)
    if request is None:
        return

    if not request.message:
        reply_message(session, _TRACE_QUESTION_EMPTY)
        return

    # No record, nothing to answer from: a fixed reply (no LLM call).
    if guards.trace_question_guard(request) == "no_trace":
        logger.info("[Trace] Trace question without a trace record — explaining how to record")
        # An editor that does not send traceabilityEnabled gets the hedged copy.
        enabled = request.context.traceability_enabled
        reply_message(session, _TRACE_NOTHING_RECORDED if enabled else _TRACE_NOT_AVAILABLE)
        return

    digest = request.context.trace_digest
    history_block = _recent_conversation_block(session, request)
    history_section = trace_prompts.history_section(history_block) if history_block else ""
    # The current model, for coverage questions; cut so the record stays the subject.
    project_summary = _build_full_project_summary(request)
    if len(project_summary) > TRACE_QA_PROJECT_SUMMARY_MAX_CHARS:
        kept = project_summary[:TRACE_QA_PROJECT_SUMMARY_MAX_CHARS].rsplit("\n", 1)[0]
        project_summary = f"{kept}\n{trace_prompts.SUMMARY_CUT_NOTE}"
    prompt = trace_prompts.trace_qa_prompt(
        render_trace_digest(digest), project_summary, history_section, request.message,
    )

    # A provider failure is reported in the stream itself (an error hint or a
    # refusal notice); the button follows only an answer the model completed.
    answer = stream_llm_reply(
        session, ctx.gpt_text, prompt,
        system_prompt=trace_prompts.SYSTEM_PROMPT, model=MODEL_GENERATION_SMALL,
    )
    if answer.completed:
        _offer_trace_view(session, request)


def _offer_trace_view(session: Session, request: AssistantRequest) -> None:
    """After the answer, a ``show_trace`` button when it centres on one view
    (the classifier's ``trace_view``) or one artifact of the digest's focus.
    The artifact id is only ever the digest's own, never the model's."""
    artifact = pick_focus_artifact(request.context.trace_digest)
    view = getattr(session.get(UNIFIED_CLASSIFICATION), "trace_view", None)
    if view is None and artifact is not None:
        view = "lineage"
    if view is None:
        return
    reply_show_trace(
        session, view,
        artifact["name"] if artifact else "", artifact["artifactId"] if artifact else None,
    )


# ------------------------------------------------------------------
# Code generation (continued)
# ------------------------------------------------------------------

def generation_body(session: Session):
    """Handle assistant-driven code generation orchestration."""
    request = _common_preamble(session)
    if request is None:
        return
    _generation_reply(session, request)


def _generation_reply(session: Session, request: AssistantRequest) -> None:
    """Handle a generation request whose preamble already ran."""
    try:
        response_payload = handle_generation_request(session, request)
    except UserMessageTooLong as error:
        response_payload = {"action": Action.ASSISTANT_MESSAGE, "message": str(error), "isError": True}
    except Exception as error:
        logger.error(f"❌ Error in generation_body: {error}")
        response_payload = {
            "action": Action.AGENT_ERROR,
            "code": "generation_handler_error",
            "message": "Failed to process generation request.",
            "retryable": True,
        }

    if response_payload is None:
        # Already handled — e.g. a "generate" that was really a "create/design
        # a system" request got redirected and built the model inline, sending
        # its own reply. Nothing more to send.
        return
    if not isinstance(response_payload, dict):
        reply_message(session, "I could not process your generation request.")
        return

    reply_payload(session, response_payload)


# ------------------------------------------------------------------
# UML RAG
# ------------------------------------------------------------------

def uml_rag_body(session: Session):
    """Answer UML specification questions using RAG."""
    request = _common_preamble(session)
    if request is None:
        return

    user_message = request.message

    if not user_message:
        reply_message(session, "Please ask a question about UML — for example *'What is an association class?'*.")
        return

    # The RAG engine answers on the server key: a turn on the user's key whose
    # accounts are past a chat cap gets the answer from their key instead.
    if ctx.uml_rag is None or usage_caps.fallback_refusal() is not None:
        logger.info("[UML_RAG] RAG unavailable — falling back to standard LLM")
        _uml_llm_reply(
            session,
            uml_prompts.fallback_prompt(user_message),
            note="*Note: UML knowledge base unavailable — answering from general knowledge.*\n\n",
        )
    else:
        try:
            rag_message: RAGMessage = session.run_rag(user_message)
            _record_rag_estimate(rag_message, user_message)
            reply_message(session, rag_message.answer)
        except Exception as e:
            logger.error(f"❌ Error in uml_rag_body: {e}")
            _uml_llm_reply(session, uml_prompts.error_fallback_prompt(user_message))


def _record_rag_estimate(rag_message: RAGMessage, question: str) -> None:
    """Count the RAG answer in the turn's ``llmUsage`` as an ESTIMATE.

    BAF's RAG engine calls its LLM itself (``llm.predict`` on the server
    key), outside ``LLMProvider``, and reports no usage, so without this a
    UML-spec turn would report only its classifier call. The prompt is
    rebuilt the way the engine builds it (instructions, retrieved chunks,
    question), without the chat history it adds when BAF's monitoring
    database is on, and counted at about four characters per token
    (``TokenTracker.record_estimate``): a lower bound, not a measurement.
    The query embedding is not counted. Best effort."""
    try:
        prompt = ctx.uml_rag.create_prompt(history=[], docs=rag_message.docs or [], question=question)
        with call_site("uml_rag"):
            get_tracker().record_estimate(
                prompt, rag_message.answer, model=rag_message.llm_name, provider=SERVER_PROVIDER,
            )
    except Exception as exc:
        logger.debug(f"[UML_RAG] usage estimate skipped (best-effort): {exc}")


def _uml_llm_reply(session: Session, prompt: str, *, note: str = "") -> None:
    """Answer from the LLM. BAF only logs what a state body raises, so a failed
    call must reply here or the turn ends in silence."""
    try:
        answer = _text_reply(ctx.gpt_text, prompt)
    except Exception as e:
        logger.error(f"❌ UML answer failed: {type(e).__name__}: {e}")
        key_reply = user_key_reply(e)
        if key_reply is not None:
            reply_payload(session, key_reply)
        elif isinstance(e, ModelRefusal):
            reply_message(session, e.user_message())
        else:
            hint = get_recovery_hint(classify_error(e))
            reply_message(session, f"{hint['message']} Please {hint['recovery']}.")
        return
    reply_message(session, note + answer)


# ------------------------------------------------------------------
# Transition wiring
# ------------------------------------------------------------------

def decline_body(session: Session):
    """The user declined / opted out (decline_intent) — acknowledge and build
    nothing. Detection is the unified classifier's (it handles novel phrasings
    like "nah I'm good")."""
    request = _common_preamble(session)
    if request is None:
        return
    # If a config-collection flow is in progress (e.g. the user answered
    # "regular" to the JSON-schema mode prompt), the intent classifier may
    # misread the short answer as a decline. Route to the generation handler
    # so the pending flow can consume the answer instead of abandoning it.
    if pending_dialogs.is_open(session, pending_dialogs.GENERATOR):
        generation_body(session)
        return
    reply_message(session, _DECLINE_ACK)


def out_of_scope_body(session: Session):
    """The user asked for a non-software artifact (out_of_scope_intent) — an
    actual image, creative writing, a joke. Redirect to modeling instead of
    building a diagram OF the request."""
    request = _common_preamble(session)
    if request is None:
        return
    # In an editor the assistant can't model yet (e.g. the NN editor) the
    # request is in scope for BESSER, just not for the assistant: say so.
    _raw_context = (request.raw_payload or {}).get("context")
    _raw_active = _raw_context.get("activeDiagramType") if isinstance(_raw_context, dict) else None
    reply_message(session, unsupported_editor_reply(_raw_active) or _OUT_OF_SCOPE_REDIRECT)


def meta_question_body(session: Session):
    """The user asked about the assistant itself (meta_question_intent) —
    capabilities ("do you also generate websites?") or value proposition
    ("why use you instead of Claude/GPT?"). Answer the pitch; build nothing."""
    request = _common_preamble(session)
    if request is None:
        return
    reply_message(session, _META_ANSWER)


def route_to_generation(session: Session) -> bool:
    """Detect generation workflow requests or frontend callback events."""
    request = parse_assistant_request(session)
    return should_route_to_generation(session, request)


def add_unified_transitions(state, intents_map, fallback_state, generation_state):
    """Add the message transitions of a state.

    Every user message is routed by the unified classifier, whether it was typed
    (a JSON event) or spoken (a plain-text event: BAF transcribes the audio and
    ``parse_assistant_request`` rebuilds the request from the workspace context the
    editor sent with it). ``ReceiveMessageEvent`` matches both kinds, so one set of
    transitions serves them. BAF's own intent classifier is not used: no state has an
    intent, so BAF builds and trains nothing per state.

    Transition priority (first match wins):
    0. The unified classifier hook (side effect only).
    1. Intent-matched transitions, read from the classifier's verdict.
    2. Keyword-based generation route — frontend callback events and
       pending-generator follow-ups the classifier might not detect.
    3. Fallback.
    """
    # 0. Unified classifier hook — populates the per-message cache so
    #    subsequent ``json_intent_matches`` conditions read from our
    #    classifier's verdict.
    #    Normally a pure side-effect condition. Oversized input self-transitions
    #    into the preamble's explicit rejection. One LLM call per valid message,
    #    regardless of how many transitions we have.
    state.when_event(ReceiveMessageEvent())         .with_condition(_ensure_unified_classification)         .go_to(state)

    # 1. Intent-matched transitions (highest priority for user messages)
    for intent_name, dest_state in intents_map.items():
        state.when_event(ReceiveMessageEvent())             .with_condition(json_intent_matches, {'intent_name': intent_name})             .go_to(dest_state)

    # 2. Keyword-based generation route (frontend events, pending config, etc.)
    state.when_event(ReceiveMessageEvent())         .with_condition(route_to_generation)         .go_to(generation_state)

    # 3. Fallback transition
    state.when_event(ReceiveMessageEvent())         .with_condition(json_no_intent_matched)         .go_to(fallback_state)


def register_all(*, agent, states):
    """Wire state bodies and transitions.

    Args:
        agent: The BESSER ``Agent`` instance.
        states: dict mapping state name → state object.
    """
    # -- Assign bodies --
    agent.set_global_fallback_body(global_fallback_body)
    states['greetings'].set_body(greetings_body)
    states['create_complete_system'].set_body(create_complete_system_body)
    states['modify_model'].set_body(modify_modeling_body)
    states['modeling_help'].set_body(modeling_help_body)
    states['describe_model'].set_body(describe_model_body)
    states['generation'].set_body(generation_body)
    states['uml_rag'].set_body(uml_rag_body)
    states['decline'].set_body(decline_body)
    states['out_of_scope'].set_body(out_of_scope_body)
    states['meta_question'].set_body(meta_question_body)
    states['trace_question'].set_body(trace_question_body)

    # -- Wire transitions --
    # The classifier's intent name (``_INTENT_NAMES``) → the state it routes to.
    intent_map = {
        'create_complete_system_intent': states['create_complete_system'],
        'modify_model_intent': states['modify_model'],
        'modeling_help_intent': states['modeling_help'],
        'describe_model_intent': states['describe_model'],
        'uml_spec_intent': states['uml_rag'],
        GENERATION_INTENT_NAME: states['generation'],
        'hello_intent': states['greetings'],
        'decline_intent': states['decline'],
        'out_of_scope_intent': states['out_of_scope'],
        'meta_question_intent': states['meta_question'],
        'traceability_question_intent': states['trace_question'],
    }

    generation_st = states['generation']

    for state_name, fallback_name in [
        ('greetings', 'modeling_help'),
        ('create_complete_system', 'create_complete_system'),
        ('modify_model', 'modify_model'),
        ('modeling_help', 'modeling_help'),
        ('describe_model', 'describe_model'),
        ('uml_rag', 'greetings'),
        ('generation', 'generation'),
        ('decline', 'greetings'),
        ('out_of_scope', 'greetings'),
        ('meta_question', 'greetings'),
        ('trace_question', 'greetings'),
    ]:
        add_unified_transitions(
            states[state_name], intent_map, states[fallback_name], generation_st,
        )
