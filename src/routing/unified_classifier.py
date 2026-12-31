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
from typing import Any, Dict, List, Literal, Optional, get_args

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

from llm.byok_config import get_current
from llm.tracking import call_site
from prompts.classifier import SYSTEM_PROMPT
from protocol.types import UNTITLED_TAB, AssistantRequest
from routing.guards import (
    auto_fix_verdict,
    frontend_event_verdict,
    generate_button_click_verdict,
    is_generate_button_prompt,
)
from routing.generation_signals import (
    recent_smart_gen_for_project,
    repo_holds_app,
)
from utilities.original_request import (
    original_request_for_project, remember_target, request_project_id, target_for_project,
)
from common.session_keys import (
    LAST_SUGGESTED_PROMPTS,
    REPLY_LANGUAGE,
    UNIFIED_CLASSIFICATION,
    UNIFIED_CLASSIFICATION_EVENT_ID,
)
from common.agent_config import TRACE_DIGEST_MAX_COUNT
from common import pending_dialogs
from common.pending_dialogs import PENDING_GENERATOR_CONFIG, PLAN_GENERATION_CONFIRM_FLAG

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------


# Top-level intent; ``register_all`` in ``app/state_bodies.py`` maps each one
# to its state. A new intent goes in both.
_INTENT_NAMES = Literal[
    "hello_intent",
    "create_complete_system_intent",
    "modify_model_intent",
    "modeling_help_intent",
    "describe_model_intent",
    "uml_spec_intent",
    "generation_intent",
    # User declines / opts out ("nothing", "no thanks", "never mind",
    # "I'm good") — acknowledge, do NOT build or modify anything.
    "decline_intent",
    # User asks for a non-software artifact (an actual image/picture, a poem,
    # a joke, general chit-chat) — redirect, do NOT model a diagram of it.
    "out_of_scope_intent",
    # User asks about the ASSISTANT itself — capabilities ("do you generate
    # websites?", "what can you do") or value ("why use you instead of
    # Claude/GPT?") — answer the pitch, do NOT build anything.
    "meta_question_intent",
    # User asks about the project's HISTORY / PROVENANCE (who created or
    # changed what and when, which code came from which element, which
    # requirement an element realizes, what is out of date, requirement
    # coverage) — answered from the editor's trace record, never builds.
    "traceability_question_intent",
    # Catch-all — BAF's own fallback state body runs when nothing
    # matches. Routed to whatever state fallback the current state
    # has (typically modeling_help_state).
    "fallback_intent",
]


# Deterministic generators BESSER has built-in. Must stay in sync with the
# TypeScript frontend.
_DETERMINISTIC_GENERATOR_TYPES = Literal[
    "django",
    "backend",
    "web_app",
    "sql",
    "sqlalchemy",
    "python",
    "java",
    "pydantic",
    "jsonschema",
    "smartdata",
    "agent",
    "qiskit",
    "rest_api",
    "rdf",
    "export",
    "deploy",
    "github",
]
# The generators that can run as a step once a model is built. Export, deploy
# and the GitHub save are actions of their own.
_PLAN_GENERATOR_TYPES = Literal[
    "django", "backend", "web_app", "sql", "sqlalchemy", "python", "java",
    "pydantic", "jsonschema", "smartdata", "agent", "qiskit", "rest_api", "rdf",
]
# then_generate: a plan generator, or "smart" for a model edit that also asks
# to update the app; the Spec-Driven run is offered once the edit is applied.
_THEN_GENERATE_TYPES = Literal[_PLAN_GENERATOR_TYPES, "smart"]


# The settings of a built-in generator a message can state. ``no_`` switches one off;
# sign-in is only ever switched on here, off is a choice of the Generate dialog.
_GENERATOR_OPTIONS = Literal[
    "sign_in", "docker", "no_docker", "read_only", "no_read_only", "tests", "no_tests",
    "extra_routes", "no_extra_routes", "list_search", "no_list_search",
]


# Which diagram the user is talking about, for create_complete_system /
# modify_model / describe_model routes.
_TARGET_DIAGRAM_TYPES = Literal[
    "ClassDiagram",
    "ObjectDiagram",
    "StateMachineDiagram",
    "AgentDiagram",
    "GUINoCodeDiagram",
    "QuantumCircuitDiagram",
    "BPMN",
    "UserDiagram",
    "ComponentDiagram",
    "DeploymentDiagram",
]


class UnifiedClassification(BaseModel):
    """Everything the state machine needs to route a message, in one shot.

    The rules are in ``prompts.classifier.SYSTEM_PROMPT``; a field description
    only says what the field holds.
    """

    intent: _INTENT_NAMES = Field(..., description="What the user wants (section 1).")

    # --- Generation (intent == 'generation_intent') ---
    generation_route: Optional[Literal["smart", "deterministic", "modeling", "other"]] = Field(
        default=None,
        description="generation_intent only (section 2): 'deterministic' or 'smart'.",
    )
    generator_type: Optional[_DETERMINISTIC_GENERATOR_TYPES] = Field(
        default=None,
        description="The built-in generator or action of a deterministic route; null when none is named.",
    )
    generator_options: List[_GENERATOR_OPTIONS] = Field(
        default_factory=list,
        description="deterministic route or then_generate only: the options of that generator the message states.",
    )
    refined_instructions: Optional[str] = Field(
        default=None, description="smart route or then_generate smart only: the brief for the code generator (section 2).",
    )
    domain_mismatch: Optional[bool] = Field(
        default=None, description="smart route with classes in the workspace only (section 2).",
    )
    suggested_new_domain: Optional[str] = Field(
        default=None,
        description="When domain_mismatch is true: the domain the user wants, as a short noun phrase.",
    )
    start_over: bool = Field(
        default=False, description="True only for an explicit rebuild of the generated app from zero.",
    )
    states_requirements: bool = Field(
        default=True,
        description="False only when the message asks to continue, retry or finish and states no requirement.",
    )
    about_last_run: bool = Field(
        default=False, description="True only when the message asks what the last generation run produced.",
    )

    # --- Trace questions (intent == 'traceability_question_intent') ---
    trace_view: Optional[Literal["lineage", "coverage", "timeline"]] = Field(
        default=None, description="traceability_question_intent only: the view the question is about.",
    )

    # --- Diagrams (create / modify / describe / help; section 3) ---
    target_diagram_type: Optional[_TARGET_DIAGRAM_TYPES] = Field(
        default=None,
        description="The diagram the message is about. Always set for create_complete_system_intent.",
    )
    target_tab: Optional[str] = Field(
        default=None,
        description="The title of the tab the message is about, when it is not the open one.",
    )
    also_diagram_types: List[_TARGET_DIAGRAM_TYPES] = Field(
        default_factory=list,
        description="Further diagrams the same message asks to build or edit, in order.",
    )
    then_generate: Optional[_THEN_GENERATE_TYPES] = Field(
        default=None,
        description=(
            "create / modify only: the built-in generator the same message asks to run afterwards; "
            "smart (modify only) when it also asks to update the app (section 3)."
        ),
    )
    model_disposition: Optional[Literal[
        "extend_existing",
        "replace_existing",
        "new_tab",
        "reuse_for_generation",
        "new_from_scratch",
    ]] = Field(
        default=None, description="How the request relates to the model in the workspace (section 3).",
    )

    undo_last_change: bool = Field(
        default=False,
        description="modify_model_intent only: true when the message only asks to take back the assistant's last change as a whole.",
    )

    # --- What kind of software (any intent; section 4) ---
    target_kind: Optional[Literal["web_app", "backend", "other"]] = Field(
        default=None, description="The platform the message names; null when it names none.",
    )
    target_description: Optional[str] = Field(
        default=None, description="When target_kind is set: the platform as a short English noun phrase.",
    )
    architecture: Optional[str] = Field(
        default=None, description="An architecture or pattern the message explicitly asks for.",
    )

    # --- Pending question (section 5) ---
    pending_flow_action: Optional[Literal["answer", "new_request"]] = Field(
        default=None, description="Set when the input has a PENDING QUESTION; null otherwise.",
    )
    pending_flow_answer: Optional[Literal[
        "replace", "keep", "new_tab", "auto", "llm", "confirm", "cancel",
        "other_answer",
    ]] = Field(
        default=None, description="When pending_flow_action is 'answer': the VALID ANSWER it maps to.",
    )

    # --- Small fields (section 6) ---
    needs_clarification: bool = Field(
        default=False, description="True only when acting would be a guess.",
    )
    clarifying_question: Optional[str] = Field(
        default=None, description="When needs_clarification is true: one short question, max 200 characters.",
    )
    reply_language: Optional[str] = Field(
        default=None, description="ISO 639-1 code of the language the USER MESSAGE is written in.",
    )
    screens_listed: Optional[bool] = Field(
        default=None, description="True when the message names or counts the screens to build.",
    )
    reason: str = Field(..., description="One short sentence explaining the verdict, max 160 characters.")

    @field_validator(
        "generation_route", "generator_type", "trace_view", "target_diagram_type", "then_generate",
        "model_disposition", "target_kind", "pending_flow_action", "pending_flow_answer",
        "also_diagram_types", "generator_options",
        mode="wrap",
    )
    @classmethod
    def _unknown_value_is_unset(cls, value: Any, handler: Any, info: ValidationInfo) -> Any:
        """A JSON-mode answer may invent a value for an optional field
        (``model_disposition='keep_existing'``): read that field as unset
        instead of losing the whole verdict. A list keeps its known items."""
        try:
            return handler(value)
        except ValidationError:
            logger.warning("Classifier sent %s=%r, not one of its values: reading it as unset", info.field_name, value)
            if info.field_name in ("also_diagram_types", "generator_options"):
                known = get_args(_TARGET_DIAGRAM_TYPES if info.field_name == "also_diagram_types" else _GENERATOR_OPTIONS)
                items = value if isinstance(value, list) else [value]
                return [item for item in items if isinstance(item, str) and item in known]
            return None

    @field_validator(
        "start_over", "states_requirements", "needs_clarification", "also_diagram_types", "generator_options",
        "about_last_run", "undo_last_change",
        mode="before",
    )
    @classmethod
    def _null_is_default(cls, value: Any, info: ValidationInfo) -> Any:
        """A JSON-mode answer may send null for a field it leaves unset: read it as the default."""
        if value is None:
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return value


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------




def classify_message(
    request: AssistantRequest,
    llm_provider: Any,
    history: Optional[list] = None,
    recent_smart_gen: bool = False,
    pending_flow: Optional[dict] = None,
    remembered_target: Optional[dict] = None,
    conversation_language: Optional[str] = None,
    built_from_request: Optional[str] = None,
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
            {"role": "user", "content": _build_user_block(
                request, history, recent_smart_gen, pending_flow,
                remembered_target, conversation_language, built_from_request,
            )},
        ]
        # Reasoning models (gpt-5* / o-series) burn hidden reasoning tokens
        # from the SAME completion budget. With only 800 tokens the visible
        # structured output is starved → parsed=None → _safe_fallback on
        # EVERY message. Give reasoning models headroom; keep the tight
        # budget for fast non-reasoning models like gpt-4o-mini.
        from llm.model_config import supports_custom_temperature

        from llm import byok
        classifier_model = getattr(llm_provider, "model_name", "") or ""
        cfg = get_current()
        if cfg is not None:
            # A user key sends this call to the user's model; size for that one.
            classifier_model = byok.resolve_model(cfg.provider, classifier_model, cfg.model)
        max_tokens = 800 if supports_custom_temperature(classifier_model) else 4000
        with call_site("classifier"):
            result: UnifiedClassification = llm_provider.parse(
                messages=messages,
                schema=UnifiedClassification,
                temperature=0.0,
                max_tokens=max_tokens,
            )
        if result is None:
            return _safe_fallback("LLM returned no result")
        return _post_validate(result, message)
    except Exception:
        logger.exception("classify_message failed; falling back to fallback_intent")
        return _safe_fallback("LLM classifier failed")


def _pending_flow_context(session: Any) -> Optional[dict]:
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
                    + (" The AI design just failed: 'try again' = 'llm'."
                       if (dialog.payload or {}).get(pending_dialogs.AI_DESIGN_FAILED) else "")
                ),
                "valid_answers": ["auto", "llm", "cancel"],
            }
        if dialog.kind == pending_dialogs.SYSTEM_CONFIRMATION:
            pending_cs = dialog.payload
            if isinstance(pending_cs, dict) and pending_cs.get("destructive_modify"):
                return {
                    "kind": "destructive_confirm",
                    "question": (
                        "This modification would delete several elements of the "
                        "existing model — do you want to proceed?"
                    ),
                    "valid_answers": ["confirm", "cancel"],
                }
            _can_tab = bool(isinstance(pending_cs, dict) and pending_cs.get("can_add_tab"))
            _can_keep = not isinstance(pending_cs, dict) or pending_cs.get("can_keep", True)
            return {
                "kind": "replace_confirm",
                "question": (
                    "A model already exists for this diagram — should I "
                    "replace it" + (", keep it and add alongside" if _can_keep else "")
                    + (", create it in a new diagram tab" if _can_tab else "")
                    + ", or cancel?"
                ),
                "valid_answers": (
                    ["replace"] + (["keep"] if _can_keep else []) + (["new_tab"] if _can_tab else []) + ["cancel"]
                ),
            }
        if dialog.kind == pending_dialogs.SMART_GEN:
            return {
                "kind": "smart_confirm",
                "question": (
                    "Do you want me to continue and run the Spec-Driven "
                    "generator on your model?"
                ),
                "valid_answers": ["confirm", "cancel"],
            }
        if dialog.kind != pending_dialogs.GENERATOR:
            return None
        pending_gen = dialog.payload
        if pending_gen == "_awaiting_selection":
            return {
                "kind": "generator_menu",
                "question": (
                    "Which code generator should I run? (I listed the "
                    "available options.)"
                ),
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
    answer_verdict: Optional[Dict[str, Any]] = None,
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
    if (
        event_id is not None
        and cached_event_id == event_id
        and cached_classification is not None
    ):
        return cached_classification

    frontend_event = frontend_event_verdict(request)
    if frontend_event is not None:
        result = UnifiedClassification(**frontend_event)
    elif answer_verdict is not None:
        result = UnifiedClassification(**answer_verdict)
    else:
        _pending_flow = _pending_flow_context(session)
        _project_id = request_project_id(request)
        _built_from = original_request_for_project(session, _project_id)
        button_click = generate_button_click_verdict(
            request.message, session.get(LAST_SUGGESTED_PROMPTS),
            built_from_request=bool(_built_from), question_open=_pending_flow is not None,
        )
        if button_click is not None:
            result = UnifiedClassification(**button_click)
            logger.info("[classify] %s", result.reason)
        else:
            # Project-scoped: the SMART-GEN FOLLOW-UP rule is about the app in the
            # project the user is looking at. LAST_SMART_GEN_AT alone survives a
            # project switch (the BAF session is keyed on the per-browser user_id),
            # so using it raw would tell the classifier "you just generated an app" in
            # a brand-new project.
            # A linked repo holding the app counts too: "add auth to it" days later is the same follow-up.
            _recent_smart = recent_smart_gen_for_project(session, 15 * 60) or repo_holds_app(session)
            result = classify_message(
                request, llm_provider, _recent_history(session, request),
                recent_smart_gen=_recent_smart,
                pending_flow=_pending_flow,
                remembered_target=target_for_project(session, _project_id),
                conversation_language=session.get(REPLY_LANGUAGE),
                built_from_request=_built_from,
            )
            result = _generate_button_guard(result, request, session)
            _log_classification(request, result)
            _remember_stated_target_and_language(session, request, result, _project_id)
    if event_id is not None:
        session.set(UNIFIED_CLASSIFICATION, result)
        session.set(UNIFIED_CLASSIFICATION_EVENT_ID, event_id)
    return result


def _remember_stated_target_and_language(
    session: Any, request: AssistantRequest, result: UnifiedClassification,
    project_id: Optional[str],
) -> None:
    """Keep the target the user stated for this project and the language they
    write in. Never raises."""
    try:
        remember_target(
            session, project_id, kind=result.target_kind,
            description=result.target_description, architecture=result.architecture,
        )
        # A quick-action click sends the button's English prompt: it says
        # nothing about the language the user writes in.
        clicked = (request.message or "").strip() in (session.get(LAST_SUGGESTED_PROMPTS) or ())
        if result.reply_language and not clicked:
            session.set(REPLY_LANGUAGE, result.reply_language)
    except Exception:  # pragma: no cover - best effort
        logger.debug("Remembering target/language failed", exc_info=True)


def _log_classification(
    request: AssistantRequest, result: UnifiedClassification
) -> None:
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
        if result.generator_options:
            bits.append(f"options={result.generator_options}")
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
def _generate_button_guard(
    result: UnifiedClassification, request: AssistantRequest, session: Any
) -> UnifiedClassification:
    """Route the post-build button prompt to the Spec-Driven confirmation when
    the agent built this project's class diagram from the user's own request.
    Any other context keeps the classifier's verdict."""
    if (
        not is_generate_button_prompt(request.message)
        or result.intent != "generation_intent"
        or result.generation_route == "smart"
    ):
        return result
    if not original_request_for_project(session, request_project_id(request)):
        return result
    logger.warning(
        "Generate-button guard: %s/%s -> smart (agent-built model in this project)",
        result.generation_route, result.generator_type,
    )
    return result.model_copy(update={
        "generation_route": "smart",
        "generator_type": None,
        "model_disposition": "reuse_for_generation",
        # The user's original request rides along separately
        # (generation_handler._original_for_smart_generation).
        "refined_instructions": (result.refined_instructions or "").strip()
        or "Build the application from the current class diagram.",
        "reason": "Generate-button guard: post-build 'generate the application' -> smart",
    })


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

# How many prior turns to feed the classifier, and how much of each.
_HISTORY_MAX_TURNS = 6
_HISTORY_MAX_CHARS = 240


def _recent_history(session: Any, request: AssistantRequest) -> Optional[list]:
    """Best-effort: the last few conversation turns for referent resolution.

    Read at classification time — which is BEFORE ``_common_preamble``
    records the *current* user message — so this returns the PRIOR turns
    only, exactly the context needed to resolve referents in the current
    message ("the same", "continue", "do it for all", ...).

    Lazy import keeps ``unified_classifier`` importable without the memory
    stack and sidesteps any import cycle. Never raises.
    """
    try:
        from memory import get_memory, memory_session_key

        mem = get_memory(memory_session_key(session, request))
        return mem.get_last_n(_HISTORY_MAX_TURNS)
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("recent_history unavailable (best-effort): %s", exc)
        return None


def _history_lines(history: Optional[list]) -> list:
    """Render prior turns as compact ``role: content`` lines (oldest first)."""
    if not history:
        return []
    out: list = []
    for turn in history[-_HISTORY_MAX_TURNS:]:
        if not isinstance(turn, dict):
            continue
        role = (turn.get("role") or "?").strip()
        content = (turn.get("content") or "").strip().replace("\n", " ")
        if not content:
            continue
        if len(content) > _HISTORY_MAX_CHARS:
            content = content[: _HISTORY_MAX_CHARS - 3].rstrip() + "..."
        out.append(f"{role}: {content}")
    return out


_CHANGE_TARGET_LINES = {
    "app": (
        "CHANGE TARGET: the app. This project has a generated app, and the editor's "
        "indicator says the user's next change goes to that app (its code)."
    ),
    "model": (
        "CHANGE TARGET: the model. This project has a generated app, and the editor's "
        "indicator says the user's next change goes to the model (the diagrams)."
    ),
}


def _build_user_block(
    request: AssistantRequest, history: Optional[list] = None,
    recent_smart_gen: bool = False,
    pending_flow: Optional[dict] = None,
    remembered_target: Optional[dict] = None,
    conversation_language: Optional[str] = None,
    built_from_request: Optional[str] = None,
) -> str:
    """Compose the user message + recent conversation + workspace context."""
    lines = ["USER MESSAGE:", request.message or ""]

    attachments = getattr(request, "attachments", None)
    if attachments:
        # The converter reads the type off the file, unless the user asks for one.
        lines.append("")
        lines.append(
            f"ATTACHED FILES: {len(attachments)}. They decide which diagram they hold: set target_diagram_type "
            "only when the message itself names a diagram, and leave it null otherwise, also for "
            "create_complete_system_intent."
        )

    if remembered_target:
        # See REMEMBERED TARGET in the system prompt.
        parts = []
        if remembered_target.get("kind"):
            parts.append(
                f"target_kind={remembered_target['kind']}, "
                f"target_description={remembered_target.get('description') or ''!r}"
            )
        if remembered_target.get("architecture"):
            parts.append(f"architecture={remembered_target['architecture']!r}")
        lines.append("")
        lines.append(
            "REMEMBERED TARGET (stated earlier for this project): " + "; ".join(parts)
        )
    if conversation_language:
        lines.append("")
        lines.append(f"CONVERSATION LANGUAGE: {conversation_language}")
    if built_from_request:
        # See MODEL BUILT FROM in the system prompt. A session record, so the
        # scope does not depend on how the history reads.
        lines.append("")
        lines.append(
            "MODEL BUILT FROM (the assistant built this project's model from this request of the user): "
            + built_from_request.strip().replace("\n", " ")[:300]
        )

    if pending_flow:
        # The assistant is awaiting a reply — see PENDING QUESTION HANDLING
        # in the system prompt.
        lines.append("")
        lines.append(
            "PENDING QUESTION (the assistant just asked this and is awaiting "
            "a reply):"
        )
        lines.append(f"\u00ab{pending_flow.get('question', '')}\u00bb")
        lines.append(
            "VALID ANSWERS: "
            + ", ".join(pending_flow.get("valid_answers", []))
            + "  (set pending_flow_action='new_request' if the message is "
            "not a reply to this)"
        )

    if recent_smart_gen:
        # Structured recency signal (set when a smart generation completes) —
        # the primary cue for the SMART-GEN FOLLOW-UP rule, robust against
        # reply-copy rewording in the history snippets below.
        lines.append("")
        lines.append(
            "RECENT SMART GENERATION: this project already has a generated app: a "
            "smart / Spec-Driven generation completed in this conversation within "
            "the last few minutes, or its linked GitHub repo holds the app."
        )

    # See CHANGE TARGET in the system prompt: the editor's indicator, a fact.
    change_target = getattr(getattr(request, "context", None), "change_target", None)
    if change_target in _CHANGE_TARGET_LINES:
        lines.append("")
        lines.append(_CHANGE_TARGET_LINES[change_target])

    # Recent conversation turns so the classifier can resolve referents
    # ("the same", "continue", "do that for all", "it", "that one")
    # against what was just asked/done — the difference between an agent
    # that remembers the session and one that treats every message cold.
    hist_lines = _history_lines(history)
    if hist_lines:
        lines.append("")
        lines.append(
            "RECENT CONVERSATION (oldest first; resolve referents such as "
            '"the same", "continue", "it", "do that for all" against it, '
            "but classify the USER MESSAGE above — not these prior turns):"
        )
        lines.extend(hist_lines)

    ctx = getattr(request, "context", None)
    if ctx is None:
        return "\n".join(lines)

    summary_lines = []
    active_type = getattr(ctx, "active_diagram_type", None)
    if active_type:
        summary_lines.append(f"- active diagram: {active_type}")
    # FULL editor content: every relevant diagram type with its element
    # count + a few element names, and an explicit "not present" line for
    # missing ones — so the classifier can reason about what already exists
    # and about prerequisites (e.g. a webapp request when no GUI exists).
    summary_lines.extend(_workspace_summary_lines(ctx))
    # Full class-name list (up to 30) for the domain_mismatch judgement.
    class_names = _extract_class_names(ctx)
    if class_names:
        summary_lines.append(
            "- all class names: " + ", ".join(class_names[:30])
        )

    # Whether the editor sent its trace record (see traceability_question_intent).
    trace_digest = getattr(ctx, "trace_digest", None)
    if isinstance(trace_digest, dict):
        counts = trace_digest.get("counts")
        counts = counts if isinstance(counts, dict) else {}

        def _count(key: str):
            # The parser bounds counts; a hand-built context is bounded here too.
            value = counts.get(key)
            ok = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= TRACE_DIGEST_MAX_COUNT
            return value if ok else "?"

        summary_lines.append(
            "- traceability record: sent "
            f"({_count('artifacts')} artifacts, {_count('outOfDateLinks')} out-of-date links)"
        )

    if summary_lines:
        lines.append("")
        lines.append("WORKSPACE CONTEXT (what is currently in the editor):")
        lines.extend(summary_lines)
    return "\n".join(lines)


# Sub-element types whose names are member rows, not top-level diagram
# elements — excluded from the per-diagram name preview.
_NAME_SKIP_TYPES = {
    "ClassAttribute", "ClassMethod", "ClassOCLConstraint",
    "ObjectAttribute", "ObjectMethod",
}

# The diagram types worth surfacing to the classifier, with a human unit.
_RELEVANT_DIAGRAM_TYPES = [
    ("ClassDiagram", "class(es)"),
    ("ObjectDiagram", "object(s)"),
    ("StateMachineDiagram", "state(s)"),
    ("AgentDiagram", "agent element(s)"),
    ("GUINoCodeDiagram", "GUI page(s)"),
    ("QuantumCircuitDiagram", "quantum element(s)"),
    ("BPMN", "process element(s)"),
    ("UserDiagram", "user profile element(s)"),
    ("ComponentDiagram", "component element(s)"),
    ("DeploymentDiagram", "deployment element(s)"),
]


def _diagram_element_names(model: Any, limit: int = 8) -> tuple[int, list[str]]:
    """(top-level element count, up to ``limit`` element names) for a model.

    Skips member rows (attributes/methods) and child elements so the names
    are the meaningful top-level entities. Never raises.
    """
    if not isinstance(model, dict):
        return 0, []
    count = 0
    names: list[str] = []
    if isinstance(model.get("pages"), list):
        # A GUI model holds pages, not elements. The editor's empty default
        # page (no components) is not a screen yet.
        for page in model["pages"]:
            frames = page.get("frames") if isinstance(page, dict) else None
            if not any(
                isinstance(frame, dict) and (frame.get("component") or {}).get("components")
                for frame in frames or []
            ):
                continue
            count += 1
            name = page.get("name")
            if isinstance(name, str) and name.strip() and len(names) < limit:
                names.append(name.strip())
        return count, names
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return 0, []
    for elem in elements.values():
        if not isinstance(elem, dict):
            continue
        if elem.get("type") in _NAME_SKIP_TYPES:
            continue
        if elem.get("owner"):
            continue
        count += 1
        name = elem.get("name")
        if isinstance(name, str) and name.strip() and len(names) < limit:
            names.append(name.strip())
    return count, names


def _shown_names(names: list[str], count: int) -> str:
    """`` (Book, Author, +3 more)``, or nothing when no element has a name."""
    if not names:
        return ""
    return f" ({', '.join(names)}{f', +{count - len(names)} more' if count > len(names) else ''})"


def _workspace_summary_lines(ctx: Any) -> list[str]:
    """Per-diagram-type summary of everything currently in the editor.

    One line per relevant diagram type: present types show their element
    count + a few names, one line per tab when there are several;
    missing types show "not present". Never raises.
    """
    out: list[str] = []
    for dtype, unit in _RELEVANT_DIAGRAM_TYPES:
        try:
            diagrams = ctx.get_all_diagrams_of_type(dtype)
        except Exception:
            diagrams = []
        tabs = [(tab, *_diagram_element_names(tab.get("model"))) for tab in diagrams if isinstance(tab, dict)]
        if not any(count for _tab, count, _names in tabs):
            out.append(f"- {dtype}: not present")
        elif len(tabs) == 1:
            _tab, count, names = tabs[0]
            out.append(f"- {dtype}: {count} {unit}{_shown_names(names, count)}")
        else:
            # Which tab holds what: a message can name one that is not open.
            open_tab = ctx.get_diagram_from_snapshot(dtype)
            out.append(f"- {dtype}: {len(tabs)} tabs")
            out.extend(
                f'  - "{tab.get("title") or UNTITLED_TAB}"{" (open)" if tab is open_tab else ""}: '
                f"{count} {unit}{_shown_names(names, count)}"
                for tab, count, names in tabs
            )
    return out


def _extract_class_names(ctx: Any) -> list[str]:
    """Pull class names from the active ClassDiagram in the project snapshot.

    Returns an empty list when there is no ClassDiagram, the diagram is
    empty, or the snapshot shape is unexpected. Never raises.
    """
    try:
        diagram = ctx.get_diagram_from_snapshot("ClassDiagram")
    except Exception:
        return []
    if not isinstance(diagram, dict):
        return []
    model = diagram.get("model")
    if not isinstance(model, dict):
        return []
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return []
    names: list[str] = []
    for elem in elements.values():
        if not isinstance(elem, dict):
            continue
        if elem.get("type") not in ("Class", "AbstractClass"):
            continue
        name = elem.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _post_validate(result: UnifiedClassification, message: str = "") -> UnifiedClassification:
    """Complete a verdict the model left half-filled.

    Shape only: this never re-reads the user's words to send the message
    somewhere else. The verdict is final.
    """
    result = _normalize_target_fields(result)
    if result.then_generate == "smart":
        if result.intent != "modify_model_intent":
            result.then_generate = None
        elif not (result.refined_instructions or "").strip():
            result.refined_instructions = (message or "").strip()
    if result.intent != "generation_intent":
        return result
    if result.generation_route is None:
        # The route follows from the fields the model did fill in.
        result.generation_route = (
            "smart" if (result.refined_instructions or "").strip() and not result.generator_type
            else "deterministic"
        )
    if result.generation_route == "smart" and not (result.refined_instructions or "").strip():
        # The user's own words are the brief.
        result.refined_instructions = (
            (message or "").strip() or "Build a custom application from the current model."
        )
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
    return UnifiedClassification(
        intent="fallback_intent", reason=f"[classifier-error] {reason}")


def _current_event_id(session: Any) -> Optional[str]:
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
