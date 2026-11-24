import logging
import re
import time
from typing import Any

from baf.core.session import Session

from codegen.smart_generation_handler import (
    build_trigger_smart_generator_payload,
)
from common import pending_dialogs
from common.pending_dialogs import (
    CONFIG_PROMPT_ATTEMPTS,
    MISMATCH_REGEN_PENDING,
    PENDING_GENERATOR_CONFIG,
    PENDING_GENERATOR_TYPE,
    PENDING_SMART_GEN_INSTRUCTIONS,
    PENDING_SMART_GEN_MODE,
    PENDING_SMART_GEN_ORIGINAL_REQUEST,
    PENDING_SMART_GEN_PRIOR_ORIGINAL,
    PENDING_SMART_GEN_PROVIDER,
    PENDING_SMART_GEN_REMEMBER_NEWEST,
    PENDING_SMART_GEN_TIMESTAMP,
    PLAN_GENERATION_CONFIRM_FLAG,
)
from common.session_keys import (
    LAST_SMART_GEN_AT,
    LAST_SMART_GEN_PROJECT_ID,
    LAST_SMART_GEN_SUMMARY,
    SMART_GEN_ARMED_PROJECT_ID,
    UNIFIED_CLASSIFICATION,
)
from conversation.reply_copy import OUT_OF_SCOPE_REDIRECT, SPEC_DRIVEN_NAME
from conversation.session_helpers import reply_message, reply_payload
from llm import byok_config
from llm.byok import PROVIDER_NAMES
from prompts import spec_driven as spec_prompts
from protocol.actions import Action
from protocol.types import AssistantRequest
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
from routing.guards import generation_route, is_past_generation_question
from routing.unified_classifier import (
    UnifiedClassification,
)
from routing.unified_classifier import (
    classify_message as _unified_classify_message,
)
from utilities.model_context import is_diagram_nontrivial
from utilities.original_request import (
    clear_original_request,
    current_target,
    original_request_for_project,
    remember_original_request,
    restore_original_request,
    snapshot_original_request,
)

try:
    from llm.provider import get_provider as _get_llm_provider
except ImportError:  # pragma: no cover — keeps the module importable in
    # test environments where the BAF stack isn't set up. Non-ImportError
    # failures (real bugs in llm.provider) are NOT swallowed.
    _get_llm_provider = None  # type: ignore[assignment]


from codegen.generation_dialogs import (
    _AGAIN,
    _APP_OBJECT,
    _APP_SIDE,
    _BARE_GENERATE_RE,
    _CONFIG_CANCEL_PHRASES,
    _CONTENT_FREE_FOLLOW_UP_RE,
    _FIX,
    _FIX_INTENT_RE,
    _FIX_OBJECT,
    _FOLLOW_UP_OBJECT,
    _HIDDEN_MODEL_RE,
    _MAX_SHOWN_MODEL_CHARS,
    _NO_EARLIER_REQUEST_MESSAGE,
    _PLAN_GEN_CONFIRM_PHRASES,
    _POLITE_PREFIX,
    _POLITE_SUFFIX,
    _REDO,
    _SMART_GEN_CANCEL_PHRASES,
    _SMART_GEN_CONFIRM_PHRASES,
    _SMART_GEN_STASH_TTL_SECONDS,
    _STARTING_OVER_DISPOSITIONS,
    _WHOLE_APP,
    _architecture_note,
    _asks_to_start_over,
    _build_mismatch_confirmation,
    _build_smart_gen_confirmation,
    _classification_to_legacy,
    _clear_pending_smart_gen,
    _editor_edits_last_result,
    _generation_key,
    _instructions_naming_target,
    _is_content_free_follow_up,
    _iter_models_of_type,
    _key_note,
    _looks_like_fix_request,
    _missing_generator_prerequisites,
    _norm_prompt,
    _normalized_message,
    _original_for_smart_generation,
    _pending_smart_gen_project_changed,
    _plan_pause_exact_decision,
    _previous_result_gone,
    _project_has_any_model,
    _project_has_diagram_model,
    _read_unified_mismatch_info,
    _request_context,
    _request_for_run,
    _request_target,
    _run_starts_from_the_model,
    _shown_model,
    _smart_gen_confirmation_decision,
    _smart_gen_stash_is_fresh,
    _starting_over_on_linked_repo,
    _stash_smart_gen,
)
from codegen.generator_config import (
    _AWAITING_SELECTION,
    _DIAGRAM_TYPE_TOKENS,
    _DIALECT_ALIASES,
    DIALECT_VALUES,
    GENERATOR_REQUIRED_FIELDS,
    MODE_VALUES,
    QISKIT_BACKENDS,
    _build_config_prompt,
    _clear_pending_state,
    _extract_app_name_from_context,
    _extract_project_name_from_context,
    _get_pending_state,
    _required_missing,
    _resolve_dialect,
    _sanitize_identifier,
    _set_pending_state,
    _validate_config,
    parse_inline_generator_config,
)


def _get_classification_from_cache_or_classify(session, request):
    """Adapt the unified classifier's verdict for generation dispatch.

    The per-event cache is trusted only for GENERATION verdicts; anything
    else re-classifies this request's own text (see inline comment).

    The unified classifier is the SINGLE rulebook for generation
    sub-routing. The legacy generation-only classifier (a second prompt
    that had drifted out of sync — e.g. it contradicted the SQL-dialect
    and rest_api/backend deterministic rules) is retired; whatever the
    unified call decided is adapted via ``_classification_to_legacy``.
    """
    cached: UnifiedClassification | None = session.get(UNIFIED_CLASSIFICATION)
    if cached is not None and cached.intent == "generation_intent":
        return _classification_to_legacy(cached)
    # Empty or NON-generation cache: the per-event cache belongs to the
    # ORIGINAL user message, and internally synthesized sub-requests (the
    # planner's Phase-2 "generate django" step of a compound "create X and
    # generate Y" plan) share that event — adapting the original create
    # verdict for them routed the generation back into modeling and RECURSED
    # instead of generating. Classify THIS request's own text directly
    # (uncached; one classifier-tier call).
    llm_provider = _get_llm_provider() if _get_llm_provider else None
    return _classification_to_legacy(_unified_classify_message(request, llm_provider))


logger = logging.getLogger(__name__)

_MODEL_CHANGING_INTENTS = {"create_complete_system_intent", "modify_model_intent"}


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
    msg_lower = (request.message or "").strip().lower()

    decision = _smart_gen_confirmation_decision(msg_lower)

    if decision is None:
        # Allow the classifier to cancel on the user's behalf (novel phrasings
        # like "rather not"), but NEVER confirm: firing the generator spends a
        # run on the user's API key, so confirmation must come from the
        # exact-phrase list only.
        _uc = session.get(UNIFIED_CLASSIFICATION)
        if (
            getattr(_uc, "pending_flow_action", None) == "answer"
            and getattr(_uc, "pending_flow_answer", None) == "cancel"
        ):
            decision = "cancel"
        elif (
            getattr(_uc, "pending_flow_action", None) == "new_request"
            and getattr(_uc, "intent", None) in _MODEL_CHANGING_INTENTS
            and _norm_prompt(request.message)
            != _norm_prompt(pending_dialogs.get(session, MISMATCH_REGEN_PENDING) or "")
        ):
            # The prepared run was built for the model as it was. A create or
            # modify replaces that context: drop the stash so it can neither
            # resurface as a one-click "Continue" later nor keep feeding the
            # classifier a pending "run the generator?" question every turn.
            logger.info("[SmartGen] Model-changing request abandons the pending run")
            _clear_pending_smart_gen(session)
            return False

    if decision == "cancel":
        _clear_pending_smart_gen(session)
        _clear_pending_state(session)
        reply_message(session, "Cancelled. Your model is unchanged.")
        return True

    if decision == "confirm":
        from codegen.smart_generation_handler import GenerationClassification

        stashed_instructions = pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) or ""
        stashed_provider = pending_dialogs.get(session, PENDING_SMART_GEN_PROVIDER) or "anthropic"
        stashed_ts = pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)
        stashed_original = pending_dialogs.get(session, PENDING_SMART_GEN_ORIGINAL_REQUEST) or ""
        stashed_mode = pending_dialogs.get(session, PENDING_SMART_GEN_MODE)
        stashed_remember_newest = pending_dialogs.get(session, PENDING_SMART_GEN_REMEMBER_NEWEST) is not False
        if _pending_smart_gen_project_changed(session):
            _clear_pending_smart_gen(session)
            _clear_pending_state(session)
            reply_message(session, "The open project changed. Please prepare generation for this project again.")
            return True
        if not _smart_gen_stash_is_fresh(stashed_ts):
            _clear_pending_smart_gen(session)
            _clear_pending_state(session)
            reply_message(
                session,
                "That generation request expired — please ask again and I'll prepare a fresh run.",
            )
            return True
        _clear_pending_smart_gen(session, run_fired=bool(stashed_instructions.strip()))
        if stashed_instructions.strip():
            payload = build_trigger_smart_generator_payload(
                GenerationClassification(
                    route="smart",
                    refined_instructions=stashed_instructions,
                    provider=stashed_provider,
                    reason="user confirmed the run",
                ),
                reason_prefix="generating with current model",
                original_request=stashed_original,
                mode=stashed_mode,
                previous_result_gone=_run_starts_from_the_model(session),
                remember_newest=stashed_remember_newest,
            )
            reply_payload(session, payload)
            return True

    return False


def handle_pending_plan_generation_confirmation(session: Session) -> bool:
    """Intercept an exact answer to the plan-pause question before intent
    routing (mirrors :func:`handle_pending_smart_gen_confirmation`).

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
    if not (
        pending_generator
        and pending_generator != _AWAITING_SELECTION
        and isinstance(pending_config, dict)
        and pending_config.get(PLAN_GENERATION_CONFIRM_FLAG)
    ):
        return False

    from protocol.adapters import parse_assistant_request

    request = parse_assistant_request(session)
    if getattr(request, "action", None) == Action.FRONTEND_EVENT:
        return False
    if _plan_pause_exact_decision((request.message or "").strip().lower()) is None:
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

      1. The unified classifier (one classifier-tier call per message,
         with BAF's local Simple classifier as fallback) decides whether
         this is a generation request. Its ``json_intent_matches``
         transition routes to ``generation_state`` on its own.
      2. Inside ``generation_state``, ``handle_generation_request`` calls
         the unified classifier's cached verdict (no extra LLM
         call) for the smart-vs-deterministic sub-routing.

    The only jobs of this function are the two non-intent signals BAF's
    classifier can't see:

      * ``frontend_event`` callbacks (``generator_result``, etc.) —
        ``raw_payload`` events, not conversational messages.
      * pending generator/config or smart-generation confirmation state —
        the next message belongs to the in-progress flow, not a new intent.

    Older versions of this function ran text-content heuristics
    (``detect_generator_type``, ``_is_modeling_request``, phrase lists,
    etc.) as a safety net for BAF misclassifications. That net is
    removed — BAF's ``generation_intent`` description was strengthened
    to cover non-BESSER stacks (rails, rust, kotlin, …) so it routes
    correctly on its own.
    """
    if request.action == Action.FRONTEND_EVENT:
        return True
    return pending_dialogs.is_open(session, pending_dialogs.GENERATOR) or pending_dialogs.is_open(
        session, pending_dialogs.SMART_GEN
    )


def _normalize_defaults(generator_type: str, request: AssistantRequest, config: dict[str, Any]) -> dict[str, Any]:
    if generator_type == "django":
        config.setdefault("project_name", _extract_project_name_from_context(request))
        app_name = _extract_app_name_from_context(request)
        if config.get("project_name") == app_name:
            app_name = f"{app_name}_app"
        config.setdefault("app_name", app_name)
        config.setdefault("containerization", True)
    elif generator_type == "sql":
        config.setdefault("dialect", "sqlite")
    elif generator_type == "sqlalchemy":
        config.setdefault("dbms", "sqlite")
    elif generator_type == "jsonschema":
        config.setdefault("mode", "regular")
    elif generator_type == "backend":
        config.setdefault("framework", "django")
    elif generator_type == "smartdata":
        config.setdefault("output_format", "json")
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
_GENERATOR_DONE_MESSAGES: dict[str, str] = {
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


def _handle_frontend_event(request: AssistantRequest, session=None) -> dict[str, Any]:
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
            result_message = _GENERATOR_DONE_MESSAGES.get(gen, "Your code is generated and ready to download.")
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
    metadata: dict[str, Any],
    session,
) -> dict[str, Any]:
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
        if incomplete:
            if blocker_count:
                head = (
                    f"The {SPEC_DRIVEN_NAME} finished with {blocker_count} unresolved "
                    f"blocker{'s' if blocker_count != 1 else ''}; the result is incomplete"
                )
            else:
                head = f"The {SPEC_DRIVEN_NAME} produced output, but the run stopped early so it may be incomplete"
            if incomplete_reason:
                head += f": {incomplete_reason}"
            parts = [head + cost_text + "."]
        elif unverified:
            # Some class of checks left no evidence: never a success.
            what = (
                "finished updating your application, but the update is not verified"
                if edited
                else "generated your application, but it is not verified"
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
                f"The {SPEC_DRIVEN_NAME} {done} {real} unresolved blocker{'s' if real != 1 else ''}" + cost_text + "."
            ]
        else:
            done = "finished updating your application" if edited else "generation finished successfully"
            parts = [f"{SPEC_DRIVEN_NAME} {done}" + cost_text + "."]
            if real is None and blocker_count:
                parts.append(f"{blocker_count} check{'s' if blocker_count != 1 else ''} could not be verified.")
        if not incomplete and not unverified:
            if isinstance(not_confirmed, int) and not_confirmed > 0:
                parts.append(f"{not_confirmed} check{'s' if not_confirmed != 1 else ''} could not be confirmed.")
            if failed:
                parts.append(
                    f"{failed} test{'s' if failed != 1 else ''} the agent wrote ran against the app and failed."
                )
        if metadata.get("filename") or metadata.get("fileName"):
            parts.append(f"File: {metadata.get('filename') or metadata.get('fileName')}")
        if incomplete:
            again = "start another run" if edited else "run the generation again"
            parts.append(f"You can {again} to finish the remaining changes.")
        elif unverified:
            parts.append("You can download the application to inspect it as-is.")
        result_message = " ".join(parts)
        suggestions = None
    elif error_code == "COST_CAP":
        result_message = (
            f"The {SPEC_DRIVEN_NAME} run hit its cost cap before finishing"
            + cost_text
            + ". You can retry with a larger budget, or narrow the "
            "instructions so less code needs to be generated."
        )
        suggestions = ["Retry with refined instructions"]
    elif error_code == "CANCELLED":
        result_message = f"The {SPEC_DRIVEN_NAME} run was stopped" + cost_text + "."
        suggestions = ["Retry the generation"]
    elif error_code == "INVALID_KEY":
        result_message = (
            f"{SPEC_DRIVEN_NAME} generation failed: the provider rejected the API key. "
            "Check the key in the AI settings and try again."
        )
        suggestions = None
    else:
        detail = message if isinstance(message, str) and message.strip() else None
        result_message = (
            f"{SPEC_DRIVEN_NAME} generation failed"
            + (f" ({error_code})" if error_code else "")
            + cost_text
            + ("." if not detail else f": {detail}")
        )
        suggestions = ["Retry with refined instructions"]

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
            # comes from where the run was armed (_stash_smart_gen). Without
            # it the timestamp is project-blind and leaks into the next
            # project the user opens in the same session.
            session.set(
                LAST_SMART_GEN_PROJECT_ID,
                session.get(SMART_GEN_ARMED_PROJECT_ID),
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

    payload: dict[str, Any] = {"action": Action.ASSISTANT_MESSAGE, "message": result_message}
    if suggestions:
        payload["suggestedActions"] = suggestions
    return payload


def _build_github_import_payload(
    owner: str,
    repo: str,
    branch: str | None,
) -> dict[str, Any]:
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


def handle_generation_request(session: Session, request: AssistantRequest) -> dict[str, Any]:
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

    # Past-generation QUESTION guard: after a run finished, "What we
    # generated" can classify as generation_intent and re-arm the whole
    # confirmation instead of being answered. A past-tense/interrogative
    # reference to the finished run — with no future-directed word — is a
    # question about the outcome, never a new
    # run. Deterministic, and only fires while a completed run is fresh.
    _msg = (request.message or "").strip()
    if is_past_generation_question(_msg):
        _summary = session.get(LAST_SMART_GEN_SUMMARY)
        _at = session.get(LAST_SMART_GEN_AT) or 0
        if _summary and (time.time() - float(_at)) < 1800:
            logger.info(
                "Past-generation question answered from stashed outcome (no new run armed): %r",
                _msg[:80],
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

    # Continue-from-GitHub guard: "continue from github.com/x/y" (or
    # "continue from my repo x/y") means resuming a PAST generation that was
    # pushed to GitHub. Deterministic and terminal: extract owner/repo/branch
    # and hand the frontend a trigger_github_import action — it calls the
    # backend import endpoint, loads the project, and arms the modify
    # machinery. Runs BEFORE sub-route dispatch so no LLM verdict (smart /
    # deterministic / modeling) can swallow the import into a fresh run.
    _gh_ref = _extract_github_reference(_msg)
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
            _gh_owner,
            _gh_repo,
            _gh_branch,
        )
        return _build_github_import_payload(_gh_owner, _gh_repo, _gh_branch)

    # Pending smart-generation confirmation: short-circuit the classifier only
    # for an unambiguous whole yes/no/cancel reply. Qualified or mixed replies
    # are deliberately not treated as approval to spend the user's API key.
    msg_lower = (request.message or "").strip().lower()
    has_pending_smart_gen = bool(pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS))
    smart_gen_decision = _smart_gen_confirmation_decision(msg_lower) if has_pending_smart_gen else None
    if has_pending_smart_gen and smart_gen_decision is None:
        # ActiveFlow: the classifier may CANCEL on the user's behalf (novel
        # phrasings like "rather not" — cancelling is always safe) but must
        # NEVER CONFIRM: firing the generator SPENDS a run (the user's own
        # API key on BYOK), so confirmation stays exact-phrase/button-only
        # (an LLM can read e.g. "fast", meant for the GUI choice, as an eager
        # confirm).
        _uc_sc = session.get(UNIFIED_CLASSIFICATION)
        if (
            getattr(_uc_sc, "pending_flow_action", None) == "answer"
            and getattr(_uc_sc, "pending_flow_answer", None) == "cancel"
        ):
            smart_gen_decision = "cancel"

    if smart_gen_decision == "cancel":
        _clear_pending_smart_gen(session)
        _clear_pending_state(session)
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": "Cancelled. Your model is unchanged.",
        }

    if smart_gen_decision == "confirm":
        # Explicit user confirmation: fire the smart-gen handoff with the
        # previously-stashed instructions / provider. This is the ONLY
        # place a trigger_smart_generator payload is emitted — every
        # other path stashes + asks first (the run spends the
        # user's own API key).
        from codegen.smart_generation_handler import GenerationClassification

        stashed_instructions = pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) or ""
        stashed_provider = pending_dialogs.get(session, PENDING_SMART_GEN_PROVIDER) or "anthropic"
        stashed_ts = pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP)
        stashed_original = pending_dialogs.get(session, PENDING_SMART_GEN_ORIGINAL_REQUEST) or ""
        stashed_mode = pending_dialogs.get(session, PENDING_SMART_GEN_MODE)
        stashed_remember_newest = pending_dialogs.get(session, PENDING_SMART_GEN_REMEMBER_NEWEST) is not False
        if _pending_smart_gen_project_changed(session):
            _clear_pending_smart_gen(session)
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": "The open project changed. Please prepare generation for this project again.",
            }
        if not _smart_gen_stash_is_fresh(stashed_ts):
            # Reject stale confirmations: a stash older than the TTL may
            # belong to a long-abandoned dialog the user no longer means.
            _clear_pending_smart_gen(session)
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": ("That generation request expired — please ask again and I'll prepare a fresh run."),
            }
        _clear_pending_smart_gen(session, run_fired=bool(stashed_instructions.strip()))
        if stashed_instructions.strip():
            return build_trigger_smart_generator_payload(
                GenerationClassification(
                    route="smart",
                    refined_instructions=stashed_instructions,
                    provider=stashed_provider,
                    reason="user confirmed the run",
                ),
                reason_prefix="generating with current model",
                original_request=stashed_original,
                mode=stashed_mode,
                previous_result_gone=_run_starts_from_the_model(session),
                remember_newest=stashed_remember_newest,
            )
        # Fall through to normal classification if the stash was empty.

    # Typed "Update model + generate": users sometimes TYPE the mismatch
    # button's label instead of clicking it. The raw label would re-classify as
    # a fresh smart-gen request and re-show the mismatch question in a loop
    # (and, below, clear the stashed run as a "different request"). Treat any
    # label alias as the button press: dispatch the stashed rebuild prompt to
    # the modeling path — the create choke point
    # then resumes the stashed smart-gen exactly like the real button.
    _regen_stash_alias = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    if (
        isinstance(_regen_stash_alias, str)
        and _regen_stash_alias.strip()
        and _norm_prompt(request.message) in _MISMATCH_LABEL_ALIASES
    ):
        logger.info("[Generation] Typed mismatch-button label — dispatching the stashed rebuild prompt")
        request.message = _regen_stash_alias
        try:
            from execution import execute_planned_operations

            execute_planned_operations(
                session=session,
                request=request,
                default_mode="complete_system",
                matched_intent="create_complete_system_intent",
            )
            return None
        except Exception:
            logger.exception("[Generation] mismatch label dispatch failed")

    _regen_prompt = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    _is_regen_rebuild = isinstance(_regen_prompt, str) and _norm_prompt(request.message) == _norm_prompt(_regen_prompt)
    if has_pending_smart_gen and not _is_regen_rebuild:
        _stash_intent = getattr(session.get(UNIFIED_CLASSIFICATION), "intent", None)
        if _stash_intent == "out_of_scope_intent":
            # Off-topic interjection ("draw me a cat") at the confirmation:
            # answer it and KEEP the prepared run so "Continue" still works.
            # (out_of_scope_state is unreachable here — the pending stash
            # suppresses intent routing.)
            return {"action": Action.ASSISTANT_MESSAGE, "message": OUT_OF_SCOPE_REDIRECT}
        if _stash_intent == "decline_intent":
            # A decline at the confirmation IS the answer: cancel cleanly.
            _clear_pending_smart_gen(session)
            _clear_pending_state(session)
            return {"action": Action.ASSISTANT_MESSAGE, "message": "Cancelled. Your model is unchanged."}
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
        _use_pending and isinstance(pending_config, dict) and bool(pending_config.get(PLAN_GENERATION_CONFIRM_FLAG))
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
        pending_config = {k: v for k, v in pending_config.items() if k != PLAN_GENERATION_CONFIRM_FLAG}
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
            elif (_flow_act == "answer" and _flow_ans == "cancel") or _pause_intent == "decline_intent":
                _decision = "cancel"

        if _decision == "cancel":
            _clear_pending_state(session)
            pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    "Understood — I won't run code generation. Your model is ready whenever you'd like to continue."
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
                "[Generation] Plan-paused '%s' generation abandoned — message is not a confirmation",
                pending_generator,
            )
            _clear_pending_state(session)
            pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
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
        if not _plan_pause_confirmed and (
            _norm_prompt(request.message) in _CONFIG_CANCEL_PHRASES
            or getattr(_uc_cfg, "intent", None) == "decline_intent"
            or (
                getattr(_uc_cfg, "pending_flow_action", None) == "answer"
                and getattr(_uc_cfg, "pending_flow_answer", None) == "cancel"
            )
        ):
            logger.info(
                "[Generation] Pending '%s' config flow cancelled by the user",
                pending_generator,
            )
            _clear_pending_state(session)
            pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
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
                _fresh.route == "deterministic" and _fresh.generator_type and _fresh.generator_type != pending_generator
            )
            if pivoted:
                logger.info(
                    "generation pivot: abandoning pending '%s' config flow for route=%s generator_type=%s",
                    pending_generator,
                    _fresh.route,
                    _fresh.generator_type,
                )
                _clear_pending_state(session)
                pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
                _use_pending = False
                classification = _fresh  # reuse below; avoids a second lookup

    if _use_pending:
        # Multi-turn continuation: user is answering the pending generator's
        # config prompt (e.g. "what's your Django project name?"). Use the
        # already-picked generator and fall through to the config parsing /
        # dispatch path below without re-routing.
        generator_type: str | None = pending_generator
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
            classification.route,
            classification.generator_type,
            classification.reason,
        )

        if classification.route == "smart":
            _clear_pending_state(session)
            pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)

            # Domain-mismatch guard: when the user's request describes a
            # different domain than their existing class diagram, refuse
            # to silently rewrite generated code that won't match their
            # model. Surface the choice to the user via quick actions.
            is_mismatch, suggested = _read_unified_mismatch_info(session)
            if is_mismatch and suggested:
                return _build_mismatch_confirmation(
                    session,
                    classification,
                    suggested,
                    user_message=getattr(request, "message", None),
                )

            # Never fire directly: the Spec-Driven Agent spends the user's
            # own API key, so stash + ask for explicit confirmation.
            # Pass the user's own message so the confirmation copy can tell a
            # fix/modify apart from a first build.
            return _build_smart_gen_confirmation(
                session,
                classification.refined_instructions or "",
                classification.provider or "anthropic",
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
                _mode, _intent = "modify_model", "modify_model_intent"
            else:
                _mode, _intent = "complete_system", "create_complete_system_intent"
            try:
                from execution import execute_planned_operations

                execute_planned_operations(
                    session=session,
                    request=request,
                    default_mode=_mode,
                    matched_intent=_intent,
                )
                return None
            except Exception as exc:
                logger.error(f"[GenRedirect] modeling build failed: {exc}", exc_info=True)
                return {
                    "action": Action.ASSISTANT_MESSAGE,
                    "message": (
                        'It looks like you want to design a system. Try **"create a class diagram for a library"**.'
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
        _lower_msg = (request.message or "").lower()

        # If the message is really about creating a diagram (class diagram,
        # state diagram, etc.) rather than generating code, redirect the user
        # back to the modeling intent instead of showing the generator menu.
        _non_gui_diagram_tokens = [
            "class diagram",
            "object diagram",
            "state machine",
            "state diagram",
            "structural diagram",
            "domain model",
            "quantum circuit",
            "quantum diagram",
            "agent diagram",
            "bpmn",
            "business process",
            "process diagram",
            "component diagram",
            "deployment diagram",
        ]
        if any(token in _lower_msg for token in _non_gui_diagram_tokens):
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    "It sounds like you want to **create a diagram**, not "
                    "generate source code. Try rephrasing as: "
                    '**"create a class diagram for a library system"** or '
                    '**"design a state machine for order processing"**.'
                ),
            }

        # Check if the user actually wants a GUI/frontend diagram, not code
        _gui_hints = [
            "gui",
            "frontend",
            "no-code",
            "nocode",
            "grapesjs",
            "ui diagram",
            "gui diagram",
            "create the gui",
        ]
        if any(hint in _lower_msg for hint in _gui_hints):
            _clear_pending_state(session)
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    "It sounds like you want to create a GUI diagram rather "
                    "than generate source code. Try saying something like: "
                    '**"create a GUI for the shoe store"** or '
                    '**"create the frontend diagram"**.'
                ),
            }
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

    config = parse_inline_generator_config(
        generator_type=generator_type,
        message=request.message,
        request=request,
        existing_config=pending_config,
    )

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
    if "use default" in _lower_msg or _lower_msg.strip() == "defaults":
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
            prompt = _build_config_prompt(generator_type, missing_fields, request=request)
            if config_attempts >= 2:
                prompt += "\n\n*Or just say **use defaults** to proceed with suggested values.*"
            return {
                "action": Action.ASSISTANT_MESSAGE,
                "message": prompt,
            }

    # Only apply defaults AFTER confirming none are required-but-missing,
    # so users are always asked for parameters the generator needs.
    config = _normalize_defaults(generator_type, request, config)

    _clear_pending_state(session)
    pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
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
            "message": ("Opening **Save to GitHub** — connect GitHub if asked, then choose the repository."),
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
    # Validate the diagrams this specific generator consumes. An unrelated
    # model must not satisfy a ClassDiagram prerequisite, and canonical GUI
    # models carry ``pages`` rather than an ``elements`` map.
    request_context = getattr(request, "context", None)
    missing_prerequisites = _missing_generator_prerequisites(
        request_context,
        generator_type,
    )
    if missing_prerequisites:
        labels = {
            "ClassDiagram": "Class Diagram",
            "GUINoCodeDiagram": "GUI Diagram",
            "AgentDiagram": "Agent Diagram",
            "QuantumCircuitDiagram": "Quantum Circuit Diagram",
        }
        missing_text = " and ".join(f"**{labels.get(dtype, dtype)}**" for dtype in missing_prerequisites)
        if not _project_has_any_model(request_context):
            lead = "Your workspace looks empty"
        else:
            lead = f"Your workspace is missing a usable {missing_text}"
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "message": (
                f"{lead} — **{generator_type}** generation requires {missing_text}. "
                f"Describe what you want first "
                f'(e.g. *"create a library management system"*), then ask me to '
                f"generate the code."
            ),
        }

    return {
        "action": Action.TRIGGER_GENERATOR,
        "generatorType": generator_type,
        "config": config,
        "message": f"Starting **{generator_type}** code generation — this may take a moment.",
    }
