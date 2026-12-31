"""Orchestrator-driven multi-step dispatch and parallel execution.

Runs the request planner, splits operations into parallel-safe groups,
dispatches model and generation operations, and handles error reporting.
"""

import concurrent.futures
import contextvars
import logging
from typing import Dict, List, Optional, Tuple

from baf.core.session import Session

from protocol.types import AssistantRequest
from conversation.session_helpers import reply_message, reply_payload, emit_webapp_generate_prompt
from orchestrator import plan_assistant_operations, verdict_targets
from orchestrator.request_builders import build_request_for_target
from routing.generation_signals import GENERATOR_PREREQUISITES
from conversation.reply_copy import unsupported_editor_reply
from utilities.original_request import current_target
from common.errors import ErrorCode, ModelRefusal, classify_error, build_error_response
from common import pending_dialogs
from common.pending_dialogs import (
    PENDING_COMPLETE_SYSTEM,
    PENDING_GENERATOR_CONFIG,
    PENDING_GENERATOR_TYPE,
    PENDING_GUI_CHOICE,
    PENDING_WEBAPP_GENERATE,
    PLAN_GENERATION_CONFIRM_FLAG,
    PLAN_PAUSED_GENERATION_OP_KEY,
)

from .model_operations import (
    FAILED, SCREENS_LISTED_OP_KEY, Deferred, execute_model_operation,
)
from .progress import _report_progress
from .tabs import aim, keep_tabs

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Structured error payloads
# ------------------------------------------------------------------

def _build_error_payload(operation: dict, error: Exception, error_code: str = "unknown") -> dict:
    """Build a structured error payload with recovery hints."""
    try:
        code_enum = ErrorCode(error_code)
    except ValueError:
        code_enum = ErrorCode.UNKNOWN
    logger.error(f"Operation error: {error}")
    return build_error_response(
        code_enum,
        error.user_message() if isinstance(error, ModelRefusal) else "",
        operation=operation,
    )


def _classify_error(error: Exception) -> str:
    """Map an exception to a structured error code string."""
    return classify_error(error).value


def _clear_paused_plan_generation(session: Session, failed_type: Optional[str] = None) -> None:
    """Drop a plan-paused generation stash after a model-op failure or a cancel.

    Only clears the pending-generation state when it carries the plan-pause
    marker — a user-driven config flow (no marker) is never touched. A
    broken build must never leave a generator armed to fire on a later,
    unrelated affirmative. A failed *failed_type* the generator is not built
    from leaves it armed: its question was already asked."""
    config = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
    if isinstance(config, dict) and config.get(PLAN_GENERATION_CONFIRM_FLAG):
        needed = set(GENERATOR_PREREQUISITES.get(pending_dialogs.get(session, PENDING_GENERATOR_TYPE), ()))
        needed |= {source for diagram in needed for source in _DIAGRAM_DEPENDENCIES.get(diagram, ())}
        if failed_type and needed and failed_type not in needed:
            return
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, None)
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, None)
        logger.info("[PlannedOps] Cleared the plan's paused generation: its model step was not built")


# ------------------------------------------------------------------
# Parallel operation dispatch helpers
# ------------------------------------------------------------------

# A diagram built from another one: it waits for it, and is skipped when it failed.
_DIAGRAM_DEPENDENCIES: Dict[str, set] = {
    "GUINoCodeDiagram": {"ClassDiagram"},
    "ObjectDiagram": {"ClassDiagram"},
}


def _can_run_parallel(operations: List[dict]) -> Tuple[List[List[dict]], List[dict]]:
    """Split operations into parallel-safe groups.

    Model operations for DIFFERENT diagram types with no dependencies can run
    in parallel. Generation ops are returned apart.
    """
    model_ops = [op for op in operations if isinstance(op, dict) and op.get("type") == "model"]
    gen_ops = [op for op in operations if isinstance(op, dict) and op.get("type") == "generation"]

    independent_model_groups: Dict[str, List[dict]] = {}
    for op in model_ops:
        dt = op.get("diagramType", "unknown")
        independent_model_groups.setdefault(dt, []).append(op)

    all_types = set(independent_model_groups.keys())
    has_dependency = any(
        _DIAGRAM_DEPENDENCIES.get(dtype, set()) & all_types
        for dtype in all_types
    )
    if has_dependency:
        return [model_ops], gen_ops

    return list(independent_model_groups.values()), gen_ops


# ------------------------------------------------------------------
# Planned-operation dispatch
# ------------------------------------------------------------------

def execute_planned_operations(
    session: Session,
    request: AssistantRequest,
    default_mode: str,
    use_verdict: bool = True,
) -> None:
    """Plan the request from the classifier's verdict and dispatch each operation.

    ``use_verdict=False`` is for a request that is not the message the cached
    verdict classified (a stashed rebuild prompt): its plan is the default one.
    """
    from common.session_keys import UNIFIED_CLASSIFICATION

    _uc = session.get(UNIFIED_CLASSIFICATION) if use_verdict else None
    # Only an edit: a build asks replace or keep, and its answer comes with the open tab.
    if getattr(_uc, "intent", None) == "modify_model_intent" and getattr(_uc, "target_tab", None):
        _unaimed = aim(
            request, _uc.target_diagram_type or request.context.active_diagram_type, title=_uc.target_tab)
        if _unaimed:
            reply_message(session, _unaimed)
            return
    _targets = verdict_targets(_uc, request, default_mode)
    # An editor the assistant cannot model in has its type normalized to
    # ClassDiagram: unless the verdict names a diagram, the request would edit
    # the class diagram instead.
    _raw_context = (request.raw_payload or {}).get("context")
    _raw_active = _raw_context.get("activeDiagramType") if isinstance(_raw_context, dict) else None
    _unsupported = unsupported_editor_reply(_raw_active)
    if _unsupported and not _targets:
        reply_message(session, _unsupported)
        return
    _app_target = current_target(session, request) or {}
    operations = plan_assistant_operations(
        request=request,
        default_mode=default_mode,
        targets=_targets,
        then_generate=getattr(_uc, "then_generate", None),
        app_target_kind=_app_target.get("kind"),
    )

    if not operations:
        reply_message(session, "I couldn't determine an execution plan from your request.")
        return

    if getattr(_uc, "screens_listed", None):
        for op in operations:
            if isinstance(op, dict) and op.get("diagramType") == "GUINoCodeDiagram":
                op[SCREENS_LISTED_OP_KEY] = True

    model_groups, gen_ops = _can_run_parallel(operations)

    # ── WEB-APP PAUSE ────────────────────────────────────────────────
    # A "create a web app" plan builds the model + GUI and would then auto-run
    # web_app code generation. STRIP that generation op from the plan at the
    # source, so there is nothing to auto-run on ANY execution path (this is the
    # single source of truth — it supersedes the per-path gates). A session flag
    # then drives the "generate the web app?" prompt once the GUI is built; the
    # user triggers generation explicitly afterwards. Every other generator
    # (django, sql, ..., with or without screens) takes the general pause below.
    _webapp_build = (
        any(isinstance(op, dict) and op.get("diagramType") == "GUINoCodeDiagram" for op in operations)
        and any(op.get("generatorType") == "web_app" for op in gen_ops)
    )
    # The flag belongs to this plan: one left by an earlier web-app plan that
    # failed or was abandoned must not announce screens for this one.
    _webapp_plan = None
    if _webapp_build:
        from codegen.generation_handler import with_asked_options

        _webapp_plan = with_asked_options("web_app", {}, _uc) or True
    pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, _webapp_plan)
    if _webapp_build:
        logger.info("⏸️ [PlannedOps] Web-app build — stripped auto-generation; "
                    "user will be asked to generate after the GUI is built")

    # ── GENERALIZED PAUSE (every other generator) ────────────────────
    # A mixed "design X and generate Y" plan would auto-run generation the
    # moment the model lands — while the injection message is literally
    # asking "review or continue with generating?", self-answering its own
    # question. Extend the web-app pause to ALL generator types: strip the
    # generation op(s) from the plan and stash the first one in the existing
    # pending-generation state (PENDING_GENERATOR_TYPE / _CONFIG), marked as
    # awaiting confirmation. The injected model's follow-up question and
    # quick actions then let the user decide; an affirmative answer fires
    # the stashed generator through handle_generation_request's pending
    # path. Every plan has a model step (the planner always names a diagram),
    # so after these two pauses no generation op runs here.
    _mixed_plan = (
        bool(gen_ops)
        and not _webapp_build
        and any(isinstance(op, dict) and op.get("type") == "model" for op in operations)
    )
    if _mixed_plan:
        _paused_op = next(
            (op for op in gen_ops
             if isinstance(op.get("generatorType"), str) and op.get("generatorType")),
            None,
        )
        if _paused_op is not None:
            if len(gen_ops) > 1:
                logger.info(
                    "⏸️ [PlannedOps] Mixed plan carried %d generation ops — "
                    "stashing the first (%s); the user drives the rest explicitly",
                    len(gen_ops), _paused_op.get("generatorType"),
                )
            from codegen.generation_handler import parse_inline_generator_config, with_asked_options

            # The answer to the pause does not repeat the settings, so read them here.
            _paused_config = parse_inline_generator_config(
                _paused_op["generatorType"], request.message, request,
                existing_config=_paused_op.get("config"), describes_app=True,
            )
            _paused_config = with_asked_options(_paused_op["generatorType"], _paused_config, _uc)
            pending_dialogs.put(session, PENDING_GENERATOR_TYPE, _paused_op["generatorType"])
            pending_dialogs.put(session,
                PENDING_GENERATOR_CONFIG, {**_paused_config, PLAN_GENERATION_CONFIRM_FLAG: True},
            )
            for group in model_groups:
                for model_op in group:
                    model_op[PLAN_PAUSED_GENERATION_OP_KEY] = True
            logger.info(
                "⏸️ [PlannedOps] Mixed modeling+generation plan — paused '%s' "
                "generation until the user confirms",
                _paused_op["generatorType"],
            )

    total_steps = sum(len(g) for g in model_groups)

    working_request = request
    step_counter = 0
    screens_built = False  # a GUINoCodeDiagram step of this plan produced its diagram
    failed_types = set()  # diagram types this plan failed to build
    asks_app_update = getattr(_uc, "then_generate", None) == "smart"

    def _step_failed(operation: dict) -> None:
        failed_types.add(operation.get("diagramType"))
        _clear_paused_plan_generation(session, operation.get("diagramType"))
        if operation.get("diagramType") == "GUINoCodeDiagram":
            pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)

    # ── Phase 1: Model operations ────────────────────────────────────
    if len(model_groups) > 1:
        logger.info(
            f"[PlannedOps] Running {len(model_groups)} independent model group(s) in parallel"
        )

        confirmation_triggered = False
        # (planned op, op to queue) whose question waits for the plan's one dialog.
        deferred: List[Tuple[dict, dict]] = []

        def _run_model_group(group: List[dict]) -> List[Tuple[dict, Optional[str], Optional[Exception]]]:
            results = []
            for op in group:
                try:
                    executed = execute_model_operation(
                        session, working_request, op, default_mode=default_mode,
                    )
                    results.append((op, executed, None))
                except Exception as exc:
                    results.append((op, None, exc))
            return results

        # Steps are announced before they run: a line sent after a result would
        # end the turn on a progress frame.
        for op in operations:
            if isinstance(op, dict) and op.get("type") == "model":
                step_counter += 1
                _report_progress(session, step_counter - 1, total_steps, op)

        with pending_dialogs.one_per_plan() as plan_dialog, concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(model_groups), 4),
        ) as executor:
            # Each group runs in a copy of this context: worker threads start
            # with an empty one and would lose the request's BYOK key.
            futures = {
                executor.submit(contextvars.copy_context().run, _run_model_group, group): group
                for group in model_groups
            }
            for future in concurrent.futures.as_completed(futures):
                group = futures[future]
                try:
                    group_results = future.result()
                except Exception as exc:
                    for op in group:
                        error_code = _classify_error(exc)
                        error_payload = _build_error_payload(op, exc, error_code)
                        reply_payload(session, error_payload)
                        logger.error(f"❌ [PlannedOps] Parallel group error: {exc}")
                        _step_failed(op)
                    continue

                for op, executed_target, error in group_results:
                    if error is not None:
                        error_code = _classify_error(error)
                        error_payload = _build_error_payload(op, error, error_code)
                        reply_payload(session, error_payload)
                        _step_failed(op)
                        logger.error(f"❌ [PlannedOps] Model op error: {error}")
                        continue

                    if isinstance(executed_target, Deferred):
                        deferred.append((op, executed_target.operation))
                        logger.info(
                            "[PlannedOps] %s waits for the plan's open dialog",
                            op.get("diagramType"),
                        )
                        continue

                    if executed_target is FAILED:
                        _step_failed(op)
                        continue

                    if executed_target is None:
                        confirmation_triggered = True
                        continue

                    if isinstance(executed_target, str) and executed_target:
                        screens_built = screens_built or op.get("diagramType") == "GUINoCodeDiagram"
                        working_request = build_request_for_target(
                            working_request, executed_target,
                        )

        # Asked in plan order once the open dialog is answered.
        queued = [q for op in operations for d, q in deferred if op is d]
        flat_model_ops = []
        if queued and not (plan_dialog.slot and pending_dialogs.get(session, plan_dialog.slot)):
            # The op that claimed the dialog failed before opening it: run the
            # queued ops in order, so the first of them asks instead.
            logger.info(
                "[PlannedOps] The plan's dialog never opened — running %d waiting operation(s) in order",
                len(queued),
            )
            flat_model_ops = queued
            step_counter -= len(queued)  # their steps were counted above
        elif confirmation_triggered or queued:
            _store_remaining_ops(
                session, queued, request,
                slots=(plan_dialog.slot,) if plan_dialog.slot else None,
                app_update=_uc if asks_app_update and not failed_types else None,
            )
            logger.info("⏸️ [PlannedOps] Pending confirmation stored — halting remaining operations")
            return
    else:
        flat_model_ops = model_groups[0] if model_groups else []

    if flat_model_ops:
        for idx, operation in enumerate(flat_model_ops):
            step_counter += 1
            if _DIAGRAM_DEPENDENCIES.get(operation.get("diagramType"), set()) & failed_types:
                logger.info("[PlannedOps] Skipping %s: the diagram it is built from failed",
                            operation.get("diagramType"))
                _step_failed(operation)
                continue
            _report_progress(session, step_counter - 1, total_steps, operation)

            try:
                executed_target = execute_model_operation(
                    session, working_request, operation, default_mode=default_mode,
                )
                if executed_target is FAILED:
                    _step_failed(operation)
                    continue
                if executed_target is None:
                    remaining = [op for op in flat_model_ops[idx + 1:] if isinstance(op, dict)]
                    _store_remaining_ops(
                        session, remaining, request,
                        app_update=_uc if asks_app_update and not failed_types else None,
                    )
                    logger.info("⏸️ [PlannedOps] Pending confirmation stored — halting remaining operations")
                    return
                if isinstance(executed_target, str) and executed_target:
                    screens_built = screens_built or operation.get("diagramType") == "GUINoCodeDiagram"
                    working_request = build_request_for_target(working_request, executed_target)
            except Exception as error:
                error_code = _classify_error(error)
                error_payload = _build_error_payload(operation, error, error_code)
                reply_payload(session, error_payload)
                for key in (PENDING_COMPLETE_SYSTEM, PENDING_GUI_CHOICE):
                    if pending_dialogs.get(session, key):
                        pending_dialogs.put(session, key, None)
                _step_failed(operation)
                logger.error(f"❌ [PlannedOps] Model op error ({error_code}): {error}")
            continue

    # Web-app builds had their generation stripped above; show the pause prompt
    # once the GUI is built. This is the FALL-THROUGH path (the GUI op did NOT
    # halt for a choice, e.g. a slow/timeout auto-completion, so execution reached
    # here directly). The GUI-choice path emits the same prompt from
    # confirmation._resume_remaining_ops.
    if pending_dialogs.get(session, PENDING_WEBAPP_GENERATE):
        # Only when the screen step produced screens: a step that raised has
        # already sent its error.
        if screens_built:
            pending_dialogs.offer_webapp(session)
            logger.info("⏸️ [PlannedOps] Web-app GUI built — asking the user to generate")
            emit_webapp_generate_prompt(session)
        else:
            pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)

    # "Make X required, then update the generated app": once the edit is
    # applied, offer the Spec-Driven run the same message asked for.
    if asks_app_update and not failed_types:
        _offer_app_update(session, request.message, _uc)


def _offer_app_update(session: Session, message: str, verdict) -> None:
    """Ask to run the Spec-Driven Agent on the edited model, as a generation
    request for the app does (the run spends a key, so it is never started here).

    *message* and its *verdict* asked for the update; the edit may have waited
    for a confirmation, so they can be an earlier turn's."""
    from codegen.generation_handler import _build_smart_gen_confirmation, _suggested_provider
    from common.session_keys import UNIFIED_CLASSIFICATION

    logger.info("⏸️ [PlannedOps] Model edited — offering the app update the message asked for")
    # The card reads the session's verdict (start over, target, requirements).
    turn_verdict = session.get(UNIFIED_CLASSIFICATION)
    session.set(UNIFIED_CLASSIFICATION, verdict)
    try:
        payload = _build_smart_gen_confirmation(
            session,
            verdict.refined_instructions or "",
            _suggested_provider(session),
            user_message=message,
        )
    finally:
        session.set(UNIFIED_CLASSIFICATION, turn_verdict)
    reply_payload(session, payload)


def _store_remaining_ops(
    session: Session, remaining: List[dict], request: AssistantRequest,
    slots: Optional[Tuple[str, ...]] = None, app_update=None,
) -> None:
    """Persist remaining operations alongside a pending confirmation (the
    dialog in *slots*, by default whichever is open). *app_update* is the
    verdict of a message that also asks to update the app."""
    remaining = [op for op in remaining if isinstance(op, dict)]
    if not remaining and app_update is None:
        return

    for key in slots or (PENDING_COMPLETE_SYSTEM, PENDING_GUI_CHOICE):
        pending = pending_dialogs.get(session, key)
        if isinstance(pending, dict):
            pending['remaining_operations'] = keep_tabs(request, remaining)
            pending['original_message'] = request.message
            pending['app_update'] = app_update
            pending_dialogs.put(session, key, pending)
            logger.info(
                f"[PlannedOps] Stored {len(remaining)} remaining operation(s) "
                f"alongside {key}"
            )
