"""Orchestrator-driven multi-step dispatch and parallel execution.

Runs the request planner, splits operations into parallel-safe groups,
dispatches model and generation operations, and handles error reporting.
"""

import concurrent.futures
import contextvars
import logging
from typing import Dict, List, Optional, Tuple

from baf.core.session import Session

from protocol.actions import Action
from protocol.types import AssistantRequest
from conversation.session_helpers import reply_message, reply_payload, emit_webapp_generate_prompt
from orchestrator import plan_assistant_operations, verdict_targets
from codegen.generation_handler import handle_generation_request
from orchestrator.request_builders import build_request_for_target, build_generation_request
from utilities.original_request import current_target
from conversation.suggestions import get_suggested_actions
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


def _clear_paused_plan_generation(session: Session) -> None:
    """Drop a plan-paused generation stash after a model-op failure.

    Only clears the pending-generation state when it carries the plan-pause
    marker — a user-driven config flow (no marker) is never touched. A
    broken build must never leave a generator armed to fire on a later,
    unrelated affirmative."""
    config = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
    if isinstance(config, dict) and config.get(PLAN_GENERATION_CONFIRM_FLAG):
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, None)
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, None)
        logger.info("[PlannedOps] Cleared paused generation after a model-op failure")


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
    in parallel.  Generation ops always run after their prerequisite model ops.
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
    matched_intent: Optional[str],
    use_verdict: bool = True,
) -> None:
    """Plan the request from the classifier's verdict and dispatch each operation.

    ``use_verdict=False`` is for a request that is not the message the cached
    verdict classified (a stashed rebuild prompt): its plan is the default one.
    """
    from common.session_keys import UNIFIED_CLASSIFICATION

    _uc = session.get(UNIFIED_CLASSIFICATION) if use_verdict else None
    _targets = verdict_targets(_uc, request, default_mode)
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
    # user triggers generation explicitly afterwards. Explicit non-GUI plans
    # ("create X and generate django") have no GUINoCodeDiagram op, so their
    # generation is untouched and still runs. Screens plus another generator
    # (django, sql, ...) take the general pause below.
    _webapp_build = (
        any(isinstance(op, dict) and op.get("diagramType") == "GUINoCodeDiagram" for op in operations)
        and any(op.get("generatorType") == "web_app" for op in gen_ops)
    )
    # The flag belongs to this plan: one left by an earlier web-app plan that
    # failed or was abandoned must not announce screens for this one.
    pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, True if _webapp_build else None)
    if _webapp_build:
        gen_ops = []  # nothing auto-runs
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
    # path. A DIRECT generation request (no model op in the plan) is
    # untouched and still runs immediately.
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
            _paused_config = (
                _paused_op.get("config")
                if isinstance(_paused_op.get("config"), dict) else {}
            )
            pending_dialogs.put(session, PENDING_GENERATOR_TYPE, _paused_op["generatorType"])
            pending_dialogs.put(session,
                PENDING_GENERATOR_CONFIG, {**_paused_config, PLAN_GENERATION_CONFIRM_FLAG: True},
            )
            gen_ops = []  # nothing auto-runs
            for group in model_groups:
                for model_op in group:
                    model_op[PLAN_PAUSED_GENERATION_OP_KEY] = True
            logger.info(
                "⏸️ [PlannedOps] Mixed modeling+generation plan — paused '%s' "
                "generation until the user confirms",
                _paused_op["generatorType"],
            )

    total_steps = sum(len(g) for g in model_groups) + len(gen_ops)

    working_request = request
    step_counter = 0
    screens_built = False  # a GUINoCodeDiagram step of this plan produced its diagram
    failed_types = set()  # diagram types this plan failed to build

    def _step_failed(operation: dict) -> None:
        failed_types.add(operation.get("diagramType"))
        _clear_paused_plan_generation(session)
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
                session, queued + gen_ops, request,
                slots=(plan_dialog.slot,) if plan_dialog.slot else None,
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
                    remaining = (
                        [op for op in flat_model_ops[idx + 1:] if isinstance(op, dict)]
                        + gen_ops
                    )
                    _store_remaining_ops(session, remaining, request)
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

    # ── Phase 2: Generation operations (always sequential) ───────────
    # Web-app builds had their generation stripped above; show the pause prompt
    # once the GUI is built. This is the FALL-THROUGH path (the GUI op did NOT
    # halt for a choice, e.g. a slow/timeout auto-completion, so execution reached
    # here directly). The GUI-choice path emits the same prompt from
    # confirmation._resume_remaining_ops. Non-web-app generations still run below.
    if pending_dialogs.get(session, PENDING_WEBAPP_GENERATE):
        pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, None)
        # Only when the screen step produced screens: a step that raised has
        # already sent its error.
        if screens_built:
            logger.info("⏸️ [PlannedOps] Web-app GUI built — asking the user to generate")
            emit_webapp_generate_prompt(session)
        return

    for operation in gen_ops:
        step_counter += 1
        _report_progress(session, step_counter - 1, total_steps, operation)

        generator_type = operation.get("generatorType")
        if not isinstance(generator_type, str) or not generator_type:
            continue

        generation_message = operation.get("request") if isinstance(operation.get("request"), str) else None
        generation_request = build_generation_request(
            working_request,
            generator_type=generator_type,
            config=operation.get("config") if isinstance(operation.get("config"), dict) else {},
            message_override=generation_message,
        )
        try:
            response_payload = handle_generation_request(session, generation_request)
        except Exception as error:
            error_code = _classify_error(error)
            response_payload = _build_error_payload(operation, error, error_code)
            logger.error(f"❌ [PlannedOps] Generation error ({error_code}): {error}")

        if isinstance(response_payload, dict):
            # Only a generation that ran gets the post-generation chips, not a question or an error.
            if response_payload.get("action") in (Action.TRIGGER_GENERATOR, Action.TRIGGER_SMART_GENERATOR):
                response_payload["suggestedActions"] = get_suggested_actions(
                    diagram_type="", operation_mode="generation", generator_type=generator_type,
                )
            reply_payload(session, response_payload)
        elif isinstance(response_payload, str):
            reply_message(session, response_payload)


def _store_remaining_ops(
    session: Session, remaining: List[dict], request: AssistantRequest,
    slots: Optional[Tuple[str, ...]] = None,
) -> None:
    """Persist remaining operations alongside a pending confirmation (the
    dialog in *slots*, by default whichever is open)."""
    remaining = [op for op in remaining if isinstance(op, dict)]
    if not remaining:
        return

    for key in slots or (PENDING_COMPLETE_SYSTEM, PENDING_GUI_CHOICE):
        pending = pending_dialogs.get(session, key)
        if isinstance(pending, dict):
            pending['remaining_operations'] = remaining
            pending['original_message'] = request.message
            pending_dialogs.put(session, key, pending)
            logger.info(
                f"[PlannedOps] Stored {len(remaining)} remaining operation(s) "
                f"alongside {key}"
            )
