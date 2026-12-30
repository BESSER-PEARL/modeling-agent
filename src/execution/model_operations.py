"""Single model-operation execution and helpers.

Handles the core execute_model_operation flow: existing-model guards,
GUI-choice prompts, handler dispatch, progress threads, and result enrichment.
"""

import logging
import threading
import uuid
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from baf.core.session import Session

from conversation import agent_context as ctx
from common.agent_config import MAX_TABS, CONVERSATION_HISTORY_DEPTH
from common.errors import ErrorCode
from common.flow_answers import is_bare_flow_answer, normalize_flow_token
from protocol.types import AssistantRequest
from conversation.session_helpers import reply_message, reply_payload, reply_progress, user_key_reply
from utilities.model_utils import keeps_circuit, model_has_elements, project_is_empty
from diagram_handlers.core.base_handler import NOTHING_TO_DO
from diagram_handlers.registry.metadata import get_diagram_type_info
from orchestrator import default_diagram_type, resolve_diagram_id, workspace_diagram_types
from prompts import model_operations as operation_prompts
from routing.guards import auto_fix_verdict
from utilities.model_resolution import (
    resolve_target_model,
    resolve_object_reference_diagram,
    count_reference_classes,
    resolve_agent_diagram_refs,
    resolve_class_diagram,
)
from utilities.workspace_context import build_workspace_context_block
from utilities.class_metadata import apply_class_edits, extract_class_metadata
from utilities.model_context import is_diagram_nontrivial, lost_gates
from utilities.original_request import (
    current_target, original_request_for_project, remember_original_request, request_project_id,
)
from conversation.reply_copy import (
    AUTO_FIX_UNFIXED, REFINE_MODEL_PROMPT, REFINE_SCREENS_PROMPT, continue_generating_prompt,
)
from conversation.suggestions import (
    get_artifact_label, get_change_suggestions, get_post_spec_suggestions, get_suggested_actions,
)
from common.session_keys import UNIFIED_CLASSIFICATION
from common import pending_dialogs
from common.pending_dialogs import (
    AI_DESIGN_FAILED,
    MISMATCH_REGEN_PENDING,
    PENDING_COMPLETE_SYSTEM,
    PENDING_GENERATOR_CONFIG,
    PENDING_GENERATOR_TYPE,
    PENDING_GUI_CHOICE,
    PENDING_WEBAPP_GENERATE,
    PLAN_GENERATION_CONFIRM_FLAG,
    PLAN_PAUSED_GENERATION_OP_KEY,
    PENDING_SMART_GEN_INSTRUCTIONS,
    PENDING_SMART_GEN_PROVIDER,
    PENDING_SMART_GEN_TIMESTAMP,
)
from protocol.actions import Action, assistant_message
from schemas.class_diagram import clean_max_length, clean_value_range, digits_problem

from .tabs import TAB_OP_KEY, aim, tab_name

logger = logging.getLogger(__name__)


class Deferred(NamedTuple):
    """execute_model_operation's result when its question waits behind another
    dialog of the same parallel plan (pending_dialogs.one_per_plan).

    *operation* is what to queue; a destructive modify carries its computed
    change under :data:`_QUEUED_DESTRUCTIVE` so asking later costs no LLM call.
    """
    operation: Dict[str, Any]


class Failed:
    """execute_model_operation's result when the step built nothing; its
    failure reply is already sent and no question is open."""

    def __repr__(self) -> str:
        return "FAILED"


FAILED = Failed()


_QUEUED_DESTRUCTIVE = "_queued_destructive_confirmation"
# The user's request on an operation parked behind the replace/keep question.
_ORIGINAL_REQUEST_KEY = "_original_request"
# Set by the planner on the screen step of a request that lists its screens.
SCREENS_LISTED_OP_KEY = "_screens_listed"
# The screen question to re-offer after a failed design, parked behind the
# plan's open dialog so asking later designs nothing again.
_QUEUED_GUI_REOFFER = "_queued_gui_reoffer"
# "replace" / "new_tab" on a queued screen step whose replace question is settled.
_SCREENS_DECIDED_OP_KEY = "_screens_decided"
_GUI = "GUINoCodeDiagram"

# Handler replies that ask the user to rephrase: the LLM call failed, or the
# handler crashed (generate_fallback_modification).
_REPHRASE_ERROR_CODES = frozenset({ErrorCode.LLM_FAILURE.value, ErrorCode.GENERATION_ERROR.value})


def gui_choice_actions() -> list:
    """The two buttons of the screen-creation question.

    Neither is pre-selected. Each sends its own label, which
    confirmation.handle_pending_gui_choice routes by keyword
    ("basic"/"crud" vs "experimental"/"ai"/"design").
    """
    return [
        {"label": "Basic CRUD pages", "prompt": "Basic CRUD pages"},
        {"label": "Experimental AI design", "prompt": "Experimental AI design"},
    ]


def destructive_confirm_actions() -> list:
    """The two buttons of the destructive-edit question."""
    return [
        {"label": "Confirm — apply the change", "prompt": "confirm"},
        {"label": "Cancel — keep my model", "prompt": "cancel"},
    ]


# The answer each button label stands for.
_GUI_CHOICE_LABELS = {
    "basic crud pages": "auto",
    "experimental ai design": "llm",
}

# Set on a screen question opened by a message that already answers it.
GUI_CHOICE_IN_REQUEST = "answered_in_request"


def gui_choice_from_label(message: Optional[str]) -> Optional[str]:
    """"auto" / "llm" when *message* is, or starts with, a button label."""
    token = normalize_flow_token(message)
    return next(
        (answer for label, answer in _GUI_CHOICE_LABELS.items()
         if token == label or token.startswith(label + " ")),
        None,
    )


def reoffer_gui_choice(session: Session, pending: dict, lead: str = "") -> None:
    """After a failed AI screen build: the question stays open, so the user can
    retry or take the other option from the same two buttons."""
    pending_dialogs.put(session, PENDING_GUI_CHOICE, {**pending, AI_DESIGN_FAILED: True})
    reply_payload(session, assistant_message(
        f"{lead}You can try the AI design again, or use basic CRUD pages instead.",
        suggestedActions=gui_choice_actions(),
    ))


def _non_web_target_label(session, request):
    """The non-web app the user asked for ("native mobile app"), or None."""
    target = current_target(session, request) or {}
    if target.get("kind") == "other" and target.get("description"):
        return target["description"]
    return None


def _has_non_web_target(session, request) -> bool:
    """True when this message states, or the project remembers, a target without web pages."""
    return (current_target(session, request) or {}).get("kind") in ("other", "backend")


def _verdict_plans_screens(session) -> bool:
    """True when this turn's verdict names the GUI diagram (main or further target)."""
    verdict = session.get(UNIFIED_CLASSIFICATION)
    named = [getattr(verdict, "target_diagram_type", None), *(getattr(verdict, "also_diagram_types", None) or [])]
    return "GUINoCodeDiagram" in named


def _paused_generator(session, operation) -> Optional[str]:
    """The generator this request asked for and its plan paused, or None.

    A mixed "design X and generate Y" plan pauses its generation op before the
    model step runs (``execution.planning``): it stashes the generator, marks
    the stash with ``PLAN_GENERATION_CONFIRM_FLAG`` and marks that plan's model
    operations with ``PLAN_PAUSED_GENERATION_OP_KEY``. Only such an operation's
    reply may ask whether to continue with generation; a later modeling turn,
    while the pause is still stashed, may not (BESSER-PEARL/BESSER#747).
    """
    if not (isinstance(operation, dict) and operation.get(PLAN_PAUSED_GENERATION_OP_KEY)):
        return None
    config = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
    if not (isinstance(config, dict) and config.get(PLAN_GENERATION_CONFIRM_FLAG)):
        return None
    generator = pending_dialogs.get(session, PENDING_GENERATOR_TYPE)
    return generator if isinstance(generator, str) and generator else None


def _paused_generation_closing(session, request, operation) -> Tuple[str, List[dict]]:
    """The question that ends the reply of an edit whose plan paused a generation, and its buttons; ``("", [])``
    when there is none (the web app has a question of its own)."""
    generator = _paused_generator(session, operation)
    if not generator or generator == "web_app":
        return "", []
    label = _non_web_target_label(session, request)
    artifact = label or get_artifact_label(generator)
    return (f"\n\nWant to keep refining, or continue with generating your {artifact}?",
            get_post_spec_suggestions(generator, label=label))


def original_request_to_stash(request, operation_mode, target_diagram_type):
    """The user's verbatim app description, or None.

    Returns the USER'S OWN message, never the planner's ``operation.request``:
    the planner rewrites a long spec into a short sub-request, which drops
    the sentences naming status values, actions and business rules before
    they reach the run's gap analyser.
    """
    if operation_mode != "complete_system" or target_diagram_type != "ClassDiagram":
        return None
    message = (getattr(request, "message", "") or "").strip()
    # A concise specification is still authoritative; length is not evidence
    # that the user's own requirements can safely be replaced by a summary.
    return message or None


# ------------------------------------------------------------------
# In-turn creation → snapshot bridge (empty-workspace guard fix)
#
# A create/complete-system op pushes the freshly built model STRAIGHT to the
# frontend; it never round-trips through the backend's project snapshot. When a
# single user turn is planned into "create diagram → generate code", the later
# generate step reads the pre-create (often empty) snapshot and wrongly refuses
# with "your workspace looks empty — there's no model to turn into code yet".
#
# These helpers record a lightweight canonical copy of the just-created model
# back into the working request's project snapshot so a later generate step can
# validate its diagram prerequisites. The frontend remains authoritative.
# ------------------------------------------------------------------
def _elements_from_result(
    result_payload: Any,
    diagram_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract a non-empty ``elements`` map from a handler result payload.

    Understands class and agent ``systemSpec`` payloads, an editor-model
    ``model.elements`` shape, and a single-``element`` shape. Falls back to a
    marker for legacy callers; the snapshot bridge validates that marker
    against the requested diagram type before recording it.
    """
    if not isinstance(result_payload, dict):
        return {}

    # Editor-model style: {"model": {"elements": {...}}}
    model = result_payload.get("model")
    if isinstance(model, dict) and isinstance(model.get("elements"), dict):
        return dict(model["elements"])

    # Class-diagram style: {"systemSpec": {"classes": [...], ...}}
    spec = result_payload.get("systemSpec")
    if isinstance(spec, dict):
        elements: Dict[str, Any] = {}
        if diagram_type == "AgentDiagram":
            for index, state in enumerate(spec.get("states") or []):
                if not isinstance(state, dict):
                    continue
                name = state.get("stateName") or state.get("name") or f"state_{index}"
                elements[f"created-state-{index}-{name}"] = {
                    "type": "AgentState",
                    "name": str(name),
                }
            for index, intent in enumerate(spec.get("intents") or []):
                if not isinstance(intent, dict):
                    continue
                name = intent.get("intentName") or intent.get("name") or f"intent_{index}"
                elements[f"created-intent-{index}-{name}"] = {
                    "type": "AgentIntent",
                    "name": str(name),
                }
            return elements

        classes = spec.get("classes")
        if isinstance(classes, list):
            for i, cls in enumerate(classes):
                if not isinstance(cls, dict):
                    continue
                name = cls.get("className") or cls.get("name") or f"class_{i}"
                class_id = cls.get("id") or f"created-{i}-{name}"
                # The element types the editor gives the spec's classes.
                class_type = (
                    "Interface" if cls.get("isInterface")
                    else "Enumeration" if cls.get("isEnumeration")
                    else "AbstractClass" if cls.get("isAbstract")
                    else "Class"
                )
                elements[class_id] = {"id": class_id, "type": class_type, "name": str(name), "owner": None}
                for j, attr in enumerate(cls.get("attributes") or []):
                    if isinstance(attr, dict) and attr.get("name"):
                        attr_id = attr.get("id") or f"{class_id}-attr-{j}"
                        element = {
                            "id": attr_id, "type": "ClassAttribute", "owner": class_id,
                            "name": str(attr["name"]), "attributeType": str(attr.get("type") or ""),
                        }
                        for flag in ("isOptional", "isDerived", "isExternalId", "isId"):
                            if attr.get(flag):
                                element[flag] = True
                        if attr.get("defaultValue") is not None:
                            element["defaultValue"] = attr["defaultValue"]
                        low, high = clean_value_range(attr.get("type"), attr.get("minValue"), attr.get("maxValue"))
                        if low is not None:
                            element["minValue"] = low
                        if high is not None:
                            element["maxValue"] = high
                        length = clean_max_length(attr.get("type"), attr.get("maxLength"))
                        if length is not None:
                            element["maxLength"] = length
                        digits = {k: attr[k] for k in ("precision", "scale") if attr.get(k) is not None}
                        if digits and digits_problem(attr.get("type"), attr.get("precision"), attr.get("scale")) is None:
                            element.update(digits)
                        elements[attr_id] = element
                for j, method in enumerate(cls.get("methods") or []):
                    if isinstance(method, dict) and method.get("name"):
                        method_id = method.get("id") or f"{class_id}-method-{j}"
                        params = ", ".join(
                            str(p.get("name")) for p in method.get("parameters") or []
                            if isinstance(p, dict) and p.get("name")
                        )
                        elements[method_id] = {
                            "id": method_id, "type": "ClassMethod", "owner": class_id,
                            "name": f"{method['name']}({params})",
                        }
        # May be {} when the spec had no classes → guard should still fire.
        return elements

    # Single-element style: {"element": {...}}
    element = result_payload.get("element")
    if isinstance(element, dict):
        name = element.get("className") or element.get("name") or "element"
        return {f"created-{name}": {"type": "Class", "name": str(name)}}

    # Unrecognized but successful create → mark non-empty with a placeholder so
    # a later generate step doesn't think the workspace is empty.
    return {"created-marker": {"type": "Element"}}


_SPEC_RELATIONSHIP_TYPES = {
    "inheritance": "ClassInheritance",
    "generalization": "ClassInheritance",
    "realization": "ClassRealization",
    "dependency": "ClassDependency",
    "composition": "ClassComposition",
    "aggregation": "ClassAggregation",
}


def _relationships_from_spec(spec: Any, elements: Dict[str, Any]) -> Dict[str, Any]:
    """The class systemSpec's relationships between the classes in *elements*,
    with the editor's relationship types (anything else is an association)."""
    if not isinstance(spec, dict):
        return {}
    class_ids = {
        el["name"]: eid for eid, el in elements.items()
        if isinstance(el, dict) and el.get("owner") is None and el.get("name")
    }
    relationships: Dict[str, Any] = {}
    for i, rel in enumerate(spec.get("relationships") or []):
        if not isinstance(rel, dict):
            continue
        source = class_ids.get(rel.get("sourceClass") or rel.get("source"))
        target = class_ids.get(rel.get("targetClass") or rel.get("target"))
        if not (source and target):
            continue
        rel_id = rel.get("id") or f"created-rel-{i}"
        kind = str(rel.get("type") or "").strip().lower().removeprefix("class")
        relationships[rel_id] = {
            "id": rel_id,
            "type": _SPEC_RELATIONSHIP_TYPES.get(kind, "ClassBidirectional"),
            "name": str(rel.get("name") or ""),
            # Role and multiplicity of both ends, as the editor's converter stores
            # them (the target end's role is the relationship's name): a step of
            # the same message reads the links by these, like one message later.
            "source": {"element": source, "multiplicity": str(rel.get("sourceMultiplicity") or ""),
                       "role": str(rel.get("sourceRole") or "")},
            "target": {"element": target, "multiplicity": str(rel.get("targetMultiplicity") or ""),
                       "role": str(rel.get("name") or "")},
        }
    return relationships


def _stamp_class_spec_ids(spec: Any) -> None:
    """Give each class, member and relationship of a class systemSpec an id.

    The editor keeps a spec's ids when it builds the system onto an empty
    diagram, so a later step of the same turn (the screens) binds to the ids
    the canvas will have.
    """
    if not isinstance(spec, dict):
        return
    items = list(spec.get("relationships") or [])
    for cls in spec.get("classes") or []:
        if isinstance(cls, dict):
            items += [cls, *(cls.get("attributes") or []), *(cls.get("methods") or [])]
    for item in items:
        if isinstance(item, dict) and not item.get("id"):
            item["id"] = str(uuid.uuid4())


def _record_created_model_in_snapshot(
    context: Any, diagram_type: str, result_payload: Dict[str, Any],
) -> bool:
    """Make an in-turn creation visible to a later generate step in the same plan.

    Records a lightweight representation of the just-created model under
    ``context.project_snapshot["diagrams"][diagram_type]`` so a generate op
    planned in the SAME turn passes ``_project_has_any_model``.

    Returns ``True`` when the snapshot was updated. No-op (``False``) when the
    context/type is missing, the payload produced nothing, or a non-empty model
    for that type is already present in the snapshot.
    """
    if context is None or not isinstance(diagram_type, str) or not diagram_type:
        return False

    def _entry_is_nonempty(entry: Any) -> bool:
        return (
            isinstance(entry, dict)
            and isinstance(entry.get("model"), dict)
            and is_diagram_nontrivial(entry["model"], diagram_type)
        )

    snapshot = getattr(context, "project_snapshot", None)
    if not isinstance(snapshot, dict):
        snapshot = {}
        try:
            context.project_snapshot = snapshot
        except Exception:  # pragma: no cover — context without a settable field
            return False

    diagrams = snapshot.get("diagrams")
    if not isinstance(diagrams, dict):
        diagrams = {}
        snapshot["diagrams"] = diagrams

    existing = diagrams.get(diagram_type)
    existing_entries = (
        existing if isinstance(existing, list)
        else ([existing] if existing is not None else [])
    )
    if any(_entry_is_nonempty(e) for e in existing_entries):
        # A non-empty model for this type is already in the snapshot; the guard
        # already passes, so there is nothing to bridge.
        return False

    direct_model = result_payload.get("model")
    if isinstance(direct_model, dict) and is_diagram_nontrivial(
        direct_model, diagram_type,
    ):
        bridged_model = dict(direct_model)
    else:
        elements = _elements_from_result(result_payload, diagram_type)
        if not elements:
            # The create genuinely produced nothing — leave the guard to fire.
            return False
        bridged_model = {
            "elements": elements,
            "relationships": _relationships_from_spec(result_payload.get("systemSpec"), elements),
        }

    if not is_diagram_nontrivial(bridged_model, diagram_type):
        # Do not let a generic placeholder satisfy a typed prerequisite (for
        # example, GUI readiness requires canonical ``pages`` content).
        return False

    diagrams[diagram_type] = [{"model": bridged_model}]
    logger.info(
        f"[ModelOp] Recorded in-turn {diagram_type} creation into snapshot "
        "so a later generate step can validate its prerequisites."
    )
    return True


# The edits a class-diagram step of this turn sent, kept in the request's
# snapshot: the snapshot's class diagram is the one the turn began with.
_CLASS_EDITS_KEY = "classEditsThisTurn"


def _record_added_classes_in_snapshot(context: Any, result_payload: Dict[str, Any]) -> None:
    """Make what a class-diagram edit changes visible to a later screen step of
    the same plan ("add a phone to Team and show it in the Teams table")."""
    mods = result_payload.get("modifications") or [result_payload.get("modification")]
    mods = [mod for mod in mods if isinstance(mod, dict)]
    snapshot = getattr(context, "project_snapshot", None)
    if not mods or context is None:
        return
    if not isinstance(snapshot, dict):
        snapshot = {}
        context.project_snapshot = snapshot
    snapshot.setdefault(_CLASS_EDITS_KEY, []).extend(mods)


def _with_added_classes(
    class_metadata: Optional[List[Dict[str, Any]]], request: AssistantRequest,
) -> Optional[List[Dict[str, Any]]]:
    """*class_metadata* with the class edits of this turn applied."""
    snapshot = getattr(request.context, "project_snapshot", None)
    edits = snapshot.get(_CLASS_EDITS_KEY) if isinstance(snapshot, dict) else None
    if not edits:
        return class_metadata
    return apply_class_edits(class_metadata, edits)


# ------------------------------------------------------------------
# Shared confirmation flow for existing-model guard
# ------------------------------------------------------------------

def _matches_regen_prompt(session: Session, request: AssistantRequest) -> bool:
    """True when this message IS the stashed mismatch rebuild prompt."""
    _regen_prompt = pending_dialogs.get(session, MISMATCH_REGEN_PENDING)
    if not isinstance(_regen_prompt, str) or not _regen_prompt.strip():
        return False
    msg = " ".join((getattr(request, "message", "") or "").strip().lower().split())
    return msg == " ".join(_regen_prompt.strip().lower().split())


def _classifier_asked_to_replace_screens(session: Session) -> bool:
    """True when this turn's verdict says the user gives up the screens there are."""
    verdict = session.get(UNIFIED_CLASSIFICATION)
    return (
        getattr(verdict, "model_disposition", None) == "replace_existing"
        and getattr(verdict, "target_diagram_type", None) == _GUI
    )


def _classifier_asked_for_new_tab(
    session: Session, request: AssistantRequest, target_diagram_type: str,
) -> bool:
    """True when this turn's verdict is disposition new_tab for this type and a tab is free."""
    verdict = session.get(UNIFIED_CLASSIFICATION)
    if getattr(verdict, "model_disposition", None) != "new_tab":
        return False
    if getattr(verdict, "target_diagram_type", None) not in (None, target_diagram_type):
        return False
    tabs = request.context.get_all_diagrams_of_type(target_diagram_type)
    return (len(tabs) if tabs else 1) < MAX_TABS


# The diagrams the editor only takes whole: it cannot put a second one beside the
# first in the same tab. The value is what the user calls them.
WHOLE_ONLY = {"QuantumCircuitDiagram": "circuit", "GUINoCodeDiagram": "screens"}


def existing_model_actions(can_add_tab: bool, can_keep: bool = True, diagram_type: str = "") -> list:
    """The buttons of the replace / keep question. For a diagram of ``WHOLE_ONLY`` (*can_keep*
    False) the other choice is to leave it as it is."""
    actions = [
        {"label": "Replace existing", "prompt": "replace"},
        {"label": "Keep and add alongside", "prompt": "keep"} if can_keep
        else {"label": f"Cancel — keep my {WHOLE_ONLY.get(diagram_type, 'model')}", "prompt": "cancel"},
    ]
    if can_add_tab:
        # "new diagram tab" disambiguates from a browser tab. The prompt stays
        # "new tab" so the existing NEW_TAB_KEYWORDS / classifier routing is
        # unchanged — only the user-visible label is clearer.
        actions.append({"label": "Create in a new diagram tab", "prompt": "new tab"})
    return actions


def _build_existing_model_confirmation(
    session: Session,
    request: AssistantRequest,
    target_diagram_type: str,
    existing_summary: str,
    pending_data: dict,
    source_description: str = "",
) -> None:
    """Build and send confirmation prompt when target diagram already has elements.

    Computes tab count, builds confirmation message with replace/keep/new-tab options,
    stores pending state, and sends the reply.
    """
    all_tabs = request.context.get_all_diagrams_of_type(target_diagram_type)
    tab_count = len(all_tabs) if all_tabs else 1
    max_tabs = MAX_TABS
    can_add_tab = tab_count < max_tabs

    can_keep = target_diagram_type not in WHOLE_ONLY
    confirmation_actions = existing_model_actions(can_add_tab, can_keep, target_diagram_type)

    # Store pending state
    pending_data['can_add_tab'] = can_add_tab
    pending_data['can_keep'] = can_keep
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, pending_data)

    # Build message
    if can_add_tab:
        tab_info = f"({tab_count}/{max_tabs} tabs used)"
    else:
        tab_info = f"(All {max_tabs} tabs are in use)"

    # source_description differentiates file-upload vs model-operation path
    screens = target_diagram_type == _GUI
    existing, it = ("screens", "them") if screens else ("a model", "it")
    confirmation_msg = (
        f"{source_description}, but you already have {existing} ({existing_summary}). "
        f"Would you like me to **replace** {it}"
        + (", **keep** it and add alongside" if can_keep else "")
        + (f", or create {it if not screens else 'the new ones'} in a **new diagram tab**? {tab_info}"
           if can_add_tab else f"? {tab_info}")
    )

    reply_payload(session, assistant_message(confirmation_msg, suggestedActions=confirmation_actions))


# ------------------------------------------------------------------
# Destructive modify-model guard
#
# A vague correction ("that's wrong, redo it") can produce a modify_model
# plan of remove_element operations that wipes the ENTIRE model. Every
# diagram handler's generate_modification
# (see diagram_handlers/core/base_handler.py::_execute_modification) returns
# either a single "modification" dict or a batch "modifications" list of
# {action, target, changes} entries; when that batch's *net effect* is to
# remove many of the existing top-level elements, we must ask before
# applying it instead of trusting the LLM's plan blindly.
# ------------------------------------------------------------------

# Target fields that scope a remove_element to a CHILD of a top-level
# element (an attribute, method, relationship, OCL constraint, or transition endpoint)
# rather than to the top-level element itself. Deleting ONE class together
# with its relationships requires several remove_element entries -- one per
# relationship, per class_diagram_handler's REMOVE_ELEMENT_RULE -- so these
# must be excluded from the "how many top-level elements would this remove"
# tally below, or a normal single-class deletion would be over-guarded.
_CHILD_SCOPE_TARGET_KEYS = (
    "attributeName", "attributeId",
    "methodName", "methodId",
    "constraintName",
    "relationshipName", "relationshipId",
    "sourceClass", "targetClass",
    "sourceStateName", "targetStateName",
    "sourceState", "targetState",
    "sourceObject", "targetObject",
    "transitionName", "transitionId",
)

# Element "type" values that are always children of another element:
# these never count as a top-level element when tallying
# the EXISTING model either.
_CHILD_ELEMENT_TYPES = {
    "ClassAttribute", "ClassMethod",
    "AgentStateBody", "AgentStateFallbackBody", "AgentIntentBody",
}

# Any ONE of these being true means the modify_model plan would destroy a
# large fraction of the existing model:
#   - 3+ top-level elements removed in a single plan, or
#   - the removal would clear the model entirely, or
#   - 2+ removed AND that is at least half of what currently exists.
# The >=2 floor on the fraction rule keeps it from flagging e.g. "remove 1
# of my 2 classes" (a normal single edit) while still catching "remove 1 of
# my 1 class" via the clears-the-model rule.
_DESTRUCTIVE_MIN_REMOVED = 3
_DESTRUCTIVE_MIN_REMOVED_FOR_FRACTION = 2
_DESTRUCTIVE_FRACTION = 0.5
# How many of the removed elements the question names.
_MAX_REMOVED_NAMES = 10


def _is_top_level_removal(target: Any) -> bool:
    """True when a remove_element target identifies a top-level element
    (a class/state/object/intent) rather than one of its children."""
    if not isinstance(target, dict) or not target:
        return False
    if any(target.get(key) for key in _CHILD_SCOPE_TARGET_KEYS):
        return False
    return any(
        isinstance(value, str) and value.strip()
        for value in target.values()
    )


def _removed_top_level_elements(result: Dict[str, Any], elements: Any = None) -> List[str]:
    """The names of the TOP-LEVEL elements a modify_model result would delete.

    Handles both the single-``modification`` and batch-``modifications``
    shapes emitted by every diagram handler's ``generate_modification``.
    Returns [] (never crashes) when the result doesn't have either shape --
    e.g. GUINoCodeDiagram's modify path returns an already-applied ``model``
    instead, and only ever performs one edit at a time, so it's out of
    scope for this batch-plan guard. A target that names its element only by
    id is looked up in *elements*, the current model's element map.
    """
    if not isinstance(result, dict):
        return []
    mods = result.get("modifications")
    if not isinstance(mods, list):
        single = result.get("modification")
        mods = [single] if isinstance(single, dict) else []

    names = []
    for mod in mods:
        if not (isinstance(mod, dict) and mod.get("action") == "remove_element"
                and _is_top_level_removal(mod.get("target"))):
            continue
        given = next(v.strip() for v in mod["target"].values() if isinstance(v, str) and v.strip())
        known = elements.get(given) if isinstance(elements, dict) else None
        names.append((known.get("name") if isinstance(known, dict) else None) or given)
    return names


def _count_existing_top_level_elements(model: Optional[Dict[str, Any]]) -> int:
    """Count top-level (non-child) elements in the CURRENT model."""
    if not isinstance(model, dict):
        return 0
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return 0
    count = 0
    for element in elements.values():
        if not isinstance(element, dict):
            continue
        if element.get("type") in _CHILD_ELEMENT_TYPES:
            continue
        if element.get("owner"):
            continue
        count += 1
    return count


def _is_mass_deletion(removed: int, existing: int) -> bool:
    """True when *removed* top-level elements is a destructive fraction of
    *existing* -- see threshold rationale in the constants above."""
    if removed <= 0:
        return False
    if removed >= _DESTRUCTIVE_MIN_REMOVED:
        return True
    if existing > 0 and removed >= existing:
        return True
    if (
        removed >= _DESTRUCTIVE_MIN_REMOVED_FOR_FRACTION
        and existing > 0
        and (removed / existing) >= _DESTRUCTIVE_FRACTION
    ):
        return True
    return False


def _build_destructive_modify_confirmation(
    session: Session,
    target_diagram_type: str,
    removed: List[str],
    existing_count: int,
    result: Dict[str, Any],
    tab: Optional[str] = None,
) -> None:
    """Ask the user to confirm a modify_model plan that deletes many elements
    (see ``_is_mass_deletion``), instead of silently applying it.

    Stores the ALREADY-COMPUTED ``result`` payload (not an operation to
    re-run): re-invoking the LLM on confirm could produce a different plan
    than the one the user just approved, so ``handle_pending_system_
    confirmation`` in confirmation.py sends this exact payload back on a
    "confirm" answer, or discards it entirely otherwise. *tab*: the title of the
    tab it is for, when the project has several.
    """
    shown = ", ".join(f"**{name}**" for name in removed[:_MAX_REMOVED_NAMES])
    if len(removed) > _MAX_REMOVED_NAMES:
        shown += f" (+{len(removed) - _MAX_REMOVED_NAMES} more)"
    of_existing = f" of the {existing_count}" if existing_count > 0 else ""
    in_tab = f" in the {tab} tab" if tab else ""
    what = f"would remove {len(removed)}{of_existing} element(s) of your {target_diagram_type}{in_tab}: {shown}."
    if target_diagram_type == "QuantumCircuitDiagram":
        what = f"would build a new circuit{in_tab} in place of yours" + (f", without {shown}." if removed else ".")
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {
        "destructive_modify": True,
        "diagram_type": target_diagram_type,
        "precomputed_payload": result,
        "change": what,
    })
    message = f"That change {what} **Confirm** to go ahead, or **cancel** to keep your model as is."
    reply_payload(session, assistant_message(message, suggestedActions=destructive_confirm_actions()))


# ------------------------------------------------------------------
# Single model operation
# ------------------------------------------------------------------

def _complete_system_progress_steps(target_diagram_type: str, diagram_label: str) -> list:
    """Timed progress lines for a complete build, worded for the diagram being built."""
    if target_diagram_type == "GUINoCodeDiagram":
        # An AI-designed GUI legitimately takes ~2 minutes (reasoning
        # pass + a large structured pass): pace the progress steps
        # across the REAL duration and set the expectation up front.
        return [
            (3, "Designing your screens — this takes about two minutes…"),
            (25, "Laying out the pages and navigation…"),
            (55, "Writing the styles and the copy…"),
            (90, "Binding your data to tables and charts…"),
            (120, "Assembling the final pages…"),
            (160, "Still working — larger apps take a little longer…"),
        ]
    if target_diagram_type == "ClassDiagram":
        return [
            (8, "Generating classes and relationships..."),
            (20, "Building attributes and methods..."),
            (35, "Almost there..."),
        ]
    return [
        (8, f"Building your {diagram_label}..."),
        (20, "Connecting the elements..."),
        (35, "Almost there..."),
    ]


def execute_model_operation(
    session: Session,
    request: AssistantRequest,
    operation: Dict[str, Any],
    default_mode: str,
    _skip_existing_check: bool = False,
    _replace_existing: Optional[bool] = None,
    _skip_gui_choice: bool = False,
    _create_new_tab: bool = False,
) -> Any:
    """Execute a single model operation (create, modify, etc.).

    Returns the target diagram type on success, ``None`` if a confirmation
    prompt was stored (existing-model guard or GUI-choice prompt),
    :data:`FAILED` when the step built nothing, and :class:`Deferred` when that
    prompt must wait for another dialog of the same parallel plan.
    """
    queued_reoffer = operation.get(_QUEUED_GUI_REOFFER)
    if isinstance(queued_reoffer, dict):
        if not pending_dialogs.may_open(PENDING_GUI_CHOICE):
            return Deferred(operation)
        reoffer_gui_choice(session, queued_reoffer)
        return None
    queued_destructive = operation.get(_QUEUED_DESTRUCTIVE)
    if isinstance(queued_destructive, dict):
        if not pending_dialogs.may_open(PENDING_COMPLETE_SYSTEM):
            return Deferred(operation)
        _build_destructive_modify_confirmation(session=session, **queued_destructive)
        return None

    target_diagram_type = operation.get("diagramType")
    if not isinstance(target_diagram_type, str) or not target_diagram_type:
        target_diagram_type = default_diagram_type(request, operation.get("mode") or default_mode)

    operation_mode = operation.get("mode")
    if not isinstance(operation_mode, str) or not operation_mode:
        operation_mode = default_mode

    operation_request = operation.get("request")
    if not isinstance(operation_request, str) or not operation_request.strip():
        operation_request = request.message
    operation_request = operation_request.strip()

    # A step that waited for an answer: another tab may be open by now.
    if operation.get(TAB_OP_KEY):
        unaimed = aim(request, target_diagram_type, tab_id=operation[TAB_OP_KEY])
        if unaimed:
            reply_message(session, unaimed)
            return FAILED

    # A bare answer ("replace") is no description: building from it invents a
    # model from the project name (prod, 2026-11-20).
    if operation_mode == "complete_system" and is_bare_flow_answer(operation_request):
        logger.info("[ModelOp] Bare answer %r as a system request — asking for the description", operation_request)
        reply_message(
            session,
            "I don't have a description to build from. Please describe what you "
            "want, or send your earlier request again.",
        )
        return FAILED

    # ── Modify-without-target guard ──────────────────────────────────────
    # A modify_model op on a flow-style diagram only makes sense when that
    # diagram already exists with content. When it doesn't (e.g. the user
    # asks to "add an agent/chatbot to the app" while sitting on the
    # class/GUI diagram — so the request resolves to an AgentDiagram that
    # hasn't been created yet), promote the op to complete_system so the
    # diagram is actually generated instead of failing in
    # generate_modification on an empty model.
    #
    # Scoped to AgentDiagram / StateMachineDiagram / QuantumCircuitDiagram:
    # their generate_modification needs an existing structure to edit. The
    # ClassDiagram / ObjectDiagram / GUI handlers already create elements
    # from an empty model on modify (e.g. "create a class called User"), so
    # they are intentionally excluded to avoid regressing single-element
    # creation into a full-system build.
    _PROMOTE_MODIFY_WHEN_EMPTY = {
        "AgentDiagram",
        "StateMachineDiagram",
        "QuantumCircuitDiagram",
    }
    _promoted_modify_to_complete = False
    if operation_mode == "modify_model" and target_diagram_type in _PROMOTE_MODIFY_WHEN_EMPTY:
        _existing = resolve_target_model(request, target_diagram_type)
        if not model_has_elements(_existing):
            logger.info(
                "[ModelOp] No existing %s to modify — promoting modify_model "
                "to complete_system so the diagram is created.",
                target_diagram_type,
            )
            operation_mode = "complete_system"
            _promoted_modify_to_complete = True

    logger.info(
        f"⚙️ [ModelOp] Executing: diagram={target_diagram_type}, mode={operation_mode}, "
        f"request={operation_request[:120]!r}"
    )

    # A queued operation carries the user's own words: when it resumes, the
    # request holds the prompt of the step that asked first.
    spec_to_stash = operation.get(_ORIGINAL_REQUEST_KEY) or original_request_to_stash(
        request, operation_mode, target_diagram_type,
    )
    resuming_spec = _skip_existing_check or _matches_regen_prompt(session, request)
    if _skip_existing_check and operation.get(_ORIGINAL_REQUEST_KEY):
        # A replace/keep answer resumes with the planner's step request; the
        # user's own words come back on the operation the question stored.
        remember_original_request(session, operation[_ORIGINAL_REQUEST_KEY], request_project_id(request))
    if resuming_spec and operation_mode == "complete_system" and target_diagram_type == "ClassDiagram":
        # Resume requests may contain only the planner summary or the mismatch
        # button's synthesized prompt. Reuse only a proven same-project source.
        spec_to_stash = original_request_for_project(session, request_project_id(request)) or operation_request
    # Confirmation resumes and mismatch buttons can carry synthesized
    # sub-prompts. They must not overwrite the original create request.
    remember_request = spec_to_stash if spec_to_stash and not resuming_spec else None

    # ── Existing-model guard for complete_system ─────────────────────────
    if operation.get(_SCREENS_DECIDED_OP_KEY):
        # A queued screen step: what happens to the screens there are was settled before.
        _skip_existing_check, _replace_existing = True, True
        _create_new_tab = operation[_SCREENS_DECIDED_OP_KEY] == "new_tab"
    if (
        not _skip_existing_check
        and operation_mode == 'complete_system'
    ):
        # Mismatch "Update model + generate" rebuild: the user ALREADY chose
        # to replace their model at the mismatch question. Re-asking replace/
        # keep here would derail the resume when the model arrived via
        # workspace context only (a fresh session on a loaded project). One
        # consistent rule: the stashed rebuild prompt proceeds directly,
        # replace semantics, no second question.
        if _matches_regen_prompt(session, request):
            logger.info(
                "[ModelOp] Mismatch rebuild prompt — skipping the replace/"
                "keep re-ask (user already chose replace at the mismatch question)"
            )
        else:
            existing_model = resolve_target_model(request, target_diagram_type)
            if model_has_elements(existing_model) and _classifier_asked_for_new_tab(
                session, request, target_diagram_type,
            ):
                # "In a new diagram tab, create ..." already answers the
                # replace/keep/new-tab question.
                logger.info(
                    f"[ModelOp] Classifier disposition new_tab — creating the "
                    f"{target_diagram_type} in a new tab without asking"
                )
                _create_new_tab = True
                _replace_existing = True
            elif (
                target_diagram_type == _GUI and model_has_elements(existing_model)
                and _classifier_asked_to_replace_screens(session)
            ):
                logger.info("[ModelOp] The user asked to replace the screens — not asking again")
                _replace_existing = True
            elif model_has_elements(existing_model):
                from utilities.model_context import compact_model_summary

                if not pending_dialogs.may_open(PENDING_COMPLETE_SYSTEM):
                    return Deferred(
                        {**operation, _ORIGINAL_REQUEST_KEY: remember_request}
                        if remember_request else operation
                    )
                summary = compact_model_summary(existing_model, target_diagram_type)
                stored_message, creates = operation_request, f"I can create a new {target_diagram_type}"
                if target_diagram_type == _GUI:
                    pages = len(existing_model.get("pages") or [])
                    summary, creates = f"{pages} page{'' if pages == 1 else 's'}", "I can create new screens"
                    if gui_choice_from_label(request.message):
                        # It also answers the question that comes next.
                        stored_message = request.message
                stored_operation = {**operation, 'mode': operation_mode}
                if remember_request:
                    stored_operation[_ORIGINAL_REQUEST_KEY] = remember_request

                _build_existing_model_confirmation(
                    session=session,
                    request=request,
                    target_diagram_type=target_diagram_type,
                    existing_summary=summary,
                    pending_data={
                        'message': stored_message,
                        'diagram_type': target_diagram_type,
                        'operation': stored_operation,
                        'default_mode': default_mode,
                    },
                    source_description=creates,
                )
                logger.info(
                    f"[ModelOp] Asked user to confirm replace/keep for existing {target_diagram_type}"
                )
                return None

    # Remembered only once the build goes ahead: a reply that only raised the
    # replace/keep question again (a mistyped answer) must not replace it.
    if remember_request:
        remember_original_request(session, remember_request, request_project_id(request))

    # ── GUI generation-mode choice ───────────────────────────────────────
    # Asked unless this step's request listed the screens (the classifier read
    # the user's message, not the planner's rewritten step request).
    _resolved_class_diagram = None
    if target_diagram_type == "GUINoCodeDiagram" and operation_mode in ("complete_system", None, ""):
        _resolved_class_diagram = resolve_class_diagram(request)
        _has_class_diagram = (
            isinstance(_resolved_class_diagram, dict)
            and isinstance(_resolved_class_diagram.get("elements"), dict)
            and len(_resolved_class_diagram["elements"]) > 0
        )

        # A typed answer ("Basic CRUD pages") wins over listed screens.
        _typed_answer = gui_choice_from_label(getattr(request, "message", ""))
        # A mockup (operation["images"]) is reproduced by the AI design path;
        # Basic CRUD pages would ignore it, so there is nothing to choose.
        if _has_class_diagram and not _skip_gui_choice and not operation.get("images"):
            pending = {
                'operation_request': operation_request,
                'operation': operation,
                'default_mode': default_mode,
                'diagram_type': target_diagram_type,
                '_replace_existing': _replace_existing,
                '_create_new_tab': _create_new_tab,
            }
            if _create_new_tab or _replace_existing:
                operation = {**operation, _SCREENS_DECIDED_OP_KEY: "new_tab" if _create_new_tab else "replace"}
            if not _typed_answer and operation.get(SCREENS_LISTED_OP_KEY):
                logger.info("[ModelOp] The request lists its screens; designing them without the CRUD/AI question")
                built = execute_model_operation(
                    session, request, operation, default_mode,
                    _skip_existing_check=_skip_existing_check, _replace_existing=_replace_existing,
                    _skip_gui_choice=True, _create_new_tab=_create_new_tab,
                )
                if not isinstance(built, str):
                    # Failed: open the question for a retry or Basic CRUD pages.
                    if not pending_dialogs.may_open(PENDING_GUI_CHOICE):
                        return Deferred({**operation, _QUEUED_GUI_REOFFER: pending})
                    reoffer_gui_choice(session, pending)
                    return None
                return built
            if not pending_dialogs.may_open(PENDING_GUI_CHOICE):
                return Deferred(operation)
            if _typed_answer:
                # A button label typed with no question open (the screens were
                # built before): the app layer applies it, nothing is asked.
                pending_dialogs.put(session, PENDING_GUI_CHOICE, {**pending, GUI_CHOICE_IN_REQUEST: True})
                logger.info("[ModelOp] The request answers the screen question; not asking it")
                return None
            pending_dialogs.put(session, PENDING_GUI_CHOICE, pending)
            reply_payload(session, {
                "action": Action.ASSISTANT_MESSAGE,
                "message": (
                    "How would you like me to create your screens?\n\n"
                    "1️⃣ **Basic CRUD pages** — pages to list, create, edit and "
                    "delete the records of your classes.\n"
                    "2️⃣ **Experimental AI design** — custom-designed screens "
                    "with navigation, styling and realistic content."
                ),
                "suggestedActions": gui_choice_actions(),
            })
            logger.info("[ModelOp] Asked user to choose GUI generation mode")
            return None

    handler = ctx.diagram_factory.get_handler(target_diagram_type)
    if not handler:
        logger.warning(f"⚠️ [ModelOp] No handler for diagram type: {target_diagram_type}")
        reply_message(
            session,
            f"{target_diagram_type} is not supported by the modeling handler yet.",
        )
        return FAILED

    # Send progress feedback
    diagram_info = get_diagram_type_info(target_diagram_type)
    diagram_label = diagram_info.get("name", target_diagram_type)
    if operation_mode == "complete_system":
        reply_progress(session, f"Thinking about your {diagram_label} design...")
    elif operation_mode == "modify_model":
        reply_progress(session, "Analyzing changes...")

    target_model = resolve_target_model(request, target_diagram_type)

    # Inject conversation context for multi-turn awareness: the rolling
    # SUMMARY of older turns (so the agent remembers beyond the recent
    # window) PLUS the last CONVERSATION_HISTORY_DEPTH messages verbatim.
    conversation_context = ""
    if not _skip_existing_check:
        try:
            from memory import get_memory, memory_session_key
            # Stable payload sessionId so memory survives reconnects.
            session_id = memory_session_key(session, request)
            mem = get_memory(session_id)
            summary = (mem.get_summary() or "").strip()
            recent = mem.get_last_n(CONVERSATION_HISTORY_DEPTH)
            blocks = []
            if summary:
                blocks.append(
                    "Summary of earlier conversation (remember what the user has "
                    f"already created or discussed):\n  {summary}"
                )
            if recent and len(recent) > 1:
                history_lines = []
                for msg in recent[:-1]:
                    role = msg.get("role", "user")
                    # A user turn is often the spec itself; 200 chars would
                    # cut a long description off inside its first sentence.
                    limit = 2000 if role == "user" else 300
                    content = msg.get("content", "")[:limit]
                    history_lines.append(f"  {role}: {content}")
                if history_lines:
                    blocks.append(
                        "Recent messages (oldest first):\n" + "\n".join(history_lines)
                    )
            if blocks:
                conversation_context = (
                    "Recent conversation context (use this to understand what the "
                    "user has been working on):\n"
                    + "\n\n".join(blocks)
                    + "\n\n"
                )
        except Exception as exc:
            logger.debug(f"Conversation memory retrieval failed (best-effort): {exc}")

    # The planner rewrites a long spec into a one-line sub-request and the
    # conversation history is clipped, so without this block the generator
    # loses the described enums, named actions and constraints.
    spec_block = ""
    if spec_to_stash and spec_to_stash not in operation_request:
        spec_block = operation_prompts.spec_block(spec_to_stash)

    modeling_prompt = (
        f"{conversation_context}"
        f"{spec_block}"
        f"{operation_request}\n\n"
        f"{build_workspace_context_block(request, target_diagram_type, operation_mode == 'modify_model')}"
    )

    # ── Resolve class metadata for GUI diagram ──
    gui_class_metadata = None
    if target_diagram_type == "GUINoCodeDiagram":
        class_diagram_model = _resolved_class_diagram or resolve_class_diagram(request)
        if isinstance(class_diagram_model, dict):
            gui_class_metadata = extract_class_metadata(class_diagram_model)
        gui_class_metadata = _with_added_classes(gui_class_metadata, request)
        if gui_class_metadata:
            logger.info(
                f"[ModelOp] Resolved {len(gui_class_metadata)} class(es) for GUI chart binding"
            )

    logger.debug(f"[ModelOp] Modeling prompt ({len(modeling_prompt)} chars): {modeling_prompt[:300]!r}")
    logger.debug(f"[ModelOp] Target model present: {target_model is not None}, type: {type(target_model).__name__}")

    # Timed progress updates while the handler runs
    _progress_stop = threading.Event()

    def _timed_progress():
        steps = []
        if operation_mode == "complete_system":
            steps = _complete_system_progress_steps(target_diagram_type, diagram_label)
        elif operation_mode == "modify_model":
            steps = [
                (4, "Updating model..."),
            ]
        for delay, msg in steps:
            if _progress_stop.wait(timeout=delay):
                return
            reply_progress(session, msg)

    if operation_mode in ("complete_system", "modify_model"):
        progress_thread = threading.Thread(target=_timed_progress, daemon=True)
        progress_thread.start()
    else:
        progress_thread = None

    # BPMN agentDiagramRef must point at one of the project's AgentDiagrams.
    bpmn_kwargs: Dict[str, Any] = (
        {"agent_diagram_refs": resolve_agent_diagram_refs(request)}
        if target_diagram_type == "BPMN" else {}
    )
    # Screenshots / mockups the GUI reproduces (see ingestion/file_handling.py).
    # The GUI reasoning pass gets the class model in its own section; the
    # workspace block's model summaries would repeat it (~1k tokens per call).
    gui_kwargs: Dict[str, Any] = (
        {"reasoning_request": (
            f"{conversation_context}{spec_block}{operation_request}\n\n"
            f"{build_workspace_context_block(request, target_diagram_type, include_model_summaries=False)}"
        )}
        if target_diagram_type == "GUINoCodeDiagram" and gui_class_metadata else {}
    )
    mockup_kwargs: Dict[str, Any] = (
        {"images": operation["images"]}
        if target_diagram_type == "GUINoCodeDiagram" and operation.get("images") else {}
    )
    # The requirements a class diagram realizes are extracted only for a project
    # that records them in its trace: otherwise the extraction is an LLM call for nothing.
    # Only in an empty project may a guard respell what the model generated:
    # nothing else there names its elements yet.
    class_kwargs: Dict[str, Any] = (
        {"record_requirements": request.context.traceability_enabled,
         "new_project": project_is_empty(request.context)}
        if target_diagram_type == "ClassDiagram" else {}
    )
    # The editor's validation repair: a failure reply must not ask its author,
    # the editor, to rephrase. The editor lists the open issues.
    auto_fix = operation_mode == "modify_model" and auto_fix_verdict(request.message or "") is not None

    try:
        if operation_mode == "modify_model":
            # ``raw_request`` lets handlers distinguish the user's actual
            # message from the context-enriched modeling prompt (used for the
            # two-pass fast-path length check).
            extra_kwargs: Dict[str, Any] = {
                "class_metadata": gui_class_metadata,
                "raw_request": operation_request,
                "conversation_context": conversation_context,
                **bpmn_kwargs,
            }
            if target_diagram_type == "GUINoCodeDiagram":
                extra_kwargs["gui_focus"] = request.context.gui_focus
            if target_diagram_type == "ObjectDiagram":
                reference_diagram = resolve_object_reference_diagram(request, target_model)
                reference_class_count = count_reference_classes(reference_diagram)
                if reference_class_count > 0:
                    logger.info(
                        f"[ModelOp] ObjectDiagram modify reference resolved with {reference_class_count} class(es)."
                    )
                elif not model_has_elements(target_model):
                    # No class diagram to instantiate from AND the object
                    # diagram is empty — this modify would create the first,
                    # unlinked object. Apply the same guard the complete_system
                    # path uses instead of silently producing a dangling object.
                    # Edits to an EXISTING object diagram still proceed.
                    logger.warning(
                        "[ModelOp] ObjectDiagram modify with no reference classes "
                        "and no existing objects — blocking unlinked object creation."
                    )
                    reply_message(
                        session,
                        "Please create a **Class Diagram** first — Object Diagrams "
                        "need class definitions to instantiate from.",
                    )
                    return FAILED
                else:
                    logger.warning(
                        "[ModelOp] ObjectDiagram modify reference is missing or empty; output may drift."
                    )
                extra_kwargs["reference_diagram"] = reference_diagram
            result = handler.generate_modification(
                modeling_prompt,
                target_model,
                **extra_kwargs,
            )
        else:
            if target_diagram_type == "ObjectDiagram":
                reference_diagram = resolve_object_reference_diagram(request, target_model)
                reference_class_count = count_reference_classes(reference_diagram)
                if reference_class_count > 0:
                    logger.info(
                        f"[ModelOp] ObjectDiagram reference resolved with {reference_class_count} class(es)."
                    )
                else:
                    logger.warning(
                        "[ModelOp] ObjectDiagram reference is missing or empty."
                    )
                    reply_message(
                        session,
                        "Please create a **Class Diagram** first — Object Diagrams "
                        "need class definitions to instantiate from.",
                    )
                    return FAILED
                result = handler.generate_complete_system(
                    modeling_prompt,
                    reference_diagram=reference_diagram,
                    existing_model=target_model,
                    raw_request=operation_request,
                )
            else:
                result = handler.generate_complete_system(
                    modeling_prompt,
                    existing_model=target_model,
                    class_metadata=gui_class_metadata,
                    raw_request=spec_to_stash or operation_request,
                    **bpmn_kwargs,
                    **mockup_kwargs,
                    **class_kwargs,
                    **gui_kwargs,
                )
    except Exception as exc:
        logger.error(f"❌ [ModelOp] Handler exception: {exc}", exc_info=True)
        # Smart message for provider rate-limit / auth failures. When the
        # SHARED server key hits its limit and the user has NOT supplied their
        # own key, prompt them to add one (BYOK); when the user's OWN key
        # fails, tell them to check it. errorCode (rate_limit / auth_error) is
        # carried so the frontend can offer "Add your API key".
        from common.errors import (
            classify_error, ErrorCode, ran_on_server_key, MODEL_UNAVAILABLE_MESSAGE,
            SERVER_IMAGE_FALLBACK_MESSAGE,
        )
        try:
            _code = classify_error(exc)
        except Exception:
            _code = ErrorCode.UNKNOWN
        try:
            from llm import byok
            _byok_active = byok.is_active()
        except Exception:
            _byok_active = False
        # Emit action='agent_error' with errorCode so the frontend surfaces an
        # inline "Add your API key" button (it keys on rate_limit/auth_error).
        _key_reply = user_key_reply(exc)
        if _key_reply is not None:
            reply_payload(session, _key_reply)
        elif _byok_active and ran_on_server_key(exc) and _code in (ErrorCode.RATE_LIMIT, ErrorCode.AUTH_ERROR):
            # The user's key cannot read images, and the server key's fallback failed.
            reply_payload(session, {
                "action": Action.AGENT_ERROR,
                "errorCode": ErrorCode.LLM_FAILURE.value,
                "message": SERVER_IMAGE_FALLBACK_MESSAGE,
                "retryable": True,
            })
        elif _byok_active and _code in (ErrorCode.RATE_LIMIT, ErrorCode.AUTH_ERROR):
            # No SDK error to go by. Not retryable: the "Try again" chip would
            # send suggestedRecovery as the prompt.
            reply_payload(session, {
                "action": Action.AGENT_ERROR,
                "errorCode": "auth_error",
                "message": (
                    "Your API key was rejected or hit its rate limit. Check the "
                    "key (the key icon in the assistant) and try again."
                ),
                "retryable": False,
                "suggestedRecovery": "Check your API key",
            })
        elif _code == ErrorCode.RATE_LIMIT:
            reply_payload(session, {
                "action": Action.AGENT_ERROR,
                "errorCode": "rate_limit",
                "message": (
                    "We've hit the shared free usage limit for the AI service. "
                    "Add your own API key (the key icon in the assistant) to keep "
                    "going — it stays in your browser and is used only for your "
                    "requests."
                ),
                "retryable": True,
                "suggestedRecovery": "Add your own API key",
            })
        elif _code == ErrorCode.MODEL_REFUSAL:
            reply_payload(session, {
                "action": Action.AGENT_ERROR,
                "errorCode": "model_refusal",
                "message": exc.user_message(),
                "retryable": False,
                "suggestedRecovery": "Rephrase the request or switch models",
            })
        elif _code == ErrorCode.MODEL_UNAVAILABLE:
            reply_payload(session, {
                "action": Action.AGENT_ERROR,
                "errorCode": ErrorCode.MODEL_UNAVAILABLE.value,
                "message": MODEL_UNAVAILABLE_MESSAGE,
                "retryable": False,
            })
        elif _code == ErrorCode.AUTH_ERROR:
            reply_payload(session, {
                "action": Action.AGENT_ERROR,
                "errorCode": "auth_error",
                "message": (
                    "The AI service is temporarily unavailable. Please try again "
                    "shortly, or add your own API key in the assistant settings."
                ),
                "retryable": False,
                "suggestedRecovery": "Try again shortly, or add your own API key",
            })
        elif auto_fix:
            reply_message(session, AUTO_FIX_UNFIXED)
        else:
            reply_message(
                session,
                f"Something went wrong while processing your {diagram_label} request. "
                "Please try again or rephrase.",
            )
        return FAILED
    finally:
        _progress_stop.set()
        if progress_thread is not None:
            progress_thread.join(timeout=1)

    logger.info(
        f"✅ [ModelOp] Handler result: action={result.get('action') if isinstance(result, dict) else 'N/A'}, "
        f"has_message={bool(result.get('message')) if isinstance(result, dict) else False}"
    )
    logger.debug(f"[ModelOp] Full result keys: {list(result.keys()) if isinstance(result, dict) else 'not a dict'}")

    if not isinstance(result, dict):
        reply_message(session, f"I could not create a valid {target_diagram_type} response.")
        return FAILED

    if result.get("action") == Action.ASSISTANT_MESSAGE:
        # Only the "rephrase" failures; a refusal or a handler's own guidance
        # (a duplicate-end note, a member it could not find) is kept.
        if auto_fix and result.get("errorCode") in _REPHRASE_ERROR_CODES:
            reply_message(session, AUTO_FIX_UNFIXED)
        elif result.get("suggestedActions"):
            reply_payload(session, result)
        elif result.pop(NOTHING_TO_DO, None):
            # The diagram already has what the step asks for: the steps after it still run.
            closing, actions = _paused_generation_closing(session, request, operation)
            if closing:
                reply_payload(session, assistant_message(result["message"] + closing, suggestedActions=actions))
            else:
                reply_message(session, result["message"])
            return target_diagram_type
        else:
            reply_message(session, result.get("message", "Something went wrong. Please try again."))
        return FAILED

    # When a modify_model op was silently promoted to a full complete_system
    # build (no existing diagram to edit), tell the user the scope changed so
    # they aren't surprised by a whole new diagram instead of a small edit.
    if _promoted_modify_to_complete and isinstance(result.get("message"), str):
        result["message"] = (
            f"There wasn't an existing {diagram_label} to modify, so I created a "
            f"new one instead. " + result["message"]
        )

    result["diagramType"] = target_diagram_type
    diagram_id = resolve_diagram_id(request, target_diagram_type)
    if isinstance(diagram_id, str):
        result["diagramId"] = diagram_id

    if _replace_existing is not None:
        result["replaceExisting"] = bool(_replace_existing)
        logger.info(f"[ModelOp] replaceExisting={_replace_existing} (from direct parameter)")

    if _create_new_tab:
        result["createNewTab"] = True

    available_diagrams = sorted(workspace_diagram_types(request))
    model_summary = _get_model_summary(result)
    suggestions = get_suggested_actions(
        diagram_type=target_diagram_type,
        operation_mode=operation_mode,
        available_diagrams=available_diagrams,
        model_summary=model_summary,
        client_mode=request.client_mode,
        non_web_target=_has_non_web_target(session, request),
        screens_planned=_verdict_plans_screens(session),
    )
    # What the handler offers (a class its screens need) comes first
    offered = result.get("suggestedActions") or []
    if operation_mode == "modify_model" and target_diagram_type == "ClassDiagram":
        # then what this change leaves open
        offered = offered + get_change_suggestions(result, available_diagrams)
    if suggestions:
        result["suggestedActions"] = (offered + suggestions)[:4]

    # Closing line and quick actions. A modeling reply never closes with
    # "continue with generating your application?", and only the drawer's
    # suggestions above offer a "Generate ..." button
    # (BESSER-PEARL/BESSER#747). The one exception is a request that itself
    # asked to generate ("design X and generate Y"): planning paused that
    # generation (PLAN_GENERATION_CONFIRM_FLAG) and this reply is where the
    # user confirms it, so it names the artifact and offers the button.
    # web_app is left to the GUI-choice flow's own prompt.
    if operation_mode in ("complete_system", "modify_model") and isinstance(result.get("message"), str):
        _paused_gen = _paused_generator(session, operation)
        # The paused generator (web_app for a web-app plan) names the artifact
        # and the button, never a guess from the wording.
        _detected_gen = _paused_gen or ("web_app" if pending_dialogs.get(session, PENDING_WEBAPP_GENERATE) else None)
        if _detected_gen != "web_app":
            if _paused_gen:
                _closing, _actions = _paused_generation_closing(session, request, operation)
                if operation_mode == "complete_system":
                    _closing = "\n\n" + continue_generating_prompt(
                        _non_web_target_label(session, request) or get_artifact_label(_detected_gen))
                result["message"] += _closing
                result["suggestedActions"] = offered + _actions
            elif operation_mode == "complete_system":
                if target_diagram_type != "GUINoCodeDiagram":
                    result["message"] += "\n\n" + REFINE_MODEL_PROMPT
                elif not pending_dialogs.get(session, PENDING_WEBAPP_GENERATE):
                    # A web-app plan closes its screens with "Your screens are ready ...".
                    result["message"] += "\n\n" + REFINE_SCREENS_PROMPT

    # ── Destructive modify-model guard ───────────────────────────────────
    # Block a modify_model plan whose net effect would delete many of
    # the existing top-level elements (see the guard section above); ask
    # for confirmation instead of applying it silently.
    if operation_mode == "modify_model":
        _removed = _removed_top_level_elements(
            result, target_model.get("elements") if isinstance(target_model, dict) else None)
        # A circuit comes back whole: gates that are not where they were would be lost.
        _new_circuit = target_diagram_type == "QuantumCircuitDiagram" and not keeps_circuit(
            target_model, result.get("model"))
        if _new_circuit:
            _removed = lost_gates(target_model, result.get("model"))
        if _removed or _new_circuit:
            _existing_count = _count_existing_top_level_elements(target_model)
            if _new_circuit or _is_mass_deletion(len(_removed), _existing_count):
                if auto_fix and pending_dialogs.set_aside_now():
                    # The user is still asked something else, and did not write this request.
                    reply_message(session, AUTO_FIX_UNFIXED)
                    return FAILED
                logger.warning(
                    f"[ModelOp] Blocking destructive modify_model on {target_diagram_type}: "
                    f"would remove {len(_removed)} top-level element(s) "
                    f"(existing={_existing_count}) — asking for confirmation "
                    "instead of applying silently."
                )
                confirmation = {
                    "target_diagram_type": target_diagram_type,
                    "removed": _removed,
                    "existing_count": _existing_count,
                    "result": result,
                    "tab": tab_name(request, target_diagram_type),
                }
                if not pending_dialogs.may_open(PENDING_COMPLETE_SYSTEM):
                    return Deferred({**operation, _QUEUED_DESTRUCTIVE: confirmation})
                _build_destructive_modify_confirmation(session=session, **confirmation)
                return None

    if (
        result.get("action") == Action.INJECT_COMPLETE_SYSTEM
        and target_diagram_type == "ClassDiagram"
        and not model_has_elements(target_model)
    ):
        _stamp_class_spec_ids(result.get("systemSpec"))

    logger.info(
        f"📤 [ModelOp] Sending result: action={result.get('action')}, "
        f"replaceExisting={result.get('replaceExisting', 'NOT SET')}, "
        f"keys={list(result.keys())}"
    )
    reply_payload(session, result)

    # Bridge this in-turn creation into the working request's snapshot so a
    # generate op planned later in the SAME turn doesn't read the pre-create
    # (empty) snapshot and wrongly refuse with "your workspace looks empty".
    # Only genuine creations (not modify_model, which implies a pre-existing
    # model) update the snapshot here.
    if result.get("action") in (Action.INJECT_COMPLETE_SYSTEM, Action.INJECT_ELEMENT):
        _record_created_model_in_snapshot(
            getattr(request, "context", None), target_diagram_type, result,
        )
    elif result.get("action") == Action.MODIFY_MODEL and target_diagram_type == "ClassDiagram":
        _record_added_classes_in_snapshot(getattr(request, "context", None), result)

    # ── Mismatch "Update model + generate" resume ────────────────────────
    # When this build is the model-rebuild half of the domain-mismatch
    # "Update model + generate" quick action, fire the stashed Spec-Driven
    # handoff now so the "+ generate" half is actually honored — otherwise
    # the user is left to click "Generate application" again (the button
    # over-promises). Gated on the incoming message EQUALLING the exact rebuild
    # prompt stashed in MISMATCH_REGEN_PENDING, so a different create typed
    # after a mismatch never triggers this. Skipped on an explicit "keep".
    if (
        operation_mode == "complete_system"
        and result.get("action") == Action.INJECT_COMPLETE_SYSTEM
        and _replace_existing is not False
        and _matches_regen_prompt(session, request)
    ):
        pending_dialogs.clear(session, MISMATCH_REGEN_PENDING)  # consume once
        try:
            from codegen.generation_handler import (
                _build_smart_gen_confirmation,
                _smart_gen_stash_is_fresh,
            )

            _stash = pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)
            _fresh = _smart_gen_stash_is_fresh(pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP))
            if isinstance(_stash, str) and _stash.strip() and _fresh:
                logger.info("[ModelOp] Resuming stashed smart-gen after mismatch rebuild")
                _payload = _build_smart_gen_confirmation(
                    session,
                    _stash,
                    pending_dialogs.get(session, PENDING_SMART_GEN_PROVIDER) or "anthropic",
                    reason_prefix="Model rebuilt and ready.",
                )
                if isinstance(_payload, dict):
                    reply_payload(session, _payload)
        except Exception:
            logger.exception("[ModelOp] mismatch smart-gen resume failed")

    return target_diagram_type


def _get_model_summary(result: dict) -> dict:
    """Summarize what was created/modified from a handler result payload."""
    if not isinstance(result, dict):
        return {}
    summary: Dict[str, Any] = {
        "action": result.get("action", "unknown"),
    }
    # A class reply's systemSpec has classes + relationships, a state
    # machine's has states + transitions.
    spec = result.get("systemSpec")
    if not isinstance(spec, dict):
        return summary
    for elements_key, name_key, links_key in (
        ("classes", "className", "relationships"),
        ("states", "stateName", "transitions"),
    ):
        elements = spec.get(elements_key)
        if not isinstance(elements, list):
            continue
        names = [el.get(name_key) or el.get("name") for el in elements if isinstance(el, dict)]
        summary["element_count"] = len(elements)
        summary["element_names"] = [n for n in names if n][:20]
        links = spec.get(links_key)
        summary["relationship_count"] = len(links) if isinstance(links, list) else 0
        break
    return summary
