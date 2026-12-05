"""
Model Resolution
-----------------
Functions to resolve the correct model and reference data from the
``AssistantRequest`` context.  Used by the agent orchestrator and
workspace-context builder.
"""

from typing import Any, Dict, Optional

from protocol.types import AssistantRequest, WorkspaceContext
from utilities.model_context import is_diagram_nontrivial


def resolve_target_model(
    request: AssistantRequest, target_diagram_type: str,
) -> Optional[Dict[str, Any]]:
    """Find the best available model for *target_diagram_type* in the request context.

    The model is always resolved from ``projectSnapshot``.  The legacy
    ``activeModel`` / ``current_model`` fields are no longer consulted as a
    primary source (see PR 6.2).
    """
    diagram = request.context.get_diagram_from_snapshot(target_diagram_type)
    if isinstance(diagram, dict) and isinstance(diagram.get("model"), dict):
        return diagram["model"]

    # Last resort: current_model may still be populated by adapters.py from
    # the snapshot resolution, so honour it as a final fallback — BUT only
    # when it is actually a model of the REQUESTED type. ``current_model``
    # holds the ACTIVE diagram's model; returning it for a DIFFERENT target
    # type makes callers believe that target already exists (e.g. a new
    # AgentDiagram requested while viewing a ClassDiagram would trigger a
    # replace/keep prompt for a diagram the user never had).
    active_type = (
        getattr(request.context, "active_diagram_type", None)
        or getattr(request, "diagram_type", None)
    )
    if active_type == target_diagram_type and isinstance(request.current_model, dict):
        return request.current_model
    return None


def resolve_object_reference_diagram(
    request: AssistantRequest,
    target_model: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Resolve the best available ClassDiagram model for ObjectDiagram grounding.

    Priority:
    1) The snapshot ClassDiagram the object tab is bound to
    2) Current model when it is a ClassDiagram
    3) The object diagram's own ``referenceDiagramData``, only when the live
       class diagram has no classes: the editor's copy goes stale once the
       class diagram changes
    """
    live: Optional[Dict[str, Any]] = None
    cd = referenced_class_diagram_tab(request.context, "ObjectDiagram")
    if isinstance(cd, dict) and isinstance(cd.get("model"), dict):
        live = cd["model"]
    else:
        active_diagram_type = request.context.active_diagram_type or request.diagram_type
        if (
            active_diagram_type == "ClassDiagram"
            and isinstance(request.current_model, dict)
            and isinstance(request.current_model.get("elements"), dict)
        ):
            live = request.current_model

    if count_reference_classes(live) == 0 and isinstance(target_model, dict):
        embedded = target_model.get("referenceDiagramData")
        if isinstance(embedded, dict):
            return embedded
    return live


# Element types the ObjectDiagram handler can instantiate objects from.
# Must stay in sync with object_diagram_handler's class extraction guard —
# counting only "Class" wrongly blocked object-diagram generation for class
# diagrams made entirely of abstract classes.
_INSTANTIABLE_CLASS_TYPES = ("Class", "AbstractClass")


def count_reference_classes(reference_diagram: Optional[Dict[str, Any]]) -> int:
    """Count how many class-like elements exist in a reference diagram.

    Includes both concrete and abstract classes so a class diagram of only
    abstract classes is not treated as empty (the ObjectDiagram handler can
    instantiate objects from either).
    """
    if not isinstance(reference_diagram, dict):
        return 0
    elements = reference_diagram.get("elements")
    if not isinstance(elements, dict):
        return 0
    return sum(
        1
        for element in elements.values()
        if isinstance(element, dict) and element.get("type") in _INSTANTIABLE_CLASS_TYPES
    )


def referenced_class_diagram_tab(
    context: WorkspaceContext, from_diagram_type: str,
) -> Optional[Dict[str, Any]]:
    """Return the ClassDiagram tab the open *from_diagram_type* tab is bound to.

    Mirrors the editor's ``getReferencedDiagram``: the tab's
    ``references.ClassDiagram`` id, else the active ClassDiagram tab.
    """
    source = context.get_diagram_from_snapshot(from_diagram_type)
    references = source.get("references") if isinstance(source, dict) else None
    ref_id = references.get("ClassDiagram") if isinstance(references, dict) else None
    if ref_id:
        for tab in context.get_all_diagrams_of_type("ClassDiagram"):
            if tab.get("id") == ref_id:
                return tab
    return context.get_diagram_from_snapshot("ClassDiagram")


def resolve_class_diagram(request: AssistantRequest) -> Optional[Dict[str, Any]]:
    """Return the model of the ClassDiagram the GUI tab is bound to, if available.

    Checks the project snapshot first, then falls back to the current model
    when the active diagram type is ``ClassDiagram``.
    """
    cd = referenced_class_diagram_tab(request.context, "GUINoCodeDiagram")
    if isinstance(cd, dict) and isinstance(cd.get("model"), dict):
        return cd["model"]
    if request.context.active_diagram_type == "ClassDiagram" and isinstance(request.current_model, dict):
        return request.current_model
    return None


def resolve_agent_diagram_refs(request: AssistantRequest) -> Dict[str, str]:
    """Map each non-empty AgentDiagram id in the project snapshot to its tab title.

    A BPMN lane/task ``agentDiagramRef`` is a project diagram id in the editor
    (``DiagramTabs`` matches it against the tab's id), so these ids are the
    only values the agent may emit for it. Empty diagrams (such as the default
    one every project starts with) are left out: there is no agent to link to.
    """
    refs: Dict[str, str] = {}
    for diagram in request.context.get_all_diagrams_of_type("AgentDiagram"):
        diagram_id = diagram.get("id")
        if not is_diagram_nontrivial(diagram.get("model"), "AgentDiagram"):
            continue
        if isinstance(diagram_id, str) and diagram_id.strip():
            title = diagram.get("title")
            refs[diagram_id] = title if isinstance(title, str) else ""
    return refs
