"""Which diagram a modeling step works on when the classifier named none, and
which tab of a diagram type an operation targets."""

from typing import Optional, Tuple

from protocol.types import AssistantRequest, SUPPORTED_DIAGRAM_TYPES

FALLBACK_PRIORITY: Tuple[str, ...] = (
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
)


def _normalize_context_type(diagram_type: Optional[str]) -> Optional[str]:
    if isinstance(diagram_type, str) and diagram_type in SUPPORTED_DIAGRAM_TYPES:
        return diagram_type
    return None


def default_diagram_type(request: AssistantRequest, mode: Optional[str] = None) -> str:
    """The diagram a step works on when the classifier named none.

    A new system (``complete_system``) starts with the class diagram, whatever
    tab is open: inheriting a GUI tab left from an earlier flow would build
    screens on the old model. Anything else stays on the open diagram, then on
    the first diagram type the project holds.
    """
    if mode == "complete_system":
        return "ClassDiagram"

    active_type = _normalize_context_type(request.context.active_diagram_type)
    if active_type:
        return active_type

    snapshot = request.context.project_snapshot
    if isinstance(snapshot, dict):
        diagrams = snapshot.get("diagrams")
        if isinstance(diagrams, dict):
            for preferred in FALLBACK_PRIORITY:
                payload = diagrams.get(preferred)
                if payload is None:
                    continue
                if isinstance(payload, list):
                    # Multi-tab: only count as present when at least one tab has content
                    if any(isinstance(d, dict) and isinstance(d.get("model"), dict) and d["model"] for d in payload):
                        return preferred
                elif isinstance(payload, dict):
                    return preferred

    request_type = _normalize_context_type(request.diagram_type)
    if request_type:
        return request_type

    for item in request.context.diagram_summaries or []:
        if not isinstance(item, dict):
            continue
        summary_type = _normalize_context_type(item.get("diagramType"))
        if summary_type:
            return summary_type

    return "ClassDiagram"


def resolve_diagram_id(request: AssistantRequest, target_diagram_type: str) -> Optional[str]:
    if target_diagram_type == request.context.active_diagram_type and request.context.active_diagram_id:
        return request.context.active_diagram_id

    snapshot = request.context.project_snapshot
    if not isinstance(snapshot, dict):
        return None

    diagrams = snapshot.get("diagrams")
    if not isinstance(diagrams, dict):
        return None

    target_diagram = diagrams.get(target_diagram_type)
    if isinstance(target_diagram, list):
        # Multi-tab: use the active index for this type, fall back to first entry.
        idx = (
            request.context.get_active_index(target_diagram_type)
            if hasattr(request.context, "get_active_index")
            else 0
        )
        # Try the active index first.
        if 0 <= idx < len(target_diagram) and isinstance(target_diagram[idx], dict):
            diagram_id = target_diagram[idx].get("id")
            if isinstance(diagram_id, str):
                return diagram_id
        # Fallback: return the id of the first dict entry found.
        for d in target_diagram:
            if isinstance(d, dict):
                diagram_id = d.get("id")
                if isinstance(diagram_id, str):
                    return diagram_id
    elif isinstance(target_diagram, dict):
        diagram_id = target_diagram.get("id")
        if isinstance(diagram_id, str):
            return diagram_id
    return None
