"""
Request Builders
----------------
Re-targets an ``AssistantRequest`` to another diagram for cross-diagram
orchestration.
"""

from typing import Any, Dict, Optional

from protocol.types import AssistantRequest, WorkspaceContext
from utilities.model_resolution import resolve_target_model

from .workspace_orchestrator import resolve_diagram_id


def build_request_for_target(
    base_request: AssistantRequest,
    target_diagram_type: str,
    target_diagram_id: Optional[str] = None,
    target_model: Optional[Dict[str, Any]] = None,
) -> AssistantRequest:
    """Build a new AssistantRequest re-targeted to *target_diagram_type*."""
    resolved_diagram_id = target_diagram_id or resolve_diagram_id(base_request, target_diagram_type)
    resolved_model = target_model if isinstance(target_model, dict) else resolve_target_model(base_request, target_diagram_type)

    context = WorkspaceContext(
        active_diagram_type=target_diagram_type,
        active_diagram_id=resolved_diagram_id,
        active_model=resolved_model,
        project_snapshot=base_request.context.project_snapshot,
        diagram_summaries=base_request.context.diagram_summaries,
        current_diagram_indices=base_request.context.current_diagram_indices,
    )

    raw_payload = dict(base_request.raw_payload or {})
    raw_context = raw_payload.get("context")
    if not isinstance(raw_context, dict):
        raw_context = {}
    raw_context.update(
        {
            "activeDiagramType": target_diagram_type,
            "activeDiagramId": resolved_diagram_id,
            "projectSnapshot": base_request.context.project_snapshot,
            "diagramSummaries": base_request.context.diagram_summaries,
        }
    )
    # Remove legacy activeModel if it was present in the original payload.
    raw_context.pop("activeModel", None)
    raw_payload["context"] = raw_context
    raw_payload["diagramType"] = target_diagram_type

    return AssistantRequest(
        action=base_request.action,
        protocol_version=base_request.protocol_version,
        client_mode=base_request.client_mode,
        session_id=base_request.session_id,
        message=base_request.message,
        diagram_type=target_diagram_type,
        diagram_id=resolved_diagram_id,
        current_model=resolved_model,
        context=context,
        raw_payload=raw_payload,
    )
