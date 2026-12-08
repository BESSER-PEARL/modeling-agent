"""
Workspace Context Builder
--------------------------
Builds the multi-line workspace context block that is appended to every
modeling prompt, giving the model awareness of the project structure, the
open diagram and the class diagram it should stay consistent with.
"""

from __future__ import annotations

import logging
from typing import Any

from protocol.types import AssistantRequest, WorkspaceContext

from .model_context import compact_model_summary, detailed_model_summary, is_diagram_nontrivial
from .model_resolution import referenced_class_diagram_tab

logger = logging.getLogger(__name__)


def build_workspace_context_block(
    request: AssistantRequest,
    target_diagram_type: str,
    modifying: bool = False,
    include_model_summaries: bool = True,
) -> str:
    """Build a compact workspace context string to append to LLM prompts.

    Only includes information the LLM can actually act on:
    - Target diagram type
    - Detailed summary of the open model, unless *modifying* that very
      diagram: the handler then summarises the model it edits itself
    - Cross-diagram reference (for StateMachine/Object/GUI — consistency)
    - Non-empty diagram types in the project (so the LLM knows what's available)

    Without *include_model_summaries* the open model's summary and the
    cross-diagram reference are left out: for a prompt that carries the class
    model in its own section (the GUI reasoning pass).
    """
    lines: list[str] = []
    lines.append(f"Target diagram type: {target_diagram_type}")

    # Detailed model summary — the LLM needs this to know what's on the canvas
    active_model = request.context.active_model or request.current_model
    active_dt = request.context.active_diagram_type or request.diagram_type
    printed_class_model = None
    if include_model_summaries and active_model is not None and not (modifying and active_dt == target_diagram_type):
        lines.append(detailed_model_summary(active_model, active_dt))
        if active_dt == "ClassDiagram":
            printed_class_model = active_model

    # Cross-diagram reference for non-ClassDiagram targets
    snapshot = request.context.project_snapshot
    if isinstance(snapshot, dict):
        diagrams = snapshot.get("diagrams")
        if isinstance(diagrams, dict):
            cross_ref = (
                _build_cross_diagram_reference(
                    target_diagram_type,
                    request.context,
                    printed_class_model,
                )
                if include_model_summaries
                else ""
            )
            if cross_ref:
                lines.append(cross_ref)

            # Only list non-empty diagrams (empty ones are noise)
            non_empty: list[str] = []
            for dt, payload in diagrams.items():
                model = None
                if isinstance(payload, list) and payload:
                    active_idx = request.context.get_active_index(dt)
                    tab = payload[active_idx] if 0 <= active_idx < len(payload) else payload[0]
                    model = tab.get("model") if isinstance(tab, dict) else None
                elif isinstance(payload, dict):
                    model = payload.get("model")
                if not is_diagram_nontrivial(model, dt):
                    continue
                summary = compact_model_summary(model, dt)
                # A counted summary reads "<type>: <count> ...": the editor's
                # empty seeds (BPMN, User, ...) count 0.
                if not summary.startswith(f"{dt}: 0 "):
                    # A counted summary already starts with its type.
                    non_empty.append(f"- {summary}" if summary.startswith(f"{dt}: ") else f"- {dt}: {summary}")
            if non_empty:
                lines.append("Other diagrams in project:")
                lines.extend(non_empty[:6])

    return "Workspace context:\n" + "\n".join(lines)


def _build_cross_diagram_reference(
    target_diagram_type: str,
    context: WorkspaceContext,
    printed_class_model: dict[str, Any] | None = None,
) -> str:
    """Build cross-diagram reference context.

    When the target is a non-ClassDiagram type, include the ClassDiagram
    summary so the LLM can reference existing classes, attributes, and
    relationships for consistency. Only the hint is kept when that class
    diagram is *printed_class_model*, already summarised above it.
    """
    # Diagram types that benefit from ClassDiagram context
    _NEEDS_CLASS_CONTEXT = {
        "StateMachineDiagram",
        "ObjectDiagram",
        "GUINoCodeDiagram",
    }

    if target_diagram_type not in _NEEDS_CLASS_CONTEXT:
        return ""

    tab = referenced_class_diagram_tab(context, target_diagram_type)
    class_model = tab.get("model") if isinstance(tab, dict) else None
    if not isinstance(class_model, dict):
        return ""

    hint = ""
    if target_diagram_type == "StateMachineDiagram":
        hint = (
            "\nUse the class diagram above as reference: states should correspond "
            "to real operations and lifecycle stages of the domain entities."
        )
    elif target_diagram_type == "GUINoCodeDiagram":
        hint = (
            "\nUse the class diagram above as reference: GUI pages/components "
            "should display and manage the attributes and relationships defined "
            "in the class diagram."
        )
    elif target_diagram_type == "ObjectDiagram":
        hint = (
            "\nUse the class diagram above as reference: objects must be instances "
            "of the classes defined above, with matching attribute names and types."
        )

    if class_model == printed_class_model:
        return hint.lstrip("\n")

    summary = detailed_model_summary(class_model, "ClassDiagram")
    if not summary:
        return ""

    return f"Reference ClassDiagram (for consistency):\n{summary}{hint}"
