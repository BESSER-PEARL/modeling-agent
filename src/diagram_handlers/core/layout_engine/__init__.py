"""
Deterministic Layout Engine for UML Diagrams.

Computes element positions algorithmically so the LLM never needs to
generate pixel coordinates.  Supports Class, Object, StateMachine, and
Agent diagrams with collision-avoidance against existing canvas elements.

Design principles:
 - The LLM produces *semantic* output only (names, attributes, relationships …).
 - After parsing, the layout engine assigns ``position`` to every element.
 - Existing elements (from the current model) are treated as occupied
   rectangles that new elements must avoid.
 - Relationship / transition edges influence grouping (connected elements
   are placed near each other).

The engine is a package (one module per diagram type, plus ``geometry``
and ``sugiyama``); this module re-exports every name the single
``layout_engine.py`` module had, so ``from diagram_handlers.core.layout_engine
import ...`` keeps working.
"""

from __future__ import annotations

from typing import Any

from .agent_layout import (
    agent_intents_on_canvas,
    layout_agent_system,
)
from .class_layout import (
    layout_class_system,
)
from .geometry import (
    _BASE_CANVAS_MAX_X,
    _BASE_CANVAS_MAX_Y,
    _BASE_CANVAS_MIN_X,
    _BASE_CANVAS_MIN_Y,
    _CHILD_ELEMENT_TYPES,
    _PRIMARY_ELEMENT_TYPES,
    AGENT_INTENT_WIDTH,
    AGENT_NODE_MIN_HEIGHT,
    AGENT_PHRASE_ROW,
    AGENT_REPLY_ROW,
    AGENT_STATE_WIDTH,
    CANVAS_MAX_X,
    CANVAS_MAX_Y,
    CANVAS_MIN_X,
    CANVAS_MIN_Y,
    CLASS_ATTR_ROW,
    CLASS_HEADER_HEIGHT,
    CLASS_METHOD_ROW,
    CLASS_MIN_HEIGHT,
    CLASS_WIDTH,
    GRID_SNAP,
    H_GAP,
    INITIAL_NODE_SIZE,
    MARGIN,
    OBJECT_ATTR_ROW,
    OBJECT_HEADER_HEIGHT,
    OBJECT_MIN_HEIGHT,
    OBJECT_WIDTH,
    STATE_ACTION_ROW,
    STATE_MIN_HEIGHT,
    STATE_WIDTH,
    V_GAP,
    Rect,
    _collides,
    _compute_edge_directions,
    _deduplicate_layout_names,
    _dynamic_canvas_bounds,
    _estimate_text_width,
    _find_free_position,
    _snap,
    estimate_agent_element_size,
    estimate_class_size,
    estimate_object_size,
    estimate_state_size,
    extract_occupied_rects,
)
from .object_layout import (
    layout_object_system,
    layout_user_system,
)
from .state_layout import (
    layout_state_system,
)
from .sugiyama import (
    _sugiyama_assign_coordinates,
    _sugiyama_assign_layers,
    _sugiyama_build_graph,
    _sugiyama_minimize_crossings,
    _sugiyama_remove_cycles,
)

# ---------------------------------------------------------------------------
# Convenience dispatcher
# ---------------------------------------------------------------------------


_SYSTEM_LAYOUTS = {
    "ClassDiagram": layout_class_system,
    "ObjectDiagram": layout_object_system,
    "StateMachineDiagram": layout_state_system,
    "AgentDiagram": layout_agent_system,
    "UserDiagram": layout_user_system,
}


def apply_layout(
    spec: dict[str, Any],
    diagram_type: str,
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fill in the ``position`` fields of a complete-system *spec* (mutated and returned).

    *existing_model* is the editor's current model, used for collision
    avoidance. A type with no layout here is returned unchanged.
    """
    layout = _SYSTEM_LAYOUTS.get(diagram_type)
    return layout(spec, existing_model) if layout else spec
