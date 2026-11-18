"""Class diagram layout: one class, or a whole system with Sugiyama."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .geometry import (
    CANVAS_MAX_X,
    CANVAS_MAX_Y,
    CANVAS_MIN_X,
    CANVAS_MIN_Y,
    CLASS_MIN_HEIGHT,
    CLASS_WIDTH,
    Rect,
    _compute_edge_directions,
    _dynamic_canvas_bounds,
    _find_free_position,
    _snap,
    estimate_class_size,
    extract_occupied_rects,
)
from .sugiyama import (
    _sugiyama_assign_coordinates,
    _sugiyama_assign_layers,
    _sugiyama_build_graph,
    _sugiyama_minimize_crossings,
    _sugiyama_remove_cycles,
)

# ---------------------------------------------------------------------------
# Public layout functions
# ---------------------------------------------------------------------------


def layout_class_single(
    spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign a ``position`` to a single class element spec.

    Returns the spec (mutated in place) with ``position: {x, y}``.
    """
    width, height = estimate_class_size(spec)
    occupied = extract_occupied_rects(existing_model, "ClassDiagram")
    center_x = _snap((CANVAS_MIN_X + CANVAS_MAX_X) // 2 - width // 2)
    center_y = _snap((CANVAS_MIN_Y + CANVAS_MAX_Y) // 2 - height // 2)
    x, y = _find_free_position(width, height, occupied, preferred_x=center_x, preferred_y=center_y)
    spec["position"] = {"x": x, "y": y}
    return spec


def layout_class_system(
    system_spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign positions to all classes in a complete class-diagram system spec.

    Uses a **Sugiyama-based hierarchical layout** algorithm with four phases:

    0. **Graph construction** – directed edges from UML relationships
       (inheritance parent→child, composition whole→part, association by
       degree heuristic).
    1. **Cycle removal** – iterative DFS reverses back-edges while
       preferring high-priority edge directions.
    2. **Layer assignment** – longest-path via Kahn's topological sort;
       isolated nodes placed in the middle layer.
    3. **Crossing minimization** – barycenter heuristic with alternating
       sweeps; inheritance siblings grouped contiguously.
    4. **Coordinate assignment** – per-layer heights/widths → pixel
       positions, children centered under parents, layout centered on
       origin, snapped to grid, overlaps resolved.

    Inheritance parents are guaranteed to appear above their children
    (smaller Y).  Composition owners appear above/beside their parts.
    """
    classes: list[dict[str, Any]] = system_spec.get("classes", [])
    relationships: list[dict[str, Any]] = system_spec.get("relationships", [])
    if not classes:
        return system_spec

    n_classes = len(classes)
    canvas_bounds = _dynamic_canvas_bounds(n_classes)
    occupied = extract_occupied_rects(existing_model, "ClassDiagram")

    # --- Build lookup ---
    class_names: dict[str, dict[str, Any]] = {c.get("className", ""): c for c in classes}
    all_nodes = list(class_names.keys())

    # --- Compute element sizes ---
    sizes: dict[str, tuple[int, int]] = {}
    for c in classes:
        name = c.get("className", "")
        sizes[name] = estimate_class_size(c)

    # ================================================================
    # Phase 0: Graph Construction
    # ================================================================
    (successors, predecessors, parent_of, owner_of, adjacency, directed_edges) = _sugiyama_build_graph(
        class_names, relationships
    )

    # ================================================================
    # Phase 1: Cycle Removal
    # ================================================================
    _sugiyama_remove_cycles(all_nodes, successors, predecessors, directed_edges)

    # ================================================================
    # Phase 2: Layer Assignment
    # ================================================================
    node_layer = _sugiyama_assign_layers(all_nodes, successors, predecessors)

    # Build layers dict: layer_index -> [nodes]
    layers: dict[int, list[str]] = defaultdict(list)
    for node, li in node_layer.items():
        layers[li].append(node)
    # Sort each layer for determinism
    for li in layers:
        layers[li] = sorted(layers[li])

    # ================================================================
    # Phase 3: Crossing Minimization
    # ================================================================
    layers = _sugiyama_minimize_crossings(
        layers,
        successors,
        predecessors,
        parent_of,
        num_sweeps=8,
    )

    # ================================================================
    # Phase 4: Coordinate Assignment
    # ================================================================
    positions = _sugiyama_assign_coordinates(
        layers,
        sizes,
        parent_of,
        owner_of,
        default_size=(CLASS_WIDTH, CLASS_MIN_HEIGHT),
        successors=successors,
        predecessors=predecessors,
    )

    # --- Place elements, resolving overlaps with existing canvas elements ---
    for name, (px, py) in positions.items():
        spec = class_names.get(name)
        if not spec:
            continue
        w, h = sizes.get(name, (CLASS_WIDTH, CLASS_MIN_HEIGHT))
        x, y = _find_free_position(
            w,
            h,
            occupied,
            preferred_x=px,
            preferred_y=py,
            canvas_bounds=canvas_bounds,
        )
        spec["position"] = {"x": x, "y": y}
        occupied.append(Rect(x, y, w, h))

    # --- Compute relationship connection directions ---
    _compute_edge_directions(
        relationships,
        {
            name: (spec.get("position", {}), sizes.get(name, (CLASS_WIDTH, CLASS_MIN_HEIGHT)))
            for name, spec in class_names.items()
        },
    )

    return system_spec
