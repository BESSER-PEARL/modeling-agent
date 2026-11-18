"""Object diagram layout, and User Profile diagrams (laid out as object diagrams)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .geometry import (
    CANVAS_MAX_X,
    CANVAS_MAX_Y,
    CANVAS_MIN_X,
    CANVAS_MIN_Y,
    OBJECT_MIN_HEIGHT,
    OBJECT_WIDTH,
    Rect,
    _compute_edge_directions,
    _deduplicate_layout_names,
    _dynamic_canvas_bounds,
    _find_free_position,
    _snap,
    estimate_object_size,
    extract_occupied_rects,
)
from .sugiyama import (
    _sugiyama_assign_coordinates,
    _sugiyama_assign_layers,
    _sugiyama_minimize_crossings,
    _sugiyama_remove_cycles,
)


def layout_object_single(
    spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign position to a single object element."""
    width, height = estimate_object_size(spec)
    occupied = extract_occupied_rects(existing_model, "ObjectDiagram")
    center_x = _snap((CANVAS_MIN_X + CANVAS_MAX_X) // 2 - width // 2)
    center_y = _snap((CANVAS_MIN_Y + CANVAS_MAX_Y) // 2 - height // 2)
    x, y = _find_free_position(width, height, occupied, preferred_x=center_x, preferred_y=center_y)
    spec["position"] = {"x": x, "y": y}
    return spec


def layout_object_system(
    system_spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign positions to all objects in a complete object diagram.

    Uses a **Sugiyama-based hierarchical layout** algorithm with four phases:

    0. **Graph construction** – directed edges from object links
       (higher-degree node above lower-degree node, like associations
       in class diagrams).
    1. **Cycle removal** – iterative DFS reverses back-edges.
    2. **Layer assignment** – longest-path via Kahn's topological sort;
       isolated nodes placed in the middle layer.
    3. **Crossing minimization** – barycenter heuristic with alternating
       sweeps.
    4. **Coordinate assignment** – per-layer heights/widths to pixel
       positions, layout centered on origin, snapped to grid, overlaps
       resolved.
    """
    objects: list[dict[str, Any]] = system_spec.get("objects", [])
    if not objects:
        return system_spec

    # Make duplicate object names unique so none get dropped from the
    # name-keyed lookups below.
    _deduplicate_layout_names(objects, "objectName")

    links: list[dict[str, Any]] = system_spec.get("links", [])
    n_objects = len(objects)
    canvas_bounds = _dynamic_canvas_bounds(n_objects)
    occupied = extract_occupied_rects(existing_model, "ObjectDiagram")

    # --- Build lookup ---
    obj_names: dict[str, dict[str, Any]] = {o.get("objectName", ""): o for o in objects}
    all_nodes = list(obj_names.keys())

    # --- Compute element sizes ---
    sizes: dict[str, tuple[int, int]] = {}
    for obj in objects:
        name = obj.get("objectName", "")
        sizes[name] = estimate_object_size(obj)

    # ================================================================
    # Phase 0: Graph Construction (manual — all links are associations)
    # ================================================================
    successors: dict[str, set[str]] = defaultdict(set)
    predecessors: dict[str, set[str]] = defaultdict(set)
    adjacency: dict[str, set[str]] = {name: set() for name in obj_names}
    directed_edges: list[tuple[str, str, int]] = []

    # Compute degree for heuristic direction (higher-degree node on top)
    degree: dict[str, int] = defaultdict(int)
    for link in links:
        src = link.get("source", "")
        tgt = link.get("target", "")
        if src in obj_names and tgt in obj_names:
            degree[src] += 1
            degree[tgt] += 1

    for link in links:
        src = link.get("source", "")
        tgt = link.get("target", "")
        if src not in obj_names or tgt not in obj_names:
            continue
        if src == tgt:
            continue

        adjacency[src].add(tgt)
        adjacency[tgt].add(src)

        # Higher-degree node above lower-degree node (priority 2 = association)
        if degree[src] >= degree[tgt]:
            successors[src].add(tgt)
            predecessors[tgt].add(src)
            directed_edges.append((src, tgt, 2))
        else:
            successors[tgt].add(src)
            predecessors[src].add(tgt)
            directed_edges.append((tgt, src, 2))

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
    # Object diagrams have no inheritance, so parent_of is empty
    parent_of: dict[str, str] = {}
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
    # Object diagrams have no inheritance or composition, so both
    # parent_of and owner_of are empty dicts.
    owner_of: dict[str, str] = {}
    positions = _sugiyama_assign_coordinates(
        layers,
        sizes,
        parent_of,
        owner_of,
        default_size=(OBJECT_WIDTH, OBJECT_MIN_HEIGHT),
        successors=successors,
        predecessors=predecessors,
    )

    # --- Place elements, resolving overlaps with existing canvas elements ---
    for name, (px, py) in positions.items():
        spec = obj_names.get(name)
        if not spec:
            continue
        w, h = sizes.get(name, (OBJECT_WIDTH, OBJECT_MIN_HEIGHT))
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

    # --- Compute link directions ---
    _compute_edge_directions(
        links,
        {
            name: (spec.get("position", {}), sizes.get(name, (OBJECT_WIDTH, OBJECT_MIN_HEIGHT)))
            for name, spec in obj_names.items()
        },
    )

    return system_spec


# ---------------------------------------------------------------------------
# User Profile layout — profiles behave like objects (boxes + links).
# We alias ``profileName`` -> ``objectName`` and reuse the object layout so
# positions and edge directions are computed by the existing Sugiyama code.
# ---------------------------------------------------------------------------


def layout_user_single(
    spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign position to a single user-profile box."""
    width, height = estimate_object_size(spec)
    occupied = extract_occupied_rects(existing_model, "UserDiagram")
    center_x = _snap((CANVAS_MIN_X + CANVAS_MAX_X) // 2 - width // 2)
    center_y = _snap((CANVAS_MIN_Y + CANVAS_MAX_Y) // 2 - height // 2)
    x, y = _find_free_position(width, height, occupied, preferred_x=center_x, preferred_y=center_y)
    spec["position"] = {"x": x, "y": y}
    return spec


def layout_user_system(
    system_spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign positions to a complete user-profile model.

    Reuses :func:`layout_object_system` by aliasing each profile's
    ``profileName`` to ``objectName`` (the object layout reads that key and
    sets ``position`` on the same dicts).  The temporary alias is removed
    afterwards.  Existing-canvas collision uses ``UserModelName`` boxes.
    """
    profiles = system_spec.get("profiles", [])
    if not profiles:
        return system_spec
    links = system_spec.get("links", [])

    for profile in profiles:
        profile["objectName"] = profile.get("profileName") or profile.get("className", "")

    object_view = {"objects": profiles, "links": links}
    # extract_occupied_rects keys off diagram type; object layout uses
    # "ObjectDiagram" internally, which still picks up UserModelName boxes
    # (owner == null) from an existing user-profile model.
    layout_object_system(object_view, existing_model)

    for profile in profiles:
        profile.pop("objectName", None)

    return system_spec
