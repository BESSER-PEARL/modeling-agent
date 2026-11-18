"""State machine layout: one state, or a whole machine with Sugiyama."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .geometry import (
    CANVAS_MAX_X,
    CANVAS_MAX_Y,
    CANVAS_MIN_X,
    CANVAS_MIN_Y,
    STATE_MIN_HEIGHT,
    STATE_WIDTH,
    Rect,
    _compute_edge_directions,
    _deduplicate_layout_names,
    _dynamic_canvas_bounds,
    _find_free_position,
    _snap,
    estimate_state_size,
    extract_occupied_rects,
)
from .sugiyama import (
    _sugiyama_assign_coordinates,
    _sugiyama_assign_layers,
    _sugiyama_minimize_crossings,
    _sugiyama_remove_cycles,
)


def layout_state_single(
    spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign position to a single state element."""
    width, height = estimate_state_size(spec)
    occupied = extract_occupied_rects(existing_model, "StateMachineDiagram")
    center_x = _snap((CANVAS_MIN_X + CANVAS_MAX_X) // 2 - width // 2)
    center_y = _snap((CANVAS_MIN_Y + CANVAS_MAX_Y) // 2 - height // 2)
    x, y = _find_free_position(width, height, occupied, preferred_x=center_x, preferred_y=center_y)
    spec["position"] = {"x": x, "y": y}
    return spec


def layout_state_system(
    system_spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign positions to a complete state machine using Sugiyama hierarchical layout.

    Uses the same four-phase Sugiyama algorithm as ``layout_class_system``,
    adapted for state-machine semantics:

    0. **Graph construction** -- directed edges follow transition direction
       (source -> target).  Built manually from transitions (no UML
       relationship heuristics needed).
    1. **Cycle removal** -- iterative DFS reverses back-edges.
    2. **Layer assignment** -- longest-path via Kahn's topological sort.
       Initial states are forced to layer 0; final states are forced to
       the maximum layer so the diagram flows top-to-bottom.
    3. **Crossing minimization** -- barycenter heuristic with alternating
       sweeps.
    4. **Coordinate assignment** -- per-layer heights/widths to pixel
       positions, layout centered on origin, snapped to grid, overlaps
       resolved against existing canvas elements.
    """
    states: list[dict[str, Any]] = system_spec.get("states", [])
    if not states:
        return system_spec

    # Make duplicate state names unique so none get dropped from the
    # name-keyed lookups below.
    _deduplicate_layout_names(states, "stateName")

    transitions: list[dict[str, Any]] = system_spec.get("transitions", [])
    n_states = len(states)
    canvas_bounds = _dynamic_canvas_bounds(n_states)

    occupied = extract_occupied_rects(existing_model, "StateMachineDiagram")

    # --- Build state lookup ---
    state_names: dict[str, dict[str, Any]] = {s.get("stateName", ""): s for s in states}
    all_nodes = list(state_names.keys())

    # --- Categorize states ---
    initial_states: list[str] = []
    final_states: list[str] = []
    for s in states:
        name = s.get("stateName", "")
        stype = s.get("stateType", "regular")
        if stype == "initial":
            initial_states.append(name)
        elif stype == "final":
            final_states.append(name)

    # --- Compute element sizes ---
    sizes: dict[str, tuple[int, int]] = {}
    for s in states:
        name = s.get("stateName", "")
        sizes[name] = estimate_state_size(s)

    # ================================================================
    # Phase 0: Graph Construction (from transitions)
    # ================================================================
    successors: dict[str, set[str]] = defaultdict(set)
    predecessors: dict[str, set[str]] = defaultdict(set)
    directed_edges: list[tuple[str, str, int]] = []

    for t in transitions:
        src = t.get("source", "")
        tgt = t.get("target", "")
        if src in state_names and tgt in state_names and src != tgt:
            successors[src].add(tgt)
            predecessors[tgt].add(src)
            directed_edges.append((src, tgt, 0))

    # ================================================================
    # Phase 1: Cycle Removal
    # ================================================================
    _sugiyama_remove_cycles(all_nodes, successors, predecessors, directed_edges)

    # ================================================================
    # Phase 2: Layer Assignment
    # ================================================================
    node_layer = _sugiyama_assign_layers(all_nodes, successors, predecessors)

    # Force initial states to layer 0
    for name in initial_states:
        if name in node_layer:
            node_layer[name] = 0

    # Force final states to the maximum layer
    if final_states:
        # Ensure final states are at least one layer below everything else
        non_final_max = max(
            (layer for n, layer in node_layer.items() if n not in final_states),
            default=0,
        )
        final_layer = max(max(node_layer.values()) if node_layer else 0, non_final_max + 1)
        for name in final_states:
            if name in node_layer:
                node_layer[name] = final_layer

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
    # parent_of is empty for state machines (no inheritance hierarchy)
    layers = _sugiyama_minimize_crossings(
        layers,
        successors,
        predecessors,
        parent_of={},
        num_sweeps=8,
    )

    # ================================================================
    # Phase 4: Coordinate Assignment
    # ================================================================
    # parent_of and owner_of are empty for state machines
    positions = _sugiyama_assign_coordinates(
        layers,
        sizes,
        parent_of={},
        owner_of={},
        default_size=(STATE_WIDTH, STATE_MIN_HEIGHT),
        successors=successors,
        predecessors=predecessors,
    )

    # --- Place elements, resolving overlaps with existing canvas elements ---
    for name, (px, py) in positions.items():
        spec = state_names.get(name)
        if not spec:
            continue
        w, h = sizes.get(name, (STATE_WIDTH, STATE_MIN_HEIGHT))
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

    # --- Compute transition directions ---
    _compute_edge_directions(
        transitions,
        {
            name: (spec.get("position", {}), sizes.get(name, (STATE_WIDTH, STATE_MIN_HEIGHT)))
            for name, spec in state_names.items()
        },
    )

    return system_spec
