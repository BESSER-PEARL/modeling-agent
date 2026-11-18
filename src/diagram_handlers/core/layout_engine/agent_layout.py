"""Agent diagram layout: states and intents, in two bands."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .geometry import (
    AGENT_NODE_MIN_HEIGHT,
    AGENT_STATE_WIDTH,
    CANVAS_MAX_X,
    CANVAS_MAX_Y,
    CANVAS_MIN_X,
    CANVAS_MIN_Y,
    INITIAL_NODE_SIZE,
    Rect,
    _compute_edge_directions,
    _dynamic_canvas_bounds,
    _find_free_position,
    _snap,
    estimate_agent_element_size,
    extract_occupied_rects,
)
from .sugiyama import (
    _sugiyama_assign_coordinates,
    _sugiyama_assign_layers,
    _sugiyama_minimize_crossings,
    _sugiyama_remove_cycles,
)


def agent_intents_on_canvas(existing_model: dict[str, Any] | None) -> bool:
    """True when the existing agent model is in the old format that keeps
    intents as canvas elements (``model["elements"]``).

    The editor's new format stores intents (and all other agent components) in
    ``model["components"]`` without bounds, so the layout must not reserve
    canvas space for them.  An empty/new diagram is treated as new format; the
    old editor's converter still falls back to its own intent row when an
    intent arrives without a position.
    """
    if not isinstance(existing_model, dict):
        return False
    elements = existing_model.get("elements")
    if not isinstance(elements, dict):
        return False
    return any(isinstance(e, dict) and e.get("type") == "AgentIntent" for e in elements.values())


def layout_agent_single(
    spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign position to a single agent diagram element."""
    elem_type = spec.get("type", "state")
    if elem_type == "intent" and not agent_intents_on_canvas(existing_model):
        # New format: intents are components without canvas bounds.
        spec.pop("position", None)
        return spec
    width, height = estimate_agent_element_size(spec)
    occupied = extract_occupied_rects(existing_model, "AgentDiagram")
    # Intents go to the upper half, states to the lower half
    if elem_type == "intent":
        pref_y = _snap(CANVAS_MIN_Y + 60)
    elif elem_type == "initial":
        pref_y = _snap(CANVAS_MIN_Y + 40)
    else:
        pref_y = _snap((CANVAS_MIN_Y + CANVAS_MAX_Y) // 2)
    pref_x = _snap((CANVAS_MIN_X + CANVAS_MAX_X) // 2 - width // 2)
    x, y = _find_free_position(width, height, occupied, preferred_x=pref_x, preferred_y=pref_y)
    spec["position"] = {"x": x, "y": y}
    return spec


def layout_agent_system(
    system_spec: dict[str, Any],
    existing_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign positions to a complete agent diagram.

    Uses a **two-band hybrid layout** designed specifically for agent
    diagrams (cyclic state machines with a separate intent concept):

    **Band 1 (top)** -- Initial node (+ intents, but only for old-format
    models that keep intents on the canvas; in the new format intents are
    bound-less components and get no position).
    **Band 2 (bottom)** -- States laid out with Sugiyama on the
    state-to-state transition subgraph only.

    This avoids the problems of pure Sugiyama on cyclic agent graphs
    where intents get scattered among state layers.
    """
    states_list: list[dict[str, Any]] = system_spec.get("states", [])
    all_intents: list[dict[str, Any]] = system_spec.get("intents", [])
    if agent_intents_on_canvas(existing_model):
        intents_list = all_intents
    else:
        intents_list = []
        for intent in all_intents:
            if isinstance(intent, dict):
                intent.pop("position", None)
    initial_nodes: list[dict[str, Any]] = system_spec.get("initialNodes", [])
    agent_transitions: list[dict[str, Any]] = system_spec.get("transitions", [])
    has_initial = bool(system_spec.get("hasInitialNode", False))

    n_total = len(states_list) + len(intents_list) + len(initial_nodes)
    if has_initial:
        n_total += 1
    if n_total == 0:
        return system_spec

    canvas_bounds = _dynamic_canvas_bounds(n_total)
    occupied = extract_occupied_rects(existing_model, "AgentDiagram")

    # --- Build unified lookup: name -> spec dict for every element ---
    element_lookup: dict[str, dict[str, Any]] = {}
    for node in initial_nodes:
        name = node.get("name", node.get("stateName", ""))
        if name:
            element_lookup[name] = node
    for intent in intents_list:
        name = intent.get("intentName", intent.get("name", ""))
        if name:
            element_lookup[name] = intent
    for state in states_list:
        name = state.get("stateName", state.get("name", ""))
        if name:
            element_lookup[name] = state

    # If hasInitialNode is set and "initial" is referenced in transitions
    # but not in the element lookup, create a synthetic initial node.
    # Store it in system_spec so the position propagates to the response.
    if has_initial and "initial" not in element_lookup:
        if not isinstance(system_spec.get("initialNode"), dict):
            system_spec["initialNode"] = {}
        system_spec["initialNode"]["type"] = "initial"
        element_lookup["initial"] = system_spec["initialNode"]

    all_nodes = list(element_lookup.keys())
    if not all_nodes:
        return system_spec

    # --- Compute sizes for all elements ---
    sizes: dict[str, tuple[int, int]] = {}
    intent_name_set: set[str] = set()
    for intent in intents_list:
        iname = intent.get("intentName", intent.get("name", ""))
        if iname:
            intent_name_set.add(iname)

    for name, spec in element_lookup.items():
        etype = spec.get("type", "")
        if etype == "initial" or name == "initial":
            sizes[name] = (INITIAL_NODE_SIZE, INITIAL_NODE_SIZE)
        elif name in intent_name_set:
            sizes[name] = estimate_agent_element_size({"type": "intent", **spec})
        else:
            sizes[name] = estimate_agent_element_size({"type": "state", **spec})

    # --- Separate elements into bands ---
    initial_name: str | None = None
    if has_initial and "initial" in element_lookup:
        initial_name = "initial"

    intent_names_ordered: list[str] = []
    for intent in intents_list:
        iname = intent.get("intentName", intent.get("name", ""))
        if iname and iname in element_lookup:
            intent_names_ordered.append(iname)

    state_names: list[str] = []
    for state in states_list:
        sname = state.get("stateName", state.get("name", ""))
        if sname and sname in element_lookup:
            state_names.append(sname)

    # ================================================================
    # Band 1: Intent band — initial node + intents in a horizontal row
    # ================================================================
    intent_h_gap = 60
    band1_positions: dict[str, tuple[int, int]] = {}
    band1_max_h = 0

    # Place initial node at (0, 0) — it will be on its own row or
    # at the start of the first intent row if there are few intents.
    intent_v_gap = 50
    max_intents_per_row = 4
    cur_x = 0
    cur_y = 0
    row_max_h = 0
    col_in_row = 0

    if initial_name is not None:
        iw, ih = sizes[initial_name]
        band1_positions[initial_name] = (cur_x, cur_y)
        row_max_h = max(row_max_h, ih)
        cur_x += iw + intent_h_gap
        col_in_row += 1

    # Place intents in rows of max_intents_per_row
    for iname in intent_names_ordered:
        if col_in_row >= max_intents_per_row:
            # Wrap to next row
            cur_y += row_max_h + intent_v_gap
            cur_x = 0
            row_max_h = 0
            col_in_row = 0
        iw, ih = sizes[iname]
        band1_positions[iname] = (cur_x, cur_y)
        row_max_h = max(row_max_h, ih)
        cur_x += iw + intent_h_gap
        col_in_row += 1

    band1_max_h = cur_y + row_max_h

    # ================================================================
    # Band 2: State band — Sugiyama on state-to-state transitions only
    # ================================================================
    band2_v_gap = 80  # gap between intent band and state band

    # Find the initial state (target of the initial -> state transition)
    initial_state_name: str | None = None
    for t in agent_transitions:
        src = t.get("source", "")
        tgt = t.get("target", "")
        if src == "initial" and tgt in element_lookup and tgt not in intent_name_set:
            initial_state_name = tgt
            break

    band2_positions: dict[str, tuple[int, int]] = {}
    if state_names:
        # Build state-only subgraph (skip transitions involving "initial",
        # skip self-loops, skip intents)
        state_set = set(state_names)
        state_successors: dict[str, set[str]] = defaultdict(set)
        state_predecessors: dict[str, set[str]] = defaultdict(set)
        state_edges: list[tuple[str, str, int]] = []

        for t in agent_transitions:
            src = t.get("source", "")
            tgt = t.get("target", "")
            if src == tgt:
                continue  # skip self-loops
            if src == "initial" or tgt == "initial":
                continue  # skip initial transitions
            if src not in state_set or tgt not in state_set:
                continue  # skip edges involving intents
            state_successors[src].add(tgt)
            state_predecessors[tgt].add(src)
            state_edges.append((src, tgt, 1))

        # Run Sugiyama phases on the state subgraph
        _sugiyama_remove_cycles(
            state_names,
            state_successors,
            state_predecessors,
            state_edges,
        )

        state_layer = _sugiyama_assign_layers(
            state_names,
            state_successors,
            state_predecessors,
        )

        # If there is an initial state, force it to layer 0
        if initial_state_name and initial_state_name in state_layer:
            init_layer = state_layer[initial_state_name]
            if init_layer != 0:
                # Shift all layers so the initial state is at layer 0
                for sn in state_layer:
                    state_layer[sn] -= init_layer

        # Build layers dict
        state_layers: dict[int, list[str]] = defaultdict(list)
        for sname, li in state_layer.items():
            state_layers[li].append(sname)
        for li in state_layers:
            state_layers[li] = sorted(state_layers[li])

        # Crossing minimization
        state_layers = _sugiyama_minimize_crossings(
            state_layers,
            state_successors,
            state_predecessors,
            parent_of={},
            num_sweeps=8,
        )

        # Coordinate assignment
        default_state_size = (AGENT_STATE_WIDTH, AGENT_NODE_MIN_HEIGHT)
        band2_positions = _sugiyama_assign_coordinates(
            state_layers,
            sizes,
            parent_of={},
            owner_of={},
            default_size=default_state_size,
            successors=state_successors,
            predecessors=state_predecessors,
        )

        # Resolve within-layer overlaps caused by swap optimization or
        # centering.  Push overlapping nodes apart horizontally.
        min_gap = 60
        for li in sorted(state_layers.keys()):
            layer_nodes = [n for n in state_layers[li] if n in band2_positions]
            if len(layer_nodes) < 2:
                continue
            # Sort by x position
            layer_nodes.sort(key=lambda n: band2_positions[n][0])
            for idx in range(1, len(layer_nodes)):
                prev = layer_nodes[idx - 1]
                curr = layer_nodes[idx]
                prev_x, prev_y = band2_positions[prev]
                curr_x, curr_y = band2_positions[curr]
                prev_w = sizes.get(prev, default_state_size)[0]
                needed_x = prev_x + prev_w + min_gap
                if curr_x < needed_x:
                    band2_positions[curr] = (needed_x, curr_y)

    # ================================================================
    # Combine bands: place band 2 below band 1 with absolute offsets
    # ================================================================
    all_positions: dict[str, tuple[int, int]] = {}

    # Band 1 is already positioned starting at y=0.
    all_positions.update(band1_positions)

    # Band 2: normalize to start at y = band1_max_h + band2_v_gap
    if band2_positions:
        b2_min_x = min(x for x, _ in band2_positions.values())
        b2_min_y = min(y for _, y in band2_positions.values())
        state_y_start = band1_max_h + band2_v_gap
        for sname in band2_positions:
            sx, sy = band2_positions[sname]
            # Shift so band 2 top-left starts at (0, state_y_start)
            all_positions[sname] = (sx - b2_min_x, sy - b2_min_y + state_y_start)

    # Center horizontally only — preserve vertical band separation.
    # Vertical centering would pull states up into the intent band.
    if all_positions:
        pos_names = list(all_positions.keys())
        ds = (AGENT_STATE_WIDTH, AGENT_NODE_MIN_HEIGHT)
        all_xs = [all_positions[n][0] for n in pos_names]
        all_ws = [sizes.get(n, ds)[0] for n in pos_names]

        min_x = min(all_xs)
        max_x = max(all_xs[i] + all_ws[i] for i in range(len(all_xs)))
        cx = (min_x + max_x) // 2

        for name in pos_names:
            ox, oy = all_positions[name]
            all_positions[name] = (_snap(ox - cx), _snap(oy))

    # --- Place elements ---
    # Use computed positions directly (they're already non-overlapping).
    # Only fall back to _find_free_position if there are pre-existing
    # canvas elements that might collide.
    default_size = (AGENT_STATE_WIDTH, AGENT_NODE_MIN_HEIGHT)
    has_preexisting = len(occupied) > 0
    for name, (px, py) in all_positions.items():
        spec = element_lookup.get(name)
        if not spec:
            continue
        w, h = sizes.get(name, default_size)
        if has_preexisting:
            x, y = _find_free_position(
                w,
                h,
                occupied,
                preferred_x=px,
                preferred_y=py,
                canvas_bounds=canvas_bounds,
            )
        else:
            x, y = px, py
        spec["position"] = {"x": x, "y": y}
        occupied.append(Rect(x, y, w, h))

    # --- Compute transition directions ---
    _compute_edge_directions(
        agent_transitions,
        {name: (spec.get("position", {}), sizes.get(name, default_size)) for name, spec in element_lookup.items()},
    )

    return system_spec
