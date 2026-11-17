"""The four Sugiyama phases (graph, cycle removal, layering, crossing
minimization, coordinates) the class, object, state and agent layouts run."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from .geometry import (
    _snap,
)

# ---------------------------------------------------------------------------
# Sugiyama hierarchical layout helpers (used by layout_class_system)
# ---------------------------------------------------------------------------


def _sugiyama_build_graph(
    class_names: dict[str, dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> tuple[
    dict[str, set[str]],   # successors
    dict[str, set[str]],   # predecessors
    dict[str, str],        # parent_of  (child -> parent for inheritance)
    dict[str, str],        # owner_of   (part -> whole for composition)
    dict[str, set[str]],   # adjacency  (undirected)
    list[tuple[str, str, int]],  # directed edges with priority
]:
    """Phase 0 – Build a directed graph from UML relationships.

    Returns successors, predecessors, parent_of, owner_of, undirected
    adjacency, and a list of directed edges (src, tgt, priority) where
    lower priority numbers mean the edge direction is more important
    to preserve (inheritance=0, composition=1, other=2).
    """
    successors: dict[str, set[str]] = defaultdict(set)
    predecessors: dict[str, set[str]] = defaultdict(set)
    parent_of: dict[str, str] = {}
    owner_of: dict[str, str] = {}
    adjacency: dict[str, set[str]] = {name: set() for name in class_names}
    directed_edges: list[tuple[str, str, int]] = []

    # Compute degree for heuristic direction of association edges
    degree: dict[str, int] = defaultdict(int)
    for rel in relationships:
        src = rel.get("source", "")
        tgt = rel.get("target", "")
        if src in class_names and tgt in class_names:
            degree[src] += 1
            degree[tgt] += 1

    for rel in relationships:
        src = rel.get("source", "")
        tgt = rel.get("target", "")
        rtype = (rel.get("type") or "").lower()
        if src not in class_names or tgt not in class_names:
            continue
        if src == tgt:
            continue

        adjacency[src].add(tgt)
        adjacency[tgt].add(src)

        if rtype in ("inheritance", "generalization"):
            # source = child, target = parent  => edge: parent -> child
            parent_of[src] = tgt
            successors[tgt].add(src)
            predecessors[src].add(tgt)
            directed_edges.append((tgt, src, 0))
        elif rtype in ("composition", "aggregation"):
            # source = part, target = whole (the diamond end, as in the
            # editor and BUML; BESSER-PEARL/BESSER#746) => edge: whole -> part
            owner_of[src] = tgt
            successors[tgt].add(src)
            predecessors[src].add(tgt)
            directed_edges.append((tgt, src, 1))
        else:
            # Association / other: higher-degree node above lower-degree node
            if degree[src] >= degree[tgt]:
                successors[src].add(tgt)
                predecessors[tgt].add(src)
                directed_edges.append((src, tgt, 2))
            else:
                successors[tgt].add(src)
                predecessors[src].add(tgt)
                directed_edges.append((tgt, src, 2))

    return successors, predecessors, parent_of, owner_of, adjacency, directed_edges


def _sugiyama_remove_cycles(
    nodes: list[str],
    successors: dict[str, set[str]],
    predecessors: dict[str, set[str]],
    directed_edges: list[tuple[str, str, int]],
) -> None:
    """Phase 1 – Remove cycles via iterative DFS, reversing back-edges.

    High-priority edges (inheritance/composition) are preferred to keep
    in their original direction.  Mutates *successors* and *predecessors*
    in place.
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {n: WHITE for n in nodes}
    back_edges: list[tuple[str, str]] = []

    # Sort starting nodes: prefer nodes with no predecessors (roots)
    start_order = sorted(nodes, key=lambda n: (len(predecessors.get(n, set())), n))

    for start in start_order:
        if color[start] != WHITE:
            continue
        # Iterative DFS using explicit stack of (node, iterator)
        stack: list[tuple[str, list[str], int]] = []
        color[start] = GRAY
        neighbors = sorted(successors.get(start, set()))
        stack.append((start, neighbors, 0))

        while stack:
            node, nbrs, idx = stack[-1]
            if idx < len(nbrs):
                stack[-1] = (node, nbrs, idx + 1)
                nxt = nbrs[idx]
                if color.get(nxt, WHITE) == GRAY:
                    # Back edge found
                    back_edges.append((node, nxt))
                elif color.get(nxt, WHITE) == WHITE:
                    color[nxt] = GRAY
                    nxt_nbrs = sorted(successors.get(nxt, set()))
                    stack.append((nxt, nxt_nbrs, 0))
            else:
                color[node] = BLACK
                stack.pop()

    # Reverse back edges (remove cycle)
    for u, v in back_edges:
        if v in successors.get(u, set()):
            successors[u].discard(v)
            predecessors[v].discard(u)
            successors[v].add(u)
            predecessors[u].add(v)


def _sugiyama_assign_layers(
    nodes: list[str],
    successors: dict[str, set[str]],
    predecessors: dict[str, set[str]],
) -> dict[str, int]:
    """Phase 2 – Assign layers using longest-path + Kahn's topological sort.

    Sources (no predecessors) get layer 0.  Each node's layer is
    max(predecessor layers) + 1.  Isolated nodes go to the middle layer.
    """
    # Kahn's algorithm for topological sort
    in_degree: dict[str, int] = {n: 0 for n in nodes}
    for n in nodes:
        for s in successors.get(n, set()):
            if s in in_degree:
                in_degree[s] += 1

    queue: deque = deque()
    for n in sorted(nodes):  # sorted for determinism
        if in_degree[n] == 0:
            queue.append(n)

    topo_order: list[str] = []
    layer: dict[str, int] = {}

    while queue:
        n = queue.popleft()
        topo_order.append(n)
        # Layer = max of predecessor layers + 1, or 0 if no predecessors
        pred_layers = [layer[p] for p in predecessors.get(n, set())
                       if p in layer]
        layer[n] = (max(pred_layers) + 1) if pred_layers else 0

        for s in sorted(successors.get(n, set())):
            if s in in_degree:
                in_degree[s] -= 1
                if in_degree[s] == 0:
                    queue.append(s)

    # Handle nodes not reached by topo sort (remaining cycles, shouldn't happen
    # after cycle removal but just in case)
    for n in nodes:
        if n not in layer:
            layer[n] = 0

    # Compact layers: pull nodes up to min_allowed = max(pred layers) + 1
    for n in topo_order:
        if n not in layer:
            continue
        pred_layers = [layer[p] for p in predecessors.get(n, set())
                       if p in layer]
        min_allowed = (max(pred_layers) + 1) if pred_layers else 0
        layer[n] = min_allowed

    # Isolated nodes (no edges at all) go to the middle layer
    max_layer = max(layer.values()) if layer else 0
    mid_layer = max_layer // 2
    for n in nodes:
        has_edges = bool(successors.get(n, set())) or bool(predecessors.get(n, set()))
        if not has_edges:
            layer[n] = mid_layer

    # --- Layer balancing: split overly wide layers ---
    # If a layer has more than max_per_layer nodes AND some can be pushed
    # down without violating constraints, redistribute to reduce width.
    import math as _math
    max_per_layer = max(3, int(_math.ceil(_math.sqrt(len(nodes)))))

    # Build layers dict temporarily
    _layers_tmp: dict[int, list[str]] = defaultdict(list)
    for n, li in layer.items():
        _layers_tmp[li].append(n)

    changed = True
    iterations = 0
    while changed and iterations < 10:
        changed = False
        iterations += 1
        for li in sorted(_layers_tmp.keys()):
            if len(_layers_tmp[li]) <= max_per_layer:
                continue
            # Try to push some nodes down to a new sub-layer
            # Candidates: nodes that have NO successors in layer li+1
            # that depend on them being in layer li
            movable = []
            for n in _layers_tmp[li]:
                # Can move n to li+1 if none of its successors are in li+1
                # AND all its predecessors are in layers < li+1
                succs_in_next = [s for s in successors.get(n, set())
                                 if layer.get(s) == li + 1]
                # Don't move nodes that have inheritance children expecting
                # them to stay in this layer
                if not succs_in_next:
                    movable.append(n)
            if not movable:
                continue
            # Move excess nodes (prefer those with fewer predecessors in this layer)
            n_to_move = len(_layers_tmp[li]) - max_per_layer
            movable.sort(key=lambda n: (
                len([p for p in predecessors.get(n, set()) if layer.get(p, -1) == li]),
                n
            ))
            moved = movable[:n_to_move]
            if not moved:
                continue
            # Shift all layers >= li+1 down by 1 to make room
            for n2 in list(layer.keys()):
                if layer[n2] > li:
                    layer[n2] += 1
            # Rebuild temp layers
            for m in moved:
                layer[m] = li + 1
            _layers_tmp = defaultdict(list)
            for n2, l2 in layer.items():
                _layers_tmp[l2].append(n2)
            changed = True
            break

    return layer


def _sugiyama_minimize_crossings(
    layers: dict[int, list[str]],
    successors: dict[str, set[str]],
    predecessors: dict[str, set[str]],
    parent_of: dict[str, str],
    num_sweeps: int = 4,
) -> dict[int, list[str]]:
    """Phase 3 – Barycenter crossing minimization with sibling grouping.

    Performs *num_sweeps* alternating top-down / bottom-up sweeps.
    After sweeps, groups inheritance siblings contiguously and centers
    them under their parent.
    """
    if not layers:
        return layers

    layer_indices = sorted(layers.keys())

    # Build position lookup
    def _pos_map(layers_dict: dict[int, list[str]]) -> dict[str, int]:
        pm: dict[str, int] = {}
        for _li, nodes_in_layer in layers_dict.items():
            for idx, nd in enumerate(nodes_in_layer):
                pm[nd] = idx
        return pm

    for sweep in range(num_sweeps):
        if sweep % 2 == 0:
            # Top-down sweep
            for li_idx in range(1, len(layer_indices)):
                li = layer_indices[li_idx]
                prev_li = layer_indices[li_idx - 1]
                pos = _pos_map(layers)
                barycenters: dict[str, float] = {}
                for node in layers[li]:
                    # Neighbors in the previous (upper) layer
                    upper_neighbors = [
                        p for p in predecessors.get(node, set())
                        if p in pos and p in set(layers.get(prev_li, []))
                    ]
                    if upper_neighbors:
                        barycenters[node] = sum(pos[p] for p in upper_neighbors) / len(upper_neighbors)
                    else:
                        barycenters[node] = float(pos.get(node, 0))
                layers[li] = sorted(layers[li], key=lambda nd: barycenters.get(nd, 0.0))
        else:
            # Bottom-up sweep
            for li_idx in range(len(layer_indices) - 2, -1, -1):
                li = layer_indices[li_idx]
                next_li = layer_indices[li_idx + 1]
                pos = _pos_map(layers)
                barycenters: dict[str, float] = {}
                for node in layers[li]:
                    lower_neighbors = [
                        s for s in successors.get(node, set())
                        if s in pos and s in set(layers.get(next_li, []))
                    ]
                    if lower_neighbors:
                        barycenters[node] = sum(pos[s] for s in lower_neighbors) / len(lower_neighbors)
                    else:
                        barycenters[node] = float(pos.get(node, 0))
                layers[li] = sorted(layers[li], key=lambda nd: barycenters.get(nd, 0.0))

    # Group inheritance siblings contiguously under their parent
    # Build parent -> children mapping per layer
    children_of: dict[str, list[str]] = defaultdict(list)
    for child, parent in parent_of.items():
        children_of[parent].append(child)

    for li in layer_indices:
        current = layers[li]
        # Find siblings in this layer
        sibling_groups: dict[str, list[str]] = defaultdict(list)
        for node in current:
            p = parent_of.get(node)
            if p and p in children_of:
                sibling_groups[p].append(node)

        if not sibling_groups:
            continue

        # For each parent, ensure its children appear contiguously
        pos = _pos_map(layers)
        for parent, children in sibling_groups.items():
            if len(children) < 2:
                continue
            # Find the parent's position in its layer to compute ideal center
            parent_pos = pos.get(parent, 0)
            # Remove children from current layer, reinsert contiguously
            others = [n for n in current if n not in children]
            # Determine insertion point: closest to parent_pos
            best_insert = 0
            if others:
                # Insert near the position that centers children under parent
                for i in range(len(others) + 1):
                    best_insert = i
                    # Heuristic: insert where avg position would be closest to parent_pos
                    if i < len(others) and pos.get(others[i], 0) > parent_pos:
                        break
            # Sort children deterministically
            children_sorted = sorted(children, key=lambda c: pos.get(c, 0))
            new_layer = others[:best_insert] + children_sorted + others[best_insert:]
            layers[li] = new_layer

    return layers


def _sugiyama_assign_coordinates(
    layers: dict[int, list[str]],
    sizes: dict[str, tuple[int, int]],
    parent_of: dict[str, str],
    owner_of: dict[str, str],
    default_size: tuple[int, int],
    successors: dict[str, set[str]] | None = None,
    predecessors: dict[str, set[str]] | None = None,
) -> dict[str, tuple[int, int]]:
    """Phase 4 – Convert layer assignments to pixel coordinates.

    Y is computed from cumulative layer heights + v_gap (50px).
    X is sequential within each layer with h_gap (60px), then each
    layer is centered.  Inheritance children are shifted to center
    under their parent.  The entire layout is centered on origin (0, 0).
    All coordinates are snapped to the grid.
    """
    if successors is None:
        successors = {}
    if predecessors is None:
        predecessors = {}
    if not layers:
        return {}

    h_gap = 60
    v_gap = 50

    layer_indices = sorted(layers.keys())

    # Compute per-layer max height and cumulative Y offsets
    layer_heights: dict[int, int] = {}
    for li in layer_indices:
        max_h = 0
        for node in layers[li]:
            _, h = sizes.get(node, default_size)
            max_h = max(max_h, h)
        layer_heights[li] = max_h

    # Y offset for each layer (cumulative)
    layer_y: dict[int, int] = {}
    cum_y = 0
    for li in layer_indices:
        layer_y[li] = cum_y
        cum_y += layer_heights[li] + v_gap

    # Compute per-node X positions within each layer, then center the layer
    positions: dict[str, tuple[int, int]] = {}
    layer_widths: dict[int, int] = {}

    for li in layer_indices:
        nodes = layers[li]
        if not nodes:
            continue
        # Use smaller gap for wider layers
        layer_h_gap = h_gap if len(nodes) <= 3 else max(30, h_gap - (len(nodes) - 3) * 8)
        # Sequential X placement
        x_positions: list[int] = []
        cur_x = 0
        for node in nodes:
            w, _ = sizes.get(node, default_size)
            x_positions.append(cur_x)
            cur_x += w + layer_h_gap
        # Total layer width
        last_node = nodes[-1]
        last_w, _ = sizes.get(last_node, default_size)
        total_layer_width = x_positions[-1] + last_w if x_positions else 0
        layer_widths[li] = total_layer_width

        # Store raw x positions (before centering)
        for idx, node in enumerate(nodes):
            _, h = sizes.get(node, default_size)
            # Center vertically within the layer row
            y_offset = (layer_heights[li] - h) // 2
            positions[node] = (x_positions[idx], layer_y[li] + y_offset)

    # Center each layer horizontally: shift so each layer is centered at x=0
    max_width = max(layer_widths.values()) if layer_widths else 0
    for li in layer_indices:
        lw = layer_widths.get(li, 0)
        offset = (max_width - lw) // 2
        for node in layers[li]:
            old_x, old_y = positions[node]
            positions[node] = (old_x + offset, old_y)

    # Post-adjustment: shift inheritance children to center under parent
    children_of: dict[str, list[str]] = defaultdict(list)
    for child, parent in parent_of.items():
        if child in positions and parent in positions:
            children_of[parent].append(child)

    for parent, children in children_of.items():
        if not children:
            continue
        parent_x, _ = positions[parent]
        parent_w, _ = sizes.get(parent, default_size)
        parent_center = parent_x + parent_w // 2

        # Compute children span center
        child_xs = [positions[c][0] for c in children]
        child_ws = [sizes.get(c, default_size)[0] for c in children]
        children_min_x = min(child_xs)
        children_max_x = max(child_xs[i] + child_ws[i] for i in range(len(children)))
        children_center = (children_min_x + children_max_x) // 2

        shift = parent_center - children_center
        if abs(shift) > 5:  # Only shift if meaningful
            # Check that shifting won't cause overlap with other nodes in the same layer
            # Get the layer for the children
            child_layer = None
            for li, nodes in layers.items():
                if children[0] in nodes:
                    child_layer = li
                    break
            if child_layer is not None:
                layer_nodes = layers[child_layer]
                child_set = set(children)
                # Check boundaries: find non-child neighbors
                can_shift = True
                for c in children:
                    new_cx = positions[c][0] + shift
                    cw, _ = sizes.get(c, default_size)
                    for other in layer_nodes:
                        if other in child_set:
                            continue
                        other_x, _ = positions[other]
                        other_w, _ = sizes.get(other, default_size)
                        # Check overlap
                        if new_cx < other_x + other_w + h_gap and new_cx + cw + h_gap > other_x:
                            can_shift = False
                            break
                    if not can_shift:
                        break
                if can_shift:
                    for c in children:
                        old_x, old_y = positions[c]
                        positions[c] = (old_x + shift, old_y)

    # Similarly shift composition parts near their owner
    parts_of: dict[str, list[str]] = defaultdict(list)
    for part, whole in owner_of.items():
        if part in positions and whole in positions:
            parts_of[whole].append(part)

    for whole, parts in parts_of.items():
        if not parts:
            continue
        whole_x, _ = positions[whole]
        whole_w, _ = sizes.get(whole, default_size)
        whole_center = whole_x + whole_w // 2

        part_xs = [positions[p][0] for p in parts]
        part_ws = [sizes.get(p, default_size)[0] for p in parts]
        parts_min_x = min(part_xs)
        parts_max_x = max(part_xs[i] + part_ws[i] for i in range(len(parts)))
        parts_center = (parts_min_x + parts_max_x) // 2

        shift = whole_center - parts_center
        if abs(shift) > 5:
            # Similar overlap check
            part_layer = None
            for li, nodes in layers.items():
                if parts[0] in nodes:
                    part_layer = li
                    break
            if part_layer is not None:
                layer_nodes = layers[part_layer]
                part_set = set(parts)
                can_shift = True
                for p in parts:
                    new_px = positions[p][0] + shift
                    pw, _ = sizes.get(p, default_size)
                    for other in layer_nodes:
                        if other in part_set:
                            continue
                        other_x, _ = positions[other]
                        other_w, _ = sizes.get(other, default_size)
                        if new_px < other_x + other_w + h_gap and new_px + pw + h_gap > other_x:
                            can_shift = False
                            break
                    if not can_shift:
                        break
                if can_shift:
                    for p in parts:
                        old_x, old_y = positions[p]
                        positions[p] = (old_x + shift, old_y)

    # --- Post-processing: swap nodes within layers to reduce long edges ---
    # Build adjacency from successors/predecessors for edge-distance check
    import math as _math
    all_edges: list[tuple[str, str]] = []
    all_adj: dict[str, set[str]] = defaultdict(set)
    for n in positions:
        for s in successors.get(n, set()):
            if s in positions:
                all_edges.append((n, s))
                all_adj[n].add(s)
                all_adj[s].add(n)
        for p in predecessors.get(n, set()):
            if p in positions:
                all_adj[n].add(p)

    def _edge_dist(a: str, b: str) -> float:
        ax, ay = positions[a]
        aw, ah = sizes.get(a, default_size)
        bx, by = positions[b]
        bw, bh = sizes.get(b, default_size)
        return _math.sqrt((ax + aw/2 - bx - bw/2)**2 + (ay + ah/2 - by - bh/2)**2)

    def _total_edge_cost() -> float:
        return sum(_edge_dist(a, b) for a, b in all_edges)

    # Try swapping pairs within the same layer to reduce total edge cost
    for _iteration in range(3):
        improved = False
        for li in layer_indices:
            nodes = layers[li]
            if len(nodes) < 2:
                continue
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    a, b = nodes[i], nodes[j]
                    # Only consider swapping if at least one has a long edge
                    a_max = max((_edge_dist(a, nb) for nb in all_adj.get(a, set()) if nb in positions), default=0)
                    b_max = max((_edge_dist(b, nb) for nb in all_adj.get(b, set()) if nb in positions), default=0)
                    if a_max < 350 and b_max < 350:
                        continue
                    # Swap positions
                    old_a, old_b = positions[a], positions[b]
                    # Swap X coordinates but keep Y (same layer)
                    positions[a] = (old_b[0], old_a[1])
                    positions[b] = (old_a[0], old_b[1])
                    new_a_max = max((_edge_dist(a, nb) for nb in all_adj.get(a, set()) if nb in positions), default=0)
                    new_b_max = max((_edge_dist(b, nb) for nb in all_adj.get(b, set()) if nb in positions), default=0)
                    if max(new_a_max, new_b_max) < max(a_max, b_max):
                        improved = True
                        # Keep the swap - update layer order too
                        nodes[i], nodes[j] = nodes[j], nodes[i]
                    else:
                        # Revert
                        positions[a] = old_a
                        positions[b] = old_b
        if not improved:
            break

    # --- Final overlap resolution: ensure no two nodes in the same layer
    #     overlap after all centering and swap post-processing. ---
    for li in layer_indices:
        layer_nodes = [n for n in layers[li] if n in positions]
        if len(layer_nodes) < 2:
            continue
        layer_nodes.sort(key=lambda n: positions[n][0])
        for idx in range(1, len(layer_nodes)):
            prev_name = layer_nodes[idx - 1]
            curr_name = layer_nodes[idx]
            prev_x, prev_y = positions[prev_name]
            curr_x, curr_y = positions[curr_name]
            prev_w = sizes.get(prev_name, default_size)[0]
            needed_x = prev_x + prev_w + h_gap
            if curr_x < needed_x:
                positions[curr_name] = (needed_x, curr_y)

    # Center entire layout on origin (0, 0)
    if positions:
        all_xs = [x for x, _ in positions.values()]
        all_ys = [y for _, y in positions.values()]
        all_ws = [sizes.get(n, default_size)[0] for n in positions]
        all_hs = [sizes.get(n, default_size)[1] for n in positions]

        min_x = min(all_xs)
        max_x = max(all_xs[i] + all_ws[i] for i in range(len(all_xs)))
        min_y = min(all_ys)
        max_y = max(all_ys[i] + all_hs[i] for i in range(len(all_ys)))

        center_x = (min_x + max_x) // 2
        center_y = (min_y + max_y) // 2

        for node in list(positions.keys()):
            old_x, old_y = positions[node]
            positions[node] = (_snap(old_x - center_x), _snap(old_y - center_y))

    return positions
