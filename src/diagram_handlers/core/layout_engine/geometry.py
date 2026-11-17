"""Canvas constants, element sizes and the collision helpers every layout shares."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Canvas & sizing constants (match the web editor coordinate system)
# ---------------------------------------------------------------------------

_BASE_CANVAS_MIN_X = -900
_BASE_CANVAS_MAX_X = 900
_BASE_CANVAS_MIN_Y = -500
_BASE_CANVAS_MAX_Y = 500

# Active canvas bounds — may be expanded dynamically for large diagrams
CANVAS_MIN_X = _BASE_CANVAS_MIN_X
CANVAS_MAX_X = _BASE_CANVAS_MAX_X
CANVAS_MIN_Y = _BASE_CANVAS_MIN_Y
CANVAS_MAX_Y = _BASE_CANVAS_MAX_Y

# Element sizing defaults per diagram type
CLASS_WIDTH = 220
CLASS_HEADER_HEIGHT = 50
CLASS_ATTR_ROW = 25
CLASS_METHOD_ROW = 25
CLASS_MIN_HEIGHT = 90

OBJECT_WIDTH = 220
OBJECT_HEADER_HEIGHT = 50
OBJECT_ATTR_ROW = 25
OBJECT_MIN_HEIGHT = 90

STATE_WIDTH = 220
STATE_MIN_HEIGHT = 80
STATE_ACTION_ROW = 20

AGENT_STATE_WIDTH = 210
AGENT_INTENT_WIDTH = 230
AGENT_NODE_MIN_HEIGHT = 80
AGENT_REPLY_ROW = 20
AGENT_PHRASE_ROW = 18
INITIAL_NODE_SIZE = 45

# Spacing & margins
H_GAP = 100         # horizontal gap between elements
V_GAP = 80          # vertical gap between elements
REL_EXTRA_GAP = 60  # additional gap between classes connected by a relationship
MARGIN = 40         # minimum margin from any existing occupied rect
GRID_SNAP = 20      # snap coordinates to multiples of this value


def _dynamic_canvas_bounds(num_elements: int) -> tuple:
    """Return (min_x, max_x, min_y, max_y) expanded for large diagrams.

    The web editor canvas can scroll arbitrarily, so we expand beyond
    the default viewport for big diagrams to avoid cramming elements.
    """
    if num_elements <= 6:
        return _BASE_CANVAS_MIN_X, _BASE_CANVAS_MAX_X, _BASE_CANVAS_MIN_Y, _BASE_CANVAS_MAX_Y

    # Scale canvas proportionally: +300px per 4 extra elements
    extra = num_elements - 6
    expand_x = (extra // 4 + 1) * 300
    expand_y = (extra // 4 + 1) * 200
    return (
        _BASE_CANVAS_MIN_X - expand_x,
        _BASE_CANVAS_MAX_X + expand_x,
        _BASE_CANVAS_MIN_Y - expand_y,
        _BASE_CANVAS_MAX_Y + expand_y,
    )




# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

@dataclass
class Rect:
    """Axis-aligned bounding rectangle."""
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def expanded(self, margin: int) -> Rect:
        return Rect(self.x - margin, self.y - margin,
                     self.width + 2 * margin, self.height + 2 * margin)

    def overlaps(self, other: Rect) -> bool:
        return not (self.right <= other.x or other.right <= self.x or
                    self.bottom <= other.y or other.bottom <= self.y)


def _snap(value: int) -> int:
    """Snap a coordinate value to the nearest grid multiple."""
    return round(value / GRID_SNAP) * GRID_SNAP


@dataclass
class LayoutItem:
    """An element waiting to be positioned."""
    key: str                          # logical name / id used for edge references
    width: int
    height: int
    group: str = ""                   # optional grouping hint (e.g. "parent", "child")
    order_hint: int = 0               # optional ordering priority (lower = placed first)
    position: tuple[int, int] | None = None  # assigned by layout engine


# ---------------------------------------------------------------------------
# Size estimators
# ---------------------------------------------------------------------------

def estimate_class_size(spec: dict[str, Any]) -> tuple[int, int]:
    """Return (width, height) for a class element spec."""
    n_attrs = len(spec.get("attributes", []))
    n_methods = len(spec.get("methods", []))
    height = CLASS_HEADER_HEIGHT + n_attrs * CLASS_ATTR_ROW + n_methods * CLASS_METHOD_ROW
    return CLASS_WIDTH, max(height, CLASS_MIN_HEIGHT)


def estimate_object_size(spec: dict[str, Any]) -> tuple[int, int]:
    """Return (width, height) for an object element spec."""
    n_attrs = len(spec.get("attributes", []))
    height = OBJECT_HEADER_HEIGHT + n_attrs * OBJECT_ATTR_ROW
    return OBJECT_WIDTH, max(height, OBJECT_MIN_HEIGHT)


def estimate_state_size(spec: dict[str, Any]) -> tuple[int, int]:
    """Return (width, height) for a state element spec."""
    extra_rows = 0
    if spec.get("entryAction"):
        extra_rows += 1
    if spec.get("exitAction"):
        extra_rows += 1
    if spec.get("doActivity"):
        extra_rows += 1
    height = STATE_MIN_HEIGHT + extra_rows * STATE_ACTION_ROW
    stype = spec.get("stateType", "regular")
    if stype in ("initial", "final"):
        return INITIAL_NODE_SIZE, INITIAL_NODE_SIZE
    return STATE_WIDTH, max(height, STATE_MIN_HEIGHT)


def _estimate_text_width(texts: list[Any], base_width: int, char_px: int = 11, padding: int = 40) -> int:
    """Estimate rendered width from the longest text line.

    The frontend auto-sizes elements based on content.  This heuristic
    uses ~char_px pixels per character + padding to approximate the
    rendered width so the layout engine can avoid overlaps.
    """
    max_w = base_width
    for text in texts:
        if isinstance(text, str) and text:
            estimated = len(text) * char_px + padding
            max_w = max(max_w, estimated)
    return max_w


def estimate_agent_element_size(spec: dict[str, Any]) -> tuple[int, int]:
    """Return (width, height) for an agent diagram element spec."""
    elem_type = spec.get("type", "state")
    if elem_type == "initial":
        return INITIAL_NODE_SIZE, INITIAL_NODE_SIZE
    if elem_type == "intent":
        phrases = spec.get("trainingPhrases", [])
        n_phrases = len(phrases)
        height = AGENT_NODE_MIN_HEIGHT + n_phrases * AGENT_PHRASE_ROW
        # Estimate width from longest training phrase
        width = _estimate_text_width(phrases, AGENT_INTENT_WIDTH)
        return width, max(height, AGENT_NODE_MIN_HEIGHT)
    # state (default)
    n_replies = len(spec.get("replies", []))
    n_fallback = len(spec.get("fallbackBodies", []))
    height = AGENT_NODE_MIN_HEIGHT + (n_replies + n_fallback) * AGENT_REPLY_ROW
    # Estimate width from longest reply or fallback text
    all_texts = list(spec.get("replies", [])) + list(spec.get("fallbackBodies", []))
    width = _estimate_text_width(all_texts, AGENT_STATE_WIDTH)
    return width, max(height, AGENT_NODE_MIN_HEIGHT)


# ---------------------------------------------------------------------------
# Occupied-area extraction from an existing model
# ---------------------------------------------------------------------------

_PRIMARY_ELEMENT_TYPES: dict[str, set[str]] = {
    "ClassDiagram": {"Class"},
    "ObjectDiagram": {"Object"},
    "StateMachineDiagram": {"State", "StateInitialNode", "StateFinalNode"},
    "AgentDiagram": {"AgentState", "StateInitialNode"},
    "UserDiagram": {"UserModelName"},
}

_CHILD_ELEMENT_TYPES: set[str] = {
    "ClassAttribute", "ClassMethod",
    "AgentStateBody", "AgentStateFallbackBody",
}


def extract_occupied_rects(
    model: dict[str, Any] | None,
    diagram_type: str,
) -> list[Rect]:
    """Parse the existing model and return occupied rectangles for primary elements."""
    if not isinstance(model, dict):
        return []
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return []

    primary_types = _PRIMARY_ELEMENT_TYPES.get(diagram_type, set())
    rects: list[Rect] = []
    for elem in elements.values():
        if not isinstance(elem, dict):
            continue
        etype = elem.get("type", "")
        # Skip child elements (attributes, methods, bodies)
        if etype in _CHILD_ELEMENT_TYPES:
            continue
        # Keep primary elements or anything with an owner == null
        owner = elem.get("owner")
        is_primary = etype in primary_types or (not isinstance(owner, str) or not owner)
        if not is_primary:
            continue

        bounds = elem.get("bounds")
        if isinstance(bounds, dict):
            try:
                x = int(round(float(bounds["x"])))
                y = int(round(float(bounds["y"])))
                w = int(round(float(bounds.get("width", CLASS_WIDTH))))
                h = int(round(float(bounds.get("height", CLASS_MIN_HEIGHT))))
                rects.append(Rect(x, y, w, h))
            except (KeyError, TypeError, ValueError):
                continue
    return rects


# ---------------------------------------------------------------------------
# Core placement algorithm
# ---------------------------------------------------------------------------

def _find_free_position(
    width: int,
    height: int,
    occupied: list[Rect],
    preferred_x: int = CANVAS_MIN_X,
    preferred_y: int = CANVAS_MIN_Y,
    scan_direction: str = "right-then-down",
    canvas_bounds: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Find the first non-overlapping position using a scanning strategy.

    Starts near (preferred_x, preferred_y) and scans outward.
    canvas_bounds: optional (min_x, max_x, min_y, max_y) for dynamic sizing.
    """
    c_min_x, c_max_x, c_min_y, c_max_y = canvas_bounds or (
        CANVAS_MIN_X, CANVAS_MAX_X, CANVAS_MIN_Y, CANVAS_MAX_Y,
    )
    step_x = width + H_GAP
    step_y = height + V_GAP

    # Try the preferred position first
    candidate = Rect(_snap(preferred_x), _snap(preferred_y), width, height)
    if not _collides(candidate, occupied):
        return candidate.x, candidate.y

    # Spiral outward from the preferred position
    for ring in range(1, 60):
        for dx_mult in range(-ring, ring + 1):
            for dy_mult in range(-ring, ring + 1):
                if abs(dx_mult) != ring and abs(dy_mult) != ring:
                    continue  # only check the ring perimeter
                cx = _snap(preferred_x + dx_mult * step_x)
                cy = _snap(preferred_y + dy_mult * step_y)
                # Keep within canvas bounds
                if cx < c_min_x or cx + width > c_max_x:
                    continue
                if cy < c_min_y or cy + height > c_max_y:
                    continue
                candidate = Rect(cx, cy, width, height)
                if not _collides(candidate, occupied):
                    return cx, cy

    # Last-resort fallback: place at preferred position anyway
    return _snap(preferred_x), _snap(preferred_y)


def _collides(rect: Rect, occupied: list[Rect]) -> bool:
    """Check whether *rect* overlaps any occupied rectangle (with margin)."""
    expanded = rect.expanded(MARGIN)
    return any(expanded.overlaps(occ) for occ in occupied)


# ---------------------------------------------------------------------------
# Grid helpers for relationship-aware layout
# ---------------------------------------------------------------------------

def _nearest_free_grid_cell(
    grid: dict[tuple[int, int], str],
    preferred_row: int,
    preferred_col: int,
) -> tuple[int, int]:
    """Return the free grid cell closest to *(preferred_row, preferred_col)*.

    Ties are broken by preferring non-negative coordinates (grow right and
    down rather than left and up) and then by (row, col) order.
    """
    if (preferred_row, preferred_col) not in grid:
        return (preferred_row, preferred_col)
    for ring in range(1, 30):
        best: tuple[int, int] | None = None
        best_key: tuple | None = None
        for dr in range(-ring, ring + 1):
            for dc in range(-ring, ring + 1):
                if abs(dr) != ring and abs(dc) != ring:
                    continue
                r = preferred_row + dr
                c = preferred_col + dc
                if (r, c) in grid:
                    continue
                dist = abs(dr) + abs(dc)
                neg_row = 0 if r >= 0 else 1
                neg_col = 0 if c >= 0 else 1
                key = (dist, neg_row, neg_col, r, c)
                if best_key is None or key < best_key:
                    best = (r, c)
                    best_key = key
        if best is not None:
            return best
    return (preferred_row, preferred_col)








# ---------------------------------------------------------------------------
# Edge direction computation (shared by all diagram types)
# ---------------------------------------------------------------------------

def _compute_edge_directions(
    edges: list[dict[str, Any]],
    element_info: dict[str, tuple[dict[str, Any], tuple[int, int]]],
) -> None:
    """Compute ``sourceDirection`` / ``targetDirection`` for every edge.

    Parameters
    ----------
    edges : list[dict]
        Relationship or transition dicts.  Each must have ``source`` and
        ``target`` keys that are element-name strings.  The function
        **mutates** each dict by adding ``sourceDirection`` and
        ``targetDirection`` (one of ``"Left"``, ``"Right"``, ``"Up"``,
        ``"Down"``).
    element_info : dict[str, (position_dict, (width, height))]
        Mapping from element name → (its ``position`` dict, its pixel
        ``(width, height)``).  Position dicts must have ``x`` and ``y``.
    """
    for edge in edges:
        src_name = edge.get("source", "")
        tgt_name = edge.get("target", "")
        src_info = element_info.get(src_name)
        tgt_info = element_info.get(tgt_name)
        if not src_info or not tgt_info:
            continue

        src_pos, (src_w, src_h) = src_info
        tgt_pos, (tgt_w, tgt_h) = tgt_info

        # Centre of each element
        src_cx = src_pos.get("x", 0) + src_w / 2
        src_cy = src_pos.get("y", 0) + src_h / 2
        tgt_cx = tgt_pos.get("x", 0) + tgt_w / 2
        tgt_cy = tgt_pos.get("y", 0) + tgt_h / 2

        dx = tgt_cx - src_cx
        dy = tgt_cy - src_cy

        etype = (edge.get("type") or "").lower()
        if etype in ("inheritance", "generalization"):
            # Inheritance: child always points Up toward parent
            if dy < 0:
                edge["sourceDirection"] = "Up"
                edge["targetDirection"] = "Down"
            else:
                edge["sourceDirection"] = "Down"
                edge["targetDirection"] = "Up"
        else:
            # General rule: pick the axis with the larger delta
            if abs(dx) >= abs(dy):
                if dx >= 0:
                    edge["sourceDirection"] = "Right"
                    edge["targetDirection"] = "Left"
                else:
                    edge["sourceDirection"] = "Left"
                    edge["targetDirection"] = "Right"
            else:
                if dy >= 0:
                    edge["sourceDirection"] = "Down"
                    edge["targetDirection"] = "Up"
                else:
                    edge["sourceDirection"] = "Up"
                    edge["targetDirection"] = "Down"


def _deduplicate_layout_names(elements: list[dict[str, Any]], name_key: str) -> None:
    """Suffix duplicate element names in-place before layout.

    The system layouts key their lookups on ``{name: element}``. When two
    elements share a name the second collapses onto the first, leaving the
    duplicate without a computed position (it then renders at 0,0 / on top of
    its twin). Renaming the later duplicate (``Foo`` -> ``Foo_2``) keeps every
    element addressable so all of them get laid out. Transitions/links that
    referenced the shared name still resolve to the first occurrence (which
    keeps its original name) — the best we can do for an inherently ambiguous
    spec.
    """
    seen: set[str] = set()
    for el in elements:
        if not isinstance(el, dict):
            continue
        name = el.get(name_key) or ""
        if name not in seen:
            seen.add(name)
            continue
        suffix = 2
        candidate = f"{name}_{suffix}"
        while candidate in seen:
            suffix += 1
            candidate = f"{name}_{suffix}"
        el[name_key] = candidate
        seen.add(candidate)
