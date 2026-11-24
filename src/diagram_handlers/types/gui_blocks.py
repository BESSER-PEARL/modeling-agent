"""GUI No-Code builders: metric cards and filters, stats grids, footers, buttons, navigation and class pages."""

from __future__ import annotations

import json
import re
from datetime import datetime
from decimal import Decimal
from typing import Any

from .gui_design_system import _hex_to_rgba, theme_tokens
from .gui_forms_charts import (
    _all_attributes,
    _chart_component,
    _names_match,
    _pick_data_field,
    _resolve_class_binding,
    _table_component,
    _value_attribute,
)
from .gui_widgets_base import _aggregation, _clean_text, _default_wrapper_component, _human_label, _page_routes


def _card_wrap(title: str, inner: dict[str, Any]) -> dict[str, Any]:
    """Wrap a bare data component (table, chart) inside a styled card with a title."""
    components: list[dict[str, Any]] = []
    if title:
        components.append(
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "margin": "0 0 16px 0",
                    "font-size": "1.25rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                },
            }
        )
    components.append(inner)
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-card"},
        "style": {
            "padding": "28px",
            "background-color": "#ffffff",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid #f1f5f9",
        },
        "components": components,
    }


# ---------------------------------------------------------------------------
# Metric card component
# ---------------------------------------------------------------------------


def _metric_binding(
    cls: dict[str, Any],
    value_field: Any,
    aggregation: Any,
) -> tuple:
    """``(data attribute or None, aggregation)`` of a metric card on *cls*.

    With no value field (or a count) the card counts records; otherwise it
    aggregates the numeric field, a sum unless another aggregation is asked.
    A non-numeric field would show the last row's text/id as the "metric".
    """
    agg = _aggregation(aggregation)
    if agg == "count" or (not _clean_text(value_field) and agg is None):
        return None, "count"
    attr = _value_attribute(cls, value_field) or _pick_data_field(cls)
    if attr and attr.get("isNumeric"):
        return attr, agg or "sum"
    return None, "count"


# Spellings of a comparison -> the operator the generated app's filter reads.
_FILTER_OPERATORS = {
    "==": "==",
    "=": "==",
    "eq": "==",
    "equals": "==",
    "is": "==",
    "!=": "!=",
    "<>": "!=",
    "ne": "!=",
    "neq": "!=",
    "not": "!=",
    ">": ">",
    "gt": ">",
    ">=": ">=",
    "gte": ">=",
    "ge": ">=",
    "<": "<",
    "lt": "<",
    "<=": "<=",
    "lte": "<=",
    "le": "<=",
}
_FILTER_TRUTH = {
    "true": "true",
    "yes": "true",
    "1": "true",
    "false": "false",
    "no": "false",
    "0": "false",
}
_ISO_DATE_START_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# A number with a "." decimal point and no grouping: "1,5" or "1.000,50" is refused.
_FILTER_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
# What the generated app's filter parser reads as syntax in a value: a
# separator anywhere, or the word 'in' / 'contains' followed by more text.
_FILTER_SYNTAX_RE = re.compile(r"&&|[;,]|\band\b|(?:^|\s)(?:in|contains)\s+\S", re.IGNORECASE)


def _bind_filter(bind: Any) -> dict[str, Any] | None:
    """The filter a bind states, or ``None`` (a blank one states nothing)."""
    spec = bind.get("filter") if isinstance(bind, dict) else None
    if not isinstance(spec, dict):
        return None
    value = spec.get("value")
    stated = _clean_text(spec.get("field")) or (value is not None and str(value).strip())
    return spec if stated else None


def _filter_value(attr: dict[str, Any], raw: Any, equality: bool) -> str | None:
    """*raw* as a value of *attr*'s type for the generated app's filter: a
    literal of its enumeration, true / false, a plain decimal number, an ISO
    date or text. ``None`` when it is no such value, or the comparison is an
    ordering the type does not have."""
    if isinstance(raw, bool):
        text = "true" if raw else "false"
    elif isinstance(raw, (int, float)):
        text = str(raw)
    else:
        text = _clean_text(raw)
        if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
            text = text[1:-1].strip()
    if not text:
        return None
    attr_type = str(attr.get("type", "")).lower()
    if attr.get("enumLiterals"):

        def key(name: str) -> str:
            return re.sub(r"[^a-z0-9]", "", name.lower())

        literals = attr["enumLiterals"]
        hits = [lit for lit in literals if lit.lower() == text.lower()] or [
            lit for lit in literals if key(lit) == key(text)
        ]
        return hits[0] if equality and len(hits) == 1 else None
    if attr_type in ("bool", "boolean"):
        return _FILTER_TRUTH.get(text.lower()) if equality else None
    if attr.get("isNumeric"):
        # Written out in full: the app reads neither an exponent nor a rounded value as meant.
        return format(Decimal(text), "f") if _FILTER_NUMBER_RE.fullmatch(text) else None
    if attr_type in ("date", "datetime"):
        stamp = text.replace(" ", "T")
        try:
            datetime.fromisoformat(stamp)
        except ValueError:
            return None
        return stamp if _ISO_DATE_START_RE.match(stamp) else None
    if attr.get("isString"):
        return text if equality and "\n" not in text else None
    return None


def _filter_expression(
    cls: dict[str, Any],
    spec: dict[str, Any],
    classes: list[dict[str, Any]],
) -> str | None:
    """The filter BESSER reads off a widget (``status == active``), or
    ``None`` when *spec* is not a condition the class model can evaluate:
    one attribute of *cls* compared with a fixed value of its type.
    """
    attr = next(
        (a for a in _all_attributes(cls, classes) if _names_match(a["name"], spec.get("field"))),
        None,
    )
    operator = _FILTER_OPERATORS.get(_clean_text(spec.get("operator"), fallback="==").lower())
    if not attr or not operator:
        return None
    value = _filter_value(attr, spec.get("value"), operator in ("==", "!="))
    if value is None:
        return None
    if _FILTER_SYNTAX_RE.search(value):
        # The app would split the text form there; it reads the JSON form as one condition.
        return json.dumps({"field": attr["name"], "op": operator, "value": value}, ensure_ascii=False)
    if attr.get("isString") and not attr.get("enumLiterals"):
        value = f"'{value}'"
    return f"{attr['name']} {operator} {value}"


def _has_unusable_filter(bind: Any, class_metadata: list[dict[str, Any]] | None) -> bool:
    """Whether *bind* is a class-bound metric card stating a filter the class
    model cannot evaluate: built without it, the card shows the wrong figure."""
    spec = _bind_filter(bind)
    if not spec or _clean_text(bind.get("kind")).lower() != "metric_card":
        return False
    cls = _resolve_class_binding({"className": bind.get("className")}, class_metadata)
    return bool(cls) and _filter_expression(cls, spec, class_metadata or [cls]) is None


_UNUSABLE_FILTER_MESSAGE = (
    "I couldn't add that metric: its condition does not match an attribute and "
    "a value of the class diagram, so the card would show the wrong number. "
    "Your GUI is unchanged."
)


def _metric_card_component(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build a GrapesJS metric-card component bound to a class attribute."""
    title = _clean_text(section_spec.get("title"), fallback="Metric")
    cls = _resolve_class_binding(section_spec, class_metadata)

    card_attrs: dict[str, Any] = {
        "class": "metric-card-component",
        "metric-title": title,
        "value-color": "#2c3e50",
        "value-size": "32",
        "show-trend": "false",
        "positive-color": "#27ae60",
        "negative-color": "#e74c3c",
        "format": "number",
    }

    if cls:
        card_attrs["data-source"] = cls["id"]
        data_attr, aggregation = _metric_binding(
            cls,
            section_spec.get("valueField"),
            section_spec.get("aggregation"),
        )
        if data_attr:
            card_attrs["data-field"] = data_attr["id"]
        card_attrs["aggregation"] = aggregation
        filter_spec = _bind_filter(section_spec)
        expression = _filter_expression(cls, filter_spec, class_metadata or [cls]) if filter_spec else None
        if expression:
            card_attrs["filter"] = expression

    return {
        "type": "metric-card",
        "attributes": card_attrs,
        "style": {
            "width": "100%",
            "min-height": "140px",
            "margin": "8px 0",
        },
    }


# ---------------------------------------------------------------------------
# Stats grid — multiple metric cards in a responsive grid
# ---------------------------------------------------------------------------


def _stats_grid_component(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build a grid of metric cards from a list of stat items.

    Reads the typed ``stats`` list (``{label, value}`` pairs) first, then
    falls back to ``items`` — which on the free-text complete-system path
    arrives as ``{label, value}`` dicts (or plain label strings). The
    LLM-provided ``value`` is preserved on the card. For the class-bound case each card binds to a
    DISTINCT numeric attribute instead of all cards sharing the first field.
    """
    title = _clean_text(section_spec.get("title"), fallback="Key Metrics")
    raw_stats = section_spec.get("stats") if isinstance(section_spec.get("stats"), list) else []
    if not raw_stats:
        raw_stats = section_spec.get("items") if isinstance(section_spec.get("items"), list) else []

    # Resolve class metadata for data binding
    cls = _resolve_class_binding(section_spec, class_metadata)

    # Distinct numeric fields so each card binds to its OWN attribute rather
    # than every card showing the same first numeric field.
    numeric_attrs: list[dict[str, Any]] = []
    if cls:
        numeric_attrs = [a for a in cls.get("attributes", []) if a.get("isNumeric")]
        if not numeric_attrs:
            fallback_attr = _pick_data_field(cls)
            numeric_attrs = [fallback_attr] if fallback_attr else []

    cards: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_stats):
        if isinstance(item, dict):
            label = _clean_text(item.get("label") or item.get("name"), fallback="Metric")
            value = _clean_text(item.get("value"))
            fmt = _clean_text(item.get("format"), fallback="number")
        elif isinstance(item, str):
            label = item
            value = ""
            fmt = "number"
        else:
            continue

        card_attrs: dict[str, Any] = {
            "class": "metric-card-component",
            "metric-title": label,
            "value-color": "#2c3e50",
            "value-size": "32",
            "show-trend": "false",
            "positive-color": "#27ae60",
            "negative-color": "#e74c3c",
            "format": fmt,
        }
        # Preserve the LLM-provided figure so it renders instead of being
        # discarded and recomputed to nothing.
        if value:
            card_attrs["metric-value"] = value
        if cls:
            card_attrs["data-source"] = cls["id"]
            if numeric_attrs:
                data_attr = numeric_attrs[idx % len(numeric_attrs)]
                if data_attr:
                    card_attrs["data-field"] = data_attr["id"]

        cards.append(
            {
                "type": "metric-card",
                "attributes": card_attrs,
                "style": {
                    "width": "100%",
                    "min-height": "140px",
                },
            }
        )

    if not cards:
        cards = [
            _stat_placeholder("Total", cls),
            _stat_placeholder("Active", cls),
            _stat_placeholder("Growth", cls),
        ]

    col_count = min(len(cards), 4)
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-stats-grid"},
        "style": {
            "display": "grid",
            "grid-template-columns": f"repeat({col_count}, 1fr)",
            "gap": "16px",
            "margin": "12px 24px",
        },
        "components": [
            *(
                [
                    {
                        "tagName": "h2",
                        "content": title,
                        "style": {
                            "grid-column": "1 / -1",
                            "font-size": "1.25rem",
                            "font-weight": "700",
                            "color": "#0f172a",
                            "margin": "0 0 4px 0",
                        },
                    }
                ]
                if title
                else []
            ),
            *cards,
        ],
    }


def _stat_placeholder(label: str, cls: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a real metric-card component as a placeholder stat card."""
    card_attrs: dict[str, Any] = {
        "class": "metric-card-component",
        "metric-title": label,
        "value-color": "#2c3e50",
        "value-size": "32",
        "show-trend": "false",
        "positive-color": "#27ae60",
        "negative-color": "#e74c3c",
        "format": "number",
    }
    if cls:
        card_attrs["data-source"] = cls["id"]
        data_attr = _pick_data_field(cls)
        if data_attr:
            card_attrs["data-field"] = data_attr["id"]
    return {
        "type": "metric-card",
        "attributes": card_attrs,
        "style": {
            "width": "100%",
            "min-height": "140px",
        },
    }


# ---------------------------------------------------------------------------
# Footer component
# ---------------------------------------------------------------------------


def _footer_component(title: str, body: str, items: list[str]) -> dict[str, Any]:
    """Build a page footer with project name and optional link labels."""
    link_components = []
    for item in items:
        if isinstance(item, str) and item.strip():
            link_components.append(
                {
                    "tagName": "a",
                    "attributes": {"href": "#"},
                    "content": item.strip(),
                    "style": {
                        "color": "#94a3b8",
                        "text-decoration": "none",
                        "font-size": "0.85rem",
                        "transition": "color 0.2s",
                    },
                }
            )

    return {
        "tagName": "footer",
        "attributes": {"class": "assistant-footer"},
        "style": {
            "padding": "32px 48px",
            "background-color": "#0f172a",
            "color": "#94a3b8",
            "display": "flex",
            "justify-content": "space-between",
            "align-items": "center",
            "margin-top": "24px",
            "font-family": "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif",
        },
        "components": [
            {
                "tagName": "div",
                "components": [
                    {
                        "tagName": "div",
                        "content": title or "Project",
                        "style": {
                            "font-weight": "700",
                            "font-size": "1.1rem",
                            "color": "#ffffff",
                            "margin-bottom": "4px",
                        },
                    },
                    {
                        "tagName": "div",
                        "content": body or "\u00a9 2026 All rights reserved.",
                        "style": {"font-size": "0.8rem"},
                    },
                ],
            },
            *(
                [
                    {
                        "tagName": "div",
                        "style": {"display": "flex", "gap": "20px"},
                        "components": link_components,
                    }
                ]
                if link_components
                else []
            ),
        ],
    }


# ---------------------------------------------------------------------------
# Two-column layout
# ---------------------------------------------------------------------------


def _action_button_component(
    method: dict[str, Any],
    cls: dict[str, Any],
    table_id: str = "",
) -> dict[str, Any]:
    """Build a GrapesJS action-button component for a class method."""
    label = _human_label(method["name"])
    return {
        "type": "action-button",
        "content": label,
        "attributes": {
            "class": "action-button-component",
            "type": "button",
            "data-button-label": label,
            "data-action-type": "run-method",
            "data-method-class": cls["id"],
            "data-method": method["id"],
            "data-instance-source": table_id,
            "instance-method": "true" if method.get("isInstanceMethod") else "false",
        },
        "button-label": label,
        "action-type": "run-method",
        "method-class": cls["id"],
        "method": method["id"],
        "instance-source": table_id,
        "confirmation-required": False,
        "style": {
            "display": "inline-flex",
            "align-items": "center",
            "padding": "6px 14px",
            "background": "linear-gradient(90deg, #2563eb 0%, #1e40af 100%)",
            "color": "#fff",
            "border-radius": "4px",
            "font-size": "13px",
            "font-weight": "600",
            "cursor": "pointer",
            "border": "none",
            "margin": "4px",
        },
    }


def _method_buttons_row(cls: dict[str, Any], table_id: str = "") -> dict[str, Any] | None:
    """Build a row of action buttons for all methods in *cls*.

    Returns ``None`` when the class has no methods.
    """
    methods = cls.get("methods", [])
    if not methods:
        return None

    buttons = [_action_button_component(m, cls, table_id) for m in methods]
    return {
        "tagName": "div",
        "attributes": {"class": "assistant-method-buttons"},
        "style": {
            "display": "flex",
            "flex-wrap": "wrap",
            "gap": "8px",
            "margin": "16px 0",
        },
        "components": buttons,
    }


# ---------------------------------------------------------------------------
# Navigation sidebar
# ---------------------------------------------------------------------------


def _nav_header_component(
    page_names: list[str],
    active_page: str = "",
    project_name: str = "BESSER",
    tokens: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a horizontal navigation header bar with links to all pages.

    This is injected at the top of every LLM-generated page so users can
    navigate between pages.  The active page link is visually highlighted.
    Uses a clean white design with subtle accents.
    """
    # Theme-aware: the nav is part of the app, so it wears the app's tokens —
    # the old hardcoded blue/Inter header visibly clashed with themed pages.
    t = tokens or theme_tokens("default")
    palette = t.get("palette", {})
    primary = palette.get("primary", "#2563eb")
    try:
        active_bg = _hex_to_rgba(primary, 0.10)
    except Exception:
        active_bg = "transparent"

    nav_links: list[dict[str, Any]] = []
    for name, route in zip(page_names, _page_routes(page_names)):
        is_active = name.lower() == active_page.lower()
        nav_links.append(
            {
                "type": "link",
                "attributes": {
                    "href": route,
                    "data-navigate-to": route.strip("/"),
                },
                "style": {
                    "color": primary if is_active else palette.get("muted", "#64748b"),
                    "text-decoration": "none",
                    "font-weight": "600" if is_active else "500",
                    "font-size": "0.9rem",
                    "padding": "8px 16px",
                    "border-radius": t.get("radius", "8px"),
                    "background-color": active_bg if is_active else "transparent",
                    "transition": "all 0.2s",
                },
                "components": [{"type": "textnode", "content": name}],
            }
        )

    return {
        "tagName": "nav",
        "attributes": {"class": "assistant-nav-header"},
        "style": {
            "background-color": palette.get("surface", "#ffffff"),
            "padding": "0 32px",
            "height": "64px",
            "display": "flex",
            "justify-content": "space-between",
            "align-items": "center",
            "font-family": t.get("font", "'Segoe UI', system-ui, sans-serif"),
            "box-shadow": "0 1px 3px rgba(0,0,0,0.06)",
            "border-bottom": f"1px solid {palette.get('border', '#e2e8f0')}",
            "position": "sticky",
            "top": "0",
            "z-index": "50",
        },
        "components": [
            {
                "type": "text",
                "style": {
                    "font-size": "1.25rem",
                    "font-weight": "700",
                    "color": palette.get("text", "#0f172a"),
                    "letter-spacing": "-0.01em",
                },
                "components": [{"type": "textnode", "content": project_name}],
            },
            {
                "style": {
                    "display": "flex",
                    "gap": "4px",
                    "align-items": "center",
                },
                "components": nav_links,
            },
        ],
    }


def _nav_sidebar_component(class_metadata: list[dict[str, Any]], active_index: int = 0) -> dict[str, Any]:
    """Build a navigation sidebar with links to all class pages."""
    nav_links: list[dict[str, Any]] = []
    for idx, cls in enumerate(class_metadata):
        page_name = cls["name"].lower().replace(" ", "-")
        is_active = idx == active_index
        nav_links.append(
            {
                "tagName": "a",
                "content": cls["name"],
                "attributes": {
                    "href": f"/{page_name}",
                    "data-navigate-to": page_name,
                    "class": "nav-link" + (" active" if is_active else ""),
                },
                "style": {
                    "display": "block",
                    "padding": "10px 20px",
                    "color": "#e2e8f0" if not is_active else "#ffffff",
                    "text-decoration": "none",
                    "font-weight": "600" if is_active else "400",
                    "font-size": "0.9rem",
                    "border-left": "3px solid " + ("#38bdf8" if is_active else "transparent"),
                    "background-color": "rgba(255,255,255,0.1)" if is_active else "transparent",
                    "transition": "all 0.2s",
                },
            }
        )

    return {
        "tagName": "nav",
        "attributes": {"class": "assistant-nav-sidebar"},
        "style": {
            "width": "250px",
            "min-height": "100vh",
            "background": "linear-gradient(180deg, #4b3c82 0%, #5a3d91 100%)",
            "padding": "20px 0",
            "flex-shrink": "0",
        },
        "components": [
            {
                "tagName": "div",
                "style": {"padding": "0 20px 20px 20px", "border-bottom": "1px solid rgba(255,255,255,0.15)"},
                "components": [
                    {
                        "tagName": "h2",
                        "content": "BESSER",
                        "style": {"color": "#ffffff", "font-size": "1.4rem", "margin": "0", "font-weight": "700"},
                    },
                ],
            },
            {
                "tagName": "div",
                "style": {"padding-top": "16px"},
                "components": nav_links,
            },
        ],
    }


# ---------------------------------------------------------------------------
# Full class page builder  (mirrors frontend autoGenerateGUIFromClassDiagram)
# ---------------------------------------------------------------------------


def _build_class_page(
    cls: dict[str, Any],
    class_metadata: list[dict[str, Any]],
    page_counter: int,
) -> dict[str, Any]:
    """Build one GrapesJS page for a single class, matching the auto-generate layout.

    Layout:
    ┌───────────┬──────────────────────────────────────────────┐
    │ Nav       │ Page Title                                   │
    │ sidebar   │ Description                                  │
    │           │ [Data Table – bound to class]                │
    │           │ [Method buttons – for each method]           │
    │           │ [Bar Chart – if numeric attrs]               │
    └───────────┴──────────────────────────────────────────────┘
    """
    class_name = cls["name"]
    page_name = class_name.lower().replace(" ", "-")
    table_id = f"table-{page_name}-{page_counter}"

    # -- Sidebar --
    sidebar = _nav_sidebar_component(class_metadata, active_index=page_counter)

    # -- Main content components --
    main_children: list[dict[str, Any]] = [
        # Page title
        {
            "tagName": "h1",
            "content": class_name,
            "style": {
                "margin": "0 0 8px 0",
                "font-size": "1.75rem",
                "font-weight": "700",
                "color": "#1e293b",
            },
        },
        # Description
        {
            "tagName": "p",
            "content": f"Manage {class_name} data",
            "style": {"margin": "0 0 24px 0", "color": "#64748b", "font-size": "0.95rem"},
        },
    ]

    # -- Data table bound to class --
    table_spec: dict[str, Any] = {"className": class_name, "title": f"{class_name} List"}
    table_comp = _table_component(table_spec, class_metadata)
    # Inject a stable ID for button linkage
    table_comp.setdefault("attributes", {})["id"] = table_id
    main_children.append(table_comp)

    # -- Method buttons --
    buttons_row = _method_buttons_row(cls, table_id=table_id)
    if buttons_row:
        main_children.append(buttons_row)

    # -- Charts (bar chart if numeric attrs exist) --
    numeric_attrs = [a for a in cls.get("attributes", []) if a.get("isNumeric")]
    if numeric_attrs:
        chart_spec: dict[str, Any] = {"className": class_name, "title": f"{class_name} Overview"}
        main_children.append(_chart_component("bar-chart", chart_spec, class_metadata))

    # -- Main content area --
    main_area: dict[str, Any] = {
        "tagName": "main",
        "style": {
            "flex": "1",
            "padding": "32px",
            "background-color": "#f1f5f9",
            "min-height": "100vh",
            "overflow-y": "auto",
        },
        "components": main_children,
    }

    # -- Root layout (flex row) --
    root: dict[str, Any] = {
        "tagName": "div",
        "attributes": {"class": "assistant-page-layout"},
        "style": {"display": "flex", "min-height": "100vh"},
        "components": [sidebar, main_area],
    }

    wrapper = _default_wrapper_component()
    wrapper["components"] = [root]

    return {
        "name": class_name,
        "route_path": f"/{page_name}",
        "frames": [{"component": wrapper}],
    }
