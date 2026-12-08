"""GUI No-Code builders: authored HTML sections, bound widgets, two-column and legacy sections."""

from __future__ import annotations

import logging
from typing import Any

from .gui_blocks import _card_wrap, _footer_component, _metric_binding, _metric_card_component, _stats_grid_component
from .gui_forms_charts import (
    _chart_component,
    _dashboard_component,
    _form_component,
    _resolve_class_binding,
    _table_component,
)
from .gui_html_converter import html_to_components, restore_kept, splice_widget
from .gui_widgets_base import (
    _classes_of,
    _clean_text,
    _content_component,
    _feature_list_component,
    _hero_component,
    _human_label,
    _node_text,
    _section_has_heading,
)

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("diagram_handlers.types.gui_nocode_diagram_handler")


def _two_column_component(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build a two-column layout.  The LLM provides left/right sub-sections."""
    title = _clean_text(section_spec.get("title"), fallback="")
    left_spec = section_spec.get("left") if isinstance(section_spec.get("left"), dict) else {}
    right_spec = section_spec.get("right") if isinstance(section_spec.get("right"), dict) else {}

    left_child = (
        _build_section_component(left_spec, class_metadata) if left_spec else _content_component("Left", "Content")
    )
    right_child = (
        _build_section_component(right_spec, class_metadata) if right_spec else _content_component("Right", "Content")
    )

    # Remove outer margins from children since the grid handles spacing
    for child in (left_child, right_child):
        if isinstance(child, dict) and "style" in child:
            child["style"]["margin"] = "0"

    components: list[dict[str, Any]] = []
    if title:
        components.append(
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "grid-column": "1 / -1",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                    "margin": "0 0 8px 0",
                },
            }
        )
    components.extend([left_child, right_child])

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-two-column"},
        "style": {
            "display": "grid",
            "grid-template-columns": "1fr 1fr",
            "gap": "20px",
            "margin": "12px 24px",
        },
        "components": components,
    }


# ---------------------------------------------------------------------------
# Action button component (method execution)
# ---------------------------------------------------------------------------


def _legacy_section_component(
    section_spec: dict[str, Any], class_metadata: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    section_type = _clean_text(section_spec.get("type"), fallback="content").lower()
    title = _clean_text(section_spec.get("title"), fallback="New Section")
    body = _clean_text(section_spec.get("body"), fallback="Section content")
    cta_label = _clean_text(section_spec.get("ctaLabel"), fallback="Continue")
    items = section_spec.get("items") if isinstance(section_spec.get("items"), list) else []
    fields = section_spec.get("fields") if isinstance(section_spec.get("fields"), list) else []

    if section_type in {"hero", "landing"}:
        return _hero_component(title, body, cta_label)
    if section_type in {"feature_list", "features", "list"}:
        return _feature_list_component(title, [str(item) for item in items])
    if section_type in {"form", "contact_form", "signup_form"}:
        # Only a form naming its class creates records: a contact or search
        # form in a one-class app must not post to that class.
        form_cls = (
            _resolve_class_binding(section_spec, class_metadata) if _clean_text(section_spec.get("className")) else None
        )
        return _form_component(
            title,
            [str(field) for field in fields],
            cta_label,
            form_cls,
            class_metadata,
        )
    if section_type in {"footer"}:
        return _footer_component(title, body, [str(i) for i in items])
    if section_type in {"stats_grid", "stats-grid", "stats", "metrics_grid", "metrics"}:
        return _stats_grid_component(section_spec, class_metadata)
    if section_type in {"two_column", "two-column", "split", "columns"}:
        return _two_column_component(section_spec, class_metadata)

    # ── Data-bound components (charts, tables, dashboards) ──────────
    if section_type in {"table", "data_table"}:
        return _card_wrap(title, _table_component(section_spec, class_metadata))
    if section_type in {"bar_chart", "bar-chart", "barchart"}:
        return _card_wrap(title, _chart_component("bar-chart", section_spec, class_metadata))
    if section_type in {"pie_chart", "pie-chart", "piechart"}:
        return _card_wrap(title, _chart_component("pie-chart", section_spec, class_metadata))
    if section_type in {"line_chart", "line-chart", "linechart"}:
        return _card_wrap(title, _chart_component("line-chart", section_spec, class_metadata))
    if section_type in {"radar_chart", "radar-chart", "radarchart"}:
        return _card_wrap(title, _chart_component("radar-chart", section_spec, class_metadata))
    if section_type in {"chart"}:
        return _card_wrap(title, _chart_component("bar-chart", section_spec, class_metadata))
    if section_type in {"dashboard"}:
        return _dashboard_component(section_spec, class_metadata)
    if section_type in {"metric_card", "metric-card", "metric_cards", "kpi", "metric"}:
        return _metric_card_component(section_spec, class_metadata)

    return _content_component(title, body)


# ---------------------------------------------------------------------------
# LLM-authored HTML sections + structured widget binding
# ---------------------------------------------------------------------------
#
# A section may now be authored three ways (checked in this order):
#   1. ``bind``  — a structured data binding; the server builds the typed,
#                  recognizer-compatible widget and splices it into optional
#                  LLM-authored HTML *chrome* at a ``<!--WIDGET:slot-->`` marker.
#   2. ``html``  — rich themed markup the LLM wrote using the .ds-* classes;
#                  converted to a component tree and normalized to a single
#                  section carrying a stable class + leading heading.
#   3. legacy    — today's typed ``type``/``fields`` builders (full back-compat).
# Every branch degrades gracefully: a failure falls back to the typed builder
# for the declared kind or a themed content box — a section NEVER crashes the
# whole page.

_HEADING_TAGS = ("h1", "h2", "h3")

# Chart ``bind.kind`` -> the chart-type token the typed builder expects.
_BIND_CHART_KINDS = {
    "bar_chart": "bar-chart",
    "pie_chart": "pie-chart",
    "line_chart": "line-chart",
    "radar_chart": "radar-chart",
}


def _ensure_section_class(node: dict[str, Any], fallback: str = "ds-section") -> None:
    """Guarantee *node* carries a non-empty ``class`` so edit-ops can locate it."""
    attrs = node.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}
        node["attributes"] = attrs
    if not _clean_text(attrs.get("class")):
        attrs["class"] = fallback


def _is_chrome_section(node: dict[str, Any]) -> bool:
    """True for full-width chrome (footer / nav) that locates by class, not a
    heading — so we don't inject a spurious filler heading into it."""
    tag = node.get("tagName", "")
    if tag in ("footer", "nav"):
        return True
    attrs = node.get("attributes")
    cls = attrs.get("class", "") if isinstance(attrs, dict) else ""
    classes = set(cls.split()) if isinstance(cls, str) else set()
    return bool(classes & {"ds-footer", "ds-nav", "assistant-footer", "assistant-nav-header"})


def _prepend_heading(node: dict[str, Any], title: str) -> None:
    """Insert a leading ``<h2 class="ds-heading">`` so the section has a title."""
    heading = {
        "tagName": "h2",
        "attributes": {"class": "ds-heading"},
        "content": _clean_text(title, fallback="Section"),
    }
    # A section whose only child was text is stored via ``content`` — convert it
    # back to a textnode child so we can prepend the heading before it.
    if "content" in node and not isinstance(node.get("components"), list):
        node["components"] = [{"type": "textnode", "content": node.pop("content")}]
    comps = node.get("components")
    if not isinstance(comps, list):
        comps = []
        node["components"] = comps
    comps.insert(0, heading)


def _normalize_html_section(
    nodes: list[dict[str, Any]],
    title: str = "Section",
    class_hint: str = "ds-section",
    kept: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Collapse a converted-HTML node list into ONE stable section node.

    Guarantees exactly one top-level node with a class + a leading heading so
    downstream edit-ops (which treat one section == one node) keep matching.
    Returns ``None`` when there is nothing renderable (caller then falls back).
    *kept* is set when edit_section rebuilds a section from its own source:
    that markup is taken as written, with no heading or class added.
    """
    real = [n for n in nodes if isinstance(n, dict)]
    if not real:
        return None
    if len(real) == 1 and real[0] in (kept or []):
        return real[0]  # a lone widget restored from its keep marker (a copy) is the section
    if len(real) == 1 and _clean_text(real[0].get("tagName")):
        section = real[0]
    else:
        section = {"tagName": "section", "attributes": {"class": class_hint}, "components": real}
    if kept is not None:
        return section
    _ensure_section_class(section, class_hint)
    # Only inject a heading when we have a REAL title. Prepending a generic
    # "Section" (the old fallback) leaked ugly placeholder headings onto every
    # heading-less band (stats rows, CTA bands, image strips). Edit-op matching
    # relies on the stable class, not a forced heading, so skipping is safe.
    clean_title = _clean_text(title)
    if (
        clean_title
        and clean_title.lower() != "section"
        and not _is_chrome_section(section)
        and not _section_has_heading(section)
    ):
        _prepend_heading(section, clean_title)
    return section


def _ds_card_section(title: str, widget_node: dict[str, Any], heading: bool = True) -> dict[str, Any]:
    """Wrap a bare widget in a themed ``.ds-section > .ds-card``, with a heading unless *heading* is False."""
    card_children: list[dict[str, Any]] = [widget_node]
    if heading:
        card_children.insert(
            0,
            {
                "tagName": "h3",
                "attributes": {"class": "ds-heading"},
                "content": _clean_text(title, fallback="Section"),
            },
        )
    return {
        "tagName": "section",
        "attributes": {"class": "ds-section"},
        "components": [{"tagName": "div", "attributes": {"class": "ds-card"}, "components": card_children}],
    }


def _bind_default_title(bind: dict[str, Any]) -> str:
    return _clean_text(bind.get("kind"), fallback="Data").replace("_", " ").title()


def _first_heading_text(nodes: Any) -> str:
    """Text of the first h1-h4 in a converted node tree, or ``""``."""
    for node in nodes if isinstance(nodes, list) else []:
        if not isinstance(node, dict):
            continue
        if node.get("tagName") in ("h1", "h2", "h3", "h4"):
            text = _node_text(node)
            if text:
                return text
        found = _first_heading_text(node.get("components"))
        if found:
            return found
    return ""


def _remove_heading(nodes: Any, text: str) -> bool:
    """Remove the first h1-h4 whose text is *text* (case-insensitive); True if one was removed."""
    wanted = text.casefold()
    for i, node in enumerate(nodes if isinstance(nodes, list) else []):
        if not isinstance(node, dict):
            continue
        if node.get("tagName") in ("h1", "h2", "h3", "h4") and _node_text(node).casefold() == wanted:
            del nodes[i]
            return True
        if _remove_heading(node.get("components"), text):
            return True
    return False


def _widget_fallback_title(
    kind: str,
    cls: dict[str, Any] | None,
    value_field: str,
    aggregation: Any = None,
) -> str:
    """A specific widget title from the bound class when the LLM gave none."""
    if not cls:
        return ""
    name = cls["name"]
    if kind == "table":
        return f"{name} List"
    if kind == "metric_card":
        attr, _ = _metric_binding(cls, value_field, aggregation)
        if attr:
            return _human_label(f"{name} {attr['name']}")
        return f"{name} Count"
    return f"{name} Overview"


def _build_bind_widget(
    bind: dict[str, Any],
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build the typed, recognizer-compatible widget node for ``bind.kind``.

    Synthesizes a legacy-style section spec (className / sampleData / fields)
    the existing typed builders understand, so the widget keeps its exact
    recognizer contract (type:'table'+data-source+columns, type:'<chart>'+series,
    type:'metric-card', ...) while the surrounding skin is LLM-authored.
    """
    kind = _clean_text(bind.get("kind")).lower()
    cta = _clean_text(section_spec.get("ctaLabel"), fallback="Submit")
    class_name = _clean_text(bind.get("className")) or _clean_text(section_spec.get("className"))
    columns = [c for c in (bind.get("columns") or []) if isinstance(c, str) and c.strip()]
    sample = bind.get("sampleData") or section_spec.get("sampleData") or []
    value_field = _clean_text(bind.get("valueField"))
    title = (
        _clean_text(bind.get("title"))
        or _clean_text(section_spec.get("title"))
        or _clean_text(section_spec.get("_chromeHeading"))
        or _widget_fallback_title(
            kind,
            _resolve_class_binding({"className": class_name}, class_metadata) if class_name else None,
            value_field,
            bind.get("aggregation"),
        )
    )

    widget_spec: dict[str, Any] = {
        "title": title,
        "className": class_name,
        "sampleData": sample,
        "fields": columns,
        "rows": bind.get("rows") or [],
        "labelField": _clean_text(bind.get("labelField")),
        "valueField": value_field,
        "aggregation": _clean_text(bind.get("aggregation")),
        "filter": bind.get("filter"),
        "editable": bind.get("editable"),
    }

    if kind in _BIND_CHART_KINDS:
        return _chart_component(_BIND_CHART_KINDS[kind], widget_spec, class_metadata)
    if kind == "table":
        return _table_component(widget_spec, class_metadata)
    if kind == "metric_card":
        return _metric_card_component(widget_spec, class_metadata)
    if kind == "form":
        form_cls = _resolve_class_binding({"className": class_name}, class_metadata) if class_name else None
        if form_cls and not _clean_text(section_spec.get("ctaLabel")):
            cta = f"Add {form_cls['name'].lower()}"
        return _form_component(title or "Form", columns, cta, form_cls, class_metadata)
    if kind == "dashboard":
        return _dashboard_component(widget_spec, class_metadata)
    # Unknown kind — a data table is the safest generic widget.
    return _table_component(widget_spec, class_metadata)


def _build_bound_section(
    section_spec: dict[str, Any],
    bind: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
    kept: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Splice a typed widget into optional LLM chrome, or card-wrap it."""
    chrome = section_spec.get("html")
    nodes = restore_kept(html_to_components(chrome), kept or []) if _clean_text(chrome) else []
    widget_node = _build_bind_widget(
        bind, {**section_spec, "_chromeHeading": _first_heading_text(nodes)}, class_metadata
    )
    widget_attrs = widget_node.get("attributes") or {}
    title = (
        _clean_text(section_spec.get("title"))
        or _clean_text(bind.get("title"))
        or _clean_text(widget_attrs.get("chart-title") or widget_attrs.get("metric-title"))
        or _bind_default_title(bind)
    )
    # Tables, charts and metric cards draw their own title, in the editor and
    # in the generated app, so the section must not repeat it.
    widget_title = _clean_text(widget_attrs.get("chart-title") or widget_attrs.get("metric-title"))

    if _clean_text(chrome):
        if widget_title:
            _remove_heading(nodes, widget_title)
            title = ""
        nodes, placed = splice_widget(nodes, widget_node)
        if not placed:
            # Chrome without a marker: keep the authored skin AND append the
            # widget in a card so its data still renders (nothing lost).
            nodes = list(nodes) + [{"tagName": "div", "attributes": {"class": "ds-card"}, "components": [widget_node]}]
        section = _normalize_html_section(nodes, title=title, kept=kept)
        if section is not None:
            return section

    # No chrome (or empty conversion): wrap the widget in a themed card section.
    return _ds_card_section(title, widget_node, heading=not widget_title)


def _kpi_rows(built: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    """The section nodes of a page, with each run of two or more metric-card
    sections laid side by side in one grid section: a section holds one
    widget, so a KPI row arrives as one full-width section per figure."""
    out: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []

    def flush() -> None:
        if len(run) < 2:
            out.extend(run)
        else:
            items = []
            for node in run:
                classes = [c for c in _classes_of(node) if c != "ds-section"]
                attrs = {k: v for k, v in (node.get("attributes") or {}).items() if k != "class"}
                if classes:
                    attrs["class"] = " ".join(classes)
                items.append({**node, "tagName": "div", "attributes": attrs})
            out.append(
                {
                    "tagName": "section",
                    "attributes": {"class": "ds-section"},
                    "components": [
                        {
                            "tagName": "div",
                            "attributes": {"class": "ds-grid-2" if len(run) == 2 else "ds-grid-3"},
                            "components": items,
                        }
                    ],
                }
            )
        run.clear()

    for spec, node in built:
        bind = spec.get("bind") if isinstance(spec, dict) else None
        if isinstance(bind, dict) and _clean_text(bind.get("kind")).lower() == "metric_card":
            run.append(node)
            continue
        flush()
        out.append(node)
    flush()
    return out


def _build_section_component(
    section_spec: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None = None,
    kept: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Turn one section spec into ONE GrapesJS section node.

    *kept* holds the live widgets of the section an edit replaces: each goes
    back at its ``<!--WIDGET:keep-N-->`` marker.

    Branches: ``bind`` -> typed widget in LLM chrome; ``html`` -> authored
    themed markup; else -> legacy typed builder. Each branch is guarded so any
    failure degrades to the typed builder for the declared kind or a themed
    content box — a section is NEVER allowed to crash the page.
    """
    if not isinstance(section_spec, dict):
        return _content_component("New Section", "Section content")

    bind = section_spec.get("bind")
    html = section_spec.get("html")

    # -- (1) DATA section: structured binding (+ optional LLM chrome) --------
    if isinstance(bind, dict) and _clean_text(bind.get("kind")):
        try:
            return _build_bound_section(section_spec, bind, class_metadata, kept)
        except Exception:
            logger.warning(
                "[GUINoCode] bind section failed; falling back to typed builder",
                exc_info=True,
            )
            fallback_spec = dict(section_spec)
            fallback_spec["type"] = _clean_text(bind.get("kind")) or "content"
            if not _clean_text(fallback_spec.get("className")):
                fallback_spec["className"] = _clean_text(bind.get("className"))
            try:
                return _legacy_section_component(fallback_spec, class_metadata)
            except Exception:
                return _content_component(_clean_text(section_spec.get("title"), fallback="Section"), "")

    # -- (2) HTML section: LLM-authored themed markup -----------------------
    if _clean_text(html):
        try:
            nodes, _ = splice_widget(restore_kept(html_to_components(html), kept or []))
            section = _normalize_html_section(
                nodes,
                title=_clean_text(section_spec.get("title"), fallback="Section"),
                kept=kept,
            )
            if section is not None:
                return section
        except Exception:
            logger.warning(
                "[GUINoCode] html section failed; falling back to content box",
                exc_info=True,
            )
        # Empty / unparseable html → themed content box (never crash).
        return _content_component(
            _clean_text(section_spec.get("title"), fallback="Section"),
            _clean_text(section_spec.get("body"), fallback="Section content"),
        )

    # -- (3) Legacy typed section (full back-compat) ------------------------
    try:
        return _legacy_section_component(section_spec, class_metadata)
    except Exception:
        logger.warning(
            "[GUINoCode] legacy section build failed; content fallback",
            exc_info=True,
        )
        return _content_component(
            _clean_text(section_spec.get("title"), fallback="Section"),
            _clean_text(section_spec.get("body"), fallback="Section content"),
        )


# ---------------------------------------------------------------------------
# Page actions: links, navigation buttons, method buttons
# ---------------------------------------------------------------------------
#
# Authored markup states intent in a friendly vocabulary — ``<a href="/route">``,
# ``<button data-page="Tasks">``, ``<button data-method="complete"
# data-class="Task">`` — and this pass rewrites it into the encodings the BESSER
# GUI processor and web-app generator already turn into behaviour:
#   * link      -> ``href`` = the exact route the processor gives the page;
#   * navigate  -> action-button, ``data-action-type=navigate`` +
#                  ``data-target-screen=<page id>`` (the editor's own encoding);
#   * method    -> action-button exactly as Basic CRUD builds it, with
#                  ``data-instance-source`` = the page's table for that class.
# Every bound table whose class has methods is followed by the missing method
# buttons, like a Basic CRUD page.


# Elements that hold other parts; anything else (a line, a heading, a button) is one element.
_CONTAINER_TAGS = {"section", "div", "header", "footer", "nav", "main", "article", "aside", "form", "ul", "ol", "table"}


def _keep_element(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """An edit of one element (a line, a heading) returns that element: a lone
    bare section or div the model put around it is dropped, and it keeps its
    id, which its ``#id`` style rule selects. A styled box or a link around it
    is the user's and stays."""
    tag = old.get("tagName")
    if not tag or tag in _CONTAINER_TAGS:
        return new
    kids = [c for c in new.get("components") or [] if isinstance(c, dict)]
    bare = (
        new.get("tagName") in ("section", "div")
        and set(_classes_of(new)) <= {"ds-section"}
        and not new.get("style")
        and set(new.get("attributes") or {}) <= {"class"}
    )
    if bare and len(kids) == 1 and kids[0].get("tagName") == tag:
        new = kids[0]
    old_id = (old.get("attributes") or {}).get("id")
    if old_id and new.get("tagName") == tag:
        attrs = new.get("attributes") if isinstance(new.get("attributes"), dict) else {}
        attrs.setdefault("id", old_id)
        new["attributes"] = attrs
    return new
