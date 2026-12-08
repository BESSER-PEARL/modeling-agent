"""GUI No-Code: page routes, buttons, CRUD forms and navigation wiring across pages."""

from __future__ import annotations

import copy
import logging
import re
from typing import Any

from .gui_blocks import _method_buttons_row
from .gui_forms_charts import _all_attributes, _is_required, _make_enum_select, _names_match, _resolve_class_binding
from .gui_html_converter import lift_actions_from_text, lift_controls_from_labels, splice_widget
from .gui_sections import _node_text
from .gui_widgets_base import (
    _classes_of,
    _clean_text,
    _ensure_page_wrapper,
    _human_label,
    _is_main,
    _model_page_routes,
    _navs,
    _page_band,
    _page_routes,
    _page_shell,
    _slug,
    _walk_nodes,
)

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("diagram_handlers.types.gui_nocode_diagram_handler")


def _route_table(model: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """``(page, route)`` for each page of *model*."""
    pages = [p for p in model.get("pages") or [] if isinstance(p, dict)]
    return list(zip(pages, _model_page_routes(pages)))


def _build_page_index(page_names: list[str]) -> list[dict[str, str]]:
    """Stable ``{name, id, route}`` per page; ids are unique and name-derived."""
    index: list[dict[str, str]] = []
    used: set = set()
    for name, route in zip(page_names, _page_routes(page_names)):
        base = f"page-{_slug(name) or 'page'}"
        page_id, n = base, 2
        while page_id in used:
            page_id, n = f"{base}-{n}", n + 1
        used.add(page_id)
        index.append({"name": name, "id": page_id, "route": route})
    return index


def _words(text: Any) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _contains_phrase(words: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(
        all(_names_match(words[i + j], phrase[j]) for j in range(n)) for i in range(len(words) - n + 1)
    )


def _find_page(
    ref: Any,
    page_index: list[dict[str, str]],
    class_pages: dict[str, dict[str, str]],
) -> dict[str, str] | None:
    """Resolve a route / page name / class name to a page entry."""
    ref = _clean_text(ref)
    if not ref:
        return None
    for page in page_index:
        if ref in (page["route"], page["id"]) or ref.lower() == page["name"].lower():
            return page
    path = ref.split("?")[0].strip("/#")
    candidates = [path] + [seg for seg in path.split("/") if seg]
    for cand in candidates:
        for page in page_index:
            if _names_match(cand, page["name"]):
                return page
        for class_name, page in class_pages.items():
            if _names_match(cand, class_name):
                return page
    return None


def _page_from_label(
    label: str,
    page_index: list[dict[str, str]],
    class_pages: dict[str, dict[str, str]],
    current: dict[str, str],
) -> dict[str, str] | None:
    """Infer a navigation target from visible text ("View all tasks" -> Tasks).

    Never returns the current page: a control that "navigates" to where the
    user already is does nothing.
    """
    words = _words(label)
    best, best_len = None, 0
    for page in page_index:
        phrase = _words(page["name"])
        if page is not current and len(phrase) > best_len and _contains_phrase(words, phrase):
            best, best_len = page, len(phrase)
    if best:
        return best
    for class_name, page in class_pages.items():
        if page is not current and any(_names_match(w, class_name) for w in words):
            return page
    return None


def _find_method(
    ref: Any,
    classes: list[dict[str, Any]],
) -> tuple | None:
    """``(class, method)`` whose method name matches *ref*, if unique."""
    key = _words(ref)
    hits = [(cls, m) for cls in classes for m in cls.get("methods", []) if key and _words(m.get("name")) == key]
    return hits[0] if len(hits) == 1 else None


def _method_from_label(label: str, classes: list[dict[str, Any]]) -> tuple | None:
    """``(class, method)`` whose name words all appear in *label*, if unique."""
    words = _words(label)
    hits = []
    for cls in classes:
        for m in cls.get("methods", []):
            mw = _words(m.get("name"))
            if mw and all(any(_names_match(w, x) for x in words) for w in mw):
                hits.append((cls, m))
    return hits[0] if len(hits) == 1 else None


def _make_method_button(node: dict[str, Any], cls: dict[str, Any], method: dict[str, Any], table_id: str) -> None:
    """Turn an authored button into a run-method action-button, in place.

    Same props as ``_action_button_component`` (the Basic CRUD encoding); the
    authored classes, content and style are kept so the design survives.
    """
    label = _node_text(node) or _human_label(method["name"])
    attrs = node.setdefault("attributes", {})
    attrs.update(
        {
            "type": "button",
            "data-button-label": label,
            "data-action-type": "run-method",
            "data-method-class": cls["id"],
            "data-method": method["id"],
            "data-instance-source": table_id,
            "instance-method": "true" if method.get("isInstanceMethod") else "false",
        }
    )
    node.update(
        {
            "type": "action-button",
            "button-label": label,
            "action-type": "run-method",
            "method-class": cls["id"],
            "method": method["id"],
            "instance-source": table_id,
            "confirmation-required": False,
        }
    )
    # An explicit style keeps the editor's action-button default look off it.
    node.setdefault("style", {})


def _make_navigate_button(node: dict[str, Any], page: dict[str, str]) -> None:
    """Turn an authored button into a navigate action-button, in place."""
    label = _node_text(node) or page["name"]
    attrs = node.setdefault("attributes", {})
    attrs.update(
        {
            "type": "button",
            "data-button-label": label,
            "data-action-type": "navigate",
            "data-target-screen": page["id"],
        }
    )
    node.update(
        {
            "type": "action-button",
            "button-label": label,
            "action-type": "navigate",
            "target-screen": f"page:{page['id']}",
        }
    )
    node.setdefault("style", {})


# Label verbs of a record button, and words that may stand in for the class
# ("Delete selected" next to the page's only table).
_CRUD_VERBS = {
    "add": "create",
    "new": "create",
    "create": "create",
    "edit": "update",
    "update": "update",
    "modify": "update",
    "delete": "delete",
    "remove": "delete",
}
_CRUD_FILLER = {"new", "selected", "record", "item", "entry", "row", "this", "the", "a", "an"}
# "Add to cart" / "Remove from list" link records; they do not create or delete one.
_CRUD_RELATION_WORDS = {"to", "from", "into", "onto"}


def _crud_intent(
    label: str,
    class_ref: Any,
    classes: list[dict[str, Any]],
    page_classes: list[dict[str, Any]],
) -> tuple | None:
    """``(action, class)`` for an "Add book" / "Edit" / "Delete loan" label.

    The class is the explicit ``data-class``, else the longest class name in
    the label, else - for a bare "Edit" / "Delete selected" - the page's only
    bound class.
    """
    words = _words(label)
    action = next((_CRUD_VERBS[w] for w in words if w in _CRUD_VERBS), None)
    if not action or _CRUD_RELATION_WORDS & set(words):
        return None
    cls = _resolve_class_binding({"className": class_ref}, classes) if _clean_text(class_ref) else None
    if cls is None:
        best = 0
        for candidate in classes:
            phrase = _words(candidate["name"])
            if len(phrase) > best and _contains_phrase(words, phrase):
                cls, best = candidate, len(phrase)
    if cls is None and len(page_classes) == 1 and all(w in _CRUD_VERBS or w in _CRUD_FILLER for w in words):
        cls = page_classes[0]
    return (action, cls) if cls else None


def _make_crud_button(node: dict[str, Any], action: str, cls: dict[str, Any], table_id: str) -> None:
    """Turn an authored button into a create/update/delete action-button, in place.

    The editor's own encoding: ``data-entity-class`` = the class id and, when
    the class's table is on this page, ``data-instance-source`` = its id. The
    generated app runs the action through that table (its add dialog, or the
    selected row); a create with no table here navigates to the table's page.
    """
    label = _node_text(node) or f"{action.title()} {cls['name']}"
    attrs = node.setdefault("attributes", {})
    attrs.update(
        {
            "type": "button",
            "data-button-label": label,
            "data-action-type": action,
            "data-entity-class": cls["id"],
        }
    )
    node.update(
        {
            "type": "action-button",
            "button-label": label,
            "action-type": action,
            "entity-class": cls["id"],
        }
    )
    if table_id:
        attrs["data-instance-source"] = table_id
        node["instance-source"] = table_id
    if action == "delete":
        # A string: the processor lowercases the flag
        node["confirmation-required"] = "true"
        node["confirmation-message"] = f"Delete the selected {cls['name'].lower()}?"
    node.setdefault("style", {})


# Form controls a create form posts (not its buttons or a search box).
_FORM_CONTROL_TAGS = ("input", "select", "textarea")
_NON_FIELD_INPUT_TYPES = {"submit", "button", "reset", "image", "hidden", "search"}


def _form_controls(form: dict[str, Any]) -> list[tuple]:
    """``(control node, names it goes by)`` for each field of *form*, in order.

    The names: its ``name``, ``id``, the text of its ``<label>`` (by ``for``,
    else the label right before it) and its placeholder.
    """
    label_for: dict[str, str] = {}
    nodes: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        nodes.append(node)
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("tagName") == "label" and attrs.get("for"):
            label_for[str(attrs["for"])] = _node_text(node)
        for child in node.get("components") or []:
            _walk(child)

    for child in form.get("components") or []:
        _walk(child)

    controls: list[tuple] = []
    pending = ""
    for node in nodes:
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        tag = node.get("tagName")
        if tag == "label":
            pending = "" if attrs.get("for") else _node_text(node)
        elif tag in _FORM_CONTROL_TAGS:
            if tag == "input" and str(attrs.get("type", "text")).lower() in _NON_FIELD_INPUT_TYPES:
                continue
            ref = str(attrs.get("id") or attrs.get("name") or "")
            label = label_for.get(ref) or pending
            names = [attrs.get("name"), attrs.get("id"), label, attrs.get("placeholder")]
            controls.append((node, [n for n in names if _clean_text(n)]))
            pending = ""
    return controls


def _control_attribute(names: list[str], attrs: list[dict[str, Any]]) -> dict[str, Any] | None:
    for name in names:
        attr = next((a for a in attrs if _names_match(a["name"], name)), None)
        if attr:
            return attr
    return None


def _bind_form(form: dict[str, Any], classes: list[dict[str, Any]]) -> None:
    """Bind an authored ``<form>`` to the class it creates records of, in place.

    The class is the form's ``data-class``, else the one class whose own (then
    also inherited) attributes name every field. It is bound only when its
    fields cover every attribute a new record needs, so a search, login or
    lookup form stays a plain form. Binding sets ``data-source`` = the class
    id and renames each field after its attribute.
    """
    attrs = form.get("attributes") if isinstance(form.get("attributes"), dict) else {}
    if attrs.get("data-source"):
        return  # already bound
    class_ref = attrs.pop("data-class", None)
    controls = _form_controls(form)
    if not controls:
        return
    if _clean_text(class_ref):
        cls = _resolve_class_binding({"className": class_ref}, classes)
    else:
        cls = None
        for scope in (lambda c: c.get("attributes", []), lambda c: _all_attributes(c, classes)):
            matches = [c for c in classes if all(_control_attribute(names, scope(c)) for _, names in controls)]
            if matches:
                cls = matches[0] if len(matches) == 1 else None
                break
    if cls is None:
        return
    class_attrs = _all_attributes(cls, classes)
    fields = [(node, _control_attribute(names, class_attrs)) for node, names in controls]
    covered = {attr["name"] for _, attr in fields if attr}
    if any(_is_required(a) and a["name"] not in covered for a in class_attrs):
        logger.info("[GUINoCode] form fields do not cover %s; left unbound", cls["name"])
        return
    attrs["data-source"] = cls["id"]
    form["attributes"] = attrs
    required_groups = set()
    for node, attr in fields:
        if attr:
            control_attrs = node.setdefault("attributes", {})
            control_attrs["name"] = attr["name"]
            # A radio group already offers its choices; a checkbox sends false unticked
            control_type = str(control_attrs.get("type", "")).lower()
            choice = control_type in ("radio", "checkbox")
            if attr.get("enumLiterals") and node.get("tagName") in ("input", "select") and not choice:
                _make_enum_select(node, attr)
            # One required radio makes HTML require a choice from its whole group
            radio_group = control_type == "radio" and attr["name"] not in required_groups
            if _is_required(attr) and (not choice or radio_group):
                control_attrs["required"] = "required"
                required_groups.add(attr["name"])


def _wire_page_actions(
    components: list[dict[str, Any]],
    current: dict[str, str],
    page_index: list[dict[str, str]],
    class_pages: dict[str, dict[str, str]],
    class_metadata: list[dict[str, Any]] | None,
) -> None:
    """Wire links, buttons and method rows on one page's component tree, in place."""
    classes_by_id = {c["id"]: c for c in (class_metadata or [])}
    all_classes = list(classes_by_id.values())

    entries: list[tuple] = []  # (node, parent list, the <form> it is in or None)

    def _collect(items: list[Any], form: dict[str, Any] | None) -> None:
        for node in items:
            if not isinstance(node, dict):
                continue
            entries.append((node, items, form))
            children = node.get("components")
            if isinstance(children, list):
                _collect(children, node if node.get("tagName") == "form" else form)

    _collect(components, None)

    # 1. Give each bound table a stable id so method buttons can target it.
    first_table: dict[str, tuple] = {}
    new_tables: set = set()  # class ids whose table had no id: built in this pass
    page_slug = _slug(current["name"]) or "page"
    used_ids: set = set()
    for node, parent, _ in entries:
        if node.get("type") != "table":
            continue
        attrs = node.setdefault("attributes", {})
        class_id = attrs.get("data-source")
        if class_id not in classes_by_id:
            continue
        base = attrs.get("id") or f"table-{_slug(classes_by_id[class_id]['name'])}-{page_slug}"
        table_id, n = base, 2
        while table_id in used_ids:
            table_id, n = f"{base}-{n}", n + 1
        used_ids.add(table_id)
        if class_id not in first_table and not attrs.get("id"):
            new_tables.add(class_id)
        attrs["id"] = table_id
        first_table.setdefault(class_id, (table_id, node, parent))
    page_classes = [classes_by_id[cid] for cid in first_table]

    # 2. Forms that create a record of a class post it.
    for node, _, _ in entries:
        if node.get("tagName") == "form" and all_classes:
            _bind_form(node, all_classes)

    # 3. Authored buttons and links.
    wired: set = set()
    for node, _, form in entries:
        in_form = form is not None
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("type") == "action-button":
            # The editor also keeps these as data-* attributes.
            method_class = node.get("method-class") or attrs.get("data-method-class")
            method_id = node.get("method") or attrs.get("data-method") or attrs.get("data-method-name")
            if method_class and method_id:
                wired.add((method_class, method_id))
            continue
        tag = node.get("tagName")
        if tag == "button":
            method_ref = attrs.pop("data-method", None)
            class_ref = attrs.pop("data-class", None)
            page_ref = attrs.pop("data-page", None) or attrs.pop("data-target", None)
            label = _node_text(node)
            is_submit = str(attrs.get("type", "submit")).lower() == "submit"
            form_bound = in_form and bool((form.get("attributes") or {}).get("data-source"))
            if in_form and is_submit and not method_ref and (form_bound or not page_ref):
                continue  # the form's own submit
            hit = target = None
            if method_ref:
                scope = all_classes
                if class_ref:
                    cls = _resolve_class_binding({"className": class_ref}, all_classes)
                    scope = [cls] if cls else []
                hit = _find_method(method_ref, scope) or _find_method(method_ref, page_classes)
                if not hit:
                    logger.warning("[GUINoCode] button method %r not in the class diagram", method_ref)
            crud = None
            if not method_ref:
                crud = _crud_intent(label, class_ref, all_classes, page_classes)
                # Without an explicit page, a label naming a method runs it
                if crud and not page_ref and _method_from_label(label, page_classes):
                    crud = None
            if crud:
                action, cls = crud
                table_id = first_table.get(cls["id"], ("",))[0]
                # Update/delete act on the selected row of a table on this page;
                # create opens the add dialog of the class's table, here or on its page.
                if table_id or (action == "create" and cls["name"] in class_pages):
                    _make_crud_button(node, action, cls, table_id)
                    continue
            if not hit and page_ref:
                target = _find_page(page_ref, page_index, class_pages)
            if not hit and not target:
                hit = _method_from_label(label, page_classes)
                if not hit:
                    target = _page_from_label(label, page_index, class_pages, current)
            if hit:
                cls, method = hit
                table_id = first_table.get(cls["id"], ("",))[0]
                if table_id:
                    _make_method_button(node, cls, method, table_id)
                    wired.add((cls["id"], method["id"]))
                    continue
                # The generated app calls every method as '/x/{x_id}/methods/..'
                # on the row selected in the class's table; with no table here
                # the id is never filled in. Send the user to that table's page.
                target = class_pages.get(cls["name"])
                if target is current:
                    target = None
            if target:
                _make_navigate_button(node, target)
        elif tag == "a" or node.get("type") == "link":
            href = _clean_text(attrs.get("href"))
            page_ref = attrs.pop("data-page", None)
            if href.startswith("#") and len(href) > 1 and not _find_page(href, page_index, {}):
                continue  # an in-page anchor
            target = (
                _find_page(page_ref, page_index, class_pages)
                or (_find_page(href, page_index, class_pages) if href not in ("", "#") else None)
                or _page_from_label(_node_text(node), page_index, class_pages, current)
            )
            if target:
                attrs["href"] = target["route"]
            else:
                # No better target: stay on this page. An empty/'#' href is
                # rendered as '/', which silently jumps to the start page.
                logger.info("[GUINoCode] link %r has no page target", _node_text(node)[:40])
                attrs["href"] = current["route"]
            node["attributes"] = attrs

    # 4. Basic CRUD parity: every method of a bound class gets a button.
    # The table records the methods it gave one, so a button the user removed
    # stays removed and a method added to the class later gets one.
    for class_id, (table_id, node, parent) in first_table.items():
        cls = classes_by_id[class_id]
        methods = cls.get("methods", [])
        record = node["attributes"].get("data-method-buttons")
        if record is None and class_id not in new_tables:
            given = {m["id"] for m in methods}  # a table from before the record: left as it is
        else:
            given = set(str(record or "").split())
        node["attributes"]["data-method-buttons"] = " ".join(m["id"] for m in methods)
        missing = [m for m in methods if (class_id, m["id"]) not in wired and m["id"] not in given]
        row = _method_buttons_row({**cls, "methods": missing}, table_id=table_id) if missing else None
        if row:
            pos = next(i for i, item in enumerate(parent) if item is node)
            parent.insert(pos + 1, row)


def _class_host_pages(
    pages_spec: list[dict[str, Any]],
    page_index: list[dict[str, str]],
    class_metadata: list[dict[str, Any]] | None,
) -> dict[str, dict[str, str]]:
    """Class name -> the first page with an editable table of it (where its
    records are created and edited), else with any table of it, so "Add book"
    can navigate there."""
    hosts: dict[str, dict[str, str]] = {}
    read_only: dict[str, dict[str, str]] = {}
    for page, entry in zip(pages_spec, page_index):
        for section in page.get("sections") or []:
            bind = section.get("bind") if isinstance(section, dict) else None
            if not isinstance(bind, dict) or bind.get("kind") not in ("table", "dashboard"):
                continue
            cls = _resolve_class_binding({"className": bind.get("className")}, class_metadata)
            if cls and bind.get("className"):
                (read_only if bind.get("editable") is False else hosts).setdefault(cls["name"], entry)
    return {**read_only, **hosts}


def _wire_model_actions(
    model: dict[str, Any],
    class_metadata: list[dict[str, Any]] | None,
) -> None:
    """Run the page action pass over every page of a whole GUI model, in place.

    Used after a modification, so links and buttons resolve against all pages,
    old and new. Existing page and table ids are kept and wired buttons are
    skipped, so a model that is already wired comes out unchanged.
    """
    pages = [p for p in model.get("pages") or [] if isinstance(p, dict)]
    used = {p["id"] for p in pages if isinstance(p.get("id"), str) and p["id"]}
    page_index: list[dict[str, str]] = []
    new_ids: set = set()  # a page a modification added has no id yet
    for page in pages:
        name = _clean_text(page.get("name"), fallback="Page")
        if not (isinstance(page.get("id"), str) and page["id"]):
            base = f"page-{_slug(name) or 'page'}"
            page_id, n = base, 2
            while page_id in used:
                page_id, n = f"{base}-{n}", n + 1
            used.add(page_id)
            new_ids.add(page_id)
            page["id"] = page_id
        page_index.append({"name": name, "id": page["id"]})
    for entry, route in zip(page_index, _model_page_routes(pages)):
        entry["route"] = route

    classes_by_id = {c["id"]: c for c in (class_metadata or [])}
    wrappers = [_ensure_page_wrapper(p) for p in pages]
    class_pages: dict[str, dict[str, str]] = {}

    def _find_tables(node: Any, entry: dict[str, str]) -> None:
        if not isinstance(node, dict):
            return
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("type") == "table" and attrs.get("data-source") in classes_by_id:
            pages = read_only_pages if attrs.get("action-buttons") == "false" else class_pages
            pages.setdefault(classes_by_id[attrs["data-source"]]["name"], entry)
        for child in node.get("components") or []:
            _find_tables(child, entry)

    read_only_pages: dict[str, dict[str, str]] = {}
    for wrapper, entry in zip(wrappers, page_index):
        _find_tables(wrapper, entry)
    # A read-only table's page hosts its class only when no table of it is editable
    for name, entry in read_only_pages.items():
        class_pages.setdefault(name, entry)
    if new_ids and len(new_ids) < len(page_index):
        _add_new_pages_to_navs(wrappers, page_index, new_ids, model)
    for wrapper, entry in zip(wrappers, page_index):
        # Designs saved before these fixes still carry surplus widget markers
        # and links in text tags, and both survive the editor round-trip.
        wrapper["components"], _ = splice_widget(wrapper["components"])
        lift_actions_from_text(wrapper["components"])
        lift_controls_from_labels(wrapper["components"])
        _wire_page_actions(wrapper["components"], entry, page_index, class_pages, class_metadata)


def _is_link(node: Any) -> bool:
    return isinstance(node, dict) and (node.get("tagName") == "a" or node.get("type") == "link")


def _point_link(link: dict[str, Any], page: dict[str, str], relabel: bool = True) -> None:
    """Aim *link* at *page*; with *relabel*, its first text becomes the page name."""
    attrs = link.setdefault("attributes", {})
    attrs["href"] = page["route"]
    if "data-navigate-to" in attrs:
        attrs["data-navigate-to"] = page["route"].strip("/")
    if not relabel:
        return

    def _first_text(node: dict[str, Any]) -> bool:
        if isinstance(node.get("content"), str) and node["content"].strip():
            node["content"] = page["name"]
            return True
        return any(isinstance(c, dict) and _first_text(c) for c in node.get("components") or [])

    if not _first_text(link):
        link["content"] = page["name"]


def _single_link(node: Any) -> dict[str, Any] | None:
    """The link that *node* is, or wraps as its only element (``li > a``)."""
    while isinstance(node, dict):
        if _is_link(node):
            return node
        kids = [k for k in node.get("components") or [] if isinstance(k, dict) and k.get("type") != "textnode"]
        if len(kids) != 1:
            return None
        node = kids[0]
    return None


def _nav_entries(nav: dict[str, Any], routes: dict[str, Any]) -> list[tuple]:
    """``(entry, parent list, link)`` for each page link in *nav*; the entry is
    the link or its single-child wrapper."""
    found: list[tuple] = []

    def _walk(items: Any) -> None:
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            link = _single_link(item)
            if link is not None and (link.get("attributes") or {}).get("href") in routes:
                found.append((item, items, link))
            elif not _is_link(item):
                _walk(item.get("components"))

    _walk(nav.get("components"))
    return found


def _page_list_entries(nav: dict[str, Any], routes: dict[str, dict[str, str]]) -> list[tuple]:
    """The nav's page entries when it lists pages, else ``[]``.

    A page list names 2+ pages by their names; a nav of task links ("Manage
    booking", "Staff sign in") that happen to open pages is not one.
    """
    entries = _nav_entries(nav, routes)
    named = {
        href
        for _, _, link in entries
        for href in [link["attributes"]["href"]]
        if _node_text(link).lower() == routes[href]["name"].lower()
    }
    return entries if len(named) >= 2 else []


def _swap_look(a: dict[str, Any], b: dict[str, Any]) -> None:
    """Swap the style and classes of two components."""
    for key in ("style", "classes"):
        if key in a or key in b:
            a[key], b[key] = b.get(key), a.get(key)
    aa, ba = a.setdefault("attributes", {}), b.setdefault("attributes", {})
    if "class" in aa or "class" in ba:
        aa["class"], ba["class"] = ba.get("class"), aa.get("class")
    for node, attrs in ((a, aa), (b, ba)):
        for key in ("style", "classes"):
            if key in node and node[key] is None:
                del node[key]
        if "class" in attrs and attrs["class"] is None:
            del attrs["class"]


def _list_pages(
    nav: dict[str, Any],
    routes: dict[str, Any],
    current_route: str,
    new_pages: list[dict[str, str]],
    model: dict[str, Any] | None = None,
) -> None:
    """Add an entry for each of *new_pages* (``{name, route}``) to *nav*, the
    nav of the page at *current_route*, when it lists pages and lacks it. With
    *model*, the nav is in the model and the entry gets its own ids."""
    entries = _page_list_entries(nav, routes)
    if not entries:
        return
    listed = {link["attributes"]["href"] for _, _, link in entries}
    # Copy an entry for another page so the active look stays put.
    item, parent, _ = next(
        (e for e in reversed(entries) if e[2]["attributes"]["href"] != current_route),
        entries[-1],
    )
    pos = max(i for i, x in enumerate(parent) if any(x is e[0] for e in entries))
    for page in new_pages:
        if page["route"] in listed:
            continue
        clone = copy.deepcopy(item)
        _point_link(_single_link(clone), page)
        if model is not None:
            _fresh_ids(clone, model)
        pos += 1
        parent.insert(pos, clone)


def _add_new_pages_to_navs(
    wrappers: list[dict[str, Any]],
    page_index: list[dict[str, str]],
    new_ids: set,
    model: dict[str, Any],
) -> None:
    """List pages a modification added in every nav that lists pages, and give
    a new page without a nav or footer a copy of a sibling's."""
    routes = {p["route"]: p for p in page_index}
    new_pages = [p for p in page_index if p["id"] in new_ids]
    for wrapper, current in zip(wrappers, page_index):
        for nav in _navs(wrapper):
            _list_pages(nav, routes, current["route"], new_pages, model)

    for kind in ("nav", "footer"):
        sibling = next(
            (
                (band[1], entry, _shell_holding(wrapper, band[1]))
                for wrapper, entry in zip(wrappers, page_index)
                if entry["id"] not in new_ids
                for band in [_page_band(wrapper, kind)]
                if band
            ),
            None,
        )
        if sibling is None:
            continue
        band_src, sibling_page, src_shell = sibling
        for wrapper, entry in zip(wrappers, page_index):
            if entry["id"] not in new_ids or _page_band(wrapper, kind) or (kind == "nav" and _navs(wrapper)):
                continue
            band = _band_copy(band_src, routes, sibling_page["route"], entry["route"])
            _fresh_ids(band, model)
            _place_band(model, wrapper, band, kind, src_shell)


def _band_copy(src: dict[str, Any], routes: dict[str, Any], src_route: str, dst_route: str) -> dict[str, Any]:
    """A copy of *src* for another page: the look of the entry of its own page
    (the active one) moves to the entry of the page it goes to."""
    twin = copy.deepcopy(src)
    links = {link["attributes"]["href"]: link for _, _, link in _nav_entries(twin, routes)}
    if src_route in links and dst_route in links:
        a, b = links[src_route], links[dst_route]
        _swap_look(a, b)
        # A look kept in ``#id`` style rules moves with the id.
        if a["attributes"].get("id") and b["attributes"].get("id"):
            a["attributes"]["id"], b["attributes"]["id"] = b["attributes"]["id"], a["attributes"]["id"]
    return twin


def _shell_holding(wrapper: dict[str, Any], comp: dict[str, Any]) -> dict[str, Any] | None:
    """The app shell of the page when *comp* is one of its children, else None."""
    shell = _page_shell(wrapper)
    return shell if shell and any(kid is comp for kid in shell["components"]) else None


def _place_band(
    model: dict[str, Any],
    wrapper: dict[str, Any],
    band: dict[str, Any],
    kind: str,
    src_shell: dict[str, Any] | None,
) -> None:
    """Put the new *band* on a page: a nav at the top, a footer at the bottom.
    A nav taken from the app shell *src_shell* of its page brings a copy of
    that shell, with the page's content in its ``<main>``."""
    shell = _page_shell(wrapper)
    if kind == "footer":
        wrapper["components"].append(band)
    elif shell:
        shell["components"].insert(0, band)
    elif src_shell:

        def bare(node: dict[str, Any]) -> dict[str, Any]:
            return {k: copy.deepcopy(v) for k, v in node.items() if k != "components"}

        kids = [k for k in src_shell["components"] if isinstance(k, dict)]
        main = bare(next(k for k in kids if _is_main(k)))
        frame = {**bare(src_shell), "components": [main]}
        _fresh_ids(frame, model)
        main["components"] = wrapper["components"]
        nav_first = next(k for k in kids if k.get("tagName") == "nav" or _is_main(k)).get("tagName") == "nav"
        frame["components"] = [band, main] if nav_first else [main, band]
        wrapper["components"] = [frame]
    else:
        wrapper["components"].insert(0, band)


def _reid(node: dict[str, Any], new_id) -> list[tuple[str, str]]:
    """Rename each ``attributes.id`` under *node* to ``new_id(old)``, with the
    references to it inside *node*. Returns ``(old, new)`` per component."""
    nodes = list(_walk_nodes(node))
    pairs: list[tuple[str, str]] = []
    for item in nodes:
        attrs = item.get("attributes")
        if isinstance(attrs, dict) and isinstance(attrs.get("id"), str) and attrs["id"]:
            pairs.append((attrs["id"], new_id(attrs["id"])))
            attrs["id"] = pairs[-1][1]
    renamed = dict(reversed(pairs))  # a reference follows the first component of an id
    for item in nodes:
        attrs = item.get("attributes")
        for holder, key in ((attrs, "for"), (attrs, "data-instance-source"), (item, "instance-source")):
            if isinstance(holder, dict) and isinstance(holder.get(key), str) and holder[key] in renamed:
                holder[key] = renamed[holder[key]]
    return pairs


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


def _id_of_rule(rule: Any) -> str | None:
    """The id a style rule selects alone, else None: ``selectors: ["#id"]``,
    a selector object ``{"name": id, "type": 2}``, or ``selectorsAdd: "#id"``
    (as _parse_llm_css writes it)."""
    if not isinstance(rule, dict):
        return None
    selectors = rule.get("selectors") or []
    if isinstance(selectors, list) and len(selectors) == 1:
        sel = selectors[0]
        if isinstance(sel, str) and sel.startswith("#"):
            return sel[1:]
        if isinstance(sel, dict) and sel.get("type") == 2 and isinstance(sel.get("name"), str):
            return sel["name"]
        return None
    add = rule.get("selectorsAdd")
    if not selectors and isinstance(add, str) and re.fullmatch(r"#[-\w]+", add.strip()):
        return add.strip()[1:]
    return None


def _rule_for_id(rule: dict[str, Any], new: str) -> dict[str, Any]:
    """A copy of the ``#id`` rule *rule* that selects the id *new*, in the same form."""
    twin = copy.deepcopy(rule)
    if twin.get("selectors"):
        sel = twin["selectors"][0]
        twin["selectors"] = [{**sel, "name": new} if isinstance(sel, dict) else f"#{new}"]
    else:
        twin["selectorsAdd"] = f"#{new}"
    return twin


def _model_ids(model: dict[str, Any]) -> set:
    """Every ``attributes.id`` on the model's pages."""
    return {
        item["attributes"]["id"]
        for page in model.get("pages") or []
        if isinstance(page, dict)
        for item in _walk_nodes(_ensure_page_wrapper(page))
        if isinstance(item.get("attributes"), dict) and "id" in item["attributes"]
    }


def _fresh_ids(node: dict[str, Any], model: dict[str, Any]) -> None:
    """Give each id in the copy *node* a new one, with a copy of its ``#id``
    style rules: the editor keeps one component per id and drops the rest."""
    used = _model_ids(model)

    def new_id(old: str) -> str:
        n = 2
        while f"{old}-{n}" in used:
            n += 1
        used.add(f"{old}-{n}")
        return f"{old}-{n}"

    pairs = _reid(node, new_id)
    styles: list[Any] = []
    for rule in model.get("styles") or []:
        styles.append(rule)
        styles += [_rule_for_id(rule, new) for old, new in pairs if old == _id_of_rule(rule)]
    model["styles"] = styles


def _drop_id_rules(node: dict[str, Any], model: dict[str, Any]) -> None:
    """Remove the ``#id`` style rules of the ids in *node*, a component that
    left the model, unless a component still in the model carries that id."""
    ids = {old for old, _new in _reid(copy.deepcopy(node), lambda old: old)} - _model_ids(model)
    model["styles"] = [rule for rule in model.get("styles") or [] if _id_of_rule(rule) not in ids]


def _without_ids(node: dict[str, Any], model: dict[str, Any]) -> tuple:
    """*node* with each id replaced by its position, and the style of those
    ids: equal for two copies of one component."""
    twin = copy.deepcopy(node)
    seen: list[str] = []
    _reid(twin, lambda old: seen.append(old) or f"#{len(seen)}")
    rules = [
        [
            {k: v for k, v in rule.items() if k not in ("selectors", "selectorsAdd")}
            for rule in model.get("styles") or []
            if _id_of_rule(rule) == old
        ]
        for old in seen
    ]
    return twin, rules


def _drop_nav_entries(
    model: dict[str, Any],
    before: list[tuple[dict[str, Any], str]],
    gone: dict[str, Any],
) -> None:
    """Remove the entries of the deleted page *gone* from every nav that lists
    pages; *before* is the route table of the model before the deletion."""
    routes = {route: {"name": _clean_text(page.get("name"))} for page, route in before}
    route = next(route for page, route in before if page is gone)
    for page in model.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for nav in _navs(_ensure_page_wrapper(page)):
            for item, parent, link in _page_list_entries(nav, routes):
                if link["attributes"]["href"] == route:
                    parent.remove(item)


def _retarget_links(
    model: dict[str, Any],
    before: list[tuple[dict[str, Any], str]],
    renamed: dict[str, Any] | None = None,
    old_name: str = "",
) -> None:
    """Point the links of each page whose route changed since *before* (the
    route table of the model before the change) at its new route. A link to
    the *renamed* page labelled with its *old_name*, like a nav entry, takes
    the new name."""
    after = {id(page): route for page, route in _route_table(model)}
    moved = {
        route: page for page, route in before if id(page) in after and (after[id(page)] != route or page is renamed)
    }

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        attrs = node.get("attributes")
        if isinstance(attrs, dict) and attrs.get("href") in moved:
            page = moved[attrs["href"]]
            _point_link(
                node,
                {"name": _clean_text(page.get("name")), "route": after[id(page)]},
                relabel=page is renamed and _node_text(node) == old_name,
            )
            return
        for child in node.get("components") or []:
            _walk(child)

    for page in model.get("pages") or []:
        if isinstance(page, dict):
            _walk(_ensure_page_wrapper(page))
