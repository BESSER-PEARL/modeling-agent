"""Edits on Basic CRUD pages, the editor's default screens.

A Basic CRUD page is ``wrapper > div > [nav, main > [h1, p, table, buttons]]``
and its headings keep their text in text nodes. The outline read every such
page as one "section", so an edit could reach nothing but the whole page.
"""

import copy
import json
from pathlib import Path

import pytest

from diagram_handlers.types.gui_nocode_diagram_handler import (
    GUINoCodeDiagramHandler,
    _band_kind,
    _ensure_page_wrapper,
    _iter_section_components,
    _node_text,
    _section_label,
)

_FIXTURE = Path(__file__).parent / "fixtures" / "hotel_booking_reference_model.json"


@pytest.fixture
def handler():
    return GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)


@pytest.fixture
def model():
    project = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return copy.deepcopy(project["project"]["diagrams"]["GUINoCodeDiagram"][0]["model"])


def _page(model, name):
    return next(p for p in model["pages"] if p["name"] == name)


def _shell(model, name):
    return _ensure_page_wrapper(_page(model, name))["components"][0]


def _labels(model, name):
    wrapper = _ensure_page_wrapper(_page(model, name))
    return [_band_kind(c) or _section_label(c) for _p, _i, c in _iter_section_components(wrapper)]


def _apply(handler, model, **spec):
    names = [p["name"] for p in model["pages"]]
    return handler._apply_modification_spec(model, spec, names, None)


def test_outline_lists_the_parts_of_a_crud_page(handler, model):
    line = next(ln for ln in handler._page_outline(model).splitlines() if ln.startswith("- Guest:"))
    assert line == "- Guest: nav | Guest | Manage Guest data | Guest List"


def test_rename_reaches_a_heading_typed_in_the_editor(handler, model):
    model, message = _apply(
        handler, model, operation="rename_section", pageName="Booking",
        sectionTitle="Booking", newSectionTitle="Reservations",
    )
    assert "Renamed" in message
    heading = _shell(model, "Booking")["components"][1]["components"][0]
    assert _node_text(heading) == "Reservations"


def test_remove_takes_one_part_not_the_page(handler, model):
    before = _labels(model, "Booking")
    model, message = _apply(
        handler, model, operation="remove_section", pageName="Booking",
        sectionTitle="Manage Booking data",
    )
    assert "Removed" in message
    assert _labels(model, "Booking") == [label for label in before if label != "Manage Booking data"]
    assert before[:3] == ["nav", "Booking", "Manage Booking data"]


def test_appended_section_lands_in_the_page_main(handler, model):
    """It was appended next to the shell, below the full-height sidebar layout."""
    model, _ = _apply(handler, model, operation="append_section", pageName="Booking", section={
        "html": "<section class='ds-section'><h2 class='ds-heading'>Notes</h2><p>Late arrivals.</p></section>"})
    top = _ensure_page_wrapper(_page(model, "Booking"))["components"]
    assert len(top) == 1
    main = _shell(model, "Booking")["components"][1]
    assert _section_label(main["components"][-1]) == "Notes"


# -- the sidebar menu ---------------------------------------------------------

def _batch(*operations):
    class _Parsed:
        def model_dump(self):
            return {"operations": list(operations)}

    return lambda *a, **k: _Parsed()


def _nodes(node):
    if isinstance(node, dict):
        yield node
        for child in node.get("components") or []:
            yield from _nodes(child)


def _ids(model):
    return [
        n["attributes"]["id"] for p in model["pages"]
        for n in _nodes(_ensure_page_wrapper(p)) if "id" in (n.get("attributes") or {})
    ]


def _active_links(model, name):
    """Hrefs of the sidebar links that wear the active look (set in ``#id`` rules)."""
    rules = {
        r["selectors"][0][1:]: r["style"] for r in model["styles"]
        if r.get("selectors") and isinstance(r["selectors"][0], str)
    }
    nav = _shell(model, name)["components"][0]
    return [
        n["attributes"]["href"] for n in _nodes(nav)
        if n.get("type") == "link" and rules[n["attributes"]["id"]]["background"] != "transparent"
    ]


def test_added_page_gets_the_sidebar_shell(handler, model):
    """A page added to a Basic CRUD app came out blank: the sidebar sits in
    the shell, not at the top of the page."""
    handler.predict_structured = _batch({
        "operation": "add_page", "pageName": "Reports", "newPageName": "Reports",
        "section": {"html": "<section class='ds-section'><h2 class='ds-heading'>Reports</h2></section>"},
    })
    result = handler.generate_modification(
        "add a reports page", model, raw_request="add a reports page", class_metadata=None,
    )["model"]
    shell = _shell(result, "Reports")
    assert [k.get("tagName") for k in shell["components"]] == ["nav", "main"]
    assert _labels(result, "Reports") == ["nav", "Reports"]
    assert _active_links(result, "Reports") == ["/reports"]
    assert _active_links(result, "Guest") == ["/guest"]
    ids = _ids(result)
    assert len(ids) == len(set(ids))


def test_menu_is_copied_to_a_page_made_in_the_editor(handler, model):
    """BESSER #856: the menu of a Basic CRUD page could not be found ('nav'
    matched nothing), so nothing was copied."""
    model["pages"].append({
        "id": "about-1", "name": "About", "route_path": "/about",
        "frames": [{"component": {"type": "wrapper", "components": [
            {"tagName": "section", "attributes": {"id": "iabout"}, "components": [
                {"tagName": "h2", "type": "text", "components": [{"type": "textnode", "content": "About us"}]},
            ]},
        ]}}],
    })
    handler.predict_structured = _batch({"operation": "copy_section", "pageName": "Guest", "sectionTitle": "nav"})
    result = handler.generate_modification(
        "clone the menu on all pages", model, raw_request="clone the menu on all pages", class_metadata=None,
    )
    assert result["message"] == "Copied the navigation bar from **Guest** to **About**."
    shell = _shell(result["model"], "About")
    assert [k.get("tagName") for k in shell["components"]] == ["nav", "main"]
    assert _labels(result["model"], "About") == ["nav", "About us"]
    # The other pages keep their own menu, each with its own page active.
    assert _active_links(result["model"], "Booking") == ["/booking"]
    ids = _ids(result["model"])
    assert len(ids) == len(set(ids))
    again = handler.generate_modification(
        "clone the menu on all pages", copy.deepcopy(result["model"]),
        raw_request="clone the menu on all pages", class_metadata=None,
    )
    assert "model" not in again and "already on" in again["message"]


def test_recolor_wins_over_a_background_in_the_id_rule(handler, model):
    """The sidebar's gradient lives in its ``#id`` rule: the new colour was
    set next to it and the gradient still showed, under a 'changed' reply."""
    model, message = _apply(
        handler, model, operation="recolor_section", pageName="Guest", sectionTitle="nav", color="teal",
    )
    assert "Changed" in message
    nav = _shell(model, "Guest")["components"][0]
    rule = next(r for r in model["styles"] if r.get("selectors") == [f"#{nav['attributes']['id']}"])
    assert "background" not in rule["style"] and "background-image" not in rule["style"]
    assert nav["style"]["background-color"] == "#1abc9c"


@pytest.mark.parametrize("query, title, html, tag", [
    ("Manage Booking data", "Manage Booking data", "<p id='iavc1'>Manage your bookings here.</p>", "p"),
    ("Manage Booking data", "Manage Booking data", "<p>Manage your bookings here.</p>", "p"),
    ("Booking", "Bookings", "<h1>Bookings</h1>", "h1"),
])
def test_an_edited_part_stays_as_written(handler, model, query, title, html, tag):
    """edit_section on one part of a CRUD page, with the title the schema asks
    for: the p came back with an <h2> inside it, and a part without its id got
    class ds-section and the section padding."""
    model, message = _apply(
        handler, model, operation="edit_section", pageName="Booking", sectionTitle=query,
        section={"title": title, "html": html},
    )
    assert "Updated" in message
    part = next(c for c in _shell(model, "Booking")["components"][1]["components"] if c.get("tagName") == tag)
    assert not any(n.get("tagName") == "h2" for n in _nodes(part))
    assert "ds-section" not in str((part.get("attributes") or {}).get("class"))


def test_an_edited_table_part_stays_a_bare_table(handler, model):
    """The table of a CRUD page is a part of its own: rebuilt from its keep
    marker, it comes back as it was, not wrapped in a section."""
    table = copy.deepcopy(next(
        c for c in _shell(model, "Booking")["components"][1]["components"] if c.get("type") == "table"
    ))
    model, _ = _apply(
        handler, model, operation="edit_section", pageName="Booking", sectionTitle="Booking List",
        section={"title": "Booking List", "html": '<!--WIDGET:keep-0 table "Booking List"-->'},
    )
    assert table in _shell(model, "Booking")["components"][1]["components"]


@pytest.mark.parametrize("html", [
    '<section class="ds-section"><p>All reservations of the hotel</p></section>',
    "<p>All reservations of the hotel</p>",
])
def test_a_reworded_line_keeps_its_element(handler, model, html):
    """Live run on experimental, 2 Dec 2026: 'change the line Manage Booking
    data to ...' came back in 2 of 3 runs as a new ds-section holding a <p>
    without the id, so the line lost its #id style and gained band padding."""
    model, message = _apply(
        handler, model, operation="edit_section", pageName="Booking", sectionTitle="Manage Booking data",
        section={"title": "Manage Booking data", "html": html},
    )
    assert "Updated" in message
    main = _shell(model, "Booking")["components"][1]["components"]
    line = next(c for c in main if "All reservations of the hotel" in _node_text(c))
    assert line.get("tagName") == "p"
    assert line["attributes"]["id"] == "iavc1"


@pytest.mark.parametrize("html", [
    '<div class="ds-card" style="background:#fef3c7;padding:16px"><p>All reservations of the hotel</p></div>',
    '<a href="/booking"><p>All reservations of the hotel</p></a>',
])
def test_a_wrapper_the_user_asked_for_stays(handler, model, html):
    """Only a bare section band is the model's own wrapper: a card or a link
    around the line is what the user asked for."""
    model, _message = _apply(
        handler, model, operation="edit_section", pageName="Booking", sectionTitle="Manage Booking data",
        section={"title": "Manage Booking data", "html": html},
    )
    main = _shell(model, "Booking")["components"][1]["components"]
    line = next(c for c in main if "All reservations of the hotel" in _node_text(c))
    assert line.get("tagName") in ("div", "a")
