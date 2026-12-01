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
    return [_section_label(c) for _p, _i, c in _iter_section_components(wrapper)]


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


def test_appended_section_lands_in_the_page_main(handler, model):
    """It was appended next to the shell, below the full-height sidebar layout."""
    model, _ = _apply(handler, model, operation="append_section", pageName="Booking", section={
        "html": "<section class='ds-section'><h2 class='ds-heading'>Notes</h2><p>Late arrivals.</p></section>"})
    top = _ensure_page_wrapper(_page(model, "Booking"))["components"]
    assert len(top) == 1
    main = _shell(model, "Booking")["components"][1]
    assert _section_label(main["components"][-1]) == "Notes"
