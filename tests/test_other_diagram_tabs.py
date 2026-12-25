"""A message can name a diagram in a tab that is not open: "in the warehouse diagram, rename Shelf to Rack".

The other tabs of the open diagram's type were invisible: the classifier saw one merged count per type, an edit looked
for the class in the open tab ("I couldn't find Shelf"), and a question was told there is no such diagram.
"""

import json

import pytest

pytest.importorskip("baf.core.session")

from app.state_bodies import _build_full_project_summary  # noqa: E402
from protocol.adapters import parse_assistant_request  # noqa: E402
from routing.unified_classifier import _workspace_summary_lines  # noqa: E402
from tests.conftest import make_session  # noqa: E402


def _tab(title: str, *classes: str) -> dict:
    nodes = [
        {"id": f"{title}-{name}", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
         "data": {"name": name, "attributes": [], "methods": []}}
        for name in classes
    ]
    return {"id": f"tab-{title}", "title": title,
            "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes, "edges": []}}


def _request(*tabs: dict, open_tab: int = 0):
    session = make_session("anything", active_model=tabs[open_tab]["model"], project_snapshot={
        "id": "p1", "name": "Shop", "currentDiagramType": "ClassDiagram",
        "currentDiagramIndices": {"ClassDiagram": open_tab}, "diagrams": {"ClassDiagram": list(tabs)},
    })
    return parse_assistant_request(session)


SHOP, WAREHOUSE = _tab("Shop", "Customer", "Order"), _tab("Warehouse", "Shelf", "Box")


def test_the_classifier_sees_which_tab_holds_what():
    lines = _workspace_summary_lines(_request(SHOP, WAREHOUSE).context)
    assert lines[:3] == [
        "- ClassDiagram: 2 tabs",
        '  - "Shop" (open): 2 class(es) (Customer, Order)',
        '  - "Warehouse": 2 class(es) (Shelf, Box)',
    ]


def test_one_tab_keeps_its_one_line():
    assert _workspace_summary_lines(_request(SHOP).context)[0] == "- ClassDiagram: 2 class(es) (Customer, Order)"


def test_a_question_sees_the_other_tabs_and_the_open_one_once():
    summary = _build_full_project_summary(_request(SHOP, WAREHOUSE))
    assert "Shelf" in summary and "Warehouse" in summary
    assert "### Active diagram: Class Diagram — Shop" in summary
    assert summary.count("Customer") == _build_full_project_summary(_request(SHOP)).count("Customer")


def test_a_project_with_one_tab_is_described_as_before():
    assert "### Active diagram: Class Diagram\n" in _build_full_project_summary(_request(SHOP))


def test_an_edit_aims_at_the_tab_it_names():
    from orchestrator.workspace_orchestrator import resolve_diagram_id
    from utilities.model_resolution import resolve_target_model

    request = _request(SHOP, WAREHOUSE)
    focus = request.context.gui_focus = {"page": "Home"}
    assert request.aim_at_tab("ClassDiagram", "Shop") and request.context.gui_focus is focus
    assert request.aim_at_tab("ClassDiagram", " warehouse ")
    assert request.context.gui_focus is None
    assert resolve_diagram_id(request, "ClassDiagram") == "tab-Warehouse"
    assert "Shelf" in json.dumps(resolve_target_model(request, "ClassDiagram"))


@pytest.mark.parametrize("tabs, title", [
    ((SHOP, WAREHOUSE), "Garage"),
    ((SHOP, WAREHOUSE, {**WAREHOUSE, "id": "tab-copy"}), "Warehouse"),
])
def test_an_unknown_or_ambiguous_title_leaves_the_open_tab(tabs, title):
    request = _request(*tabs)
    before = request.context.current_diagram_indices
    assert not request.aim_at_tab("ClassDiagram", title)
    assert request.context.current_diagram_indices == before
