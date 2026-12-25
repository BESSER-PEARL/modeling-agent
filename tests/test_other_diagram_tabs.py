"""A message can name a diagram in a tab that is not open: "in the warehouse diagram, rename Shelf to Rack".

The other tabs of the open diagram's type were invisible: the classifier saw one merged count per type, an edit looked
for the class in the open tab ("I couldn't find Shelf"), and a question was told there is no such diagram.
"""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("baf.core.session")

from app import confirmation  # noqa: E402
from app.state_bodies import _build_full_project_summary  # noqa: E402
from common import pending_dialogs  # noqa: E402
from common.pending_dialogs import PENDING_COMPLETE_SYSTEM  # noqa: E402
from common.session_keys import UNIFIED_CLASSIFICATION  # noqa: E402
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler  # noqa: E402
from execution import model_operations as modeling, planning  # noqa: E402
from execution.tabs import aim  # noqa: E402
from orchestrator.workspace_orchestrator import resolve_diagram_id  # noqa: E402
from protocol.adapters import parse_assistant_request  # noqa: E402
from routing.unified_classifier import UnifiedClassification, _post_validate, _workspace_summary_lines  # noqa: E402
from schemas import ClassModificationResponse  # noqa: E402
from tests.conftest import FakeSession, make_session  # noqa: E402
from utilities.model_resolution import resolve_target_model  # noqa: E402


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
    request = _request(SHOP, WAREHOUSE)
    focus = request.context.gui_focus = {"page": "Home"}
    assert aim(request, "ClassDiagram", "Shop") is None and request.context.gui_focus is focus
    assert aim(request, "ClassDiagram", " warehouse ") is None
    assert request.context.gui_focus is None
    assert resolve_diagram_id(request, "ClassDiagram") == "tab-Warehouse"
    assert "Shelf" in json.dumps(resolve_target_model(request, "ClassDiagram"))


@pytest.mark.parametrize("tabs, title, asked", [
    ((SHOP, WAREHOUSE), "Garage", "Which one do you mean: **Shop** (open), **Warehouse**?"),
    ((SHOP, WAREHOUSE, {**WAREHOUSE, "id": "tab-copy"}), "Warehouse", "2 Class Diagram tabs are called **Warehouse**"),
])
def test_an_unknown_or_ambiguous_title_is_asked_about(tabs, title, asked):
    """The edit went to the open tab, a diagram the user had not named."""
    request = _request(*tabs)
    before = request.context.current_diagram_indices
    assert asked in aim(request, "ClassDiagram", title)
    assert request.context.current_diagram_indices == before


@pytest.mark.parametrize("stored, said", [
    ("Entrep\u00f4t", "Entrepo\u0302t"), ("My  stock ", "my stock"), ("", "untitled"),
])
def test_a_title_is_found_however_it_is_typed(stored, said):
    request = _request(SHOP, {**WAREHOUSE, "title": stored})
    assert aim(request, "ClassDiagram", said) is None
    assert resolve_diagram_id(request, "ClassDiagram") == "tab-Warehouse"


def test_the_only_tab_is_meant_whatever_the_title():
    assert aim(_request(SHOP), "ClassDiagram", "Garage") is None


REMOVE_BOX = {"action": "remove_element", "target": {"className": "Box"}, "changes": None}


@pytest.fixture
def turn(monkeypatch):
    """Run one edit whose verdict names *tab*; returns ``(session, replies)``."""
    classes = ClassDiagramHandler(llm=None)
    edits = []
    classes.predict_structured = lambda *a, **k: ClassModificationResponse.model_validate({"modifications": edits})
    monkeypatch.setattr(modeling.ctx, "diagram_factory", SimpleNamespace(get_handler=lambda _type: classes))
    replies = []
    for module in (modeling, planning, confirmation):
        monkeypatch.setattr(module, "reply_payload", lambda _s, payload: replies.append(payload))
        monkeypatch.setattr(module, "reply_message", lambda _s, text: replies.append({"message": text}))
    monkeypatch.setattr(modeling, "reply_progress", lambda *a, **k: None)
    monkeypatch.setattr(modeling, "build_workspace_context_block", lambda *a, **k: "")

    def run(request, tab, *wanted, diagram_type="ClassDiagram", also=()):
        edits[:] = wanted
        session = FakeSession()
        session.set(UNIFIED_CLASSIFICATION, _post_validate(UnifiedClassification(
            intent="modify_model_intent", target_diagram_type=diagram_type, target_tab=tab,
            also_diagram_types=list(also), reply_language="en", reason="x"), request.message))
        planning.execute_planned_operations(session, request, "modify_model")
        return session, replies

    return run


def _screens(request, *titles, open_tab=0):
    """*request* in a project that also has these tabs of screens."""
    request.context.project_snapshot["diagrams"]["GUINoCodeDiagram"] = [
        {"id": f"gui-{t}", "title": t, "model": {"pages": [{"name": "Home"}], "styles": []}} for t in titles]
    request.context.current_diagram_indices = {**(request.context.current_diagram_indices or {}), "GUINoCodeDiagram": open_tab}
    return request


def test_an_edit_for_a_tab_that_is_not_there_changes_nothing(turn):
    _, replies = turn(_request(SHOP, WAREHOUSE), "Warehouse diagram", REMOVE_BOX)
    assert len(replies) == 1 and "Which one do you mean" in replies[0]["message"]


def test_screens_that_are_not_open_are_not_edited(turn):
    """The editor merges an edit of the screens into the open tab: the page stayed and the reply said it was removed."""
    request = _screens(_request(SHOP), "Shop screens", "Admin screens")
    _, replies = turn(request, "Admin screens", diagram_type="GUINoCodeDiagram")
    assert len(replies) == 1 and "**Admin screens** are not open" in replies[0]["message"]
    assert resolve_diagram_id(request, "GUINoCodeDiagram") == "gui-Shop screens"


SMALL = [_tab("Shop", "Order"), _tab("Warehouse", "Box")]


def test_the_question_before_a_deletion_names_the_tab(turn):
    session, replies = turn(_request(*SMALL), "Warehouse", REMOVE_BOX)
    assert "of your ClassDiagram in the **Warehouse** tab: **Box**" in replies[0]["message"]
    assert confirmation._answer_destructive_modify(
        session, pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM), _request(*SMALL), None, "hm")
    assert "in the **Warehouse** tab: **Box**" in replies[1]["message"]


def test_a_confirmed_deletion_is_not_sent_when_its_tab_is_gone(turn):
    session, replies = turn(_request(*SMALL), "Warehouse", REMOVE_BOX)
    pending = pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
    assert confirmation._answer_destructive_modify(session, pending, _request(SMALL[0]), None, "yes")
    assert "no longer in the project" in replies[-1]["message"] and len(replies) == 2
    assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)


def test_a_step_that_waited_goes_to_the_tab_it_was_planned_for(turn, monkeypatch):
    """The deletion question comes first; the screens open when it is answered are others."""
    session, _ = turn(_screens(_request(*SMALL), "Shop screens", "Admin screens", open_tab=1),
                      "Warehouse", REMOVE_BOX, also=("GUINoCodeDiagram",))
    pending = pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
    assert [op["tabId"] for op in pending["remaining_operations"]] == ["gui-Admin screens"]
    replies = []
    monkeypatch.setattr(modeling, "reply_message", lambda _s, text: replies.append(text))
    later = _screens(_request(*SMALL), "Shop screens", "Admin screens", open_tab=0)
    assert confirmation._answer_destructive_modify(session, pending, later, None, "yes")
    assert len(replies) == 1 and "**Admin screens** are not open" in replies[0]
