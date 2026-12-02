"""Develop's 8.2.0-refresh features on models the React Flow editor sends.

Develop wrote these features and their tests against v3 (Apollon) models. The
React Flow editor sends v4 ``{nodes, edges}``, which the agent converts to v3
at the protocol boundary (``protocol.v4_to_v3``). Each test builds the v4 shape
of a model one of develop's tests uses (``test_ocl_constraint_removal``,
``test_gui_chart_generation``, ``test_model_context``,
``test_component_profile``, ``test_class_diagram_binding``) and checks the same
outcome on the converted model, most of them through ``parse_v2_payload`` as a
real request.
"""

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from diagram_handlers.types.component_diagram_handler import ComponentDiagramHandler
from protocol.adapters import parse_v2_payload
from protocol.v4_to_v3 import convert_v4_model_to_v3
from schemas import ClassModificationResponse, ComponentModificationResponse
from tests.conftest import make_v2_payload
from utilities.class_metadata import extract_class_metadata, format_class_metadata_for_prompt
from utilities.model_context import detailed_model_summary, ocl_constraint_blocks
from utilities.model_resolution import resolve_object_reference_diagram


def _node(nid, ntype, data, x=0, y=0):
    return {"id": nid, "type": ntype, "position": {"x": x, "y": y}, "width": 200, "height": 80, "data": data}


def _class(cid, name, attributes=(), stereotype=None, x=0):
    data = {"name": name, "attributes": list(attributes), "methods": []}
    if stereotype:
        data["stereotype"] = stereotype
    return _node(cid, "class", data, x=x)


def _attr(aid, name, attribute_type="str"):
    return {"id": aid, "name": name, "attributeType": attribute_type, "visibility": "public"}


def _edge(eid, etype, source, target, **data):
    return {"id": eid, "type": etype, "source": source, "target": target, "data": {"points": [], **data}}


def _v4(diagram_type, nodes, edges=()):
    return {"version": "4.0.0", "type": diagram_type, "nodes": list(nodes), "edges": list(edges)}


def _request(diagram_type, model, **diagrams):
    """A request as the editor sends it: *model* is the active tab of *diagram_type*."""
    tabs = {diagram_type: [{"id": "tab-1", "title": diagram_type, "model": model}]}
    for other_type, other in diagrams.items():
        tabs[other_type] = [{"id": f"{other_type}-1", "title": other_type, "model": other}]
    return parse_v2_payload(make_v2_payload("edit", diagram_type, project_snapshot={"diagrams": tabs}))


# --- OCL constraints removed by name (develop #101, test_ocl_constraint_removal.py) ---


def _library_with_constraints_v4():
    return _v4(
        "ClassDiagram",
        [
            _class("c-book", "Book", [_attr("a-title", "title")]),
            _class("c-account", "Account", x=300),
            _node(
                "ocl-book",
                "ClassOCLConstraint",
                {
                    "name": "",
                    "expression": "context Book inv book_has_title: self.title <> ''\n\n"
                    "context Book inv title_is_short: self.title.size() < 200",
                },
                y=300,
            ),
            _node(
                "ocl-acc",
                "ClassOCLConstraint",
                {"name": "OCL", "expression": "context Account::deposit(amount: Integer) pre: amount > 0"},
                x=300,
                y=300,
            ),
        ],
        [_edge("l-book", "ClassOCLLink", "ocl-book", "c-book")],
    )


def test_every_v4_constraint_block_gets_a_label():
    model = _request("ClassDiagram", _library_with_constraints_v4()).current_model
    blocks = ocl_constraint_blocks(model)
    assert [(b["label"], b["context"], b["element_id"]) for b in blocks] == [
        ("book_has_title", "Book", "ocl-book"),
        ("title_is_short", "Book", "ocl-book"),
        ("Account::deposit pre", "Account", "ocl-acc"),
    ]
    summary = detailed_model_summary(model, "ClassDiagram")
    assert "book_has_title" in summary and "Account::deposit pre" in summary


def test_removing_a_v4_constraint_by_name_keeps_its_class():
    model = _request("ClassDiagram", _library_with_constraints_v4()).current_model
    parsed = ClassModificationResponse.model_validate(
        {
            "modifications": [
                {
                    "action": "remove_element",
                    "target": {"className": "Book", "constraintName": "book_has_title"},
                }
            ]
        }
    )
    handler = ClassDiagramHandler(llm=None)
    handler.predict_structured = lambda *a, **k: parsed
    result = handler.generate_modification("remove book_has_title constraint", model)
    mods = result.get("modifications") or [result.get("modification")]
    assert [(m["action"], m["target"].get("constraintName")) for m in mods] == [("remove_element", "book_has_title")]
    assert mods[0]["target"]["className"] == "Book"


# --- GUI class metadata: abstract bases kept, interfaces left out (cae70f1, 54c2951) ---


def test_v4_abstract_base_reaches_the_gui_metadata_with_its_attributes():
    model = convert_v4_model_to_v3(
        _v4(
            "ClassDiagram",
            [
                _class("p", "Person", [_attr("p-email", "email")], stereotype="Abstract"),
                _class("e", "Employee", [_attr("e-salary", "salary", "float")], x=300),
            ],
            [_edge("inh", "ClassInheritance", "e", "p")],
        )
    )
    by_name = {c["name"]: c for c in extract_class_metadata(model)}
    assert by_name["Person"]["isAbstract"] is True
    assert by_name["Employee"]["inheritsFrom"] == ["Person"]
    employee = next(line for line in format_class_metadata_for_prompt(list(by_name.values())).splitlines() if '"Employee"' in line)
    assert "extends Person" in employee and "email (str)" in employee


def test_a_v4_interface_is_not_a_class_for_screens():
    model = convert_v4_model_to_v3(
        _v4(
            "ClassDiagram",
            [_class("i", "Payable", stereotype="Interface"), _class("c", "Invoice", x=300)],
            [_edge("r", "ClassRealization", "c", "i")],
        )
    )
    metadata = extract_class_metadata(model)
    assert [c["name"] for c in metadata] == ["Invoice"]
    assert metadata[0]["associationEnds"] == []


# --- Edit prompts list every transition of a mid-size model (788c471) ---


def test_every_transition_of_a_v4_order_lifecycle_is_listed():
    names = ["Created", "Paid", "Packed", "Shipped", "Delivered", "Returned", "Refunded", "Cancelled", "OnHold", "Closed"]
    nodes = [_node(f"s{i}", "State", {"name": n}, x=i * 220) for i, n in enumerate(names)]
    pairs = [(i, i + 1) for i in range(9)] + [(0, 7), (1, 7), (3, 8), (8, 3), (4, 9)]
    edges = [_edge(f"r{n}", "StateTransition", f"s{a}", f"s{b}", name=f"e{n}") for n, (a, b) in enumerate(pairs)]
    model = _request("StateMachineDiagram", _v4("StateMachineDiagram", nodes, edges)).current_model

    summary = detailed_model_summary(model, "StateMachineDiagram")

    for n, (a, b) in enumerate(pairs):
        assert f"Transition: {names[a]} -> {names[b]} e{n}" in summary
    assert "Transitions (14)" in summary


# --- Component profile: an existing v4 collaboration is not added twice (3e1240b) ---


def _team_v4():
    return _v4(
        "ComponentDiagram",
        [
            _node("c-lead", "component", {"name": "Lead", "stereotype": "supervision"}),
            _node("c-coder", "component", {"name": "Coder", "stereotype": "solution"}, x=300),
            _node("c-tester", "component", {"name": "Tester", "stereotype": "solution"}, x=600),
        ],
        [
            _edge(
                "d-1",
                "ComponentDependency",
                "c-coder",
                "c-tester",
                stereotype="collaborates",
                collaborationDirection="reciprocal",
            )
        ],
    )


def test_v4_collaboration_direction_survives_the_conversion():
    model = _request("ComponentDiagram", _team_v4()).current_model
    dep = model["relationships"]["d-1"]
    assert dep["type"] == "ComponentDependency"
    assert dep["stereotype"] == "collaborates"
    assert dep["collaborationDirection"] == "reciprocal"


def test_an_existing_v4_collaboration_is_not_added_twice(monkeypatch):
    model = _request("ComponentDiagram", _team_v4()).current_model
    response = ComponentModificationResponse.model_validate(
        {
            "modifications": [
                {
                    "action": "add_dependency",
                    "target": {},
                    "changes": {"source": "Coder", "target": "Tester", "dependencyStereotype": "collaborates"},
                },
                {
                    "action": "add_dependency",
                    "target": {},
                    "changes": {"source": "Coder", "target": "Lead", "dependencyStereotype": "submits"},
                },
            ],
            "message": "ok",
        }
    )
    monkeypatch.setattr(ComponentDiagramHandler, "predict_structured", lambda self, *a, **k: response)
    result = ComponentDiagramHandler(None).generate_modification("edit the team", current_model=model)
    mods = result.get("modifications") or [result["modification"]]
    added = [
        (m["changes"]["source"], m["changes"]["target"], m["changes"]["dependencyStereotype"])
        for m in mods
        if m["action"] == "add_dependency"
    ]
    assert added == [("Coder", "Lead", "submits")]
    assert "Coder ↔ Tester: they already collaborate" in result["message"]


# --- Objects are grounded on the live v4 class diagram, not the stale copy (d856514) ---


def _shop_v4(*names):
    return _v4("ClassDiagram", [_class(f"c-{n.lower()}", n, x=i * 300) for i, n in enumerate(names)])


@pytest.mark.parametrize("embedded", [_shop_v4("Book"), _v4("ClassDiagram", [])])
def test_live_v4_class_diagram_outranks_the_object_diagrams_copy(embedded):
    object_model = {**_v4("ObjectDiagram", []), "referenceDiagramData": embedded}
    request = _request("ClassDiagram", _shop_v4("Book", "Author"), ObjectDiagram=object_model)
    target = request.context.project_snapshot["diagrams"]["ObjectDiagram"][0]["model"]

    live = resolve_object_reference_diagram(request, target)

    assert live is request.current_model
    assert {el["name"] for el in live["elements"].values()} == {"Book", "Author"}
