"""A screen added for a class that the same turn adds is bound to that class.

Recorded case (warehouse_stock, run 6bcf250e, 2026-12-08): "Change the model:
add a class Supplier (name, email, country). Each product has exactly one
supplier ... Add a Suppliers table screen." The class step replied "Applied 2
changes", the screen step "Added a new page named Suppliers". The screen step
read the class diagram as it was when the turn began, found no Supplier, and
drew a static table of four made-up suppliers instead of a live table.
"""

import json
from unittest.mock import MagicMock

import pytest

import execution.model_operations as modeling
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler
from schemas import ClassModificationResponse
from orchestrator.request_builders import build_request_for_target
from protocol.types import AssistantRequest, WorkspaceContext
from utilities.class_metadata import extract_class_metadata

from tests.conftest import FakeSession


REQUEST = (
    "Change the model: add a class Supplier (name, email, country). Each product has "
    "exactly one supplier; a supplier supplies many products. Add a Suppliers table screen."
)

BUILD_CLASSES = {
    "Warehouse": [("name", "str"), ("city", "str")],
    "Product": [("sku", "str"), ("name", "str"), ("unitPrice", "float"),
                ("quantityInStock", "int"), ("reorderLevel", "int")],
    "StockMovement": [("date", "datetime"), ("quantity", "int")],
    "Staff": [("username", "str"), ("fullName", "str"), ("email", "str"), ("role", "str")],
}

# The class step's edit ("Applied 2 changes"), as its LLM call returns it.
CLASS_OPS = [
    {"action": "add_class", "target": {"className": "Supplier"},
     "changes": {"className": "Supplier", "attributes": [
         {"name": "name", "type": "String"}, {"name": "email", "type": "String"},
         {"name": "country", "type": "String"}]}},
    {"action": "add_relationship",
     "target": {"sourceClass": "Product", "targetClass": "Supplier"},
     "changes": {"relationshipType": "Association",
                 "sourceMultiplicity": "*", "targetMultiplicity": "1"}},
]

# The screen step's edit, as the saved page shows it: a Suppliers page holding
# a table of Supplier with the columns name, email, country and four rows.
ADD_SUPPLIERS_PAGE = {
    "operation": "add_page", "pageName": "Suppliers", "newPageName": "Suppliers",
    "section": {
        "bind": {
            "kind": "table", "className": "Supplier", "editable": True,
            "columns": ["name", "email", "country"],
            "rows": [
                {"cells": ["Northstar Supply", "orders@northstarsupply.example", "Canada"]},
                {"cells": ["Harbor Trade Co.", "hello@harbortrade.example", "United States"]},
                {"cells": ["Alpine Goods", "contact@alpinegoods.example", "Switzerland"]},
                {"cells": ["Cedar Wholesale", "sales@cedarwholesale.example", "United Kingdom"]},
            ],
        },
        "html": ("<section class='ds-section'><h1 class='ds-heading'>Suppliers</h1>"
                 "<p>Manage supplier contact details.</p>"
                 "<div class='ds-card'><!--WIDGET:table--></div></section>"),
    },
}


def _class_model(classes):
    elements = {}
    for name, attrs in classes.items():
        cid = f"cls-{name}"
        elements[cid] = {"id": cid, "name": name, "type": "Class", "owner": None,
                         "attributes": [f"{cid}-{a}" for a, _ in attrs], "methods": []}
        for attr, attr_type in attrs:
            elements[f"{cid}-{attr}"] = {"id": f"{cid}-{attr}", "name": attr,
                                         "type": "ClassAttribute", "owner": cid,
                                         "attributeType": attr_type}
    return {"version": "3.0.0", "type": "ClassDiagram", "elements": elements, "relationships": {}}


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


@pytest.fixture
def run_turn(monkeypatch):
    """Run the turn's two steps as a plan does: the class edit, then the screen edit."""
    gui = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)
    gui.predict_structured = _batch(ADD_SUPPLIERS_PAGE)
    classes = ClassDiagramHandler(llm=None)
    classes.predict_structured = lambda *a, **k: ClassModificationResponse.model_validate(
        {"modifications": CLASS_OPS})
    factory = MagicMock()
    factory.get_handler.side_effect = lambda diagram_type: (
        gui if diagram_type == "GUINoCodeDiagram" else classes
    )
    monkeypatch.setattr(modeling.ctx, "diagram_factory", factory)
    payloads = []
    monkeypatch.setattr(modeling, "reply_payload", lambda _s, payload: payloads.append(payload))
    for name in ("reply_progress", "reply_message"):
        monkeypatch.setattr(modeling, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(modeling, "build_workspace_context_block", lambda *args, **kwargs: "")

    def run():
        class_model = _class_model(BUILD_CLASSES)
        products = gui._parse_page_spec(
            {"name": "Products", "sections": [
                {"bind": {"kind": "table", "className": "Product", "columns": ["sku", "name"]}}]},
            extract_class_metadata(class_model), all_page_names=["Products"],
        )
        gui_model = {"pages": [products], "styles": [], "assets": [], "symbols": [],
                     "version": "0.21.13"}
        snapshot = {"id": "p1", "diagrams": {
            "ClassDiagram": [{"id": "cd1", "model": class_model}],
            "GUINoCodeDiagram": [{"id": "gui1", "model": gui_model}],
        }}
        request = AssistantRequest(message=REQUEST, context=WorkspaceContext(
            active_diagram_type="ClassDiagram", active_diagram_id="cd1",
            active_model=class_model, project_snapshot=snapshot,
        ))
        session = FakeSession()
        modeling.execute_model_operation(
            session, request,
            {"type": "model", "diagramType": "ClassDiagram", "mode": "modify_model",
             "request": "Add the class Supplier (name, email, country); each product has one supplier"},
            "modify_model",
        )
        modeling.execute_model_operation(
            session, build_request_for_target(request, "GUINoCodeDiagram"),
            {"type": "model", "diagramType": "GUINoCodeDiagram", "mode": "modify_model",
             "request": "Add a Suppliers table screen"},
            "modify_model",
        )
        return payloads

    return run


def test_a_table_page_for_a_class_added_in_the_same_turn_is_bound_to_it(run_turn):
    payloads = run_turn()
    gui_reply = next(p for p in payloads if p.get("diagramType") == "GUINoCodeDiagram")
    assert "Added a new page named **Suppliers**" in gui_reply["message"]
    page = next(p for p in gui_reply["model"]["pages"] if p["name"] == "Suppliers")
    nodes = list(_nodes(page["frames"][0]["component"]))

    tables = [n for n in nodes if n.get("type") == "table"]
    assert len(tables) == 1, "the Suppliers page has no data-bound table"
    attrs = tables[0]["attributes"]
    # The editor gives a new class its own id; BESSER binds by id, else by name.
    assert attrs["data-source"] == "Supplier"
    assert [c["field"] for c in json.loads(attrs["columns"])] == ["name", "email", "country"]
    assert attrs["action-buttons"] == "true"
    # No static rows of made-up suppliers
    assert not [n for n in nodes if n.get("tagName") in ("table", "td")]
    assert "Northstar Supply" not in json.dumps(page)


def test_a_class_the_diagram_already_has_keeps_its_id(run_turn):
    """Only classes missing from the class diagram are bound by name."""
    payloads = run_turn()
    gui_reply = next(p for p in payloads if p.get("diagramType") == "GUINoCodeDiagram")
    products = next(p for p in gui_reply["model"]["pages"] if p["name"] == "Products")
    table = next(n for n in _nodes(products["frames"][0]["component"]) if n.get("type") == "table")
    assert table["attributes"]["data-source"] == "cls-Product"


# ---------------------------------------------------------------------------
# Every edit of the class step reaches the screen step, not only new classes
# ---------------------------------------------------------------------------

def _team_metadata():
    return [
        {"id": "c1", "name": "Team", "isAbstract": False, "methods": [], "associationEnds": [],
         "attributes": [{"id": "a1", "name": "name", "type": "str", "isNumeric": False, "isString": True}]},
        {"id": "c2", "name": "Player", "isAbstract": False, "methods": [], "associationEnds": [],
         "attributes": [{"id": "a2", "name": "nick", "type": "str", "isNumeric": False, "isString": True}]},
    ]


def _after(*mods):
    from utilities.class_metadata import apply_class_edits

    return {cls["name"]: cls for cls in apply_class_edits(_team_metadata(), list(mods))}


def test_an_attribute_added_in_the_same_message_can_be_shown():
    """"Add a phone to Team and show it in the Teams table" answered "Team has no phone to show"."""
    classes = _after({"action": "add_attribute", "target": {"className": "Team"}, "changes": {"name": "phone", "type": "str"}})
    assert [a["name"] for a in classes["Team"]["attributes"]] == ["name", "phone"]
    assert classes["Team"]["attributes"][1]["isString"] is True


def test_a_rename_a_retype_and_a_removal_are_followed():
    classes = _after(
        {"action": "modify_attribute", "target": {"className": "Player", "attributeName": "nick"},
         "changes": {"name": "nickname"}},
        {"action": "add_attribute", "target": {"className": "Player"}, "changes": {"name": "goals", "type": "str"}},
        {"action": "modify_attribute", "target": {"className": "Player", "attributeName": "goals"}, "changes": {"type": "int"}},
        {"action": "remove_element", "target": {"className": "Team", "attributeName": "name"}},
    )
    player = {a["name"]: a for a in classes["Player"]["attributes"]}
    assert list(player) == ["nickname", "goals"] and player["nickname"]["id"] == "a2"
    assert player["goals"]["isNumeric"] is True
    assert classes["Team"]["attributes"] == []


def test_a_new_link_a_renamed_class_and_a_removed_class_are_followed():
    classes = _after(
        {"action": "add_relationship", "target": {"sourceClass": "Player", "targetClass": "Team"},
         "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1", "name": "club"}},
        {"action": "modify_class", "target": {"className": "Team"}, "changes": {"name": "Club"}},
    )
    assert [(e["role"], e["targetClassName"], e["isMany"]) for e in classes["Player"]["associationEnds"]] == [("club", "Club", False)]
    assert [(e["role"], e["isMany"]) for e in classes["Club"]["associationEnds"]] == [("Player", True)]
    assert list(_after({"action": "remove_element", "target": {"className": "Team"}})) == ["Player"]


def test_the_metadata_the_turn_began_with_is_not_changed():
    before = _team_metadata()
    from utilities.class_metadata import apply_class_edits

    apply_class_edits(before, [{"action": "add_attribute", "target": {"className": "Team"}, "changes": {"name": "phone"}}])
    assert before == _team_metadata()


def test_the_end_of_a_new_link_is_called_by_its_role_before_its_name():
    """The editor names the target end by roleName, else by the name: "writtenBy" with the role
    "author" gave the screen step an end "writtenBy", and "Review has no author to show"."""
    classes = _after({"action": "add_relationship", "target": {"sourceClass": "Player", "targetClass": "Team"},
                      "changes": {"relationshipType": "Association", "name": "playsFor", "roleName": "club"}})
    assert [e["role"] for e in classes["Player"]["associationEnds"]] == ["club"]


# ---- What an edit does not set stays, and links are followed ----

def _shop_after(*mods):
    from utilities.class_metadata import apply_class_edits

    def attr(aid, owner, name, type_, **marks):
        return {"id": aid, "type": "ClassAttribute", "owner": owner, "name": name, "attributeType": type_, **marks}

    def cls(cid, name, type_="Class"):
        return {"id": cid, "name": name, "type": type_, "owner": None}

    elements = [
        cls("c1", "Customer"), cls("c2", "Order"), cls("c3", "Person"), cls("e1", "Status", "Enumeration"),
        attr("a1", "c1", "email", "str", isId=True, isExternalId=True, isOptional=True, defaultValue="x", maxLength=80),
        attr("a2", "c2", "status", "Status"), attr("a3", "c2", "amount", "int", minValue=1, maxValue=9),
        attr("l1", "e1", "OPEN", ""),
    ]
    model = {"elements": {e["id"]: e for e in elements}, "relationships": {
        "r1": {"id": "r1", "type": "ClassBidirectional", "source": {"element": "c1", "multiplicity": "1", "role": "buyer"},
               "target": {"element": "c2", "multiplicity": "0..*", "role": "orders"}},
        "r2": {"id": "r2", "type": "ClassInheritance", "source": {"element": "c1"}, "target": {"element": "c3"}},
    }}
    return {c["name"]: c for c in apply_class_edits(extract_class_metadata(model), list(mods))}


def _edit_of(action, changes=None, **target):
    return {"action": action, "target": target, "changes": changes}


LINK = {"sourceClass": "Customer", "targetClass": "Order", "relationshipId": "r1"}


@pytest.mark.parametrize("name, changes, changed", [
    ("email", {"name": "mail"}, {"name": "mail"}),
    ("email", {"isOptional": False, "visibility": None}, {"isOptional": False}),
    ("email", {"defaultValue": ""}, {"hasDefault": False}),
    ("status", {"name": "state"}, {"name": "state"}),
    ("amount", {"maxValue": 20}, {"maxValue": 20}),
])
def test_a_changed_attribute_keeps_its_other_marks(name, changes, changed):
    """Renaming an optional field made a form require it."""
    owner = "Customer" if name == "email" else "Order"
    before = next(a for a in _shop_after()[owner]["attributes"] if a["name"] == name)
    after = _shop_after(_edit_of("modify_attribute", changes, className=owner, attributeName=name))[owner]["attributes"]
    assert {**before, **changed} in after


def test_a_range_goes_with_the_number_type():
    [amount] = [a for a in _shop_after(_edit_of("modify_attribute", {"type": "str"}, className="Order", attributeName="amount"))[
        "Order"]["attributes"] if a["name"] == "amount"]
    assert "minValue" not in amount and amount["isString"]


def test_the_values_of_an_enumeration_follow_its_edits():
    classes = _shop_after(
        _edit_of("add_attribute", {"name": "CLOSED"}, className="Status"),
        _edit_of("add_class", {"className": "Size", "isEnumeration": True, "attributes": [{"name": "S"}, {"name": "L"}]}),
        _edit_of("add_attribute", {"name": "size", "type": "Size"}, className="Order"),
    )
    assert {a["name"]: a.get("enumLiterals") for a in classes["Order"]["attributes"]} == {
        "status": ["OPEN", "CLOSED"], "amount": None, "size": ["S", "L"]}


def test_a_removed_link_is_gone_from_both_classes():
    classes = _shop_after(_edit_of("remove_element", **LINK))
    assert classes["Customer"]["associationEnds"] == classes["Order"]["associationEnds"] == []
    assert classes["Customer"]["inheritsFrom"] == ["Person"]


def test_a_changed_link_is_followed():
    classes = _shop_after(_edit_of("modify_relationship", {"targetMultiplicity": "1", "roleName": "order"}, **LINK))
    assert [(e["role"], e["isMany"]) for e in classes["Customer"]["associationEnds"]] == [("order", False)]
    assert [(e["role"], e["isMany"]) for e in classes["Order"]["associationEnds"]] == [("buyer", False)]


def test_inheritance_is_followed():
    ends = {"sourceClass": "Order", "targetClass": "Person"}
    assert _shop_after(_edit_of("add_relationship", {"relationshipType": "Inheritance"}, **ends))["Order"]["inheritsFrom"] == ["Person"]
    renamed = _shop_after(_edit_of("modify_class", {"name": "Human"}, className="Person"))
    assert renamed["Customer"]["inheritsFrom"] == ["Human"]
    gone = _shop_after(_edit_of("remove_element", sourceClass="Customer", targetClass="Person", relationshipId="r2"))
    assert gone["Customer"]["inheritsFrom"] == [] and gone["Customer"]["associationEnds"]


def test_a_link_shows_the_renamed_attribute():
    classes = _shop_after(_edit_of("modify_attribute", {"name": "mail"}, className="Customer", attributeName="email"))
    assert classes["Order"]["associationEnds"][0]["displayAttributeName"] == "mail"
