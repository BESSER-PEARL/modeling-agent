"""Tests for the inbound v4 (React Flow) -> v3 (Apollon) model normalizer.

The React Flow frontend sends ``{nodes, edges}`` diagram models; everything
downstream of ``protocol/adapters.py`` reads the v3 ``{elements,
relationships}`` shape. ``protocol/v4_to_v3.py`` is the Python inverse of the
frontend's ``versionConverter.ts`` migrator. The v4 fixtures below are
hand-written to match what that migrator emits for the paired v3 fixtures.
"""

import copy
import json
from pathlib import Path

import pytest

from protocol.adapters import parse_v2_payload
from protocol.v4_to_v3 import (
    ModelConversionError,
    convert_v4_model_to_v3,
    is_v4_model,
    normalize_model,
    normalize_project_snapshot,
)
from utilities.model_context import (
    compact_model_summary,
    detailed_model_summary,
    is_diagram_nontrivial,
)
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler

from tests.conftest import MINIMAL_CLASS_MODEL, make_v2_payload


# ---------------------------------------------------------------------------
# Representative class diagram: v3 (Apollon) and its v4 (React Flow) migration
# ---------------------------------------------------------------------------

V3_CLASS = {
    "version": "3.0.0",
    "type": "ClassDiagram",
    "size": {"width": 900, "height": 600},
    "interactive": {"elements": {}, "relationships": {}},
    "assessments": {},
    "elements": {
        "pkg": {"id": "pkg", "name": "shop", "type": "Package", "owner": None,
                "bounds": {"x": 10, "y": 20, "width": 400, "height": 300}},
        "person": {"id": "person", "name": "Person", "type": "AbstractClass", "owner": None,
                   "bounds": {"x": 500, "y": 20, "width": 200, "height": 110},
                   "attributes": ["person-name"], "methods": ["person-greet"]},
        "person-name": {"id": "person-name", "name": "name", "type": "ClassAttribute",
                        "owner": "person", "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                        "visibility": "public", "attributeType": "str"},
        "person-greet": {"id": "person-greet", "name": "+ greet(greeting: str): str", "type": "ClassMethod",
                         "owner": "person", "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                         "visibility": "public", "attributeType": "str"},
        "customer": {"id": "customer", "name": "Customer", "type": "Class", "owner": None,
                     "bounds": {"x": 500, "y": 300, "width": 200, "height": 80},
                     "attributes": ["customer-id"], "methods": []},
        "customer-id": {"id": "customer-id", "name": "customerId", "type": "ClassAttribute",
                        "owner": "customer", "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                        "visibility": "private", "attributeType": "int", "isId": True},
        "order": {"id": "order", "name": "Order", "type": "Class", "owner": "pkg",
                  "bounds": {"x": 60, "y": 80, "width": 200, "height": 80},
                  "attributes": ["order-total"], "methods": []},
        "order-total": {"id": "order-total", "name": "total", "type": "ClassAttribute",
                        "owner": "order", "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                        "visibility": "public", "attributeType": "float"},
        "status": {"id": "status", "name": "Status", "type": "Enumeration", "owner": None,
                   "bounds": {"x": 800, "y": 20, "width": 160, "height": 80},
                   "attributes": ["st-a", "st-i"], "methods": []},
        "st-a": {"id": "st-a", "name": "ACTIVE", "type": "ClassAttribute", "owner": "status",
                 "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                 "visibility": "public", "attributeType": "str"},
        "st-i": {"id": "st-i", "name": "INACTIVE", "type": "ClassAttribute", "owner": "status",
                 "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                 "visibility": "public", "attributeType": "str"},
        "ocl": {"id": "ocl", "name": "positiveTotal", "type": "ClassOCLConstraint", "owner": None,
                "bounds": {"x": 60, "y": 400, "width": 240, "height": 60},
                "constraint": "context Order inv positiveTotal: self.total > 0"},
    },
    "relationships": {
        "inh": {"id": "inh", "name": "", "type": "ClassInheritance", "owner": None,
                "bounds": {"x": 600, "y": 130, "width": 0, "height": 170},
                "path": [{"x": 0, "y": 170}, {"x": 0, "y": 0}],
                "source": {"element": "customer", "direction": "Up"},
                "target": {"element": "person", "direction": "Down"}},
        "assoc": {"id": "assoc", "name": "places", "type": "ClassBidirectional", "owner": None,
                  "bounds": {"x": 270, "y": 120, "width": 230, "height": 220},
                  "path": [{"x": 230, "y": 220}, {"x": 0, "y": 0}],
                  "source": {"element": "customer", "direction": "Left", "role": "customer",
                             "multiplicity": "1", "navigable": False},
                  "target": {"element": "order", "direction": "Right", "role": "orders",
                             "multiplicity": "0..*", "navigable": True}},
        "ocl-link": {"id": "ocl-link", "name": "", "type": "ClassOCLLink", "owner": None,
                     "bounds": {"x": 160, "y": 160, "width": 0, "height": 240},
                     "path": [{"x": 0, "y": 240}, {"x": 0, "y": 0}],
                     "source": {"element": "ocl", "direction": "Up"},
                     "target": {"element": "order", "direction": "Down"}},
    },
}


def _row(**kw):
    return kw


V4_CLASS = {
    "version": "4.0.0",
    "id": "class-tab-1",
    "title": "Shop",
    "type": "ClassDiagram",
    "size": {"width": 900, "height": 600},
    "assessments": {},
    "nodes": [
        {"id": "pkg", "type": "package", "position": {"x": 10, "y": 20},
         "width": 400, "height": 300, "measured": {"width": 400, "height": 300},
         "data": {"name": "shop"}},
        {"id": "person", "type": "class", "position": {"x": 500, "y": 20},
         "width": 200, "height": 110, "measured": {"width": 200, "height": 110},
         "data": {"name": "Person", "stereotype": "Abstract",
                  "attributes": [_row(id="person-name", name="name", visibility="public",
                                      attributeType="str")],
                  "methods": [_row(id="person-greet", name="greet", visibility="public",
                                   attributeType="str", returnType="str",
                                   parameters=[{"id": "p1", "name": "greeting",
                                                "parameterType": "str"}])]}},
        {"id": "customer", "type": "class", "position": {"x": 500, "y": 300},
         "width": 200, "height": 80, "measured": {"width": 200, "height": 80},
         "data": {"name": "Customer",
                  "attributes": [_row(id="customer-id", name="customerId", visibility="private",
                                      attributeType="int", isId=True)],
                  "methods": []}},
        # Child of the package: v4 position is RELATIVE to the parent.
        {"id": "order", "type": "class", "parentId": "pkg", "position": {"x": 50, "y": 60},
         "width": 200, "height": 80, "measured": {"width": 200, "height": 80},
         "data": {"name": "Order",
                  "attributes": [_row(id="order-total", name="total", visibility="public",
                                      attributeType="float")],
                  "methods": []}},
        {"id": "status", "type": "class", "position": {"x": 800, "y": 20},
         "width": 160, "height": 80, "measured": {"width": 160, "height": 80},
         "data": {"name": "Status", "stereotype": "Enumeration",
                  "attributes": [_row(id="st-a", name="ACTIVE", visibility="public", attributeType="str"),
                                 _row(id="st-i", name="INACTIVE", visibility="public", attributeType="str")],
                  "methods": []}},
        {"id": "ocl", "type": "ClassOCLConstraint", "position": {"x": 60, "y": 400},
         "width": 240, "height": 60, "measured": {"width": 240, "height": 60},
         "data": {"name": "positiveTotal",
                  "expression": "context Order inv positiveTotal: self.total > 0"}},
    ],
    "edges": [
        {"id": "inh", "source": "customer", "target": "person", "type": "ClassInheritance",
         "sourceHandle": "top", "targetHandle": "bottom",
         "data": {"label": "", "sourceRole": "", "targetRole": "", "sourceMultiplicity": "",
                  "targetMultiplicity": "", "isManuallyLayouted": False, "messages": [],
                  "points": [{"x": 600, "y": 300}, {"x": 600, "y": 130}]}},
        {"id": "assoc", "source": "customer", "target": "order", "type": "ClassBidirectional",
         "sourceHandle": "left", "targetHandle": "right",
         "data": {"label": "places", "name": "places",
                  "sourceRole": "customer", "sourceMultiplicity": "1",
                  "targetRole": "orders", "targetMultiplicity": "0..*",
                  "sourceNavigable": False, "targetNavigable": True,
                  "isManuallyLayouted": False, "messages": [],
                  "points": [{"x": 500, "y": 340}, {"x": 270, "y": 120}]}},
        {"id": "ocl-link", "source": "ocl", "target": "order", "type": "ClassOCLLink",
         "sourceHandle": "top", "targetHandle": "bottom",
         "data": {"label": "", "points": [{"x": 160, "y": 400}, {"x": 160, "y": 160}]}},
    ],
}


_MEMBER_FIELDS = ("name", "type", "owner", "visibility", "attributeType", "isId",
                  "returnType", "parameters")


def _class_semantics(model):
    """Structural projection of a v3 class model used for round-trip equality."""
    els = model["elements"]
    out = {}
    for eid, el in els.items():
        entry = {"type": el["type"], "name": el["name"], "owner": el.get("owner")}
        if el["type"] in ("Class", "AbstractClass", "Interface", "Enumeration", "Package",
                          "ClassOCLConstraint"):
            entry["bounds"] = el["bounds"]
        if el["type"] in ("Class", "AbstractClass", "Interface", "Enumeration"):
            entry["attributes"] = list(el.get("attributes") or [])
            entry["methods"] = list(el.get("methods") or [])
        if el["type"] in ("ClassAttribute", "ClassMethod"):
            entry.update({k: el.get(k) for k in _MEMBER_FIELDS})
        if el["type"] == "ClassOCLConstraint":
            entry["constraint"] = el.get("constraint")
        out[eid] = entry
    rels = {}
    for rid, rel in model["relationships"].items():
        ends = []
        for side in ("source", "target"):
            end = rel[side]
            ends.append({
                "element": end["element"],
                "direction": end.get("direction"),
                "role": end.get("role") or "",
                "multiplicity": end.get("multiplicity") or "",
                "navigable": end.get("navigable"),
            })
        rels[rid] = {"type": rel["type"], "name": rel.get("name") or "", "ends": ends,
                     "bounds": rel["bounds"], "path": rel["path"]}
    return out, rels


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

class TestDetection:
    def test_v4_by_version_or_nodes(self):
        assert is_v4_model({"version": "4.0.0"})
        assert is_v4_model({"nodes": [], "edges": []})
        assert is_v4_model(V4_CLASS)

    def test_v3_and_non_models_are_not_v4(self):
        assert not is_v4_model(V3_CLASS)
        assert not is_v4_model(MINIMAL_CLASS_MODEL)
        assert not is_v4_model({"pages": []})
        assert not is_v4_model(None)
        assert not is_v4_model([])

    def test_v3_model_is_returned_unchanged(self):
        assert convert_v4_model_to_v3(V3_CLASS) is V3_CLASS
        assert normalize_model(V3_CLASS, "ClassDiagram") is V3_CLASS

    def test_v3_model_with_an_empty_nodes_list_keeps_its_elements(self):
        """A v3 model carrying a stray ``nodes: []`` was converted to an empty diagram."""
        model = {**V3_CLASS, "nodes": [], "edges": []}
        assert not is_v4_model(model)
        assert normalize_model(model, "ClassDiagram") is model
        unversioned = {k: v for k, v in model.items() if k != "version"}
        assert not is_v4_model(unversioned)
        snapshot = {"diagrams": {"ClassDiagram": [{"id": "c", "model": model}]}}
        request = parse_v2_payload(make_v2_payload("hi", "ClassDiagram", project_snapshot=snapshot))
        assert request.current_model["elements"] == V3_CLASS["elements"]

    def test_version_decides_before_shape(self):
        # The editor's isV4Format: version 4.x and a nodes list.
        assert is_v4_model({"version": "4.0.0", "nodes": [], "edges": [], "elements": {"a": {}}})
        # A 3.x model with elements is v3 whatever else it carries.
        assert not is_v4_model({"version": "3.0.0", "elements": {"a": {}}, "relationships": {},
                                "nodes": [{"id": "n"}]})
        # No elements dict: the nodes list is all there is to read.
        assert is_v4_model({"version": "3.0.0", "nodes": [{"id": "n"}], "edges": []})
        assert is_v4_model({"nodes": "oops"})
        # Unversioned with both shapes populated: nodes win, as before.
        assert is_v4_model({"elements": {"a": {}}, "nodes": [{"id": "n"}]})

    def test_knowledge_graph_model_passes_through(self):
        """A KG model has its own ``nodes`` / ``edges`` lists; it is not a v4 UML model."""
        kg = {"nodes": [{"id": "k1", "type": "class", "label": "Person"}],
              "edges": [{"id": "e1", "source": "k1", "target": "k1"}]}
        assert normalize_model(kg, "KnowledgeGraphDiagram") is kg
        typed = {**kg, "type": "KnowledgeGraphDiagram"}
        assert convert_v4_model_to_v3(typed) is typed
        snapshot = {"diagrams": {"KnowledgeGraphDiagram": [{"id": "k", "title": "KG", "model": kg}]}}
        assert normalize_project_snapshot(snapshot, "KnowledgeGraphDiagram") is snapshot


# ---------------------------------------------------------------------------
# ClassDiagram
# ---------------------------------------------------------------------------

class TestClassDiagram:
    def test_round_trip_matches_v3(self):
        converted = convert_v4_model_to_v3(V4_CLASS)
        assert converted["version"].startswith("3.")
        assert _class_semantics(converted) == _class_semantics(V3_CLASS)

    def test_stereotypes_map_to_v3_types(self):
        v3 = convert_v4_model_to_v3(V4_CLASS)
        els = v3["elements"]
        assert els["person"]["type"] == "AbstractClass"
        assert els["status"]["type"] == "Enumeration"
        assert els["customer"]["type"] == "Class"
        assert "stereotype" not in els["person"]

    def test_stereotype_is_case_insensitive_and_interface_supported(self):
        model = {"version": "4.0.0", "type": "ClassDiagram", "edges": [], "nodes": [
            {"id": "i", "type": "class", "position": {"x": 0, "y": 0},
             "data": {"name": "Payable", "stereotype": "interface", "attributes": [], "methods": []}},
            {"id": "c", "type": "class", "position": {"x": 0, "y": 0},
             "data": {"name": "Svc", "stereotype": "service", "attributes": [], "methods": []}},
        ]}
        els = convert_v4_model_to_v3(model)["elements"]
        assert els["i"]["type"] == "Interface"
        # A freeform stereotype survives on a plain Class.
        assert els["c"]["type"] == "Class" and els["c"]["stereotype"] == "service"

    def test_child_position_becomes_absolute(self):
        order = convert_v4_model_to_v3(V4_CLASS)["elements"]["order"]
        assert order["owner"] == "pkg"
        assert order["bounds"] == {"x": 60, "y": 80, "width": 200, "height": 80}

    def test_association_ends_carry_roles_multiplicities_navigability(self):
        rel = convert_v4_model_to_v3(V4_CLASS)["relationships"]["assoc"]
        assert rel["name"] == "places"
        assert rel["source"] == {"element": "customer", "direction": "Left", "role": "customer",
                                 "multiplicity": "1", "navigable": False}
        assert rel["target"] == {"element": "order", "direction": "Right", "role": "orders",
                                 "multiplicity": "0..*", "navigable": True}
        # Absolute v4 points become bounds + relative v3 path.
        assert rel["bounds"] == {"x": 270, "y": 120, "width": 230, "height": 220}
        assert rel["path"] == [{"x": 230, "y": 220}, {"x": 0, "y": 0}]
        # Edge-only render state is not leaked onto the relationship.
        assert "messages" not in rel and "label" not in rel

    def test_navigability_absent_when_v4_has_none(self):
        rel = convert_v4_model_to_v3(V4_CLASS)["relationships"]["inh"]
        assert "navigable" not in rel["source"] and "navigable" not in rel["target"]

    def test_owned_ocl_rows_and_legacy_ocl_class(self):
        model = {"version": "4.0.0", "type": "ClassDiagram", "edges": [], "nodes": [
            {"id": "c", "type": "class", "position": {"x": 0, "y": 0},
             "data": {"name": "Order", "attributes": [], "methods": [],
                      "oclConstraints": [{"id": "o1", "name": "c1",
                                          "expression": "context Order inv: true"}]}},
            {"id": "legacy", "type": "class", "position": {"x": 0, "y": 0},
             "data": {"name": "c2", "stereotype": "oclConstraint",
                      "expression": "context Order inv: false"}},
            {"id": "lower", "type": "classoclconstraint", "position": {"x": 0, "y": 0},
             "data": {"name": "c3", "constraint": "context Order inv: 1 = 1"}},
        ]}
        els = convert_v4_model_to_v3(model)["elements"]
        assert els["o1"]["type"] == "ClassOCLConstraint" and els["o1"]["owner"] == "c"
        assert els["o1"]["constraint"] == "context Order inv: true"
        assert els["legacy"]["type"] == "ClassOCLConstraint"
        assert els["legacy"]["constraint"] == "context Order inv: false"
        assert els["lower"]["type"] == "ClassOCLConstraint"
        assert els["lower"]["constraint"] == "context Order inv: 1 = 1"

    def test_input_is_not_mutated(self):
        before = copy.deepcopy(V4_CLASS)
        out = convert_v4_model_to_v3(V4_CLASS)
        assert V4_CLASS == before
        # Output does not alias input containers.
        out["elements"]["person"]["attributes"].append("changed")
        assert V4_CLASS == before

    def test_partial_nodes_are_tolerated(self):
        model = {"version": "4.0.0", "nodes": [
            {"id": "a", "type": "class"},                      # no data / position / size
            {"id": "b", "type": "class", "data": {"name": "B", "attributes": [{"name": "x"}]}},
            {"type": "class"},                                 # no id -> skipped
            "garbage",
        ], "edges": [{"id": "e", "type": "ClassBidirectional", "source": "a"}]}
        v3 = convert_v4_model_to_v3(model, "ClassDiagram")
        assert v3["type"] == "ClassDiagram"
        assert v3["elements"]["a"]["name"] == "" and v3["elements"]["a"]["attributes"] == []
        attr_id = v3["elements"]["b"]["attributes"][0]
        assert v3["elements"][attr_id]["name"] == "x"
        assert v3["relationships"]["e"]["target"]["element"] == ""


# ---------------------------------------------------------------------------
# ObjectDiagram
# ---------------------------------------------------------------------------

class TestObjectDiagram:
    MODEL = {"version": "4.0.0", "type": "ObjectDiagram", "nodes": [
        {"id": "o1", "type": "objectName", "position": {"x": 10, "y": 10}, "width": 180, "height": 70,
         "data": {"name": "alice", "classId": "customer", "className": "Customer", "icon": "<svg/>",
                  "attributes": [{"id": "a1", "name": "customerId", "value": "7",
                                  "attributeId": "customer-id", "attributeType": "int"},
                                 {"id": "a2", "name": "nickname"}],
                  "methods": []}},
        {"id": "o2", "type": "objectName", "position": {"x": 300, "y": 10},
         "data": {"name": "o42", "className": "Order", "attributes": []}},
    ], "edges": [
        {"id": "l1", "type": "ObjectLink", "source": "o1", "target": "o2",
         "sourceHandle": "right", "targetHandle": "left",
         "data": {"name": "places", "associationId": "assoc", "points": []}},
    ]}

    def test_objects_attributes_and_links(self):
        v3 = convert_v4_model_to_v3(self.MODEL)
        els = v3["elements"]
        assert els["o1"]["type"] == "ObjectName"
        assert els["o1"]["classId"] == "customer" and els["o1"]["className"] == "Customer"
        assert els["o1"]["attributes"] == ["a1", "a2"]
        # v3 wire form keeps the slot value in the row name.
        assert els["a1"]["name"] == "customerId = 7"
        assert els["a1"]["attributeId"] == "customer-id" and els["a1"]["owner"] == "o1"
        assert els["a2"]["name"] == "nickname"
        assert els["o1-icon"]["type"] == "ObjectIcon" and els["o1-icon"]["icon"] == "<svg/>"
        link = v3["relationships"]["l1"]
        assert link["type"] == "ObjectLink" and link["associationId"] == "assoc"
        assert link["source"]["element"] == "o1" and link["target"]["element"] == "o2"


# ---------------------------------------------------------------------------
# StateMachineDiagram
# ---------------------------------------------------------------------------

class TestStateMachineDiagram:
    MODEL = {"version": "4.0.0", "type": "StateMachineDiagram", "nodes": [
        {"id": "init", "type": "StateInitialNode", "position": {"x": 0, "y": 0}, "data": {"name": ""}},
        {"id": "idle", "type": "State", "position": {"x": 100, "y": 0}, "width": 160, "height": 100,
         "data": {"name": "Idle", "bodies": [{"id": "b1", "name": "wait()"}],
                  "fallbackBodies": [{"id": "f1", "name": "on_error()"}]}},
        {"id": "busy", "type": "State", "position": {"x": 400, "y": 0}, "data": {"name": "Busy"}},
        # Legacy shape: body kept as a child node with parentId.
        {"id": "b2", "type": "StateBody", "parentId": "busy", "position": {"x": 0, "y": 40},
         "data": {"name": "work()"}},
        {"id": "code", "type": "StateCodeBlock", "position": {"x": 0, "y": 300},
         "data": {"name": "helpers", "code": "def f(): pass", "language": "python"}},
        {"id": "end", "type": "StateFinalNode", "position": {"x": 700, "y": 0}, "data": {"name": ""}},
    ], "edges": [
        {"id": "t0", "type": "StateTransition", "source": "init", "target": "idle",
         "data": {"points": []}},
        {"id": "t1", "type": "StateTransition", "source": "idle", "target": "busy",
         "data": {"name": "start", "guard": "ready", "params": ["job", "prio"], "points": []}},
        {"id": "t2", "type": "StateTransition", "source": "busy", "target": "end",
         "data": {"name": "done", "points": []}},
    ]}

    def test_states_bodies_and_transitions(self):
        v3 = convert_v4_model_to_v3(self.MODEL)
        els, rels = v3["elements"], v3["relationships"]
        assert els["idle"]["bodies"] == ["b1"] and els["idle"]["fallbackBodies"] == ["f1"]
        assert els["idle"]["hasBody"] and els["idle"]["hasFallbackBody"]
        assert els["b1"] == {"id": "b1", "name": "wait()", "type": "StateBody", "owner": "idle",
                             "bounds": {"x": 0, "y": 0, "width": 0, "height": 0}}
        assert els["f1"]["type"] == "StateFallbackBody"
        # Legacy child node is linked into its parent's bodies list.
        assert els["b2"]["owner"] == "busy" and els["busy"]["bodies"] == ["b2"]
        assert els["b2"]["bounds"]["x"] == 400  # absolute
        assert els["code"]["code"] == "def f(): pass"
        assert rels["t1"]["guard"] == "ready"
        assert rels["t1"]["params"] == {"0": "job", "1": "prio"}
        assert "params" not in rels["t2"]

    def test_summaries(self):
        v3 = convert_v4_model_to_v3(self.MODEL)
        assert is_diagram_nontrivial(v3, "StateMachineDiagram")
        assert "2 state(s)" in compact_model_summary(v3, "StateMachineDiagram")
        detail = detailed_model_summary(v3, "StateMachineDiagram")
        assert "Idle | body: wait() | fallback: on_error()" in detail
        assert "Transition: Idle -> Busy start [ready]" in detail


# ---------------------------------------------------------------------------
# AgentDiagram
# ---------------------------------------------------------------------------

class TestAgentDiagram:
    MODEL = {"version": "4.0.0", "type": "AgentDiagram", "nodes": [
        {"id": "s1", "type": "AgentState", "position": {"x": 400, "y": 200},
         "data": {"name": "Greeting", "initial": True, "replyType": "text",
                  "bodies": [{"id": "r1", "name": "Hello!", "replyType": "text"}],
                  "fallbackBodies": [{"id": "r2", "name": "Sorry?", "replyType": "text"}]}},
        {"id": "s2", "type": "AgentState", "position": {"x": 800, "y": 200},
         "data": {"name": "Farewell", "bodies": [{"id": "r3", "name": "Bye", "replyType": "llm",
                                                   "system_message": "be nice"}]}},
        {"id": "i1", "type": "AgentIntent", "position": {"x": 0, "y": 0},
         "data": {"name": "bye_intent", "intent_description": "user leaves",
                  "training_phrases": [{"id": "p1", "name": "bye"}, {"id": "p2", "name": "see you"}],
                  "entity_slots": [{"id": "e1", "name": "slot", "entity": "city"}]}},
        {"id": "llm", "type": "AgentLLM", "position": {"x": 0, "y": 500},
         "data": {"name": "gpt", "provider": "openai", "parameters": {}}},
        {"id": "rag", "type": "AgentRagElement", "position": {"x": 0, "y": 600},
         "data": {"name": "docs", "ragDatabaseName": "docs_db"}},
    ], "edges": [
        {"id": "t1", "type": "AgentStateTransition", "source": "s1", "target": "s2",
         "data": {"transitionType": "predefined",
                  "predefined": {"predefinedType": "when_intent_matched", "intentName": "bye_intent"},
                  "points": []}},
        {"id": "t2", "type": "AgentStateTransition", "source": "s2", "target": "s1",
         "data": {"transitionType": "custom",
                  "custom": {"event": "ReceiveTextEvent", "condition": ["len(msg) > 0"]},
                  "points": []}},
    ]}

    def test_states_intents_components_and_transitions(self):
        v3 = convert_v4_model_to_v3(self.MODEL)
        els, rels = v3["elements"], v3["relationships"]
        assert els["s1"]["bodies"] == ["r1"] and els["s1"]["fallbackBodies"] == ["r2"]
        assert els["r1"]["type"] == "AgentStateBody" and els["r1"]["owner"] == "s1"
        assert els["r2"]["type"] == "AgentStateFallbackBody"
        assert els["r3"]["replyType"] == "llm" and els["r3"]["system_message"] == "be nice"
        assert els["s2"]["replyType"] == "text"  # default
        assert "initial" not in els["s1"]
        assert els["i1"]["bodies"] == ["p1", "p2"]
        assert els["p1"]["type"] == "AgentIntentBody" and els["p1"]["owner"] == "i1"
        assert els["e1"]["type"] == "AgentIntentObjectComponent" and els["e1"]["entity"] == "city"
        assert els["i1"]["intent_description"] == "user leaves"
        assert els["llm"]["provider"] == "openai"
        assert els["rag"]["ragDatabaseName"] == "docs_db"
        assert rels["t1"]["transitionType"] == "predefined"
        assert rels["t1"]["predefined"]["intentName"] == "bye_intent"
        assert rels["t1"]["custom"] == {"condition": []}
        assert rels["t2"]["custom"] == {"event": "ReceiveTextEvent", "condition": ["len(msg) > 0"]}
        assert rels["t2"]["predefined"] == {"predefinedType": ""}

    def test_initial_state_is_re_synthesized(self):
        v3 = convert_v4_model_to_v3(self.MODEL)
        marker = v3["elements"]["s1__initial"]
        assert marker["type"] == "StateInitialNode"
        init = v3["relationships"]["s1__initial-edge"]
        assert init["type"] == "AgentStateTransitionInit"
        assert init["source"]["element"] == "s1__initial" and init["target"]["element"] == "s1"

    def test_intent_bodies_spec_spelling_is_accepted(self):
        model = {"version": "4.0.0", "type": "AgentDiagram", "edges": [], "nodes": [
            {"id": "i", "type": "AgentIntent", "data": {"name": "hi", "bodies": [{"id": "x", "name": "hello"}]}},
        ]}
        els = convert_v4_model_to_v3(model)["elements"]
        assert els["i"]["bodies"] == ["x"] and els["x"]["type"] == "AgentIntentBody"
        assert els["i"]["intent_description"] == ""

    def test_off_canvas_components_are_converted(self):
        model = {"version": "4.0.0", "type": "AgentDiagram", "nodes": [], "edges": [],
                 "components": [{"id": "i", "type": "AgentIntent",
                                 "data": {"name": "hi", "training_phrases": [{"id": "x", "name": "hello"}]}}]}
        v3 = convert_v4_model_to_v3(model)
        comps = v3["components"]
        assert comps["i"]["type"] == "AgentIntent" and "bounds" not in comps["i"]
        assert comps["x"]["type"] == "AgentIntentBody" and comps["x"]["owner"] == "i"
        assert "hi" in detailed_model_summary(v3, "AgentDiagram")

    def test_summaries(self):
        v3 = convert_v4_model_to_v3(self.MODEL)
        assert is_diagram_nontrivial(v3, "AgentDiagram")
        detail = detailed_model_summary(v3, "AgentDiagram")
        assert "States (2): Greeting, Farewell" in detail
        assert "Greeting | replies: Hello!" in detail
        assert "bye_intent | training phrases: bye, see you" in detail
        assert "LLMs (1): gpt" in detail
        assert "Greeting -> Farewell (on intent: bye_intent)" in detail


# ---------------------------------------------------------------------------
# UserDiagram
# ---------------------------------------------------------------------------

class TestUserDiagram:
    def test_profile_boxes_and_criteria(self):
        model = {"version": "4.0.0", "type": "UserDiagram", "nodes": [
            {"id": "u", "type": "UserModelName", "position": {"x": 0, "y": 0},
             "data": {"name": "adult", "className": "User", "classId": "cls-user", "icon": "<svg/>",
                      "attributes": [
                          {"id": "a1", "name": "age", "attributeOperator": ">=", "value": "18"},
                          {"id": "a2", "name": "country == LU"},
                          {"id": "a3", "name": "email", "value": "x@y"},
                      ]}},
            {"id": "p", "type": "UserModelName", "data": {"name": "p", "className": "Personality",
                                                         "attributes": []}},
        ], "edges": [{"id": "l", "type": "UserModelLink", "source": "u", "target": "p", "data": {}}]}
        v3 = convert_v4_model_to_v3(model)
        els = v3["elements"]
        assert els["u"]["attributes"] == ["a1", "a2", "a3"]
        assert els["a1"]["name"] == "age >= 18" and els["a1"]["attributeOperator"] == ">="
        assert els["a2"]["name"] == "country == LU"
        assert els["a3"]["name"] == "email = x@y"
        assert els["u-icon"]["type"] == "UserModelIcon"
        assert v3["relationships"]["l"]["type"] == "UserModelLink"
        summary = compact_model_summary(v3, "UserDiagram")
        assert "2 profile box(es)" in summary and "1 link(s)" in summary
        assert "criteria: age >= 18" in detailed_model_summary(v3, "UserDiagram")


# ---------------------------------------------------------------------------
# BPMN
# ---------------------------------------------------------------------------

class TestBPMN:
    MODEL = {"version": "4.0.0", "type": "BPMNDiagram", "nodes": [
        {"id": "pool", "type": "bpmnPool", "position": {"x": 0, "y": 0}, "width": 800, "height": 300,
         "data": {"name": "Shop"}},
        {"id": "start", "type": "bpmnStartEvent", "parentId": "pool", "position": {"x": 40, "y": 100},
         "data": {"name": "", "eventType": "default"}},
        {"id": "task", "type": "bpmnTask", "parentId": "pool", "position": {"x": 150, "y": 90},
         "data": {"name": "Ship order", "taskType": "user", "marker": "none"}},
        {"id": "gw", "type": "bpmnGateway", "parentId": "pool", "position": {"x": 350, "y": 100},
         "data": {"name": "Paid?", "gatewayType": "exclusive"}},
        {"id": "store", "type": "bpmnDataStore", "position": {"x": 150, "y": 400}, "data": {"name": "DB"}},
    ], "edges": [
        {"id": "f1", "type": "BPMNSequenceFlow", "source": "start", "target": "task",
         "data": {"label": "", "points": []}},
        {"id": "f2", "type": "BPMNSequenceFlow", "source": "task", "target": "gw",
         "data": {"label": "next", "points": []}},
        {"id": "f3", "type": "BPMNDataAssociationFlow", "source": "task", "target": "store",
         "data": {"points": []}},
    ]}

    def test_nodes_and_flows(self):
        v3 = convert_v4_model_to_v3(self.MODEL, "BPMN")
        els, rels = v3["elements"], v3["relationships"]
        assert v3["type"] == "BPMNDiagram"
        assert els["task"]["type"] == "BPMNTask" and els["task"]["taskType"] == "user"
        assert els["task"]["owner"] == "pool" and els["task"]["bounds"]["x"] == 150
        assert els["gw"]["type"] == "BPMNGateway" and els["gw"]["gatewayType"] == "exclusive"
        assert els["store"]["type"] == "BPMNDataStore"
        assert rels["f1"]["type"] == "BPMNFlow" and rels["f1"]["flowType"] == "sequence"
        assert rels["f2"]["name"] == "next"
        assert rels["f3"]["flowType"] == "dataAssociation"

    def test_summary(self):
        v3 = convert_v4_model_to_v3(self.MODEL, "BPMN")
        detail = detailed_model_summary(v3, "BPMN")
        assert "[task] Ship order (Task, taskType=user, pool=Shop)" in detail
        assert "Flow: [task] Ship order -> [gw] Paid? [next]" in detail
        assert "3 relationship(s)" in compact_model_summary(v3, "BPMN")


# ---------------------------------------------------------------------------
# Component / Deployment / agentic BPMN / A2A: v3 -> v4 -> v3 round trips
#
# Each v4 fixture is hand-built the way the frontend's ``convertV3ToV4`` emits
# it: v3 element fields on ``node.data`` under the same names, ``owner`` as
# ``parentId`` with a parent-relative position, relationships as edges whose
# ``data`` carries the relationship fields and absolute ``points``.
# ---------------------------------------------------------------------------

def _bounds(x, y, width, height):
    return {"x": x, "y": y, "width": width, "height": height}


def _v3_element(eid, name, etype, owner, bounds, **fields):
    return {"id": eid, "name": name, "type": etype, "owner": owner, "bounds": bounds, **fields}


def _v3_relationship(rid, etype, source, target, points, name="", **fields):
    """A v3 relationship whose bounds/path derive from absolute *points*."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x, y = min(xs), min(ys)
    return {
        "id": rid, "name": name, "type": etype, "owner": None,
        "bounds": _bounds(x, y, max(xs) - x, max(ys) - y),
        "path": [{"x": px - x, "y": py - y} for px, py in points],
        "source": {"element": source[0], "direction": source[1]},
        "target": {"element": target[0], "direction": target[1]},
        **fields,
    }


def _v4_node(nid, ntype, position, size, data, parent=None):
    node = {
        "id": nid, "type": ntype, "position": {"x": position[0], "y": position[1]},
        "width": size[0], "height": size[1], "measured": {"width": size[0], "height": size[1]},
        "data": data,
    }
    if parent:
        node["parentId"] = parent
    return node


_V4_HANDLE = {"Up": "top", "Right": "right", "Down": "bottom", "Left": "left"}


def _v4_edge(rid, etype, source, target, points, label="", **data):
    return {
        "id": rid, "type": etype,
        "source": source[0], "target": target[0],
        "sourceHandle": _V4_HANDLE[source[1]], "targetHandle": _V4_HANDLE[target[1]],
        "data": {
            "label": label, **({"name": label} if label else {}),
            "isManuallyLayouted": False, "messages": [],
            "points": [{"x": x, "y": y} for x, y in points],
            **data,
        },
    }


def _v3_view(model):
    """What the handlers read: the diagram type and the element / relationship maps."""
    return {"type": model["type"], "elements": model["elements"],
            "relationships": model["relationships"]}


def _v4_model(diagram_type, nodes, edges):
    return {"version": "4.0.0", "id": f"{diagram_type}-tab", "title": "Tab",
            "type": diagram_type, "nodes": nodes, "edges": edges, "assessments": {}}


# ComponentDiagram ----------------------------------------------------------

V3_COMPONENT = {
    "version": "3.0.0",
    "type": "ComponentDiagram",
    "elements": {
        "swarm": _v3_element("swarm", "Review Swarm", "Subsystem", None, _bounds(20, 20, 600, 300),
                             stereotype="subsystem", displayStereotype=True),
        "planner": _v3_element("planner", "Planner", "Component", "swarm", _bounds(60, 80, 200, 100),
                               stereotype="supervision", displayStereotype=True, realizes=["cls-task"],
                               processModelRefs=["bpmn-review"], agentModelRef="agent-planner"),
        "writer": _v3_element("writer", "Writer", "Component", "swarm", _bounds(360, 80, 200, 100),
                              stereotype="solution", displayStereotype=False, realizes=[],
                              processModelRefs=[], agentModelRef=None),
        "llm": _v3_element("llm", "GPT", "Component", None, _bounds(700, 80, 160, 80),
                           stereotype="llm", displayStereotype=True, realizes=[],
                           processModelRefs=[], agentModelRef=None),
        "llm-api": _v3_element("llm-api", "Completion API", "ComponentInterface", None,
                               _bounds(770, 260, 20, 20)),
    },
    "relationships": {
        "delegates": _v3_relationship("delegates", "ComponentDependency", ("planner", "Right"),
                                      ("writer", "Left"), [(260, 130), (360, 130)],
                                      stereotype="delegates"),
        "uses": _v3_relationship("uses", "ComponentDependency", ("writer", "Right"), ("llm", "Left"),
                                 [(560, 130), (700, 120)], name="prompts", stereotype="uses"),
        "provides": _v3_relationship("provides", "ComponentInterfaceProvided", ("llm", "Down"),
                                     ("llm-api", "Up"), [(780, 160), (780, 260)]),
    },
}

V4_COMPONENT = _v4_model("ComponentDiagram", [
    _v4_node("swarm", "componentSubsystem", (20, 20), (600, 300),
             {"name": "Review Swarm", "stereotype": "subsystem", "isComponentSubsystemHeaderShown": True}),
    _v4_node("planner", "component", (40, 60), (200, 100),
             {"name": "Planner", "stereotype": "supervision", "isComponentHeaderShown": True,
              "realizes": ["cls-task"], "processModelRefs": ["bpmn-review"],
              "agentModelRef": "agent-planner"}, parent="swarm"),
    _v4_node("writer", "component", (340, 60), (200, 100),
             {"name": "Writer", "stereotype": "solution", "isComponentHeaderShown": False,
              "realizes": [], "processModelRefs": [], "agentModelRef": None}, parent="swarm"),
    _v4_node("llm", "component", (700, 80), (160, 80),
             {"name": "GPT", "stereotype": "llm", "isComponentHeaderShown": True,
              "realizes": [], "processModelRefs": [], "agentModelRef": None}),
    _v4_node("llm-api", "componentInterface", (770, 260), (20, 20), {"name": "Completion API"}),
], [
    _v4_edge("delegates", "ComponentDependency", ("planner", "Right"), ("writer", "Left"),
             [(260, 130), (360, 130)], stereotype="delegates"),
    _v4_edge("uses", "ComponentDependency", ("writer", "Right"), ("llm", "Left"),
             [(560, 130), (700, 120)], label="prompts", stereotype="uses"),
    _v4_edge("provides", "ComponentProvidedInterface", ("llm", "Down"), ("llm-api", "Up"),
             [(780, 160), (780, 260)]),
])


# DeploymentDiagram ---------------------------------------------------------

V3_DEPLOYMENT = {
    "version": "3.0.0",
    "type": "DeploymentDiagram",
    "elements": {
        "cloud": _v3_element("cloud", "Cloud Host", "DeploymentNode", None, _bounds(0, 0, 500, 300),
                             stereotype="cloud", displayStereotype=True),
        "worker": _v3_element("worker", "worker.jar", "DeploymentArtifact", "cloud",
                              _bounds(40, 60, 160, 60), manifests=["planner"],
                              agentModelRef="agent-planner"),
        "api": _v3_element("api", "Planner Service", "DeploymentComponent", "cloud",
                           _bounds(260, 60, 200, 100), stereotype="component", displayStereotype=True),
        "db": _v3_element("db", "Memory Store", "DeploymentNode", None, _bounds(700, 0, 200, 150),
                          stereotype="database", displayStereotype=True),
        "db-port": _v3_element("db-port", "SQL", "DeploymentInterface", None, _bounds(590, 200, 20, 20)),
    },
    "relationships": {
        "link": _v3_relationship("link", "DeploymentAssociation", ("cloud", "Right"), ("db", "Left"),
                                 [(500, 75), (700, 75)], name="jdbc", stereotype="TCP/IP"),
        "dep": _v3_relationship("dep", "DeploymentDependency", ("api", "Left"), ("worker", "Right"),
                                [(260, 110), (200, 90)]),
        "requires": _v3_relationship("requires", "DeploymentInterfaceRequired", ("api", "Down"),
                                     ("db-port", "Left"), [(360, 160), (360, 210), (590, 210)]),
    },
}

V4_DEPLOYMENT = _v4_model("DeploymentDiagram", [
    _v4_node("cloud", "deploymentNode", (0, 0), (500, 300),
             {"name": "Cloud Host", "stereotype": "cloud", "isComponentHeaderShown": True}),
    _v4_node("worker", "deploymentArtifact", (40, 60), (160, 60),
             {"name": "worker.jar", "manifests": ["planner"], "agentModelRef": "agent-planner"},
             parent="cloud"),
    _v4_node("api", "deploymentComponent", (260, 60), (200, 100),
             {"name": "Planner Service", "stereotype": "component", "isComponentHeaderShown": True},
             parent="cloud"),
    _v4_node("db", "deploymentNode", (700, 0), (200, 150),
             {"name": "Memory Store", "stereotype": "database", "isComponentHeaderShown": True}),
    _v4_node("db-port", "deploymentInterface", (590, 200), (20, 20), {"name": "SQL"}),
], [
    _v4_edge("link", "DeploymentAssociation", ("cloud", "Right"), ("db", "Left"),
             [(500, 75), (700, 75)], label="jdbc", stereotype="TCP/IP"),
    _v4_edge("dep", "DeploymentDependency", ("api", "Left"), ("worker", "Right"),
             [(260, 110), (200, 90)]),
    _v4_edge("requires", "DeploymentRequiredInterface", ("api", "Down"), ("db-port", "Left"),
             [(360, 160), (360, 210), (590, 210)]),
])


# Agentic BPMN --------------------------------------------------------------

_GOVERNANCE_DSL = "Policy: MajorityPolicy\n  quorum: 2\n  tie: supervisor"

V3_AGENTIC_BPMN = {
    "version": "3.0.0",
    "type": "BPMNDiagram",
    "elements": {
        "pool": _v3_element("pool", "Review Swarm", "BPMNPool", None, _bounds(0, 0, 1000, 600)),
        "writer": _v3_element("writer", "Writer Agent", "BPMNSwimlane", "pool", _bounds(40, 0, 960, 200),
                              isAgentic=True, role="solution", trustScore=75, multiplicity=1,
                              agentDiagramRef="agent-writer"),
        "reviewers": _v3_element("reviewers", "Reviewer Agents", "BPMNSwimlane", "pool",
                                 _bounds(40, 200, 960, 200), isAgentic=True, role="solution",
                                 trustScore=80, multiplicity=3, agentDiagramRef=None),
        "supervisor": _v3_element("supervisor", "Supervisor Agent", "BPMNSwimlane", "pool",
                                  _bounds(40, 400, 960, 200), isAgentic=True, role="supervision",
                                  trustScore=90, multiplicity=1, agentDiagramRef=None),
        "start": _v3_element("start", "Document submitted", "BPMNStartEvent", "writer",
                             _bounds(80, 80, 40, 40), eventType="default"),
        "draft": _v3_element("draft", "Draft Summary", "BPMNTask", "writer", _bounds(180, 60, 160, 80),
                             taskType="service", marker="none", isAgentic=True, reflectionMode="cross",
                             reflectionReviewerLaneId="supervisor", trustScore=75,
                             agentDiagramRef="agent-writer"),
        "fan_out": _v3_element("fan_out", "", "BPMNGateway", "writer", _bounds(400, 75, 50, 50),
                               gatewayType="parallel", isAgentic=True, gatewayRole="diverging",
                               trustScore=70),
        "review": _v3_element("review", "Review Summary", "BPMNTask", "reviewers",
                              _bounds(500, 260, 160, 80), taskType="service", marker="none",
                              isAgentic=True, reflectionMode="self", trustScore=80),
        "merge": _v3_element("merge", "", "BPMNGateway", "supervisor", _bounds(700, 475, 50, 50),
                             gatewayType="parallel", isAgentic=True, gatewayRole="merging",
                             trustScore=90, governanceDsl=_GOVERNANCE_DSL),
        "published": _v3_element("published", "Summary published", "BPMNEndEvent", "supervisor",
                                 _bounds(850, 480, 40, 40), eventType="default"),
    },
    "relationships": {
        "f1": _v3_relationship("f1", "BPMNFlow", ("start", "Right"), ("draft", "Left"),
                               [(120, 100), (180, 100)], flowType="sequence"),
        "f2": _v3_relationship("f2", "BPMNFlow", ("draft", "Right"), ("fan_out", "Left"),
                               [(340, 100), (400, 100)], flowType="sequence"),
        "f3": _v3_relationship("f3", "BPMNFlow", ("fan_out", "Down"), ("review", "Left"),
                               [(425, 125), (425, 300), (500, 300)], flowType="sequence"),
        "f4": _v3_relationship("f4", "BPMNFlow", ("fan_out", "Right"), ("merge", "Up"),
                               [(450, 100), (725, 100), (725, 475)], name="skip review",
                               flowType="sequence", isDefault=True),
        "f5": _v3_relationship("f5", "BPMNFlow", ("review", "Right"), ("merge", "Left"),
                               [(660, 300), (700, 500)], flowType="sequence"),
        "f6": _v3_relationship("f6", "BPMNFlow", ("merge", "Right"), ("published", "Left"),
                               [(750, 500), (850, 500)], flowType="sequence"),
    },
}

V4_AGENTIC_BPMN = _v4_model("BPMNDiagram", [
    _v4_node("pool", "bpmnPool", (0, 0), (1000, 600), {"name": "Review Swarm"}),
    _v4_node("writer", "bpmnSwimlane", (40, 0), (960, 200),
             {"name": "Writer Agent", "isAgentic": True, "role": "solution", "trustScore": 75,
              "multiplicity": 1, "agentDiagramRef": "agent-writer"}, parent="pool"),
    _v4_node("reviewers", "bpmnSwimlane", (40, 200), (960, 200),
             {"name": "Reviewer Agents", "isAgentic": True, "role": "solution", "trustScore": 80,
              "multiplicity": 3, "agentDiagramRef": None}, parent="pool"),
    _v4_node("supervisor", "bpmnSwimlane", (40, 400), (960, 200),
             {"name": "Supervisor Agent", "isAgentic": True, "role": "supervision", "trustScore": 90,
              "multiplicity": 1, "agentDiagramRef": None}, parent="pool"),
    _v4_node("start", "bpmnStartEvent", (40, 80), (40, 40),
             {"name": "Document submitted", "eventType": "default"}, parent="writer"),
    _v4_node("draft", "bpmnTask", (140, 60), (160, 80),
             {"name": "Draft Summary", "taskType": "service", "marker": "none", "isAgentic": True,
              "reflectionMode": "cross", "reflectionReviewerLaneId": "supervisor", "trustScore": 75,
              "agentDiagramRef": "agent-writer"}, parent="writer"),
    _v4_node("fan_out", "bpmnGateway", (360, 75), (50, 50),
             {"name": "", "gatewayType": "parallel", "isAgentic": True, "gatewayRole": "diverging",
              "trustScore": 70}, parent="writer"),
    _v4_node("review", "bpmnTask", (460, 60), (160, 80),
             {"name": "Review Summary", "taskType": "service", "marker": "none", "isAgentic": True,
              "reflectionMode": "self", "trustScore": 80}, parent="reviewers"),
    _v4_node("merge", "bpmnGateway", (660, 75), (50, 50),
             {"name": "", "gatewayType": "parallel", "isAgentic": True, "gatewayRole": "merging",
              "trustScore": 90, "governanceDsl": _GOVERNANCE_DSL}, parent="supervisor"),
    _v4_node("published", "bpmnEndEvent", (810, 80), (40, 40),
             {"name": "Summary published", "eventType": "default"}, parent="supervisor"),
], [
    _v4_edge("f1", "BPMNSequenceFlow", ("start", "Right"), ("draft", "Left"),
             [(120, 100), (180, 100)], flowType="sequence"),
    _v4_edge("f2", "BPMNSequenceFlow", ("draft", "Right"), ("fan_out", "Left"),
             [(340, 100), (400, 100)], flowType="sequence"),
    _v4_edge("f3", "BPMNSequenceFlow", ("fan_out", "Down"), ("review", "Left"),
             [(425, 125), (425, 300), (500, 300)], flowType="sequence"),
    _v4_edge("f4", "BPMNSequenceFlow", ("fan_out", "Right"), ("merge", "Up"),
             [(450, 100), (725, 100), (725, 475)], label="skip review", flowType="sequence",
             isDefault=True),
    _v4_edge("f5", "BPMNSequenceFlow", ("review", "Right"), ("merge", "Left"),
             [(660, 300), (700, 500)], flowType="sequence"),
    _v4_edge("f6", "BPMNSequenceFlow", ("merge", "Right"), ("published", "Left"),
             [(750, 500), (850, 500)], flowType="sequence"),
])


# AgentDiagram A2A tags -----------------------------------------------------

_A2A_OUT = "a2a:out;peer=Reviewer;ref=agent-reviewer;flow=f3;order=1;kind=request"
_A2A_IN = "a2a:in;peer=Reviewer;ref=agent-reviewer;flow=f5;order=2;kind=response"

V3_A2A_AGENT = {
    "version": "3.0.0",
    "type": "AgentDiagram",
    "elements": {
        "drafting": _v3_element("drafting", "Drafting", "AgentState", None, _bounds(100, 100, 200, 100),
                                description=_A2A_OUT, bodies=[], fallbackBodies=[],
                                hasBody=False, hasFallbackBody=False, replyType="text"),
        "waiting": _v3_element("waiting", "AwaitReview", "AgentState", None, _bounds(500, 100, 200, 100),
                               bodies=[], fallbackBodies=[], hasBody=False, hasFallbackBody=False,
                               replyType="text"),
    },
    "relationships": {
        "t1": _v3_relationship("t1", "AgentStateTransition", ("drafting", "Right"), ("waiting", "Left"),
                               [(300, 150), (500, 150)], name=_A2A_IN,
                               transitionType="predefined",
                               predefined={"predefinedType": "when_intent_matched", "intentName": "done"},
                               custom={"condition": []}),
    },
}

V4_A2A_AGENT = _v4_model("AgentDiagram", [
    _v4_node("drafting", "AgentState", (100, 100), (200, 100),
             {"name": "Drafting", "description": _A2A_OUT, "replyType": "text",
              "bodies": [], "fallbackBodies": []}),
    _v4_node("waiting", "AgentState", (500, 100), (200, 100),
             {"name": "AwaitReview", "replyType": "text", "bodies": [], "fallbackBodies": []}),
], [
    _v4_edge("t1", "AgentStateTransition", ("drafting", "Right"), ("waiting", "Left"),
             [(300, 150), (500, 150)], label=_A2A_IN, transitionType="predefined",
             predefined={"predefinedType": "when_intent_matched", "intentName": "done"},
             legacyShape=1),
])


class TestArchitectureAndAgenticRoundTrip:
    @pytest.mark.parametrize("v3, v4, bucket", [
        (V3_COMPONENT, V4_COMPONENT, "ComponentDiagram"),
        (V3_DEPLOYMENT, V4_DEPLOYMENT, "DeploymentDiagram"),
        (V3_AGENTIC_BPMN, V4_AGENTIC_BPMN, "BPMN"),
        (V3_A2A_AGENT, V4_A2A_AGENT, "AgentDiagram"),
    ], ids=["component", "deployment", "agentic-bpmn", "a2a-agent"])
    def test_v4_normalizes_back_to_the_original_v3(self, v3, v4, bucket):
        snapshot = copy.deepcopy(v4)
        converted = normalize_model(v4, bucket)
        assert converted["version"].startswith("3.")
        assert _v3_view(converted) == _v3_view(v3)
        assert v4 == snapshot

    def test_component_summary_reads_converted_stereotypes(self):
        detail = detailed_model_summary(normalize_model(V4_COMPONENT, "ComponentDiagram"),
                                        "ComponentDiagram")
        assert "[swarm] Review Swarm (Subsystem:subsystem)" in detail
        assert "[planner] Planner (Component:supervision [in Review Swarm])" in detail
        assert "Dependency: [planner] Planner --delegates--> [writer] Writer" in detail

    def test_deployment_summary_reads_converted_nodes(self):
        detail = detailed_model_summary(normalize_model(V4_DEPLOYMENT, "DeploymentDiagram"),
                                        "DeploymentDiagram")
        assert "[cloud] Cloud Host (Node:cloud)" in detail
        assert "[worker] worker.jar (Artifact [in Cloud Host])" in detail
        assert "[api] Planner Service (Component:component)" in detail
        assert "Dependency: [api] Planner Service ---> [worker] worker.jar" in detail

    def test_agentic_bpmn_summary_reads_lane_and_node_metadata(self):
        detail = detailed_model_summary(normalize_model(V4_AGENTIC_BPMN, "BPMN"), "BPMN")
        assert "Lane: [reviewers] Reviewer Agents (role=solution, agentic=true, multiplicity=3)" in detail
        assert ("[draft] Draft Summary (Task, taskType=service, lane=Writer Agent, agentic=true, "
                "trust=75, reflection=cross, agentDiagramRef=set)") in detail
        assert "[merge] (Gateway, gatewayType=parallel, lane=Supervisor Agent, agentic=true" in detail
        assert "role=merging, governanceDsl=set" in detail


# ---------------------------------------------------------------------------
# Editor-produced fixture: the Agentic Bug-fixing template as the editor's own
# migrator writes it (v4) and as the v3 editor shipped it.
# ---------------------------------------------------------------------------

_EDITOR_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "editor_v4"
# Layout and styling fields the v4 shape stores differently (positions are
# parent-relative, paths are recomputed); everything else must survive.
_LAYOUT_FIELDS = {"bounds", "owner", "path", "id", "highlight", "fillColor", "strokeColor", "textColor",
                  "direction"}


def _empty(value):
    return value in (None, "", [], {}, False)


def _editor_project(version):
    path = _EDITOR_FIXTURES / f"bug_fixing.{version}.json"
    return json.loads(path.read_text(encoding="utf-8"))["project"]


class TestEditorProducedFixture:
    def test_bug_fixing_template_normalizes_to_the_v3_template(self):
        converted = normalize_project_snapshot(_editor_project("v4"))
        reference = _editor_project("v3")
        assert set(converted["diagrams"]) == set(reference["diagrams"])
        mismatches = []
        for diagram_type, tabs in reference["diagrams"].items():
            for index, tab in enumerate(tabs):
                model = converted["diagrams"][diagram_type][index]["model"]
                assert model["version"].startswith("3."), (diagram_type, index)
                for kind in ("elements", "relationships"):
                    for element_id, expected in tab["model"][kind].items():
                        actual = model[kind].get(element_id)
                        if actual is None:
                            mismatches.append((diagram_type, kind, element_id, "missing"))
                            continue
                        for key, value in expected.items():
                            # v3 ``actions`` is an alias of ``bodies`` (model_context reads either).
                            if key in _LAYOUT_FIELDS or (key == "actions" and expected["type"] == "AgentState"):
                                continue
                            if key in ("source", "target") and isinstance(value, dict):
                                if actual[key].get("element") != value.get("element"):
                                    mismatches.append((diagram_type, element_id, key))
                                continue
                            if actual.get(key) != value and not (_empty(value) and _empty(actual.get(key))):
                                mismatches.append((diagram_type, element_id, key, value, actual.get(key)))
        assert mismatches == []


# ---------------------------------------------------------------------------
# NNDiagram (generic structural conversion) and non-UML pass-through
# ---------------------------------------------------------------------------

class TestOtherTypes:
    def test_nn_layers_are_converted_structurally(self):
        model = {"version": "4.0.0", "type": "NNDiagram", "nodes": [
            {"id": "c", "type": "NNContainer", "position": {"x": 0, "y": 0}, "data": {"name": "net"}},
            {"id": "l1", "type": "Conv2DLayer", "parentId": "c", "position": {"x": 10, "y": 10},
             "data": {"name": "conv", "attributes": {"kernel_dim": "[3, 3]", "input_reused": False}}},
            {"id": "r", "type": "NNReference", "data": {"name": "ref", "referenceTarget": "c"}},
        ], "edges": [{"id": "n", "type": "NNNext", "source": "l1", "target": "r", "data": {}}]}
        v3 = convert_v4_model_to_v3(model)
        assert v3["elements"]["l1"]["type"] == "Conv2DLayer"
        assert v3["elements"]["l1"]["owner"] == "c"
        assert v3["elements"]["r"]["referencedNN"] == "c"
        assert v3["relationships"]["n"]["type"] == "NNNext"

    @pytest.mark.parametrize("diagram_type,model", [
        ("GUINoCodeDiagram", {"version": "4.0.0", "pages": [{"name": "Home"}], "nodes": []}),
        ("QuantumCircuitDiagram", {"version": "4.0.0", "cols": [["H"]], "nodes": []}),
    ])
    def test_gui_and_quantum_pass_through(self, diagram_type, model):
        assert normalize_model(model, diagram_type) is model
        assert convert_v4_model_to_v3({**model, "type": diagram_type}) == {**model, "type": diagram_type}


# ---------------------------------------------------------------------------
# Project snapshot
# ---------------------------------------------------------------------------

def _mixed_snapshot():
    gui_model = {"version": "4.0.0", "pages": [{"name": "Home"}], "nodes": []}
    return {
        "id": "proj-1",
        "name": "Shop",
        "diagrams": {
            "ClassDiagram": [
                {"id": "c1", "title": "Shop", "model": copy.deepcopy(V4_CLASS)},
                {"id": "c2", "title": "Legacy", "model": copy.deepcopy(MINIMAL_CLASS_MODEL)},
            ],
            "ObjectDiagram": [{"id": "o1", "title": "Objects", "model": copy.deepcopy(V3_CLASS)}],
            "GUINoCodeDiagram": [{"id": "g1", "title": "GUI", "model": gui_model}],
            "QuantumCircuitDiagram": [{"id": "q1", "title": "Q", "model": {"cols": []}}],
            # Legacy single-dict layout with a v4 model.
            "StateMachineDiagram": {"id": "s1", "title": "SM",
                                    "model": copy.deepcopy(TestStateMachineDiagram.MODEL)},
        },
    }


class TestProjectSnapshot:
    def test_mixed_snapshot(self):
        snapshot = _mixed_snapshot()
        before = copy.deepcopy(snapshot)
        out = normalize_project_snapshot(snapshot)

        assert snapshot == before, "input snapshot must not be mutated"
        assert out is not snapshot
        assert out["id"] == "proj-1" and out["name"] == "Shop"

        cls_tabs = out["diagrams"]["ClassDiagram"]
        assert cls_tabs[0]["id"] == "c1" and cls_tabs[0]["title"] == "Shop"
        assert "elements" in cls_tabs[0]["model"] and "nodes" not in cls_tabs[0]["model"]
        # v3 tabs, the v3 object diagram, GUI and Quantum are passed through as-is.
        assert cls_tabs[1] is snapshot["diagrams"]["ClassDiagram"][1]
        assert out["diagrams"]["ObjectDiagram"] is snapshot["diagrams"]["ObjectDiagram"]
        assert out["diagrams"]["GUINoCodeDiagram"] is snapshot["diagrams"]["GUINoCodeDiagram"]
        assert out["diagrams"]["QuantumCircuitDiagram"] is snapshot["diagrams"]["QuantumCircuitDiagram"]
        sm = out["diagrams"]["StateMachineDiagram"]
        assert sm["id"] == "s1" and "elements" in sm["model"]

    def test_all_v3_snapshot_is_returned_as_is(self):
        snapshot = {"diagrams": {"ClassDiagram": [{"id": "c", "model": MINIMAL_CLASS_MODEL}]}}
        assert normalize_project_snapshot(snapshot) is snapshot

    def test_non_dict_input(self):
        assert normalize_project_snapshot(None) is None
        assert normalize_project_snapshot({"diagrams": None}) == {"diagrams": None}

    def test_v4_reference_diagram_inside_v3_object_model(self):
        obj_model = {"version": "3.0.0", "type": "ObjectDiagram", "elements": {}, "relationships": {},
                     "referenceDiagramData": copy.deepcopy(V4_CLASS)}
        out = normalize_project_snapshot({"diagrams": {"ObjectDiagram": [{"model": obj_model}]}})
        ref = out["diagrams"]["ObjectDiagram"][0]["model"]["referenceDiagramData"]
        assert ref["elements"]["customer"]["type"] == "Class"
        assert "nodes" in obj_model["referenceDiagramData"]  # input untouched


# ---------------------------------------------------------------------------
# Adapter boundary (protocol/adapters.py)
# ---------------------------------------------------------------------------

def _v4_payload(message="add an email attribute to Customer", **kw):
    return make_v2_payload(message, "ClassDiagram", project_snapshot=_mixed_snapshot(), **kw)


class TestAdapterBoundary:
    def test_current_model_is_v3(self):
        request = parse_v2_payload(_v4_payload())
        model = request.current_model
        assert isinstance(model.get("elements"), dict) and "nodes" not in model
        assert request.context.active_model is model
        tab = request.context.project_snapshot["diagrams"]["ClassDiagram"][0]
        assert tab["model"] is model
        assert request.context.diagram_summaries[0]["diagramId"] == "c1"
        # raw_payload's context carries the same normalized snapshot.
        assert request.raw_payload["context"]["projectSnapshot"] is request.context.project_snapshot

    def test_summaries_are_non_empty_for_v4_input(self):
        model = parse_v2_payload(_v4_payload()).current_model
        assert is_diagram_nontrivial(model, "ClassDiagram")
        compact = compact_model_summary(model, "ClassDiagram")
        assert "Customer" in compact and "Order" in compact
        assert "3 relationship(s)" in compact
        detail = detailed_model_summary(model, "ClassDiagram")
        # A private attribute and a primary key are shown as such.
        assert "Customer | attributes: - customerId: int {id}" in detail
        # The abstract parent (a stereotyped v4 class) is listed and named.
        assert "Person (abstract)" in detail
        assert "Generalizations (1): Customer extends Person" in detail
        assert ('Customer -> Order (directed association) [Customer 1 role customer, Order 0..* role orders] "places"'
                in detail)

    def test_class_modify_path_finds_v4_classes(self):
        model = parse_v2_payload(_v4_payload()).current_model
        handler = ClassDiagramHandler(None)
        classes, attrs, methods = handler._build_model_index(model)
        assert {"person", "customer", "order", "status"} <= classes
        assert {"name", "customerid", "total"} <= attrs
        assert "greet" in methods
        assert handler._enum_names_in_model(model) == {"Status"}
        # A removal naming an existing member survives the phantom-target check.
        spec = {"action": "modify_model", "modification": {
            "action": "remove_attribute",
            "target": {"className": "Order", "attributeName": "total"}}}
        assert handler._drop_phantom_target_ops(spec, model) == []

    def test_legacy_active_model_is_ignored(self):
        """The model comes from ``projectSnapshot``; ``activeModel`` is neither read nor converted."""
        snapshot = {"diagrams": {"ClassDiagram": [{"id": "c", "model": copy.deepcopy(V4_CLASS)}]}}
        payload = make_v2_payload("hi", "ClassDiagram", active_model={"version": "4.0.0", "nodes": "broken"},
                                  project_snapshot=snapshot)
        request = parse_v2_payload(payload)
        assert "elements" in request.current_model and "nodes" not in request.current_model

    def test_v3_payload_is_unchanged(self):
        snapshot = {"diagrams": {"ClassDiagram": [{"id": "c", "model": copy.deepcopy(MINIMAL_CLASS_MODEL)}]}}
        request = parse_v2_payload(make_v2_payload("hi", "ClassDiagram", project_snapshot=snapshot))
        assert request.current_model == MINIMAL_CLASS_MODEL
        assert request.context.project_snapshot == snapshot


# ---------------------------------------------------------------------------
# Malformed v4 payloads: never read as an empty diagram
# ---------------------------------------------------------------------------

_LOGGER = "protocol.v4_to_v3"
_GOOD_NODE = {"id": "n1", "type": "class", "position": {"x": 0, "y": 0},
              "data": {"name": "Book", "attributes": [], "methods": []}}


def _v4(nodes, edges=None):
    model = {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes}
    if edges is not None:
        model["edges"] = edges
    return model


def _class_snapshot_payload(model, active="ClassDiagram"):
    return make_v2_payload("create a complete library system", active, project_snapshot={
        "id": "p1", "diagrams": {
            "ClassDiagram": [{"id": "t1", "title": "Library", "model": model}],
            "StateMachineDiagram": [{"id": "s1", "title": "States", "model": {
                "version": "3.0.0", "type": "StateMachineDiagram", "elements": {}, "relationships": {}}}],
        }})


class TestMalformedV4:
    @pytest.mark.parametrize("model", [
        _v4("oops"),
        _v4({"n1": _GOOD_NODE}),
        _v4([_GOOD_NODE], edges="oops"),
        _v4([{"type": "class", "data": {"name": "Book"}}]),
        _v4([{"id": 7, "type": "class"}, {"id": "", "type": "class"}]),
        _v4(["n1", None, 3]),
    ], ids=["nodes-string", "nodes-dict", "edges-string", "no-id", "bad-ids", "non-dict-nodes"])
    def test_an_unreadable_model_raises(self, model, caplog):
        with caplog.at_level("WARNING", logger=_LOGGER):
            with pytest.raises(ModelConversionError) as error:
                normalize_model(model, "ClassDiagram")
        assert "class diagram" in str(error.value).lower()
        assert any("ClassDiagram" in r.getMessage() for r in caplog.records)
        with pytest.raises(ModelConversionError):
            convert_v4_model_to_v3(model, "ClassDiagram")

    def test_an_unusable_node_or_edge_is_dropped_with_a_warning(self, caplog):
        model = _v4(
            [_GOOD_NODE, "junk", {"type": "class", "data": {"name": "NoId"}}],
            edges=[{"id": "e1", "source": "n1", "target": "n1", "type": "ClassBidirectional"},
                   {"source": "n1", "target": "n1"}, 5],
        )
        with caplog.at_level("WARNING", logger=_LOGGER):
            out = normalize_model(model, "ClassDiagram")
        assert list(out["elements"]) == ["n1"]
        assert list(out["relationships"]) == ["e1"]
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 4
        assert all("ClassDiagram" in w for w in warnings)
        assert any("nodes[1]" in w and "not an object" in w for w in warnings)
        assert any("nodes[2]" in w and "no id" in w for w in warnings)
        assert any("edges[1]" in w and "no id" in w for w in warnings)

    def test_an_empty_v4_model_is_an_empty_diagram(self):
        out = normalize_model(_v4([], edges=[]), "ClassDiagram")
        assert out["elements"] == {} and out["relationships"] == {}
        assert normalize_model({"version": "4.0.0", "type": "ClassDiagram"}, "ClassDiagram")["elements"] == {}

    def test_the_active_diagram_fails_the_request(self):
        with pytest.raises(ModelConversionError):
            parse_v2_payload(_class_snapshot_payload(_v4("oops")))

    def test_a_background_diagram_is_skipped_with_a_warning(self, caplog):
        with caplog.at_level("WARNING", logger=_LOGGER):
            request = parse_v2_payload(_class_snapshot_payload(_v4("oops"), active="StateMachineDiagram"))
        tab = request.context.project_snapshot["diagrams"]["ClassDiagram"][0]
        assert tab == {"id": "t1", "title": "Library", "model": None}
        assert request.current_model["type"] == "StateMachineDiagram"
        skipped = [r for r in caplog.records if "Skipped" in r.getMessage()]
        assert len(skipped) == 1 and skipped[0].levelname == "WARNING"
        assert "ClassDiagram" in skipped[0].getMessage() and "Library" in skipped[0].getMessage()


# ---------------------------------------------------------------------------
# Hardening: non-string type, deep parent chains, link messages, NaN numbers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_type", [{"a": 1}, ["ClassDiagram"], 7])
def test_normalize_model_tolerates_non_string_type(bad_type):
    model = {"type": bad_type, "version": "4.0.0", "nodes": [], "edges": []}
    try:
        normalize_model(model)
    except ModelConversionError:
        pass  # the documented contract; any other exception escapes it


def test_absolute_positions_deep_reverse_chain_is_iterative():
    from protocol.v4_to_v3 import _absolute_positions

    depth = 5000
    # Reverse order: the deepest child is listed first, so a recursive resolver nests.
    nodes = [
        {"id": f"n{i}", "position": {"x": 1, "y": 2},
         **({"parentId": f"n{i - 1}"} if i else {})}
        for i in range(depth)
    ][::-1]
    pos = _absolute_positions(nodes)
    assert pos[f"n{depth - 1}"] == (depth, 2 * depth)


def test_absolute_positions_cycle_terminates():
    from protocol.v4_to_v3 import _absolute_positions

    nodes = [
        {"id": "a", "position": {"x": 1, "y": 1}, "parentId": "b"},
        {"id": "b", "position": {"x": 2, "y": 2}, "parentId": "a"},
    ]
    pos = _absolute_positions(nodes)
    assert set(pos) == {"a", "b"}


def test_edge_messages_map_to_v3_object_with_inverted_direction():
    from protocol.v4_to_v3 import _convert_edge

    edge = {
        "id": "e1", "type": "CommunicationLink", "source": "a", "target": "b",
        "data": {"messages": [
            {"id": "m1", "text": "hello", "direction": "source"},
            {"id": "m2", "text": "back", "direction": "target"},
        ]},
    }
    rel = _convert_edge(edge)
    assert rel["messages"] == {
        "m1": {"id": "m1", "name": "hello", "direction": "target"},
        "m2": {"id": "m2", "name": "back", "direction": "source"},
    }


def test_edge_without_messages_has_no_messages_key():
    from protocol.v4_to_v3 import _convert_edge

    rel = _convert_edge({"id": "e", "type": "CommunicationLink", "data": {}})
    assert "messages" not in rel


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "nan", "inf"])
def test_num_rejects_non_finite(bad):
    from protocol.v4_to_v3 import _num

    assert _num(bad) == 0
    assert _num(bad, 5) == 5


class TestDirectedAssociationSummary:
    """The v4 editor sends a directed association as ClassBidirectional with one end not navigable."""

    @staticmethod
    def _summary(source_navigable, target_navigable):
        from utilities.model_context import detailed_model_summary

        model = {"version": "4.0.0", "type": "ClassDiagram", "nodes": [
            {"id": "a", "type": "class", "position": {"x": 0, "y": 0}, "width": 100, "height": 60,
             "data": {"name": "Order", "attributes": [], "methods": []}},
            {"id": "b", "type": "class", "position": {"x": 300, "y": 0}, "width": 100, "height": 60,
             "data": {"name": "Customer", "attributes": [], "methods": []}}],
            "edges": [{"id": "e", "type": "ClassBidirectional", "source": "a", "target": "b",
                       "data": {"sourceMultiplicity": "*", "targetMultiplicity": "1",
                                "sourceNavigable": source_navigable, "targetNavigable": target_navigable}}]}
        v3 = convert_v4_model_to_v3(model, "ClassDiagram")
        return [line for line in detailed_model_summary(v3, "ClassDiagram").splitlines() if "->" in line]

    def test_navigable_target_reads_as_a_directed_association(self):
        assert "Order -> Customer (directed association) [Order *, Customer 1]" in self._summary(False, True)[0]

    def test_navigable_source_points_the_other_way(self):
        assert "Customer -> Order (directed association) [Customer 1, Order *]" in self._summary(True, False)[0]

    def test_both_ends_navigable_stays_an_association(self):
        assert "Order -> Customer (association)" in self._summary(True, True)[0]


class TestStructuredMethodRows:
    """The v4 editor stores a method as a bare name plus ``parameters`` / ``returnType``; the old editor
    sent one signature string, which ``class_metadata`` and the class handler still parse."""

    @staticmethod
    def _v3(method_row):
        model = {"version": "4.0.0", "type": "ClassDiagram", "nodes": [
            {"id": "room", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
             "data": {"name": "Room", "attributes": [], "methods": [method_row]}}], "edges": []}
        return convert_v4_model_to_v3(model, "ClassDiagram")

    def test_a_structured_method_reaches_the_handlers_as_its_signature(self):
        v3 = self._v3({"id": "m1", "name": "calculate_price", "visibility": "public", "returnType": "float",
                       "parameters": [{"id": "p0", "name": "self", "parameterType": ""},
                                      {"id": "p1", "name": "nights", "parameterType": "int"},
                                      {"id": "p2", "name": "discount", "parameterType": "float"}]})
        method = v3["elements"]["m1"]
        assert method["name"] == "+ calculate_price(self, nights: int, discount: float): float"
        assert "parameters" not in method and "returnType" not in method and method["signatureInFields"] is True

    def test_the_metadata_sees_an_instance_method_and_its_parameters(self):
        from utilities.class_metadata import extract_class_metadata

        v3 = self._v3({"id": "m1", "name": "book", "visibility": "private", "returnType": "",
                       "parameters": [{"id": "p0", "name": "self", "parameterType": ""},
                                      {"id": "p1", "name": "guest", "parameterType": "str"}]})
        assert v3["elements"]["m1"]["name"] == "- book(self, guest: str)"
        (room,) = extract_class_metadata(v3)
        method = room["methods"][0]
        assert method["isInstanceMethod"] is True and method["params"] == ["guest"]

    def test_a_signature_the_row_already_carries_is_kept(self):
        v3 = self._v3({"id": "m1", "name": "+ ping(): str", "visibility": "public"})
        assert v3["elements"]["m1"]["name"] == "+ ping(): str" and "signatureInFields" not in v3["elements"]["m1"]
