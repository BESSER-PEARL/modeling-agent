"""An edit of one of several links between the same two elements reaches the one the user named.

With ``approve`` and ``reject`` both from Review to Done, the reply named only the two states:
"rename the reject transition" renamed ``approve`` (the editor took the first one) and "delete the
approve transition" deleted both. The model answers below are what the LLM returns; ``*Name`` /
``label`` is the field it names the existing link with.
"""

from unittest.mock import patch

import pytest

from diagram_handlers.types.agent_diagram_handler import AgentDiagramHandler
from diagram_handlers.types.bpmn_diagram_handler import BPMNDiagramHandler
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from diagram_handlers.types.deployment_diagram_handler import DeploymentDiagramHandler
from diagram_handlers.types.state_machine_handler import StateMachineHandler
from protocol.v4_to_v3 import normalize_model
from schemas import (
    AgentModificationResponse, BPMNModificationResponse, ClassModificationResponse,
    DeploymentModificationResponse, StateMachineModificationResponse,
)
from utilities.model_context import detailed_model_summary


def _model(diagram_type, elements, links):
    return {
        "type": diagram_type,
        "elements": {eid: {"id": eid, "owner": None, "type": kind, "name": name} for eid, kind, name in elements},
        "relationships": {
            rid: {"id": rid, "type": kind, "source": {"element": src}, "target": {"element": dst}, **fields}
            for rid, kind, src, dst, fields in links
        },
    }


def _modify(handler_class, schema, model, mods, request="change it"):
    parsed = schema.model_validate({"modifications": mods, "message": ""})
    with patch.object(handler_class, "predict_structured", return_value=parsed):
        spec = handler_class(None).generate_modification(request, current_model=model)
    return spec, spec.get("modifications") or [m for m in [spec.get("modification")] if m]


# --- State machine -----------------------------------------------------------

def _review(*links):
    links = links or (("t-approve", {"name": "approve"}), ("t-reject", {"name": "reject"}))
    return _model(
        "StateMachineDiagram",
        [("review", "State", "Review"), ("done", "State", "Done"), ("draft", "State", "Draft")],
        [("t-submit", "StateTransition", "draft", "review", {"name": "submit"})]
        + [(rid, "StateTransition", "review", "done", fields) for rid, fields in links],
    )


def _drawn_review(*links):
    """Review and Done with *links* between them, read from the model the editor sends (v4)."""
    return normalize_model({
        "version": "4.0.0", "type": "StateMachineDiagram",
        "nodes": [{"id": sid, "type": "State", "position": {"x": 0, "y": 0}, "data": {"name": name}}
                  for sid, name in (("review", "Review"), ("done", "Done"))],
        "edges": [{"id": rid, "type": "StateTransition", "source": "review", "target": "done", "data": data}
                  for rid, data in links],
    })


def _sm(mods, model=None):
    return _modify(StateMachineHandler, StateMachineModificationResponse, model or _review(), mods)


def _review_to_done(name=None):
    return {"sourceState": "Review", "targetState": "Done", **({"transitionName": name} if name else {})}


def _refused(spec, *existing):
    assert spec["action"] == "assistant_message"
    for name in existing:
        assert f"**{name}**" in spec["message"]


class TestStateMachine:
    def test_renames_the_named_transition(self):
        _, mods = _sm([{"action": "modify_transition", "target": _review_to_done("reject"),
                        "changes": {"trigger": "decline"}}])
        assert mods[0]["target"]["transitionId"] == "t-reject"

    def test_deletes_only_the_named_transition(self):
        spec, mods = _sm([{"action": "remove_element", "target": _review_to_done("Approve")}])
        assert [(m["action"], m["target"]["transitionId"]) for m in mods] == [("remove_transition", "t-approve")]
        assert spec["message"] == "Removed transition **Review → Done (approve)**."

    def test_deletes_both_when_both_are_named(self):
        _, mods = _sm([{"action": "remove_element", "target": _review_to_done(n)} for n in ("approve", "reject")])
        assert [m["target"]["transitionId"] for m in mods] == ["t-approve", "t-reject"]

    @pytest.mark.parametrize("mod", [
        {"action": "modify_transition", "target": _review_to_done(), "changes": {"trigger": "decline"}},
        {"action": "remove_element", "target": _review_to_done()},
        # The new name is no name of an existing transition.
        {"action": "modify_transition", "target": _review_to_done("decline"), "changes": {"trigger": "decline"}},
        {"action": "remove_element", "target": _review_to_done("cancel")},
    ])
    def test_unclear_which_one_changes_nothing_and_lists_them(self, mod):
        spec, _ = _sm([mod])
        _refused(spec, "approve", "reject")

    def test_the_other_changes_of_the_batch_are_kept(self):
        spec, mods = _sm([
            {"action": "modify_state", "target": {"stateName": "Draft"}, "changes": {"name": "Sketch"}},
            {"action": "remove_element", "target": _review_to_done()},
        ])
        assert [m["action"] for m in mods] == ["modify_state"]
        assert "**approve**, **reject**" in spec["message"]

    def test_the_guard_tells_two_transitions_on_one_event_apart(self):
        model = _review(("t-small", {"name": "approve", "guard": "amount < 10"}),
                        ("t-large", {"name": "approve", "guard": "amount >= 10"}))
        spec, _ = _sm([{"action": "remove_element", "target": _review_to_done("approve")}], model)
        _refused(spec, "approve [amount < 10]", "approve [amount >= 10]")
        _, mods = _sm([{"action": "remove_element", "target": _review_to_done("approve [amount >= 10]")}], model)
        assert mods[0]["target"]["transitionId"] == "t-large"

    def test_the_only_transition_is_found_by_the_name_the_summary_shows(self):
        model = _drawn_review(("t-only", {"name": "approve", "code": "notify"}))
        assert "approve /notify" in detailed_model_summary(model, "StateMachineDiagram")
        _, mods = _sm([{"action": "remove_element", "target": _review_to_done("approve /notify")}], model)
        assert mods[0]["target"]["transitionId"] == "t-only"

    def test_the_effect_tells_two_transitions_on_one_event_apart(self):
        model = _drawn_review(("t-mail", {"name": "approve", "code": "send_mail()"}),
                              ("t-log", {"name": "approve", "code": "write_log()"}))
        summary = detailed_model_summary(model, "StateMachineDiagram")
        assert "approve /send_mail()" in summary and "approve /write_log()" in summary
        for name in ("approve /write_log()", "write_log()"):
            _, mods = _sm([{"action": "remove_element", "target": _review_to_done(name)}], model)
            assert [m["target"]["transitionId"] for m in mods] == ["t-log"]

    def test_one_without_an_event_can_be_named(self):
        model = _review(("t-approve", {"name": "approve"}), ("t-plain", {"name": ""}))
        _, mods = _sm([{"action": "remove_element", "target": _review_to_done("no event")}], model)
        assert mods[0]["target"]["transitionId"] == "t-plain"

    def test_two_with_the_same_name_are_left_to_the_canvas(self):
        model = _review(("t-1", {"name": "approve"}), ("t-2", {"name": "approve"}))
        spec, _ = _sm([{"action": "remove_element", "target": _review_to_done("approve")}], model)
        _refused(spec, "approve")
        assert "canvas" in spec["message"]

    def test_a_single_transition_is_sent_with_its_id_too(self):
        # A batch may add a second one between the same states before it changes this one.
        _, mods = _sm([{"action": "modify_transition", "target": {"sourceState": "Draft", "targetState": "Review"},
                        "changes": {"trigger": "send"}}])
        assert mods[0]["target"] == {
            "stateName": None, "sourceState": "Draft", "targetState": "Review", "transitionId": "t-submit"}

    @pytest.mark.parametrize("action, changes, verb", [
        ("remove_element", None, "delete"), ("modify_transition", {"guard": "late"}, "change")])
    def test_a_single_transition_with_another_name_is_asked_about(self, action, changes, verb):
        spec, _ = _sm([{"action": action, "changes": changes, "target": {
            "sourceState": "Draft", "targetState": "Review", "transitionName": "withdraw"}}])
        assert spec["message"] == (
            f'The only transition from **Draft** to **Review** is **submit**. Say "{verb} submit" if you mean that one.')


# --- Agent diagram -----------------------------------------------------------

def _agent():
    def on(kind, **extra):
        return {"transitionType": "predefined", "predefined": {"predefinedType": kind, **extra}}
    return _model(
        "AgentDiagram",
        [("ask", "AgentState", "ask"), ("end", "AgentState", "end"),
         ("i1", "AgentIntent", "ApproveIntent"), ("i2", "AgentIntent", "RejectIntent")],
        [("t-approve", "AgentStateTransition", "ask", "end", on("when_intent_matched", intentName="ApproveIntent")),
         ("t-reject", "AgentStateTransition", "ask", "end", on("when_intent_matched", intentName="RejectIntent")),
         ("t-else", "AgentStateTransition", "ask", "end", on("when_no_intent_matched")),
         ("t-age", "AgentStateTransition", "ask", "end", on("when_variable_operation_matched", conditionValue={
             "variable": "age", "operator": ">", "targetValue": "18"}))],
    )


def _agent_remove(**target):
    return _modify(AgentDiagramHandler, AgentModificationResponse, _agent(), [
        {"action": "remove_transition", "target": {"sourceStateName": "ask", "targetStateName": "end", **target}}])


class TestAgentDiagram:
    @pytest.mark.parametrize("name, link_id", [
        ("RejectIntent", "t-reject"), ("when_no_intent_matched", "t-else"), ("age > 18", "t-age"),
    ])
    def test_deletes_the_named_transition(self, name, link_id):
        _, mods = _agent_remove(transitionName=name)
        assert mods[0]["target"]["transitionId"] == link_id

    def test_unclear_which_one_lists_them(self):
        spec, _ = _agent_remove()
        _refused(spec, "ApproveIntent", "RejectIntent", "no intent matched", "age > 18")

    def test_the_summary_shows_the_name_of_each(self):
        summary = detailed_model_summary(_agent(), "AgentDiagram")
        for name in ("RejectIntent", "when_no_intent_matched", "age > 18"):
            assert name in summary


# --- Class diagram -----------------------------------------------------------

def _orders():
    return _model(
        "ClassDiagram",
        [("order", "Class", "Order"), ("person", "Class", "Person"), ("shop", "Class", "Shop")],
        [("r-buyer", "ClassBidirectional", "order", "person", {"name": "buyer"}),
         ("r-seller", "ClassBidirectional", "person", "order", {"name": "seller"}),
         ("r-owner", "ClassBidirectional", "shop", "person", {"name": "owner"}),
         ("r-isa", "ClassInheritance", "shop", "person", {"name": ""}),
         ("r-shop", "ClassBidirectional", "order", "shop", {"name": "owner"})],
    )


def _class(action, target, changes=None):
    return _modify(ClassDiagramHandler, ClassModificationResponse, _orders(),
                   [{"action": action, "target": target, "changes": changes}])


class TestClassDiagram:
    @pytest.mark.parametrize("kind, fields, wanted, goes", [
        ("ClassInheritance", {}, "owner", False),
        ("ClassInheritance", {}, "extends", True),
        ("ClassBidirectional", {}, "inheritance", False),
        ("ClassBidirectional", {}, "association", True),
        ("ClassBidirectional", {}, "owner", True),  # it has no name, so the LLM made one up
        ("ClassBidirectional", {"role": "customer"}, "seller", False),
        ("ClassBidirectional", {"role": "customer"}, "customer", True),
    ])
    def test_the_only_relationship_without_a_name(self, kind, fields, wanted, goes):
        model = _model("ClassDiagram", [("order", "Class", "Order"), ("person", "Class", "Person")],
                       [("r", kind, "order", "person", {"name": ""})])
        model["relationships"]["r"]["target"].update(fields)
        ends = {"sourceClass": "Order", "targetClass": "Person", "relationshipName": wanted}
        spec, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model,
                             [{"action": "remove_element", "target": ends}])
        assert [m["target"]["relationshipId"] for m in mods] == ["r"] if goes else "The only relationship" in spec["message"]

    @pytest.mark.parametrize("action, changes", [
        ("modify_relationship", {"targetMultiplicity": "0..1"}), ("remove_element", None),
    ])
    def test_the_named_association(self, action, changes):
        ends = {"sourceClass": "Order", "targetClass": "Person"}
        _, mods = _class(action, {**ends, "relationshipName": "seller"}, changes)
        assert mods[0]["target"]["relationshipId"] == "r-seller"
        spec, _ = _class(action, ends, changes)
        _refused(spec, "buyer", "seller")

    def test_an_unnamed_one_is_named_by_its_kind(self):
        _, mods = _class("remove_element", {
            "sourceClass": "Shop", "targetClass": "Person", "relationshipName": "inheritance"})
        assert mods[0]["target"]["relationshipId"] == "r-isa"

    def test_a_name_two_pairs_of_classes_use_is_not_enough(self):
        spec, _ = _class("remove_element", {"relationshipName": "owner"})
        _refused(spec, "owner (Shop → Person)", "owner (Order → Shop)")

    def test_a_single_relationship_needs_no_name(self):
        _, mods = _class("remove_element", {"sourceClass": "Order", "targetClass": "Shop"})
        assert mods[0]["target"]["relationshipId"] == "r-shop"
        assert "relationshipName" not in mods[0]["target"]


# --- BPMN and deployment -----------------------------------------------------

def _bpmn():
    return _model("BPMN", [("g", "BPMNGateway", "Stock?"), ("s", "BPMNTask", "Ship")],
                  [("f-yes", "BPMNFlow", "g", "s", {"name": "in stock"}),
                   ("f-no", "BPMNFlow", "g", "s", {"name": "back order"})])


def _deployment():
    return _model("DeploymentDiagram", [("a", "DeploymentNode", "Web"), ("b", "DeploymentNode", "Db")],
                  [("d-read", "DeploymentDependency", "a", "b", {"name": "reads"}),
                   ("d-write", "DeploymentDependency", "a", "b", {"name": "writes"})])


@pytest.mark.parametrize("handler, schema, model, action, ends, id_key, name, link_id, existing", [
    (BPMNDiagramHandler, BPMNModificationResponse, _bpmn, "remove_flow", {"source": "g", "target": "Ship"},
     "flowId", "back order", "f-no", ("in stock", "back order")),
    (DeploymentDiagramHandler, DeploymentModificationResponse, _deployment, "remove_dependency",
     {"source": "Web", "target": "Db"}, "relationshipId", "writes", "d-write", ("reads", "writes")),
])
def test_flows_and_dependencies(handler, schema, model, action, ends, id_key, name, link_id, existing):
    def remove(changes):
        return _modify(handler, schema, model(), [{"action": action, "target": {}, "changes": changes}])
    _, mods = remove({**ends, "label": name})
    assert mods[0]["target"][id_key] == link_id
    spec, _ = remove(ends)
    _refused(spec, *existing)
    summary = detailed_model_summary(model(), model()["type"])
    assert all(label in summary for label in existing)


# --- Names as an LLM words them -----------------------------------------------

def _single(handler, link, wanted):
    """Delete the one link of a diagram, which the LLM calls *wanted*."""
    kind, ends, name_in, elements = {
        StateMachineHandler: ("StateTransition", ("sourceState", "targetState"), "transitionName", "State"),
        AgentDiagramHandler: ("AgentStateTransition", ("sourceStateName", "targetStateName"), "transitionName", "AgentState"),
        ClassDiagramHandler: ("ClassBidirectional", ("sourceClass", "targetClass"), "relationshipName", "Class"),
        BPMNDiagramHandler: ("BPMNFlow", ("source", "target"), "label", "BPMNTask"),
        DeploymentDiagramHandler: ("DeploymentDependency", ("source", "target"), "label", "DeploymentNode"),
    }[handler]
    schema, action = {
        StateMachineHandler: (StateMachineModificationResponse, "remove_element"),
        AgentDiagramHandler: (AgentModificationResponse, "remove_transition"),
        ClassDiagramHandler: (ClassModificationResponse, "remove_element"),
        BPMNDiagramHandler: (BPMNModificationResponse, "remove_flow"),
        DeploymentDiagramHandler: (DeploymentModificationResponse, "remove_dependency"),
    }[handler]
    diagram = {BPMNDiagramHandler: "BPMN"}.get(handler, handler(None).get_diagram_type())
    model = _model(diagram, [("a", elements, "Order"), ("b", elements, "Person")],
                   [("the-link", link.pop("type", kind), "a", "b", link)])
    fields = {ends[0]: "Order", ends[1]: "Person", name_in: wanted}
    place = "changes" if name_in == "label" else "target"
    spec, mods = _modify(handler, schema, model, [{"action": action, "target": {}, "changes": None, place: fields}])
    ids = [v for m in mods for k, v in m["target"].items() if k.endswith("Id") and v]
    return ids == ["the-link"], spec


def _intent(name):
    return {"predefined": {"predefinedType": "when_intent_matched", "intentName": name}}


@pytest.mark.parametrize("handler, link, wanted", [
    # as the model summary prints them
    (StateMachineHandler, {"name": "", "guard": "x > 1"}, "[x > 1]"),
    (AgentDiagramHandler, _intent("ApproveIntent"), "on intent: ApproveIntent"),
    (BPMNDiagramHandler, {"name": "yes"}, "[yes]"),
    # in another spelling, or no name at all
    (StateMachineHandler, {"name": "approve", "guard": "x > 1"}, "approve[x>1]"),
    (StateMachineHandler, {"name": "approve()"}, "approve"),
    (StateMachineHandler, {"name": "paymentReceived"}, "payment received"),
    (StateMachineHandler, {"name": ""}, "Order -> Person"),
    (StateMachineHandler, {"name": ""}, "none"),
    (AgentDiagramHandler, _intent("ApproveIntent"), "when_intent_matched"),
    (AgentDiagramHandler, {"predefined": {"predefinedType": "when_no_intent_matched"}}, "no_intent_matched"),
    (ClassDiagramHandler, {"type": "ClassInheritance"}, "extends"),
    (ClassDiagramHandler, {"type": "ClassInheritance"}, "generalization"),
    (ClassDiagramHandler, {"type": "ClassComposition"}, "association"),
    (ClassDiagramHandler, {"name": ""}, "Order_Person"),
    (BPMNDiagramHandler, {"name": "in stock"}, "In_Stock"),
    (BPMNDiagramHandler, {"name": ""}, "yes"),
    (DeploymentDiagramHandler, {"name": ""}, "HTTPS"),
])
def test_the_only_link_is_found(handler, link, wanted):
    found, spec = _single(handler, link, wanted)
    assert found, spec["message"]


def test_a_one_way_association_goes_by_the_kind_the_summary_shows():
    model = _orders()
    ends = model["relationships"]["r-seller"]
    ends["name"], ends["source"]["navigable"], ends["target"]["navigable"] = "", False, True
    assert "directed association" in detailed_model_summary(model, "ClassDiagram")
    _, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model, [{
        "action": "remove_element", "target": {
            "sourceClass": "Person", "targetClass": "Order", "relationshipName": "directed association"}}])
    assert mods[0]["target"]["relationshipId"] == "r-seller"


def test_a_role_name_finds_its_association():
    model = _orders()
    model["relationships"]["r-buyer"]["target"]["role"] = "customer"
    _, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model, [{
        "action": "remove_element", "target": {
            "sourceClass": "Order", "targetClass": "Person", "relationshipName": "customer"}}])
    assert mods[0]["target"]["relationshipId"] == "r-buyer"


@pytest.mark.parametrize("handler, link, wanted", [
    # Each of these deleted the link once. The first ones: the user wrote the name in another language or form.
    (StateMachineHandler, {"name": "approve"}, "cancel"),
    (StateMachineHandler, {"name": "approve"}, "reject"),
    (StateMachineHandler, {"name": "approve"}, "rejection"),
    (StateMachineHandler, {"name": "approve"}, "deny"),
    (StateMachineHandler, {"name": "approve"}, "no event"),
    (StateMachineHandler, {"name": "paymentReceived"}, "paymentFailure"),
    (StateMachineHandler, {"name": "turnOff"}, "turnOn"),
    (StateMachineHandler, {"name": "-1"}, "+1"),
    (StateMachineHandler, {"name": "", "guard": "temp > 5"}, "[temp > -5]"),
    (StateMachineHandler, {"name": "", "guard": "amount >= 10"}, "[amount < 10]"),
    (AgentDiagramHandler, _intent("ApproveIntent"), "RejectIntent"),
    (ClassDiagramHandler, {"name": "buyer"}, "seller"),
    (BPMNDiagramHandler, {"name": "branch B"}, "branch A"),
    (BPMNDiagramHandler, {"name": "Plan B"}, "Plan A"),
    (DeploymentDiagramHandler, {"name": "reads"}, "writes"),
])
def test_the_only_link_is_asked_about_when_it_has_another_name(handler, link, wanted):
    found, spec = _single(handler, link, wanted)
    assert not found and "The only " in spec["message"] and 'Say "delete ' in spec["message"]


@pytest.mark.parametrize("names, wanted", [
    (("Plan A", "Plan B"), "plan"), (("turnOn", "turnOff"), "turn"),
    (("Option B", "Option"), "Option A"), (("-1", "next"), "+1"),
])
def test_a_name_that_only_resembles_one_is_asked_about(names, wanted):
    model = _review(*((f"t-{n}", {"name": name}) for n, name in enumerate(names)))
    spec, _ = _sm([{"action": "remove_element", "target": _review_to_done(wanted)}], model)
    _refused(spec, *names)


def test_no_guard_names_the_unguarded_one():
    model = _review(("t-1", {"name": "approve"}), ("t-2", {"name": "approve", "guard": "x"}))
    _, mods = _sm([{"action": "remove_element", "target": _review_to_done("approve [no guard]")}], model)
    assert [m["target"]["transitionId"] for m in mods] == ["t-1"]


def test_the_new_kind_does_not_stop_a_type_change():
    model = _orders()
    _, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model, [{
        "action": "modify_relationship", "changes": {"relationshipType": "Composition"},
        "target": {"sourceClass": "Order", "targetClass": "Shop", "relationshipName": "composition"}}])
    assert not mods[0]["target"].get("relationshipName")
    assert mods[0]["target"]["relationshipId"] == "r-shop"


@pytest.mark.parametrize("links, wanted, link_id", [
    # The closest spelling wins, so each of them can be named.
    ([("t-1", {"name": "approve"}), ("t-2", {"name": "approve", "guard": "x"})], "approve", "t-1"),
    ([("t-1", {"name": "approve"}), ("t-2", {"name": "approve", "guard": "x"})], "approve [x]", "t-2"),
    ([("t-1", {"name": "Approve"}), ("t-2", {"name": "approve"})], "approve", "t-2"),
])
def test_the_closest_spelling_wins(links, wanted, link_id):
    _, mods = _sm([{"action": "remove_element", "target": _review_to_done(wanted)}], _review(*links))
    assert [m["target"]["transitionId"] for m in mods] == [link_id]


def test_an_unnamed_association_beside_a_named_one():
    model = _orders()
    model["relationships"]["r-seller"]["name"] = ""
    _, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model, [{
        "action": "remove_element", "target": {
            "sourceClass": "Order", "targetClass": "Person", "relationshipName": "association"}}])
    assert mods[0]["target"]["relationshipId"] == "r-seller"


# --- Changes of one batch -----------------------------------------------------

def _rm(name=None):
    return {"action": "remove_element", "target": _review_to_done(name)}


def _edit(name=None, **changes):
    return {"action": "modify_transition", "target": _review_to_done(name), "changes": changes}


class TestOneBatch:
    def _ids(self, mods, model=None):
        spec, out = _sm(mods, model)
        return [m["target"].get("transitionId") for m in out], spec

    def test_a_removal_said_twice_is_sent_once(self):
        assert self._ids([_rm("approve"), _rm("approve")])[0] == ["t-approve"]

    def test_the_echo_of_a_class_rename_asks_nothing(self):
        spec, mods = _modify(ClassDiagramHandler, ClassModificationResponse, _orders(), [
            {"action": "modify_class", "target": {"className": "Order"}, "changes": {"name": "Purchase"}},
            {"action": "modify_relationship", "target": {"sourceClass": "Order", "targetClass": "Person"},
             "changes": {"name": "PurchasePerson"}},
        ])
        assert [m["action"] for m in mods] == ["modify_class"]
        assert spec["message"] == "Renamed **Order** to **Purchase**."

    def test_a_removed_link_is_not_renamed_to_make_room_for_a_new_one(self):
        model = _orders()
        del model["relationships"]["r-seller"], model["relationships"]["r-shop"]
        spec, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model, [
            {"action": "remove_element", "target": {
                "sourceClass": "Order", "targetClass": "Person", "relationshipName": "buyer"}},
            {"action": "add_relationship", "target": {"sourceClass": "Person", "targetClass": "Order"},
             "changes": {"relationshipType": "Composition", "name": "buyer"}},
        ])
        assert [m["action"] for m in mods] == ["remove_element", "add_relationship"]
        assert "Renamed" not in spec["message"]

    def test_the_links_of_a_removed_element_ask_nothing(self):
        spec, mods = _sm([_rm(), {"action": "remove_element", "target": {"stateName": "Done"}}])
        assert [m["target"].get("stateName") for m in mods] == ["Done"]
        assert spec["message"] == "Removed **Done**."

    def test_the_links_of_a_removed_agent_state_or_node_ask_nothing(self):
        _, mods = _modify(AgentDiagramHandler, AgentModificationResponse, _agent(), [
            {"action": "remove_transition", "target": {"sourceStateName": "ask", "targetStateName": "end"}},
            {"action": "remove_element", "target": {"stateName": "end"}}])
        assert [m["action"] for m in mods] == ["remove_element"]
        _, mods = _modify(DeploymentDiagramHandler, DeploymentModificationResponse, _deployment(), [
            {"action": "remove_dependency", "target": {}, "changes": {"source": "Web", "target": "Db"}},
            {"action": "remove_element", "target": {"elementName": "Db"}}])
        assert [m["action"] for m in mods] == ["remove_element"]

    def test_a_link_added_before_is_left_to_the_editor(self):
        model = _review(("t-approve", {"name": "approve"}))
        add = {"action": "add_transition", "target": _review_to_done(), "changes": {"trigger": "reject"}}
        spec, mods = _sm([add, _edit("reject", guard="late")], model)
        assert mods[1]["target"]["transitionName"] == "reject" and "transitionId" not in mods[1]["target"]
        assert "couldn't" not in spec["message"]
        spec, mods = _sm([add, _rm("reject")], model)
        assert "transitionId" not in mods[1]["target"]

    def test_a_link_renamed_before_goes_by_its_new_name_too(self):
        assert self._ids([_edit("approve", trigger="accept"), _rm("accept")])[0] == ["t-approve", "t-approve"]

    def test_two_links_can_swap_their_names(self):
        ids, _ = self._ids([_edit("approve", trigger="reject"), _edit("reject", trigger="approve")])
        assert ids == ["t-approve", "t-reject"]

    def test_an_edit_after_a_removal_means_the_link_that_is_left(self):
        assert self._ids([_rm("approve"), _edit(guard="late")])[0] == ["t-approve", "t-reject"]

    def test_as_many_removals_as_links_of_the_same_name_remove_them_all(self):
        twins = _review(("t-1", {"name": "approve"}), ("t-2", {"name": "approve"}))
        assert self._ids([_rm("approve"), _rm("approve")], twins)[0] == ["t-1", "t-2"]

    def test_two_unnamed_removals_of_different_links_are_asked_about(self):
        ids, spec = self._ids([_rm(), _rm()])
        assert ids == []
        _refused(spec, "approve", "reject")

    def test_a_link_removed_and_added_again_can_be_edited(self):
        add = {"action": "add_transition", "target": _review_to_done(), "changes": {"trigger": "approve"}}
        _, mods = _sm([_rm("approve"), add, _edit("approve", guard="late")])
        assert [m["action"] for m in mods] == ["remove_transition", "add_transition", "modify_transition"]
        assert "transitionId" not in mods[2]["target"]

    def test_a_relationship_can_be_reversed_and_edited(self):
        ends = {"sourceClass": "Person", "targetClass": "Order"}
        model = _orders()
        del model["relationships"]["r-seller"]
        _, mods = _modify(ClassDiagramHandler, ClassModificationResponse, model, [
            {"action": "remove_element", "target": {
                "sourceClass": "Order", "targetClass": "Person", "relationshipName": "buyer"}},
            {"action": "add_relationship", "target": ends, "changes": {"relationshipType": "Association", "name": "buyer"}},
            {"action": "modify_relationship", "target": {**ends, "relationshipName": "buyer"},
             "changes": {"targetMultiplicity": "0..1"}},
        ])
        assert [m["action"] for m in mods] == ["remove_element", "add_relationship", "modify_relationship"]
        assert not mods[2]["target"].get("relationshipId")

    @pytest.mark.parametrize("handler, schema, model, incomplete, valid", [
        (StateMachineHandler, StateMachineModificationResponse, _review(),
         {"action": "remove_element", "target": {"transitionName": "approve"}},
         {"action": "modify_state", "target": {"stateName": "Draft"}, "changes": {"name": "Sketch"}}),
        (AgentDiagramHandler, AgentModificationResponse, _agent(),
         {"action": "remove_transition", "target": {"sourceStateName": "ask", "transitionName": "RejectIntent"}},
         {"action": "modify_state", "target": {"stateName": "ask"}, "changes": {"name": "question"}}),
        (BPMNDiagramHandler, BPMNModificationResponse, _bpmn(),
         {"action": "remove_flow", "target": {}, "changes": {"target": "Ship", "label": "back order"}},
         {"action": "modify_node", "target": {"nodeName": "Ship"}, "changes": {"name": "Send"}}),
    ])
    def test_a_name_without_both_ends_keeps_the_other_changes(self, handler, schema, model, incomplete, valid):
        _, mods = _modify(handler, schema, model, [incomplete, valid])
        assert valid["action"] in [m["action"] for m in mods]

    def test_remove_all_on_a_state_does_not_hide_that_it_goes(self):
        spec, mods = _sm([_rm(), {"action": "remove_element", "target": {"stateName": "Done", "removeAll": True}}])
        assert [m["target"].get("stateName") for m in mods] == ["Done"] and "Which one" not in spec["message"]

    def test_the_new_name_of_a_single_transition_does_not_stop_its_rename(self):
        ends = {"sourceState": "Draft", "targetState": "Review", "transitionName": "send"}
        _, mods = _sm([{"action": "modify_transition", "changes": {"trigger": "send"}, "target": ends}])
        assert mods[0]["target"]["transitionName"] == "submit" and mods[0]["changes"]["trigger"] == "send"

    def test_the_new_name_does_not_choose_between_two_transitions(self):
        spec, _ = _sm([_edit("send", trigger="send")])
        assert "**approve**" in spec["message"] and "**reject**" in spec["message"]

    def test_a_wrong_name_repeated_in_an_edit_is_asked_about(self):
        ends = {"sourceState": "Draft", "targetState": "Review", "transitionName": "send"}
        spec, _ = _sm([{"action": "modify_transition", "changes": {"trigger": "send", "guard": "late"}, "target": ends}])
        assert "is **submit**" in spec["message"]

    def test_remove_all_keeps_the_link_the_same_request_adds(self):
        add = {"action": "add_transition", "target": _review_to_done(), "changes": {"trigger": "finish"}}
        everything = {"action": "remove_element", "target": {**_review_to_done(), "removeAll": True}}
        ids, _ = self._ids([add, everything])
        assert ids == [None, "t-approve", "t-reject"]

    def test_a_link_added_and_renamed_can_be_removed(self):
        add = {"action": "add_transition", "target": _review_to_done(), "changes": {"trigger": "later"}}
        _, mods = _sm([add, _edit("later", trigger="never"), _rm("never")])
        assert [m["target"].get("transitionId") for m in mods] == [None] * 3

    def test_an_unnamed_edit_after_an_addition_is_asked_about(self):
        add = {"action": "add_transition", "target": _review_to_done(), "changes": {"trigger": "reject"}}
        spec, mods = _sm([add, _edit(guard="late")], _review(("t-approve", {"name": "approve"})))
        assert len(mods) == 1 and "**approve**, **reject**" in spec["message"]

    def test_an_edit_of_a_removed_link_is_not_dropped_silently(self):
        spec, mods = _sm([_rm("approve"), _edit("approve", guard="late")])
        assert len(mods) == 1 and "I left out a change to the transition" in spec["message"]

    def test_the_same_question_is_asked_once(self):
        _, spec = self._ids([_edit(guard="a"), _edit(guard="b")])
        assert spec["message"].count("Which one do you mean?") == 1

    def test_a_blank_state_name_is_no_state(self):
        spec, _ = _sm([{"action": "remove_element", "target": {**_review_to_done(), "stateName": " "}}])
        _refused(spec, "approve", "reject")


# --- All of them -------------------------------------------------------------

def _all_removals(**target):
    """Per diagram type: one removal without a name, for two links with different names."""
    ends = {"source": "g", "target": "Ship"}, {"source": "Web", "target": "Db"}
    return [
        (StateMachineHandler, StateMachineModificationResponse, _review(),
         {"action": "remove_element", "target": {**_review_to_done(), **target}}, ["t-approve", "t-reject"]),
        (AgentDiagramHandler, AgentModificationResponse, _agent(),
         {"action": "remove_transition", "target": {"sourceStateName": "ask", "targetStateName": "end", **target}},
         ["t-approve", "t-reject", "t-else", "t-age"]),
        (ClassDiagramHandler, ClassModificationResponse, _orders(),
         {"action": "remove_element", "target": {"sourceClass": "Order", "targetClass": "Person", **target}},
         ["r-buyer", "r-seller"]),
        (BPMNDiagramHandler, BPMNModificationResponse, _bpmn(),
         {"action": "remove_flow", "target": target, "changes": ends[0]}, ["f-yes", "f-no"]),
        (DeploymentDiagramHandler, DeploymentModificationResponse, _deployment(),
         {"action": "remove_dependency", "target": target, "changes": ends[1]}, ["d-read", "d-write"]),
    ]


@pytest.mark.parametrize("handler, schema, model, mod, ids", _all_removals(removeAll=True))
def test_remove_all_removes_each_link_between_the_two(handler, schema, model, mod, ids):
    _, mods = _modify(handler, schema, model, [mod], "Supprime toutes les transitions")
    assert [m["target"].get("transitionId") or m["target"].get("flowId") or m["target"]["relationshipId"] for m in mods] == ids
    assert not any("removeAll" in m["target"] for m in mods)


@pytest.mark.parametrize("handler, schema, model, mod, ids", _all_removals())
@pytest.mark.parametrize("request_text", [
    # The word "all" is about something else in each of them.
    "Delete the transition from Review to Done, all other transitions are fine",
    "Delete the approve transition from Review to Done and keep all other transitions",
    "Delete the transition ask to end, all other transitions stay",
    "Remove the flow from Check to Ship, every other flow stays",
    "For all users the transition from Review to Done is wrong, delete it",
    "Delete the transition from Review to Done. Leave both transitions from Draft to Review alone",
    "Delete one of the two transitions, I drew each transition twice",
    "Keep every flow except yes",
    "Remove the dependency from Web to Db, all other dependencies stay",
    "Remove the association between Order and Person, all other relationships stay",
    "Lösche den Link von Review nach Done, all die anderen Links bleiben",
    "Laesch de Link vun Review op Done, all déi aner Links bleiwen",
])
def test_the_words_of_the_request_never_mean_all(handler, schema, model, mod, ids, request_text):
    spec, mods = _modify(handler, schema, model, [mod], request_text)
    assert not mods and "Which one do you mean?" in spec["message"]


class TestOneEnd:
    @pytest.mark.parametrize("end", ["className", "sourceClass"])
    def test_all_relationships_of_a_class_go_and_the_class_stays(self, end):
        """It was read as a removal of the class."""
        spec, mods = _class("remove_element", {end: "Order", "removeAll": True})
        assert [m["target"]["relationshipId"] for m in mods] == ["r-buyer", "r-seller", "r-shop"]
        assert not any("removeAll" in m["target"] for m in mods)
        assert spec["message"].count("Removed **relationship ") == 3

    def test_all_relationships_of_one_kind_or_name(self):
        _, mods = _class("remove_element", {"className": "Order", "relationshipName": "buyer", "removeAll": True})
        assert [m["target"]["relationshipId"] for m in mods] == ["r-buyer"]

    def test_a_class_without_relationships_stays_and_the_reply_says_so(self):
        model = {**_orders(), "relationships": {}}
        spec, _ = _modify(ClassDiagramHandler, ClassModificationResponse, model, [
            {"action": "remove_element", "target": {"className": "Order", "removeAll": True}}])
        assert spec["action"] == "assistant_message" and "**Order** has no relationships to delete." in spec["message"]

    def test_other_changes_of_the_class_are_kept(self):
        _, mods = _modify(ClassDiagramHandler, ClassModificationResponse, _orders(), [
            {"action": "remove_element", "target": {"className": "Order", "removeAll": True}},
            {"action": "modify_class", "target": {"className": "Order"}, "changes": {"name": "Purchase"}}])
        assert [m["action"] for m in mods] == ["remove_element"] * 3 + ["modify_class"]

    def test_a_name_alone_never_removes_several(self):
        spec, _ = _class("remove_element", {"relationshipName": "owner", "removeAll": True})
        _refused(spec, "owner (Shop → Person)", "owner (Order → Shop)")

    @pytest.mark.parametrize("end", ["className", "sourceClass", "targetClass"])
    def test_the_given_end_limits_the_matches(self, end):
        _, mods = _class("remove_element", {end: "Order", "relationshipName": "owner"})
        assert [m["target"]["relationshipId"] for m in mods] == ["r-shop"]

    def test_a_class_name_is_the_missing_end(self):
        spec, _ = _class("modify_relationship", {"className": "Order", "targetClass": "Person"}, {"targetMultiplicity": "1"})
        assert "between **Order** and **Person**" in spec["message"]

    def test_a_name_another_class_uses_is_not_taken_for_this_one(self):
        model = _orders()
        del model["relationships"]["r-shop"]
        for end in ("className", "sourceClass"):
            spec, _ = _modify(ClassDiagramHandler, ClassModificationResponse, model, [
                {"action": "remove_element", "target": {end: "Order", "relationshipName": "owner"}}])
            _refused(spec, "buyer (Order → Person)")

    def test_an_unknown_name_is_no_removal(self):
        spec, _ = _class("remove_element", {"relationshipName": "payer"})
        assert "couldn't find a **payer** relationship in the diagram" in spec["message"]


# --- Object and user diagrams: the editor looks the link up by the name ---------

@pytest.mark.parametrize("diagram, element, kind", [
    ("ObjectDiagram", "ObjectName", "ObjectLink"), ("UserDiagram", "UserModelName", "ObjectLink")])
def test_the_summary_lists_the_links_of_objects(diagram, element, kind):
    model = _model(diagram, [("a", element, "ana"), ("b", element, "dune")],
                   [("l-1", kind, "a", "b", {"name": "borrows"}), ("l-2", kind, "b", "a", {"name": ""})])
    summary = detailed_model_summary(model, diagram)
    assert 'Link: ana -> dune "borrows"' in summary and summary.endswith("Link: dune -> ana")


# --- The reply ----------------------------------------------------------------

def test_the_question_survives_a_reply_about_the_other_changes():
    # Every return path keeps it: no change left, and an unknown class.
    spec, _ = _sm([_rm(), {"action": "modify_state", "target": {"stateName": "Draft"}, "changes": None}])
    assert "Which one do you mean?" in spec["message"]
    spec, _ = _modify(ClassDiagramHandler, ClassModificationResponse, _orders(), [
        {"action": "remove_element", "target": {"sourceClass": "Order", "targetClass": "Person"}},
        {"action": "remove_element", "target": {"className": "Ghost"}},
    ])
    assert "Which one do you mean?" in spec["message"]


@pytest.mark.parametrize("target, message", [
    ({"relationshipName": "buyer"}, "Removed **relationship buyer (Order → Person)**."),
    ({"className": "Order", "relationshipName": "buyer"}, "Removed **relationship buyer (Order → Person)**."),
    ({"sourceClass": "Order", "targetClass": "Shop", "relationshipName": "OWNER"}, "Removed **Order → Shop (owner)**."),
])
def test_the_reply_names_the_relationship_that_went(target, message):
    spec, mods = _class("remove_element", target)
    assert mods[0]["target"]["relationshipId"] and spec["message"] == message


@pytest.mark.parametrize("handler, schema, model, action, changes, message", [
    (BPMNDiagramHandler, BPMNModificationResponse, _bpmn, "remove_flow",
     {"source": "g", "target": "s", "label": "back order"}, "Removed flow **Stock? → Ship (back order)**."),
    (DeploymentDiagramHandler, DeploymentModificationResponse, _deployment, "remove_dependency",
     {"source": "a", "target": "Db", "label": "writes"}, "Removed dependency **Web → Db (writes)**."),
])
def test_the_reply_names_the_flow_or_dependency_that_went(handler, schema, model, action, changes, message):
    spec, _ = _modify(handler, schema, model(), [{"action": action, "target": {}, "changes": changes}])
    assert spec["message"] == message


def test_the_llm_is_not_asked_for_ids_it_never_sees():
    assert "transitionId" not in str(AgentModificationResponse.model_json_schema())
    assert "flowId" not in str(BPMNModificationResponse.model_json_schema())
