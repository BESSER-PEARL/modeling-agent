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


def _modify(handler_class, schema, model, mods):
    parsed = schema.model_validate({"modifications": mods, "message": ""})
    with patch.object(handler_class, "predict_structured", return_value=parsed):
        spec = handler_class(None).generate_modification("change it", current_model=model)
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

    def test_a_single_transition_with_another_name_is_not_deleted(self):
        spec, _ = _sm([{"action": "remove_element", "target": {
            "sourceState": "Draft", "targetState": "Review", "transitionName": "withdraw"}}])
        _refused(spec, "withdraw", "submit")

    def test_the_new_name_of_a_single_transition_does_not_stop_its_rename(self):
        spec, mods = _sm([{"action": "modify_transition", "changes": {"trigger": "send"}, "target": {
            "sourceState": "Draft", "targetState": "Review", "transitionName": "send"}}])
        assert spec["action"] == "modify_model" and mods[0]["changes"]["trigger"] == "send"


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

    def test_a_name_in_the_id_field_is_read_as_the_name(self):
        _, mods = _agent_remove(transitionId="RejectIntent")
        assert mods[0]["target"]["transitionId"] == "t-reject"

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
