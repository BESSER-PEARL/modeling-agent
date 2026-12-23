"""An agent-diagram edit does everything it was asked, or says what it left out.

"Rename other to help and connect it to end" lost the connection, a new state
lost the reply added to it in the same batch, and a new agent kept only five of
the training phrases of an intent. The reply reported success each time.
"""
import pytest

from diagram_handlers.types.agent_diagram_handler import AgentDiagramHandler
from schemas import AgentModificationResponse, SystemAgentSpec


def _model(transitions=()):
    elements = {
        "s1": {"id": "s1", "name": "question", "type": "AgentState"},
        "s2": {"id": "s2", "name": "end", "type": "AgentState"},
        "s3": {"id": "s3", "name": "other", "type": "AgentState"},
        "s4": {"id": "s4", "name": "think", "type": "AgentReasoningState"},
        "i1": {"id": "i1", "name": "Yes", "type": "AgentIntent"},
    }
    relationships = {
        f"t{i}": {"id": f"t{i}", "type": "AgentStateTransition",
                  "source": {"element": source}, "target": {"element": target}}
        for i, (source, target) in enumerate(transitions)
    }
    return {"type": "AgentDiagram", "elements": elements, "relationships": relationships}


@pytest.fixture
def modify(monkeypatch):
    def run(mods, model=None):
        response = AgentModificationResponse.model_validate({"modifications": mods})
        monkeypatch.setattr(AgentDiagramHandler, "predict_structured", lambda self, *a, **k: response)
        reply = AgentDiagramHandler(None).generate_modification("change it", current_model=model or _model())
        return reply.get("modifications") or [reply.get("modification")], reply["message"]
    return run


def _rename(old, new):
    return {"action": "modify_state", "target": {"stateName": old}, "changes": {"name": new}}


def _connect(source, target, **changes):
    return {"action": "add_transition", "target": {"sourceStateName": source, "targetStateName": target},
            "changes": {"condition": "auto", **changes}}


@pytest.mark.parametrize("mods", [
    [_rename("other", "help"), _connect("help", "end")],
    [_rename("other", "help"), _connect("Other", "end")],
    [_connect("other", "end"), _rename("other", "help")],
], ids=["new name", "old name", "connected first"])
def test_a_renamed_state_is_connected_under_its_new_name(modify, mods):
    kept, message = modify(mods)
    assert [m["action"] for m in kept] == ["modify_state", "add_transition"]
    assert kept[1]["target"]["sourceStateName"] == "help"
    assert "skipped" not in message


def test_the_intent_of_a_new_transition_follows_a_rename(modify):
    kept, _ = modify([
        {"action": "modify_intent", "target": {"intentName": "Yes"}, "changes": {"name": "Confirm"}},
        {"action": "add_intent_training_phrase", "target": {"intentName": "Confirm"},
         "changes": {"trainingPhrase": "sure"}},
        _connect("other", "end", condition="when_intent_matched", intentName="Yes"),
    ])
    assert [m["action"] for m in kept] == ["modify_intent", "add_intent_training_phrase", "add_transition"]
    assert kept[2]["changes"]["intentName"] == "Confirm"


def test_a_renamed_state_keeps_the_count_of_its_transitions(modify):
    """BAF allows no ``auto`` transition next to another one of the same state."""
    kept, _ = modify([_rename("other", "help"), _connect("help", "end", condition=None)],
                     _model([("s3", "s1")]))
    assert kept[1]["changes"]["condition"] == "when_no_intent_matched"


def test_an_added_element_takes_the_parts_added_to_it(modify):
    kept, message = modify([
        {"action": "add_state_body", "target": {"stateName": "faq"}, "changes": {"text": "FAQ!", "replyType": "text"}},
        {"action": "add_state", "target": {"stateName": "faq"}, "changes": {}},
        {"action": "add_intent", "target": {"intentName": "Ask"}, "changes": {"trainingPhrases": ["how"]}},
        {"action": "add_intent_training_phrase", "target": {"intentName": "Ask"}, "changes": {"trainingPhrase": "why"}},
        _connect("question", "faq"),
    ])
    assert [m["action"] for m in kept] == [
        "add_state", "add_intent", "add_state_body", "add_intent_training_phrase", "add_transition"]
    assert "skipped" not in message


def test_the_reply_names_the_changes_it_left_out(modify):
    kept, message = modify([
        _rename("other", "help"),
        _connect("help", "nowhere"),
        {"action": "add_state_body", "target": {"stateName": "think"}, "changes": {"text": "Hi", "replyType": "text"}},
    ])
    assert [m["action"] for m in kept] == ["modify_state"]
    assert "Renamed **other** to **help**." in message
    assert "I skipped 1 change(s) to elements I couldn't find: **help → nowhere**." in message
    assert "I skipped 1 reply for a reasoning state, which has no reply rows: **think**." in message


def test_a_repeated_element_is_not_reported_as_left_out(modify):
    kept, message = modify([
        {"action": "add_state", "target": {"stateName": "end"}, "changes": {}},
        _connect("other", "end"),
    ])
    assert [m["action"] for m in kept] == ["add_transition"]
    assert "skipped" not in message


def test_the_content_of_a_repeated_element_is_reported_as_left_out(modify):
    _, message = modify([
        {"action": "add_intent", "target": {"intentName": "Yes"}, "changes": {"trainingPhrases": ["sure"]}},
        _connect("other", "end"),
    ])
    assert "I skipped 1 addition(s) that already exist: **Yes**." in message


def test_a_new_agent_keeps_every_training_phrase(monkeypatch):
    phrases = [f"phrase {i}" for i in range(7)]
    spec = SystemAgentSpec.model_validate({
        "systemName": "Quiz",
        "intents": [{"intentName": "Yes", "trainingPhrases": phrases}],
        "states": [{"stateName": "question", "replies": [{"text": "Like it?"}]}],
        "transitions": [],
    })
    monkeypatch.setattr(AgentDiagramHandler, "predict_structured", lambda self, *a, **k: spec)
    reply = AgentDiagramHandler(None).generate_complete_system("a quiz agent")
    assert reply["systemSpec"]["intents"][0]["trainingPhrases"] == phrases


def test_no_transition_waits_for_an_intent_that_was_left_out(monkeypatch):
    """An intent without training phrases is dropped; its transition was kept and the backend
    refused the agent ("references intent 'Maybe' which is not defined")."""
    spec = SystemAgentSpec.model_validate({
        "systemName": "Quiz",
        "intents": [{"intentName": "Yes", "trainingPhrases": ["yes"]}, {"intentName": "Maybe", "trainingPhrases": []}],
        "states": [{"stateName": name, "replies": [{"text": name}]} for name in ("question", "end", "other")],
        "transitions": [
            {"source": "question", "target": "end", "condition": "when_intent_matched", "conditionValue": "Yes"},
            {"source": "question", "target": "other", "condition": "when_intent_matched", "conditionValue": "Maybe"},
        ],
    })
    monkeypatch.setattr(AgentDiagramHandler, "predict_structured", lambda self, *a, **k: spec)
    reply = AgentDiagramHandler(None).generate_complete_system("a quiz agent")
    assert [(t["target"], t["condition"], t["conditionValue"]) for t in reply["systemSpec"]["transitions"]] == [
        ("question", "auto", ""), ("end", "when_intent_matched", "Yes"), ("other", "when_no_intent_matched", "")]
    assert "I left out **Maybe**: an intent needs at least one training phrase." in reply["message"]
