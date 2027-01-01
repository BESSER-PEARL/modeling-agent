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


_NAMES = ("stateName", "sourceStateName", "targetStateName", "intentName")


def _targets(kept):
    return [(m["action"], *(m["target"][k] for k in _NAMES if m["target"].get(k))) for m in kept]


@pytest.mark.parametrize("op, expected", [
    (_connect("other", "question"), ("add_transition", "other", "question")),
    ({"action": "remove_transition", "target": {"sourceStateName": "other", "targetStateName": "end"}},
     ("remove_transition", "other", "end")),
    ({"action": "add_state_body", "target": {"stateName": "other"}, "changes": {"text": "Hi", "replyType": "text"}},
     ("add_state_body", "other")),
    ({"action": "remove_element", "target": {"stateName": "other"}}, ("remove_element", "other")),
], ids=lambda value: value["action"] if isinstance(value, dict) else "")
def test_a_name_taken_over_by_another_state_means_that_state(modify, op, expected):
    """After "other" became "end" and "question" became "other", an operation on "other" went to
    "end": a transition and a reply landed on the wrong state and the reply reported success."""
    kept, message = modify([_rename("end", "bye"), _rename("other", "end"), _rename("question", "other"),
                            _rename("bye", "question"), op])
    assert _targets(kept)[-1] == expected
    assert "skipped" not in message


def test_a_name_taken_over_by_another_intent_means_that_intent(modify):
    """With No renamed to Never and Yes to No, a transition on No was made to wait for Never."""
    model = _model()
    model["elements"]["i2"] = {"id": "i2", "name": "No", "type": "AgentIntent"}
    kept, _ = modify([
        {"action": "modify_intent", "target": {"intentName": "No"}, "changes": {"name": "Never"}},
        {"action": "modify_intent", "target": {"intentName": "Yes"}, "changes": {"name": "No"}},
        _connect("other", "end", condition="when_intent_matched", intentName="No"),
    ], model)
    assert kept[-1]["changes"]["intentName"] == "No"


def test_a_state_renamed_twice_is_found_by_its_first_name(modify):
    """The first name was replaced by the second one, which no state had any more."""
    kept, _ = modify([_rename("other", "help"), _rename("help", "support"), _connect("other", "end")])
    assert _targets(kept)[-1] == ("add_transition", "support", "end")


@pytest.mark.parametrize("mods", [
    [_rename("end", "goodbye"), {"action": "add_state", "target": {"stateName": "end"}, "changes": {}}],
    [{"action": "add_state", "target": {"stateName": "end"}, "changes": {}}, _rename("end", "goodbye")],
], ids=["renamed first", "added first"])
def test_a_new_state_can_take_the_name_a_rename_freed(modify, mods):
    """The new "end" was dropped as a duplicate and goodbye was connected to itself."""
    kept, message = modify([*mods, _connect("goodbye", "end", condition=None)], _model([("s1", "s2")]))
    assert _targets(kept) == [
        ("modify_state", "end"), ("add_state", "end"), ("add_transition", "goodbye", "end")]
    assert kept[-1]["changes"]["condition"] == "auto"
    assert "skipped" not in message


def test_a_new_state_does_not_inherit_the_transitions_of_the_renamed_one(modify):
    """BAF counts the transitions of a state: the one of "help" does not belong to the new "other"."""
    kept, _ = modify([
        _rename("other", "help"),
        {"action": "add_state", "target": {"stateName": "other"}, "changes": {}},
        _connect("other", "end", condition=None),
        _connect("help", "end", condition=None),
    ], _model([("s3", "s1")]))
    assert [m["changes"]["condition"] for m in kept[-2:]] == ["auto", "when_no_intent_matched"]


def test_a_regular_state_can_take_the_name_of_a_renamed_reasoning_state(modify):
    kept, message = modify([
        _rename("think", "ponder"),
        {"action": "add_state", "target": {"stateName": "think"}, "changes": {}},
        {"action": "add_state_body", "target": {"stateName": "think"}, "changes": {"text": "Hi", "replyType": "text"}},
        _connect("other", "think"),
    ])
    assert [m["action"] for m in kept] == ["modify_state", "add_state", "add_state_body", "add_transition"]
    assert "skipped" not in message


@pytest.mark.parametrize("kind, name", [("state", "end"), ("intent", "Yes")])
def test_a_removed_element_can_be_added_again(modify, kind, name):
    """"Replace end with a new one" removed it and dropped the new one as a duplicate."""
    target = {f"{kind}Name": name}
    kept, _ = modify([{"action": "remove_element", "target": target},
                      {"action": f"add_{kind}", "target": target, "changes": {}}])
    assert _targets(kept) == [("remove_element", name), (f"add_{kind}", name)]


@pytest.mark.parametrize("kind", ["state", "intent"])
def test_an_empty_new_element_can_be_added(modify, kind):
    """``changes`` was sent as null, on which the editor fails: "Cannot read properties of null
    (reading 'replies')". The reply said that the element was added."""
    kept, _ = modify([{"action": f"add_{kind}", "target": {f"{kind}Name": "faq"}}])
    assert kept[0]["changes"] == {}


def test_a_new_state_whose_freed_name_went_to_another_one_is_reported(modify):
    """The dropped state came without replies, so the reply did not mention it."""
    kept, message = modify([
        _rename("end", "bye"), _rename("other", "end"),
        {"action": "add_state", "target": {"stateName": "end"}, "changes": {}},
    ])
    assert [m["action"] for m in kept] == ["modify_state", "modify_state"]
    assert "I skipped 1 addition(s) that already exist: **end**." in message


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


@pytest.fixture
def create(monkeypatch):
    def run(intents, transitions):
        spec = SystemAgentSpec.model_validate({
            "systemName": "Quiz",
            "intents": [{"intentName": name, "trainingPhrases": phrases} for name, phrases in intents],
            "states": [{"stateName": name, "replies": [{"text": name}]} for name in ("question", "end", "other")],
            "transitions": [
                {"source": source, "target": target, "conditionValue": intent,
                 "condition": "when_intent_matched" if intent else "when_no_intent_matched"}
                for source, target, intent in transitions
            ],
        })
        monkeypatch.setattr(AgentDiagramHandler, "predict_structured", lambda self, *a, **k: spec)
        reply = AgentDiagramHandler(None).generate_complete_system("a quiz agent")
        return [(t["source"], t["target"], t["condition"], t["conditionValue"])
                for t in reply["systemSpec"]["transitions"]], reply["message"]
    return run


def test_no_transition_waits_for_an_intent_that_was_left_out(create):
    """An intent without training phrases is dropped; its transition was kept and the backend
    refused the agent ("references intent 'Maybe' which is not defined")."""
    transitions, message = create(
        [("Yes", ["yes"]), ("Maybe", [])], [("question", "end", "Yes"), ("question", "other", "Maybe")])
    assert transitions == [
        ("initial", "question", "auto", ""), ("question", "end", "when_intent_matched", "Yes"),
        ("question", "other", "when_no_intent_matched", "")]
    assert "I left out **Maybe**: an intent needs at least one training phrase." in message


def test_an_intent_listed_twice_is_not_left_out(create):
    """The copy without phrases counted as a dropped intent: the transition lost its trigger and
    the reply said that the intent was left out, while the other copy was kept."""
    transitions, message = create([("Yes", ["yes"]), ("Yes", [])], [("question", "end", "Yes")])
    assert transitions[1] == ("question", "end", "when_intent_matched", "Yes")
    assert "left out" not in message


def test_an_intent_left_out_twice_is_named_once(create):
    _, message = create([("Yes", []), ("Yes", [])], [("question", "end", "Yes")])
    assert "I left out **Yes**: an intent" in message


def test_a_state_still_waits_for_the_user_when_its_only_intent_was_left_out(create):
    """The transitions became ``auto``: the two states then sent each other's reply without end,
    and the backend accepted the agent."""
    transitions, message = create([("A", []), ("B", [])], [("question", "end", "A"), ("end", "question", "B")])
    assert transitions[1:] == [
        ("question", "end", "when_no_intent_matched", ""), ("end", "question", "when_no_intent_matched", "")]
    assert "Transitions that waited for it now follow any message that matches no other intent." in message


@pytest.mark.parametrize("fallback_first", [True, False])
def test_the_fallback_of_a_state_is_kept_when_an_intent_was_left_out(create, fallback_first):
    """The transition of the dropped intent became a second "no intent matched" one. An agent follows the
    first, so every message that was not understood went to "other" and never to the fallback."""
    answer = [("question", "other", "Maybe"), ("question", "end", "")]
    transitions, message = create([("Maybe", [])], answer[::-1] if fallback_first else answer)
    assert transitions == [("initial", "question", "auto", ""), ("question", "end", "when_no_intent_matched", "")]
    assert ("I also left out the transition **question** to **other**: that state already has one for messages "
            "that match no intent.") in message
    assert "now follow" not in message


def test_two_intents_left_out_on_one_state_give_one_fallback(create):
    transitions, message = create(
        [("A", []), ("B", [])], [("question", "end", "A"), ("question", "other", "B"), ("end", "question", "B")])
    assert transitions[1:] == [
        ("question", "end", "when_no_intent_matched", ""), ("end", "question", "when_no_intent_matched", "")]
    assert "now follow any message that matches no other intent." in message
    assert "I also left out the transition **question** to **other**:" in message


def test_a_transition_that_named_no_intent_is_the_fallback_already():
    spec = {
        "intents": [{"intentName": "Maybe", "trainingPhrases": []}],
        "states": [{"stateName": name} for name in ("question", "end", "other")],
        "transitions": [
            {"source": "question", "target": "other", "condition": "when_intent_matched", "conditionValue": "Maybe"},
            {"source": "question", "target": "end", "condition": "when_intent_matched"},
        ],
    }
    left_out = []
    transitions = AgentDiagramHandler(None)._normalize_system_spec(spec, left_out)["transitions"]
    assert [(t["target"], t["condition"]) for t in transitions[1:]] == [("end", "when_no_intent_matched")]
    assert [t["target"] for t in left_out] == ["other"]


def test_a_state_name_that_does_not_exist_counts_as_the_state_it_becomes(create):
    """An unknown source is replaced by the first state, which has a fallback here."""
    transitions, _ = create([("A", [])], [("nowhere", "other", "A"), ("question", "end", "")])
    assert transitions[1:] == [("question", "end", "when_no_intent_matched", "")]


def test_an_unused_intent_that_was_left_out_changes_no_transition(create):
    _, message = create([("Yes", ["yes"]), ("Maybe", [])], [("question", "end", "Yes")])
    assert message.endswith("I left out **Maybe**: an intent needs at least one training phrase.")
