"""Tests for the contextual suggestion engine."""
import pytest

from conversation.suggestions import get_suggested_actions


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _assert_valid_actions(actions):
    """Every action must be a dict with 'label' and 'prompt' keys, and optionally 'action'."""
    assert isinstance(actions, list)
    for action in actions:
        assert isinstance(action, dict)
        assert set(action.keys()) - {"action"} == {"label", "prompt"}
        assert isinstance(action["label"], str)
        assert isinstance(action["prompt"], str)


# ------------------------------------------------------------------
# 1. ClassDiagram complete_system
# ------------------------------------------------------------------

class TestClassDiagramCompleteSytem:
    def test_returns_non_empty_list(self):
        actions = get_suggested_actions("ClassDiagram", "complete_system")
        assert len(actions) > 0
        _assert_valid_actions(actions)

    def test_offers_review_and_explain_not_generation(self):
        # Modeling follow-ups only (BESSER-PEARL/BESSER#747).
        actions = get_suggested_actions("ClassDiagram", "complete_system")
        labels = [a["label"] for a in actions]
        assert "Review the model" in labels and "Explain the specs" in labels
        assert not any(label.lower().startswith("generate") for label in labels)

    @pytest.mark.parametrize("summary", [None, {"element_names": ["Quiz", "Question"], "element_count": 2,
                                                "relationship_count": 1}])
    def test_the_agentic_interface_offers_generating_the_code_first(self, summary):
        # The drawer ("workspace") is the agentic interface; only the small widget stays
        # modeling-only (BESSER-PEARL/BESSER#747).
        actions = get_suggested_actions("ClassDiagram", "complete_system", model_summary=summary,
                                        client_mode="workspace")
        assert actions[0] == {"label": "Generate the code", "prompt": "generate the application"}
        assert "Review the model" in [a["label"] for a in actions]
        _assert_valid_actions(actions)

    @pytest.mark.parametrize("client_mode", ["widget", None])
    def test_the_widget_offers_no_generation(self, client_mode):
        actions = get_suggested_actions("ClassDiagram", "complete_system", client_mode=client_mode)
        assert not any(a["label"].lower().startswith("generate") for a in actions)

    def test_only_a_complete_class_diagram_offers_it(self):
        actions = get_suggested_actions("ClassDiagram", "modify_model", client_mode="workspace")
        assert not any(a["label"] == "Generate the code" for a in actions)


# ------------------------------------------------------------------
# 2. "Create the screens" after a class diagram built without them (#129)
# ------------------------------------------------------------------

_CREATE_SCREENS = {"label": "Create the screens", "prompt": "create the screens for my model"}


class TestCreateTheScreens:
    @pytest.mark.parametrize("summary", [None, {"element_names": ["Task", "Project"], "element_count": 2,
                                                "relationship_count": 1}])
    @pytest.mark.parametrize("client_mode", ["workspace", "widget", None])
    def test_offered_when_the_project_has_no_gui_diagram(self, summary, client_mode):
        # An unclear "is this a web app?" request built only the class diagram:
        # the screens are one click away instead of built on a guess.
        actions = get_suggested_actions("ClassDiagram", "complete_system", available_diagrams=["ClassDiagram"],
                                        model_summary=summary, client_mode=client_mode)
        assert _CREATE_SCREENS in actions
        assert len(actions) <= 4
        _assert_valid_actions(actions)

    def test_the_drawer_still_puts_generate_the_code_first(self):
        actions = get_suggested_actions("ClassDiagram", "complete_system", client_mode="workspace")
        assert actions[0]["label"] == "Generate the code"
        assert _CREATE_SCREENS in actions

    def test_not_offered_when_the_project_has_a_gui_diagram(self):
        actions = get_suggested_actions("ClassDiagram", "complete_system",
                                        available_diagrams=["ClassDiagram", "GUINoCodeDiagram"])
        assert _CREATE_SCREENS not in actions

    def test_not_offered_for_a_non_web_target(self):
        # The GUI editor designs web pages: a native or desktop app gets none.
        actions = get_suggested_actions("ClassDiagram", "complete_system", non_web_target=True)
        assert _CREATE_SCREENS not in actions

    def test_not_offered_when_this_plan_builds_the_screens(self):
        actions = get_suggested_actions("ClassDiagram", "complete_system", screens_planned=True)
        assert _CREATE_SCREENS not in actions

    @pytest.mark.parametrize("diagram_type, mode", [("ClassDiagram", "modify_model"),
                                                    ("StateMachineDiagram", "complete_system")])
    def test_only_after_a_complete_class_diagram(self, diagram_type, mode):
        assert _CREATE_SCREENS not in get_suggested_actions(diagram_type, mode)

    def test_not_after_a_generation(self):
        actions = get_suggested_actions("ClassDiagram", "complete_system", generator_type="python")
        assert _CREATE_SCREENS not in actions


# ------------------------------------------------------------------
# 3. ClassDiagram modify_model
# ------------------------------------------------------------------

class TestClassDiagramModifyModel:
    def test_returns_modify_specific(self):
        actions = get_suggested_actions("ClassDiagram", "modify_model")
        labels = [a["label"] for a in actions]
        assert any("Describe" in l or "change" in l.lower() or "Make" in l for l in labels)
        _assert_valid_actions(actions)


# ------------------------------------------------------------------
# 4. StateMachineDiagram
# ------------------------------------------------------------------

class TestStateMachineDiagram:
    def test_returns_state_machine_suggestions(self):
        actions = get_suggested_actions("StateMachineDiagram", "complete_system")
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        assert any("state" in l.lower() for l in labels)


# ------------------------------------------------------------------
# 5. GUINoCodeDiagram with ClassDiagram available
# ------------------------------------------------------------------

class TestGUIWithClassDiagram:
    def test_returns_gui_suggestions_with_class(self):
        actions = get_suggested_actions(
            "GUINoCodeDiagram", "complete_system",
            available_diagrams=["ClassDiagram"],
        )
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        # A backend model exists, so no "create backend"; and no generation
        # button on a modeling reply (BESSER-PEARL/BESSER#747).
        assert not any("backend" in label.lower() for label in labels)
        assert not any(label.lower().startswith("generate") for label in labels)


# ------------------------------------------------------------------
# 6. GUINoCodeDiagram without ClassDiagram
# ------------------------------------------------------------------

class TestGUIWithoutClassDiagram:
    def test_returns_different_suggestions(self):
        with_class = get_suggested_actions(
            "GUINoCodeDiagram", "complete_system",
            available_diagrams=["ClassDiagram"],
        )
        without_class = get_suggested_actions(
            "GUINoCodeDiagram", "complete_system",
            available_diagrams=[],
        )
        assert with_class != without_class

    def test_suggests_create_backend_model(self):
        actions = get_suggested_actions(
            "GUINoCodeDiagram", "complete_system",
            available_diagrams=[],
        )
        labels = [a["label"] for a in actions]
        assert any("backend" in l.lower() or "class" in l.lower() for l in labels)


# ------------------------------------------------------------------
# 7. AgentDiagram
# ------------------------------------------------------------------

class TestAgentDiagram:
    def test_returns_agent_suggestions(self):
        actions = get_suggested_actions("AgentDiagram", "complete_system")
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        assert any("agent" in l.lower() for l in labels)


# ------------------------------------------------------------------
# 8. ObjectDiagram
# ------------------------------------------------------------------

class TestObjectDiagram:
    def test_returns_object_diagram_suggestions(self):
        actions = get_suggested_actions("ObjectDiagram", "complete_system")
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        assert any("object" in l.lower() for l in labels)


# ------------------------------------------------------------------
# 9. QuantumCircuitDiagram
# ------------------------------------------------------------------

class TestQuantumCircuitDiagram:
    def test_returns_quantum_suggestions(self):
        actions = get_suggested_actions("QuantumCircuitDiagram", "complete_system")
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        assert any("qiskit" in l.lower() or "circuit" in l.lower() or "gate" in l.lower() for l in labels)


# ------------------------------------------------------------------
# 10. Generation mode
# ------------------------------------------------------------------

class TestGenerationMode:
    def test_returns_post_generation_suggestions(self):
        actions = get_suggested_actions(
            "ClassDiagram", "generation", generator_type="python",
        )
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        # Offers a different generator than the one just used
        assert "Generate SQL" in labels

    def test_generation_mode_via_generator_type_only(self):
        """Even without explicit operation_mode='generation', setting generator_type triggers post-gen."""
        actions = get_suggested_actions(
            "ClassDiagram", "complete_system", generator_type="python",
        )
        assert len(actions) > 0
        labels = [a["label"] for a in actions]
        assert "Generate SQL" in labels


# ------------------------------------------------------------------
# 11. Empty diagram_type
# ------------------------------------------------------------------

class TestEmptyDiagramType:
    def test_returns_empty_list(self):
        actions = get_suggested_actions("", "complete_system")
        assert actions == []

    def test_none_diagram_type_with_no_generator(self):
        """None diagram_type and no generator_type should yield empty list."""
        actions = get_suggested_actions("", "", generator_type=None)
        assert actions == []


# ------------------------------------------------------------------
# 12. Unknown diagram type returns fallback
# ------------------------------------------------------------------

class TestUnknownDiagramType:
    def test_returns_fallback_suggestions(self):
        actions = get_suggested_actions("SomeUnknownDiagram", "complete_system")
        assert len(actions) > 0
        _assert_valid_actions(actions)
        labels = [a["label"] for a in actions]
        # Fallback is generic modeling: describe / change
        assert any("describe" in label.lower() for label in labels)
        assert not any(label.lower().startswith("generate") for label in labels)


# ------------------------------------------------------------------
# 13. Context-aware with model_summary and element_names
# ------------------------------------------------------------------

class TestContextAwareWithElementNames:
    def test_personalized_suggestions_reference_class_names(self):
        summary = {
            "element_names": ["Order", "Customer"],
            "element_count": 2,
            "relationship_count": 1,
        }
        actions = get_suggested_actions(
            "ClassDiagram", "complete_system", model_summary=summary,
        )
        assert len(actions) > 0
        _assert_valid_actions(actions)
        # At least one suggestion should reference an actual class name
        all_text = " ".join(a["label"] + " " + a["prompt"] for a in actions)
        assert "Order" in all_text


# ------------------------------------------------------------------
# 14. Context-aware: no relationships suggests adding them
# ------------------------------------------------------------------

class TestContextAwareNoRelationships:
    def test_suggests_adding_relationships(self):
        summary = {
            "element_names": ["Order", "Customer"],
            "element_count": 2,
            "relationship_count": 0,
        }
        actions = get_suggested_actions(
            "ClassDiagram", "complete_system", model_summary=summary,
        )
        all_text = " ".join(a["label"] + " " + a["prompt"] for a in actions)
        assert "relationship" in all_text.lower()


# ------------------------------------------------------------------
# 17. Suggestion structure validation
# ------------------------------------------------------------------

class TestSuggestionStructure:
    @pytest.mark.parametrize("diagram_type,mode", [
        ("ClassDiagram", "complete_system"),
        ("ClassDiagram", "modify_model"),
        ("StateMachineDiagram", "complete_system"),
        ("GUINoCodeDiagram", "complete_system"),
        ("AgentDiagram", "complete_system"),
        ("ObjectDiagram", "complete_system"),
        ("QuantumCircuitDiagram", "complete_system"),
    ])
    def test_each_action_has_label_and_prompt(self, diagram_type, mode):
        actions = get_suggested_actions(diagram_type, mode)
        _assert_valid_actions(actions)


# ------------------------------------------------------------------
# 18. Suggestion limit: no more than 4
# ------------------------------------------------------------------

class TestSuggestionLimit:
    @pytest.mark.parametrize("diagram_type,mode", [
        ("ClassDiagram", "complete_system"),
        ("ClassDiagram", "modify_model"),
        ("StateMachineDiagram", "complete_system"),
        ("GUINoCodeDiagram", "complete_system"),
        ("AgentDiagram", "complete_system"),
        ("ObjectDiagram", "complete_system"),
        ("QuantumCircuitDiagram", "complete_system"),
        ("UnknownType", "complete_system"),
    ])
    def test_no_more_than_four_suggestions(self, diagram_type, mode):
        actions = get_suggested_actions(diagram_type, mode)
        assert len(actions) <= 4

    def test_limit_with_context_aware(self):
        summary = {
            "element_names": ["A", "B", "C"],
            "element_count": 3,
            "relationship_count": 0,
        }
        actions = get_suggested_actions(
            "ClassDiagram", "complete_system", model_summary=summary,
        )
        assert len(actions) <= 4

    def test_limit_with_generation(self):
        actions = get_suggested_actions(
            "ClassDiagram", "generation", generator_type="python",
        )
        assert len(actions) <= 4


# ------------------------------------------------------------------
# 19. Every chip does something when clicked
# ------------------------------------------------------------------

_ALL_TYPES = ["ClassDiagram", "StateMachineDiagram", "GUINoCodeDiagram", "AgentDiagram",
              "ObjectDiagram", "QuantumCircuitDiagram", "BPMN", "UserDiagram",
              "ComponentDiagram", "DeploymentDiagram", "UnknownDiagram"]


class TestEveryChipActs:
    @pytest.mark.parametrize("diagram_type", _ALL_TYPES)
    @pytest.mark.parametrize("mode", ["complete_system", "modify_model", "generation"])
    @pytest.mark.parametrize("available", [None, ["ClassDiagram"]])
    def test_no_chip_sends_an_empty_message(self, diagram_type, mode, available):
        """The editor drops an empty message, so 'Make another change', 'Modify the
        object diagram' and 'Modify the model' did nothing when clicked."""
        generator = "python" if mode == "generation" else None
        for action in get_suggested_actions(diagram_type, mode, available_diagrams=available,
                                            generator_type=generator):
            assert action["prompt"].strip() or action.get("action"), action

    @pytest.mark.parametrize("available", [None, ["ClassDiagram"]])
    def test_see_gui_opens_the_tab_whatever_its_label_becomes(self, available):
        """The editor recognised 'See GUI' by its English label only, so once
        translated ('Ver la GUI') the chip sent an empty message and did nothing."""
        actions = get_suggested_actions("GUINoCodeDiagram", "complete_system", available_diagrams=available)
        [see_gui] = [a for a in actions if a["label"] == "See GUI"]
        assert see_gui["action"] == "open-gui"


# ------------------------------------------------------------------
# Summaries of real handler replies
# ------------------------------------------------------------------

def _envelope(name):
    import json
    from pathlib import Path
    fixture = Path(__file__).parent / "fixtures" / "handler_envelopes.json"
    return json.loads(json.loads(fixture.read_text(encoding="utf-8"))[name])


@pytest.mark.parametrize("envelope, diagram_type, label", [
    ("class.system.ok", "ClassDiagram", "Add attributes to Book"),
    ("state.system.ok", "StateMachineDiagram", "Add transitions from Initial"),
])
def test_suggestions_name_the_elements_of_a_real_reply(envelope, diagram_type, label):
    """After 'create a library system' the drawer offered generic suggestions:
    the summary read a top-level 'elements' key that no handler reply has."""
    from execution.model_operations import _get_model_summary

    summary = _get_model_summary(_envelope(envelope))
    actions = get_suggested_actions(diagram_type, "complete_system", model_summary=summary)
    assert label in [a["label"] for a in actions]


# ------------------------------------------------------------------
# Next steps that follow from the edits of a class diagram
# ------------------------------------------------------------------

class TestChangeSuggestions:
    ADD_INVOICE = {"action": "add_class", "target": {}, "changes": {
        "className": "Invoice", "attributes": [{"name": "number", "type": "str"}]}}
    LINK = {"action": "add_relationship", "target": {"sourceClass": "Invoice", "targetClass": "Order"},
            "changes": {"relationshipType": "Association"}}
    ADD_ENUM = {"action": "add_class", "target": {}, "changes": {
        "className": "Priority", "isEnumeration": True, "attributes": [{"name": "LOW"}, {"name": "HIGH"}]}}

    def _labels(self, mods, diagrams=None):
        from conversation.suggestions import get_change_suggestions

        actions = get_change_suggestions({"action": "modify_model", "modifications": mods}, diagrams)
        _assert_valid_actions(actions)
        return [a["label"] for a in actions]

    def test_a_new_class_nothing_links_yet_is_offered_a_connection(self):
        assert self._labels([self.ADD_INVOICE]) == ["Connect Invoice"]

    def test_a_new_class_linked_in_the_same_change_is_not(self):
        assert self._labels([self.ADD_INVOICE, self.LINK]) == []

    def test_an_enumeration_no_attribute_uses_yet_is_offered_a_use(self):
        assert self._labels([self.ADD_ENUM]) == ["Use Priority"]

    def test_an_enumeration_used_in_the_same_change_is_not(self):
        use = {"action": "add_attribute", "target": {"className": "Order"}, "changes": {"name": "priority", "type": "Priority"}}
        assert self._labels([self.ADD_ENUM, use]) == []

    def test_a_project_with_screens_is_offered_to_show_what_was_added(self):
        phone = {"action": "add_attribute", "target": {"className": "Customer"}, "changes": {"name": "phone", "type": "str"}}
        assert self._labels([phone], ["ClassDiagram", "GUINoCodeDiagram"]) == ["Show phone on the screens"]
        assert self._labels([phone], ["ClassDiagram"]) == []
        assert self._labels([self.ADD_INVOICE, self.LINK], ["GUINoCodeDiagram"]) == ["Add a page for Invoice"]

    def test_a_removal_or_a_rename_offers_nothing(self):
        mods = [{"action": "remove_element", "target": {"className": "Order"}},
                {"action": "modify_class", "target": {"className": "Customer"}, "changes": {"name": "Client"}}]
        assert self._labels(mods) == []

    def test_a_single_edit_is_read_too(self):
        from conversation.suggestions import get_change_suggestions

        assert get_change_suggestions({"modification": self.ADD_INVOICE})[0]["label"] == "Connect Invoice"
