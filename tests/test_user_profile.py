"""Tests for the User Profile (UserDiagram) handler and schemas."""

import pytest


def _mods(result):
    """Normalize a modify_model result to a flat list of modifications."""
    if "modifications" in result:
        return result["modifications"]
    return [result["modification"]]


def test_user_diagram_supported_and_registered():
    from protocol.types import SUPPORTED_DIAGRAM_TYPES
    from diagram_handlers.registry.factory import DiagramHandlerFactory

    assert "UserDiagram" in SUPPORTED_DIAGRAM_TYPES

    class _LLM:
        name = "gpt-4.1-mini"
        client = None

    factory = DiagramHandlerFactory(_LLM())
    handler = factory.get_handler("UserDiagram")
    assert handler is not None
    assert handler.get_diagram_type() == "UserDiagram"


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

def test_user_profile_attribute_operator_default():
    from schemas import UserProfileAttributeSpec

    a = UserProfileAttributeSpec(name="age", value="18")
    assert a.operator == "=="


def test_user_profile_system_spec_requires_profiles():
    from schemas import SystemUserProfileSpec
    import pytest

    with pytest.raises(Exception):
        SystemUserProfileSpec(profiles=[])  # min_length=1


# ---------------------------------------------------------------------------
# Metamodel loader
# ---------------------------------------------------------------------------

def test_metamodel_loads_expected_classes():
    from utilities.user_metamodel import load_user_metamodel

    m = load_user_metamodel()
    elements = m.get("elements", {})
    class_names = {
        el.get("name")
        for el in elements.values()
        if isinstance(el, dict) and el.get("type") == "Class"
    }
    assert {"User", "Personal_Information", "Language"} <= class_names


# ---------------------------------------------------------------------------
# Handler generation
# ---------------------------------------------------------------------------

def test_complete_system_resolves_ids_operators_and_drops_unknowns():
    from schemas import SystemUserProfileSpec
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    handler = UserProfileDiagramHandler(llm=None)

    def fake_predict_structured(prompt, schema, system_prompt="", **kw):
        assert schema is SystemUserProfileSpec
        return SystemUserProfileSpec(
            systemName="Teen Spanish speaker",
            profiles=[
                {"className": "Personal_Information", "profileName": "pi1",
                 "attributes": [{"name": "age", "operator": ">=", "value": "13"}]},
                {"className": "Language", "profileName": "lang1",
                 "attributes": [
                     {"name": "iso693_3", "operator": "==", "value": "Spanish"},
                     {"name": "level", "operator": "==", "value": "B2"},
                     {"name": "not_a_real_attr", "operator": "==", "value": "x"},
                 ]},
                {"className": "NotARealClass", "profileName": "bad1", "attributes": []},
            ],
            links=[{"source": "pi1", "target": "lang1", "relationshipType": "speaks"}],
        )

    handler.predict_structured = fake_predict_structured
    result = handler.generate_complete_system("a teenager who speaks Spanish at B2")

    assert result["action"] == "inject_complete_system"
    assert result["diagramType"] == "UserDiagram"

    profiles = result["systemSpec"]["profiles"]
    by_class = {p["className"] for p in profiles}
    # Unknown class dropped; User root + Competence intermediate auto-inserted.
    assert "NotARealClass" not in by_class
    assert {"User", "Personal_Information", "Competence", "Language"} <= by_class
    # Every box has a resolved metamodel classId.
    assert all(p["classId"] for p in profiles)
    # Unknown attribute dropped; known attrs carry attributeId + type + operator.
    lang = next(p for p in profiles if p["className"] == "Language")
    assert [a["name"] for a in lang["attributes"]] == ["iso693_3", "level"]
    assert all(a["attributeId"] for a in lang["attributes"])
    assert next(a for a in lang["attributes"] if a["name"] == "level")["type"] == "CEFR"
    pi = next(p for p in profiles if p["className"] == "Personal_Information")
    assert pi["attributes"][0]["operator"] == ">="
    # The editor places the boxes.
    assert not any("position" in p for p in profiles)

    # Structure is a tree rooted at the single User box, wired via the
    # metamodel associations: User->Personal_Information, User->Competence,
    # Competence->Language.
    name_to_class = {p["profileName"]: p["className"] for p in profiles}
    user_names = [p["profileName"] for p in profiles if p["className"] == "User"]
    assert len(user_names) == 1
    edges = {(name_to_class[l["source"]], name_to_class[l["target"]])
             for l in result["systemSpec"]["links"]}
    assert ("User", "Personal_Information") in edges
    assert ("User", "Competence") in edges
    assert ("Competence", "Language") in edges


def test_complete_system_is_rooted_at_user_for_single_class():
    """Even a one-attribute request yields User + the owning box + a link."""
    from schemas import SystemUserProfileSpec
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    handler = UserProfileDiagramHandler(llm=None)
    handler.predict_structured = lambda prompt, schema, system_prompt="", **kw: SystemUserProfileSpec(
        systemName="Aged 90",
        profiles=[{"className": "Personal_Information",
                   "attributes": [{"name": "age", "operator": "==", "value": "90"}]}],
        links=[],
    )
    result = handler.generate_complete_system("a user aged 90")
    profiles = result["systemSpec"]["profiles"]
    classes = sorted(p["className"] for p in profiles)
    assert classes == ["Personal_Information", "User"]
    links = result["systemSpec"]["links"]
    assert len(links) == 1
    name_to_class = {p["profileName"]: p["className"] for p in profiles}
    src, tgt = links[0]["source"], links[0]["target"]
    assert (name_to_class[src], name_to_class[tgt]) == ("User", "Personal_Information")


def test_box_includes_all_metamodel_attributes():
    """A class box must list every metamodel attribute (none are optional),
    filling supplied criteria and leaving the rest blank."""
    from schemas import SystemUserProfileSpec
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    handler = UserProfileDiagramHandler(llm=None)
    handler.predict_structured = lambda prompt, schema, system_prompt="", **kw: SystemUserProfileSpec(
        systemName="Dyslexic user",
        profiles=[{"className": "Disability",
                   "attributes": [{"name": "name", "operator": "==", "value": "Dyslexia"}]}],
        links=[],
    )
    result = handler.generate_complete_system("a dyslexic user")
    disability = next(p for p in result["systemSpec"]["profiles"] if p["className"] == "Disability")
    names = {a["name"] for a in disability["attributes"]}
    # Disability defines name, description, affects — all three must be present.
    assert names == {"name", "description", "affects"}
    assert all(a["attributeId"] for a in disability["attributes"])
    by_name = {a["name"]: a for a in disability["attributes"]}
    assert by_name["name"]["value"] == "Dyslexia"
    assert by_name["description"]["value"] == ""  # unspecified -> blank row
    assert by_name["affects"]["type"] == "AspectsEnum"


def test_modification_add_object_emits_full_attribute_set(monkeypatch):
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler
    from schemas import (
        UserProfileModificationResponse, UserProfileModification,
        UserProfileModificationTarget, UserProfileModificationChanges,
    )

    response = UserProfileModificationResponse(
        modifications=[
            UserProfileModification(
                action="add_object",
                target=UserProfileModificationTarget(profileName="disability1"),
                changes=UserProfileModificationChanges(
                    className="Disability",
                    attributes=[{"name": "name", "operator": "==", "value": "Dyslexia"}],
                ),
            )
        ]
    )
    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured",
                        lambda self, *a, **k: response)
    result = UserProfileDiagramHandler(None).generate_modification("add a dyslexia disability")
    mods = _mods(result)
    disability = next(m for m in mods
                      if m["action"] == "add_object" and m["changes"]["className"] == "Disability")
    names = {a["name"] for a in disability["changes"]["attributes"]}
    assert names == {"name", "description", "affects"}


def test_generate_modification_add_object_resolves_catalog(monkeypatch):
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler
    from schemas import (
        UserProfileModificationResponse,
        UserProfileModification,
        UserProfileModificationTarget,
        UserProfileModificationChanges,
    )

    response = UserProfileModificationResponse(
        modifications=[
            UserProfileModification(
                action="add_object",
                target=UserProfileModificationTarget(profileName="language2"),
                changes=UserProfileModificationChanges(
                    className="Language",
                    attributes=[{"name": "iso693_3", "operator": "==", "value": "French"},
                                {"name": "level", "operator": ">=", "value": "C1"}],
                ),
            )
        ]
    )

    def fake_predict(self, user_prompt, schema_cls, **kwargs):
        return response

    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured", fake_predict)
    handler = UserProfileDiagramHandler(None)
    result = handler.generate_modification("add a French C1 language box", current_model=None)

    assert result["action"] == "modify_model"
    mods = _mods(result)
    lang = next(m for m in mods
                if m["action"] == "add_object" and m["changes"]["className"] == "Language")
    changes = lang["changes"]
    # classId + per-attribute attributeId resolved from the bundled metamodel.
    assert changes["classId"]
    assert all(a.get("attributeId") for a in changes["attributes"])
    assert {a["name"]: a["operator"] for a in changes["attributes"]}["level"] == ">="


def _add_disability_response():
    from schemas import (
        UserProfileModificationResponse, UserProfileModification,
        UserProfileModificationTarget, UserProfileModificationChanges,
    )
    return UserProfileModificationResponse(modifications=[
        UserProfileModification(
            action="add_object",
            target=UserProfileModificationTarget(profileName="disability1"),
            changes=UserProfileModificationChanges(
                className="Disability",
                attributes=[{"name": "name", "operator": "==", "value": "Paraplegia"}],
            ),
        )
    ])


def test_modification_creates_missing_ancestor_and_links(monkeypatch):
    """Adding a Disability to a User-only model also creates Accessibility and
    wires User->Accessibility->Disability."""
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured",
                        lambda self, *a, **k: _add_disability_response())

    model = {"elements": {"u": {"type": "UserModelName", "name": "user_1",
                                "className": "User", "attributes": []}},
             "relationships": {}}
    result = UserProfileDiagramHandler(None).generate_modification(
        "add the disability paraplegia", current_model=model)

    mods = _mods(result)
    added_classes = {m["changes"]["className"] for m in mods if m["action"] == "add_object"}
    assert added_classes == {"Accessibility", "Disability"}
    link_pairs = {(m["target"]["sourceProfile"], m["target"]["targetProfile"])
                  for m in mods if m["action"] == "add_link"}
    assert ("User", "Accessibility") in link_pairs
    assert ("Accessibility", "disability1") in link_pairs


def test_modification_reuses_existing_ancestor(monkeypatch):
    """When Accessibility already exists and is linked to User, adding a
    Disability only adds the box + a single link to the existing Accessibility."""
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured",
                        lambda self, *a, **k: _add_disability_response())

    model = {
        "elements": {
            "u": {"type": "UserModelName", "name": "user_1", "className": "User", "attributes": []},
            "a": {"type": "UserModelName", "name": "accessibility", "className": "Accessibility", "attributes": []},
        },
        "relationships": {"r1": {"type": "ObjectLink",
                                 "source": {"element": "u"}, "target": {"element": "a"}}},
    }
    result = UserProfileDiagramHandler(None).generate_modification(
        "add the disability paraplegia", current_model=model)

    mods = _mods(result)
    added_classes = [m["changes"]["className"] for m in mods if m["action"] == "add_object"]
    # Accessibility is NOT re-created.
    assert added_classes == ["Disability"]
    link_pairs = {(m["target"]["sourceProfile"], m["target"]["targetProfile"])
                  for m in mods if m["action"] == "add_link"}
    # Only the new Disability link; no duplicate User->Accessibility link.
    assert link_pairs == {("Accessibility", "disability1")}


# ---------------------------------------------------------------------------
# Summaries & suggestions
# ---------------------------------------------------------------------------

def test_detailed_summary_lists_boxes_and_criteria():
    from utilities.model_context import detailed_model_summary

    model = {
        "elements": {
            "u1": {"type": "UserModelName", "name": "user_1", "className": "User",
                   "attributes": []},
            "pi": {"type": "UserModelName", "name": "personal_information1",
                   "className": "Personal_Information", "attributes": ["a1"]},
            "a1": {"type": "UserModelAttribute", "name": "age < 18", "owner": "pi"},
        },
        "relationships": {},
    }
    summary = detailed_model_summary(model, "UserDiagram")
    assert "Personal_Information" in summary
    assert "age < 18" in summary


def test_user_profile_suggestions_have_prompts():
    from conversation.suggestions import get_suggested_actions

    actions = get_suggested_actions("UserDiagram", "complete_system", [])
    assert actions
    for action in actions:
        assert action.get("prompt"), f"Chip '{action.get('label')}' has empty prompt"


# ---------------------------------------------------------------------------
# Metamodel semantics & help guide (explaining the modeling environment)
# ---------------------------------------------------------------------------

_BUNDLED_CLASSES = {
    "User", "Personal_Information", "Culture", "Competence",
    "Accessibility", "Language", "Skill", "Education", "Disability",
}


def test_semantics_cover_all_bundled_classes():
    from utilities.user_metamodel import load_user_metamodel_semantics

    sem = load_user_metamodel_semantics()
    classes = sem.get("classes", {})
    assert _BUNDLED_CLASSES <= set(classes)
    assert all(isinstance(v, str) and v.strip() for v in classes.values())


def test_metamodel_guide_lists_elements_enums_and_semantics():
    from utilities.user_metamodel import format_user_metamodel_guide

    guide = format_user_metamodel_guide()
    # Every bundled element is named.
    for cls in _BUNDLED_CLASSES:
        assert cls in guide
    # Attribute + enum values are surfaced.
    assert "affects" in guide
    assert "Sight" in guide          # AspectsEnum literal
    assert "CEFR" in guide and "B2" in guide
    # Curated semantic prose is woven in.
    assert "accessibility needs" in guide
    # The connection tree is rendered.
    assert "Accessibility -> Disability" in guide or "Accessibility ->" in guide
    # The criteria/operator note is present.
    assert "CRITERION" in guide


def test_user_profile_help_prompt_embeds_question_and_guide():
    from prompts.modeling_help import user_profile_help_prompt
    from utilities.user_metamodel import format_user_metamodel_guide

    question = "which elements are necessary to define a user that is old and has sight issues?"
    prompt = user_profile_help_prompt(question, format_user_metamodel_guide())
    assert question in prompt
    # The full metamodel guide is embedded as grounding.
    assert format_user_metamodel_guide() in prompt
    # Instructs the model to stay within the metamodel.
    assert "Do not invent" in prompt


def _add_personal_information_response():
    """What the modify prompt makes the LLM send: an add_object with every
    attribute filled, the requested age plus an invented gender."""
    from schemas import UserProfileModificationResponse
    return UserProfileModificationResponse.model_validate({"modifications": [{
        "action": "add_object",
        "target": {"profileName": "personal_information1"},
        "changes": {"className": "Personal_Information", "attributes": [
            {"name": "age", "operator": ">=", "value": "18"},
            {"name": "gender", "operator": "==", "value": "male"},
        ]},
    }]})


def _profile_with_personal_information(linked: bool):
    model = {
        "elements": {
            "u": {"type": "UserModelName", "name": "user_1", "className": "User", "attributes": []},
            "pi": {"type": "UserModelName", "name": "personal_information", "className": "Personal_Information",
                   "attributes": ["a1", "a2"]},
            "a1": {"type": "UserModelAttribute", "name": "age == ", "owner": "pi"},
            "a2": {"type": "UserModelAttribute", "name": "gender == female", "owner": "pi"},
        },
        "relationships": {},
    }
    if linked:
        model["relationships"]["r1"] = {"type": "ObjectLink", "source": {"element": "u"}, "target": {"element": "pi"}}
    return model


def test_criteria_for_an_existing_singleton_box_set_its_empty_attributes(monkeypatch):
    """'The user must be at least 18' on a profile that already has a Personal_Information
    box dropped the age criterion; the reply only claimed a link was added."""
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured",
                        lambda self, *a, **k: _add_personal_information_response())

    result = UserProfileDiagramHandler(None).generate_modification(
        "the user must be at least 18", current_model=_profile_with_personal_information(linked=False))

    mods = _mods(result)
    assert not [m for m in mods if m["action"] == "add_object"]
    sets = [(m["target"]["profileName"], m["target"]["attributeName"], m["changes"]["operator"], m["changes"]["value"])
            for m in mods if m["action"] == "modify_attribute_value"]
    # gender already has a value the user set: the invented one must not overwrite it.
    assert sets == [("personal_information", "age", ">=", "18")]


def test_criteria_for_an_existing_linked_singleton_box_still_reach_the_editor(monkeypatch):
    """With the box already linked, the batch was empty and the user got a
    'couldn't apply' reply instead of the age criterion."""
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler

    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured",
                        lambda self, *a, **k: _add_personal_information_response())

    result = UserProfileDiagramHandler(None).generate_modification(
        "the user must be at least 18", current_model=_profile_with_personal_information(linked=True))

    mods = _mods(result)
    assert [(m["action"], m["target"].get("attributeName")) for m in mods] == [("modify_attribute_value", "age")]


# ---------------------------------------------------------------------------
# "Between 18 and 30": the editor's form and BESSER hold one criterion per attribute
# ---------------------------------------------------------------------------

def _age(operator, value):
    return {"name": "age", "operator": operator, "value": value}


def _set_age(operator, value):
    return {"action": "modify_attribute_value",
            "target": {"profileName": "personal_information", "attributeName": "age"},
            "changes": {"operator": operator, "value": value}}


def _add_age(*attributes):
    return {"action": "add_object", "target": {"profileName": "personal_information1"},
            "changes": {"className": "Personal_Information", "attributes": list(attributes)}}


def _edit_profile(monkeypatch, modifications, age_row="age == "):
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler
    from schemas import UserProfileModificationResponse

    answer = UserProfileModificationResponse.model_validate({"modifications": modifications})
    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured", lambda self, *a, **k: answer)
    model = _profile_with_personal_information(linked=True)
    model["elements"]["a1"]["name"] = age_row
    result = UserProfileDiagramHandler(None).generate_modification("aged between 18 and 30", current_model=model)
    ages = [(m["changes"]["operator"], m["changes"]["value"]) for m in _mods(result)
            if m["action"] == "modify_attribute_value"] if result["action"] == "modify_model" else []
    return ages, result


@pytest.mark.parametrize("profiles", [
    [{"className": "Personal_Information", "attributes": [_age(">=", "18"), _age("<=", "30")]}],
    [{"className": "Personal_Information", "attributes": [_age(">=", "18")]},
     {"className": "Personal_Information", "attributes": [_age("<=", "30")]}],
])
def test_a_new_profile_says_which_end_of_a_range_is_missing(monkeypatch, profiles):
    from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler
    from schemas import SystemUserProfileSpec

    monkeypatch.setattr(UserProfileDiagramHandler, "predict_structured",
                        lambda self, *a, **k: SystemUserProfileSpec(profiles=profiles))
    result = UserProfileDiagramHandler(None).generate_complete_system("Users aged between 18 and 30")

    ages = [(a["operator"], a["value"]) for p in result["systemSpec"]["profiles"]
            for a in p["attributes"] if a["name"] == "age"]
    assert ages == [(">=", "18")]
    assert "**age <= 30** is missing, the profile has **age >= 18**" in result["message"]


@pytest.mark.parametrize("modifications", [
    [_set_age(">=", "18"), _set_age("<=", "30")],
    [_add_age(_age(">=", "18"), _age("<=", "30"))],
])
def test_an_edit_keeps_the_first_end_of_a_range_and_names_the_other(monkeypatch, modifications):
    ages, result = _edit_profile(monkeypatch, modifications)
    assert ages == [(">=", "18")]
    assert "**age <= 30** is missing, the profile has **age >= 18**" in result["message"]


def test_a_new_bound_that_replaces_the_other_end_says_so(monkeypatch):
    ages, result = _edit_profile(monkeypatch, [_set_age("<=", "30")], age_row="age >= 18")
    assert ages == [("<=", "30")]
    assert "**age >= 18** is missing, the profile has **age <= 30**" in result["message"]


def test_a_bound_for_a_row_that_is_taken_is_not_dropped_without_a_word(monkeypatch):
    ages, result = _edit_profile(monkeypatch, [_add_age(_age("<=", "30"))], age_row="age >= 18")
    assert ages == []
    assert result["action"] == "assistant_message"
    assert "**age <= 30** is missing, the profile has **age >= 18**" in result["message"]


@pytest.mark.parametrize("age_row, bound", [("age >= 18", (">=", "21")), ("age == 40", (">=", "18")), ("age == ", ("<=", "30"))])
def test_a_plain_change_of_a_criterion_mentions_nothing_missing(monkeypatch, age_row, bound):
    ages, result = _edit_profile(monkeypatch, [_set_age(*bound)], age_row=age_row)
    assert ages == [bound]
    assert "missing" not in result["message"]
