"""Removing an attribute from one subclass must not remove it from its siblings.

Live evidence (experimental, 2026-12-08): abstract ``Person`` (name, phone,
email) with ``Patient``, ``Doctor`` and ``Staff``. "Patients no longer have a
phone number" was applied as a removal of ``Person.phone``; Doctor and Staff
lost their phone too, and the reply said only "Removed attribute phone from
Person."
"""

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from schemas import ClassModificationResponse


@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


def _model(person_type="AbstractClass"):
    elements = {
        "person": {"id": "person", "name": "Person", "type": person_type, "owner": None},
        "patient": {"id": "patient", "name": "Patient", "type": "Class", "owner": None},
        "doctor": {"id": "doctor", "name": "Doctor", "type": "Class", "owner": None},
        "staff": {"id": "staff", "name": "Staff", "type": "Class", "owner": None},
    }
    members = [("person", "name", "str"), ("person", "phone", "str"), ("person", "email", "str"),
               ("patient", "birthDate", "date"), ("doctor", "specialty", "str"), ("staff", "role", "str")]
    for i, (owner, name, kind) in enumerate(members):
        elements[f"a{i}"] = {"id": f"a{i}", "name": name, "type": "ClassAttribute", "owner": owner,
                             "attributeType": kind, "visibility": "public"}
    relationships = {
        f"g-{child}": {"id": f"g-{child}", "type": "ClassInheritance",
                       "source": {"element": child}, "target": {"element": "person"}}
        for child in ("patient", "doctor", "staff")
    }
    return {"elements": elements, "relationships": relationships}


def _modify(handler, ops, model, request):
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def _remove(cls, attribute="phone"):
    return {"action": "remove_element", "target": {"className": cls, "attributeName": attribute}}


def _ops(result):
    return result.get("modifications") or ([result["modification"]] if result.get("modification") else [])


REQUEST = "Change the model: patients no longer have a phone number. Remove the phone attribute from Patient."


@pytest.mark.parametrize("targeted", ["Person", "Patient"])
def test_removal_for_one_subclass_moves_the_attribute_down_to_its_siblings(handler, targeted):
    result = _modify(handler, [_remove(targeted)], _model(), REQUEST)

    ops = _ops(result)
    assert [(m["action"], m["target"]["className"]) for m in ops] == [
        ("remove_element", "Person"), ("add_attribute", "Doctor"), ("add_attribute", "Staff")]
    assert ops[0]["target"]["attributeName"] == "phone"
    assert all(m["changes"]["name"] == "phone" and m["changes"]["type"] == "str" for m in ops[1:])
    assert "Only **Patient** loses it" in result["message"]


def test_a_removal_the_user_aimed_at_the_parent_is_left_alone(handler):
    result = _modify(handler, [_remove("Person")], _model(), "Remove the phone attribute from Person.")

    assert [(m["action"], m["target"]["className"]) for m in _ops(result)] == [("remove_element", "Person")]


def test_naming_every_subclass_removes_it_from_the_parent(handler):
    request = "Patients, doctors and staff no longer have a phone number."
    result = _modify(handler, [_remove("Patient")], _model(), request)

    assert [(m["action"], m["target"]["className"]) for m in _ops(result)] == [("remove_element", "Person")]


def test_a_concrete_parent_cannot_be_split_so_the_assistant_asks(handler):
    result = _modify(handler, [_remove("Person")], _model("Class"), REQUEST)

    assert result["action"] == "assistant_message"
    message = result["message"]
    assert "declared once, on **Person**" in message
    assert "**Doctor**" in message and "**Staff**" in message
    assert "I did not change it" in message


def test_a_retype_for_one_subclass_asks_instead_of_retyping_the_parent(handler):
    op = {"action": "modify_attribute", "target": {"className": "Patient", "attributeName": "phone"},
          "changes": {"type": "int"}}
    result = _modify(handler, [op], _model(), "Make the phone of a patient an int.")

    assert result["action"] == "assistant_message"
    assert "**Doctor**" in result["message"] and "**Staff**" in result["message"]
