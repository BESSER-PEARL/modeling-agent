"""Optional maximum length (``maxLength``) of str attributes.

BESSER's B-UML ``Property`` carries a ``max_length`` on str attributes only (a whole
number of at least 1). The agent reads lengths in the model it is shown, and sets them
instead of writing a character limit as an OCL invariant: the schemas, the compact
encoding (``name: str(50)``), the model description, the class metadata and the
handler's guard are pinned here.
"""

import logging

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from execution.model_operations import _elements_from_result
from prompts import class_diagram as class_prompts
from schemas import AttributeSpec, ClassModificationChanges, ClassModificationResponse
from schemas.class_diagram import clean_max_length, is_text_type
from schemas.compact_class_diagram import (
    COMPACT_ENCODING_RULES,
    CompactClassSpec,
    CompactSystemClassSpec,
    _parse_attribute,
    expand_compact_spec,
)
from utilities.class_metadata import added_class_metadata, extract_class_metadata
from utilities.model_context import _summarize_class_diagram, attribute_type_text


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class TestSchemas:
    def test_a_length_is_optional(self):
        assert AttributeSpec(name="name", type="str").maxLength is None
        assert ClassModificationChanges.model_validate({"name": "name"}).maxLength is None

    @pytest.mark.parametrize("type_name", ["str", "String", "string"])
    def test_a_str_attribute_keeps_its_length(self, type_name):
        assert AttributeSpec(name="name", type=type_name, maxLength=50).maxLength == 50

    @pytest.mark.parametrize("type_name", ["int", "float", "bool", "Date", "Customer", None])
    def test_a_length_on_another_type_is_dropped(self, type_name):
        assert AttributeSpec(name="x", type=type_name, maxLength=50).maxLength is None

    @pytest.mark.parametrize("bad", [0, -3])
    def test_a_length_below_one_is_dropped(self, bad):
        assert AttributeSpec(name="name", type="str", maxLength=bad).maxLength is None

    def test_modify_attribute_keeps_the_length_it_sets(self):
        assert ClassModificationChanges.model_validate({"maxLength": 20}).maxLength == 20

    def test_a_change_to_a_non_str_type_carries_no_length(self):
        changes = ClassModificationChanges.model_validate({"type": "int", "maxLength": 20})
        assert changes.maxLength is None

    def test_a_length_below_one_in_a_change_is_dropped(self):
        assert ClassModificationChanges.model_validate({"maxLength": -3}).maxLength is None

    @pytest.mark.parametrize("change, length", [({}, 0), ({"type": "str"}, 0), ({"type": "int"}, None)])
    def test_zero_in_a_change_removes_the_length(self, change, length):
        assert ClassModificationChanges.model_validate({**change, "maxLength": 0}).maxLength == length

    # The prompt shows a length inside the type ('name: str(50)'), so an answer can too.
    @pytest.mark.parametrize("schema", [AttributeSpec, ClassModificationChanges])
    @pytest.mark.parametrize("answer, type_name, length", [
        ({"type": "str(80)"}, "str", 80),
        ({"type": "String (80)"}, "String", 80),
        ({"type": "str(80)", "maxLength": 100}, "str", 100),
        ({"type": "str(0)"}, "str", None),
        ({"type": "int(5)"}, "int(5)", None),
    ])
    def test_a_length_written_in_the_type_is_split_off(self, schema, answer, type_name, length):
        spec = schema.model_validate({"name": "name", **answer})
        assert (spec.type, spec.maxLength) == (type_name, length)

    def test_the_schema_offers_a_nullable_integer(self):
        schema = AttributeSpec.model_json_schema()["properties"]["maxLength"]
        assert {"type": "integer"} in schema["anyOf"] and {"type": "null"} in schema["anyOf"]

    def test_helpers(self):
        assert is_text_type("str") and is_text_type(" String ") and not is_text_type("int")
        assert not is_text_type(None)
        assert clean_max_length("str", 50) == 50
        assert clean_max_length("str", 50.0) == 50
        assert clean_max_length("str", None) is None
        assert clean_max_length("int", 50) is None
        assert clean_max_length("str", True) is None
        assert clean_max_length("str", 2.5) is None
        assert clean_max_length("str", "50") is None

    def test_a_dropped_length_is_logged(self, caplog):
        with caplog.at_level(logging.WARNING):
            AttributeSpec(name="age", type="int", maxLength=5)
        assert any("[MaxLength]" in r.getMessage() for r in caplog.records)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            AttributeSpec(name="name", type="str", maxLength=5)
            AttributeSpec(name="name", type="str")
        assert not caplog.records


# ---------------------------------------------------------------------------
# Compact encoding
# ---------------------------------------------------------------------------

class TestCompactEncoding:
    @pytest.mark.parametrize("raw, name, length", [
        ("name: str(50)", "name", 50),
        ("+ name: str(50)", "name", 50),
        ("name : str ( 100 )", "name", 100),
        ("name: String(20)", "name", 20),
        ("name: str(50)?", "name", 50),
        ("code: str(10)!", "code", 10),
        ("name: str(50) = Bob", "name", 50),
    ])
    def test_the_length_is_read(self, raw, name, length):
        attribute = _parse_attribute(raw, False)
        assert attribute.name == name
        assert attribute.type in ("str", "String")
        assert attribute.maxLength == length

    def test_the_length_goes_with_the_other_decorations(self):
        attribute = _parse_attribute("-name: str(50) = Bob?", False)
        assert (attribute.visibility, attribute.type, attribute.maxLength) == ("private", "str", 50)
        assert attribute.defaultValue == "Bob" and attribute.isOptional

    def test_a_plain_attribute_has_no_length(self):
        assert _parse_attribute("name: str", False).maxLength is None

    def test_a_length_on_another_type_is_not_read(self):
        attribute = _parse_attribute("age: int(5)", False)
        assert attribute.maxLength is None
        assert attribute.type == "int(5)"

    def test_a_zero_length_is_dropped(self):
        attribute = _parse_attribute("name: str(0)", False)
        assert attribute.type == "str" and attribute.maxLength is None

    def test_the_rules_describe_the_length(self):
        assert "'name: str(50)'" in COMPACT_ENCODING_RULES

    def test_the_length_survives_the_expansion_to_the_canonical_spec(self):
        compact = CompactSystemClassSpec(
            name="Shop", classes=[CompactClassSpec(n="Item", a=["code: str(10)", "note: str"], m=[], k="")],
            rels=[], ocl=[])
        attributes = expand_compact_spec(compact).model_dump()["classes"][0]["attributes"]
        assert [a["maxLength"] for a in attributes] == [10, None]


# ---------------------------------------------------------------------------
# What the model description and the class metadata show
# ---------------------------------------------------------------------------

def _model(**attribute):
    return {
        "elements": {
            "c1": {"id": "c1", "name": "Person", "type": "Class", "owner": None},
            "a1": {"id": "a1", "name": "name", "type": "ClassAttribute", "owner": "c1",
                   "attributeType": "str", **attribute},
            "a2": {"id": "a2", "name": "age", "type": "ClassAttribute", "owner": "c1",
                   "attributeType": "int"},
        },
        "relationships": {},
    }


def _summary(model):
    return "\n".join(_summarize_class_diagram(model))


class TestModelDescription:
    @pytest.mark.parametrize("attribute, shown", [
        ({"maxLength": 50}, "name: str(50)"),
        ({"maxLength": 1}, "name: str(1)"),
        ({}, "name: str"),
    ])
    def test_the_attribute_line_shows_the_length(self, attribute, shown):
        summary = _summary(_model(**attribute))
        assert shown in summary
        assert "age: int" in summary

    def test_no_length_shows_on_another_type_or_a_bad_value(self):
        assert attribute_type_text({"maxLength": 5}, "int") == "int"
        assert attribute_type_text({"maxLength": 0}, "str") == "str"
        assert attribute_type_text({"maxLength": True}, "str") == "str"
        assert attribute_type_text({"maxLength": "5"}, "str") == "str"
        assert attribute_type_text({"maxLength": 5}, "str") == "str(5)"

    def test_the_parser_reads_back_what_the_description_prints(self):
        printed = attribute_type_text({"maxLength": 50}, "str")
        assert _parse_attribute(f"name: {printed}", False).maxLength == 50


class TestClassMetadata:
    def test_an_extracted_attribute_carries_its_length(self):
        classes = extract_class_metadata(_model(maxLength=50))
        attrs = {a["name"]: a for c in classes for a in c["attributes"]}
        assert attrs["name"]["maxLength"] == 50
        assert "maxLength" not in attrs["age"]

    def test_an_attribute_without_a_length_has_no_key(self):
        classes = extract_class_metadata(_model())
        assert all("maxLength" not in a for c in classes for a in c["attributes"])

    def test_a_stored_length_that_is_not_usable_is_dropped(self):
        for bad in (0, -1, "many", True):
            classes = extract_class_metadata(_model(maxLength=bad))
            attrs = {a["name"]: a for c in classes for a in c["attributes"]}
            assert "maxLength" not in attrs["name"]

    def test_a_generated_class_becomes_elements_with_its_lengths(self):
        elements = _elements_from_result({"systemSpec": {"classes": [{"className": "Item", "attributes": [
            {"name": "code", "type": "str", "maxLength": 10},
            {"name": "qty", "type": "int", "maxLength": 10},
            {"name": "note", "type": "str"},
        ]}]}})
        lengths = {e["name"]: e.get("maxLength")
                   for e in elements.values() if e["type"] == "ClassAttribute"}
        assert lengths == {"code": 10, "qty": None, "note": None}

    def test_a_class_the_agent_adds_carries_its_lengths(self):
        added = added_class_metadata([{
            "action": "add_class",
            "target": {"className": "Item"},
            "changes": {"className": "Item", "attributes": [
                {"name": "code", "type": "str", "maxLength": 10},
                {"name": "note", "type": "str"},
            ]},
        }])
        attrs = {a["name"]: a for c in added for a in c["attributes"]}
        assert attrs["code"]["maxLength"] == 10
        assert "maxLength" not in attrs["note"]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_a_character_limit_is_a_length_not_ocl(self):
        rules = class_prompts.CLASS_KEY_RULES_BLOCK
        assert "MAXIMUM LENGTH" in rules and "maxLength" in rules and "NOT AN OCL INVARIANT" in rules

    def test_the_generation_prompt_names_the_compact_form(self):
        assert "'name: str(50)'" in class_prompts.MAX_LENGTH_RULE_GENERATION

    def test_the_modify_prompt_shows_the_edit(self):
        assert "changes.maxLength=50" in class_prompts.MODIFY_SYSTEM_PROMPT_CLASS
        assert "changes.maxLength=0" in class_prompts.MODIFY_SYSTEM_PROMPT_CLASS


# ---------------------------------------------------------------------------
# The handler's guard
# ---------------------------------------------------------------------------

@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


def _people(**name):
    elements = {
        "c-person": {"id": "c-person", "name": "Person", "type": "Class", "owner": None},
        "a-name": {"id": "a-name", "name": "name", "type": "ClassAttribute", "owner": "c-person",
                   "attributeType": "str", **name},
        "a-age": {"id": "a-age", "name": "age", "type": "ClassAttribute", "owner": "c-person",
                  "attributeType": "int"},
    }
    return {"elements": elements, "relationships": {}}


def _modify(handler, ops, model, request="name is at most 50 characters"):
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def _op(action, attribute, **changes):
    return {"action": action, "target": {"className": "Person", "attributeName": attribute}, "changes": changes}


def _ops(result):
    mods = result.get("modifications")
    return mods if isinstance(mods, list) else ([result["modification"]] if result.get("modification") else [])


def _changes(result):
    return [(m["target"].get("attributeName"), {k: v for k, v in (m.get("changes") or {}).items() if v is not None})
            for m in _ops(result)]


class TestHandlerGuard:
    def test_a_length_on_a_str_attribute_is_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "name", maxLength=50)], _people())
        assert result["action"] == "modify_model"
        assert _changes(result) == [("name", {"maxLength": 50})]

    def test_a_length_on_an_int_attribute_is_not_set_and_the_reply_says_so(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", maxLength=5)], _people())
        assert _ops(result) == []
        assert "only str attributes have a maximum length" in result["message"]

    def test_a_length_with_a_change_to_a_non_str_type_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "name", type="int", maxLength=5)], _people())
        assert _changes(result) == [("name", {"type": "int"})]

    def test_the_other_changes_of_the_op_stay_when_the_length_is_refused(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", maxLength=5, isOptional=True)], _people())
        assert _changes(result) == [("age", {"isOptional": True})]
        assert "only str attributes have a maximum length" in result["message"]

    def test_a_length_below_one_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "name", maxLength=-1, isOptional=True)], _people())
        assert "maxLength" not in _changes(result)[0][1]

    def test_zero_removes_the_length_and_the_reply_says_so(self, handler):
        result = _modify(handler, [_op("modify_attribute", "name", maxLength=0)], _people(maxLength=50))
        assert _changes(result) == [("name", {"maxLength": 0})]
        assert "The maximum length of **name** in **Person** was removed." in result["message"]

    @pytest.mark.parametrize("attribute", ["name", "age"])
    def test_zero_without_a_length_to_remove_changes_nothing(self, handler, attribute):
        result = _modify(handler, [_op("modify_attribute", attribute, maxLength=0)], _people())
        assert _ops(result) == []
        assert "nothing changed" in result["message"] and "removed" not in result["message"]

    def test_a_new_attribute_with_zero_has_no_length(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Person"},
            "changes": {"name": "nick", "type": "str", "maxLength": 0},
        }], _people())
        assert _changes(result)[0][1] == {"name": "nick", "type": "str"}
        assert "maximum length" not in result["message"]

    def test_the_valid_ops_of_a_batch_stay(self, handler):
        result = _modify(handler, [
            _op("modify_attribute", "age", maxLength=5),
            _op("modify_attribute", "name", maxLength=30),
        ], _people())
        assert _changes(result) == [("name", {"maxLength": 30})]

    def test_the_same_length_again_changes_nothing(self, handler):
        result = _modify(handler, [_op("modify_attribute", "name", maxLength=50)], _people(maxLength=50))
        assert _ops(result) == []
        assert "already has those values" in result["message"]

    def test_a_different_length_is_a_change(self, handler):
        result = _modify(handler, [_op("modify_attribute", "name", maxLength=80)], _people(maxLength=50))
        assert _changes(result) == [("name", {"maxLength": 80})]

    def test_a_new_attribute_keeps_its_length(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Person"},
            "changes": {"name": "nick", "type": "str", "maxLength": 20},
        }], _people())
        assert _changes(result)[0][1] == {"name": "nick", "type": "str", "maxLength": 20}

    def test_a_length_written_in_the_type_reaches_the_editor_as_a_length(self, handler):
        """The editor got the type 'str(80)', and the backend refused the diagram."""
        result = _modify(handler, [
            _op("modify_attribute", "name", type="str(80)"),
            {"action": "add_attribute", "target": {"className": "Person"},
             "changes": {"name": "nick", "type": "str(20)"}},
            {"action": "add_class", "target": {"className": "City"},
             "changes": {"className": "City", "attributes": [{"name": "label", "type": "str(30)"}]}},
        ], _people(maxLength=50))
        modified, added, city = (changes for _, changes in _changes(result))
        assert modified["maxLength"] == 80 and modified.get("type", "str") == "str"
        assert (added["type"], added["maxLength"]) == ("str", 20)
        label = next(a for a in city["attributes"] if a["name"] == "label")
        assert (label["type"], label["maxLength"]) == ("str", 30)

    def test_a_new_untyped_attribute_is_a_str(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Person"},
            "changes": {"name": "nick", "maxLength": 20},
        }], _people())
        assert _changes(result)[0][1]["maxLength"] == 20

    def test_a_new_int_attribute_loses_its_length(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Person"},
            "changes": {"name": "height", "type": "int", "maxLength": 20},
        }], _people())
        # The schema already drops a length that comes with a non-str type.
        assert _changes(result)[0][1] == {"name": "height", "type": "int"}


# ---------------------------------------------------------------------------
# Refactorings that move an attribute
# ---------------------------------------------------------------------------

def _limited(person_type="Class"):
    """Person (name up to 50 characters, age) and its subclasses Guest and Staff."""
    model = _people(maxLength=50)
    elements = model["elements"]
    elements["c-person"]["type"] = person_type
    for cid, name in (("c-guest", "Guest"), ("c-staff", "Staff")):
        elements[cid] = {"id": cid, "name": name, "type": "Class", "owner": None}
        model["relationships"][f"g-{cid}"] = {
            "id": f"g-{cid}", "type": "ClassInheritance",
            "source": {"element": cid}, "target": {"element": "c-person"}}
    return model


class TestRefactoringsKeepTheLength:
    def test_extract_class_moves_the_length_with_the_attribute(self, handler):
        result = _modify(handler, [{
            "action": "extract_class",
            "target": {"className": "Person", "attributeName": "name, age"},
            "changes": {"className": "Profile"},
        }], _people(maxLength=50), "extract name and age into Profile")
        [added] = [m for m in _ops(result) if m["action"] == "add_class"]
        assert {a["name"]: a.get("maxLength") for a in added["changes"]["attributes"]} == {
            "name": 50, "age": None}

    def test_merge_classes_moves_the_length_with_the_attribute(self, handler):
        result = _modify(handler, [{
            "action": "merge_classes", "target": {"className": "Person"}, "changes": {"name": "Guest"},
        }], _limited(), "merge Person into Guest")
        added = {m["changes"]["name"]: m["changes"].get("maxLength")
                 for m in _ops(result) if m["action"] == "add_attribute"}
        assert added == {"name": 50, "age": None}

    def test_a_pushed_down_attribute_keeps_its_length(self, handler):
        result = _modify(
            handler, [{"action": "remove_element", "target": {"className": "Guest", "attributeName": "name"}}],
            _limited("AbstractClass"), "Guests no longer have a name. Remove the name attribute from Guest.")
        ops = _ops(result)
        assert [(m["action"], m["target"]["className"]) for m in ops] == [
            ("remove_element", "Person"), ("add_attribute", "Staff")]
        assert ops[1]["changes"]["maxLength"] == 50
