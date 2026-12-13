"""Optional value range (``minValue`` / ``maxValue``) of int and float attributes.

BESSER's B-UML ``Property`` carries an inclusive range on int and float
attributes only (whole numbers on an int). The agent reads ranges in the model
it is shown, and sets them instead of writing a plain bound as an OCL
invariant: the schemas, the compact encoding, the model description, the class
metadata and the handler's guard are pinned here.
"""

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from prompts import class_diagram as class_prompts
from schemas import AttributeSpec, ClassModificationChanges, ClassModificationResponse
from schemas.class_diagram import clean_value_range, numeric_kind
from schemas.compact_class_diagram import (
    COMPACT_ENCODING_RULES,
    CompactClassSpec,
    CompactSystemClassSpec,
    _parse_attribute,
    expand_compact_spec,
)
from utilities.class_metadata import added_class_metadata, extract_class_metadata
from utilities.model_context import _summarize_class_diagram, value_range_suffix


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class TestSchemas:
    def test_a_range_is_optional(self):
        attribute = AttributeSpec(name="age", type="int")
        assert attribute.minValue is None and attribute.maxValue is None
        changes = ClassModificationChanges.model_validate({"name": "age"})
        assert changes.minValue is None and changes.maxValue is None

    def test_an_int_keeps_whole_bounds_either_alone(self):
        both = AttributeSpec(name="age", type="int", minValue=0, maxValue=130)
        assert (both.minValue, both.maxValue) == (0, 130)
        low = AttributeSpec(name="age", type="int", minValue=18)
        assert (low.minValue, low.maxValue) == (18, None)
        high = AttributeSpec(name="age", type="int", maxValue=100)
        assert (high.minValue, high.maxValue) == (None, 100)

    def test_a_whole_float_bound_is_written_as_a_whole_number(self):
        attribute = AttributeSpec(name="age", type="int", minValue=18.0, maxValue=130.0)
        assert attribute.minValue == 18 and isinstance(attribute.minValue, int)
        assert attribute.model_dump()["maxValue"] == 130

    def test_a_float_attribute_keeps_fractional_bounds(self):
        attribute = AttributeSpec(name="rating", type="float", minValue=0.5, maxValue=4.5)
        assert (attribute.minValue, attribute.maxValue) == (0.5, 4.5)

    def test_a_fractional_bound_on_an_int_is_dropped(self):
        attribute = AttributeSpec(name="age", type="int", minValue=1.5, maxValue=9)
        assert (attribute.minValue, attribute.maxValue) == (None, 9)

    @pytest.mark.parametrize("type_name", ["str", "String", "bool", "date", "datetime", "Color", None])
    def test_a_range_on_another_type_is_dropped(self, type_name):
        attribute = AttributeSpec(name="x", type=type_name, minValue=0, maxValue=5)
        assert (attribute.minValue, attribute.maxValue) == (None, None)

    @pytest.mark.parametrize("type_name", ["int", "Integer", "long", "float", "Double", "decimal"])
    def test_the_numeric_type_names_an_llm_uses_are_numeric(self, type_name):
        assert AttributeSpec(name="x", type=type_name, minValue=0).minValue == 0

    def test_crossed_bounds_are_no_range(self):
        attribute = AttributeSpec(name="x", type="int", minValue=9, maxValue=1)
        assert (attribute.minValue, attribute.maxValue) == (None, None)

    def test_a_bound_of_zero_is_a_bound(self):
        attribute = AttributeSpec(name="x", type="int", minValue=0)
        assert attribute.minValue == 0 and attribute.minValue is not None

    def test_modify_attribute_keeps_the_range_it_sets(self):
        changes = ClassModificationChanges.model_validate({"minValue": 18.0})
        assert changes.minValue == 18 and changes.maxValue is None

    def test_a_change_to_a_non_numeric_type_carries_no_range(self):
        changes = ClassModificationChanges.model_validate({"type": "str", "minValue": 1, "maxValue": 3})
        assert (changes.minValue, changes.maxValue) == (None, None)

    def test_a_change_to_int_drops_a_fractional_bound(self):
        changes = ClassModificationChanges.model_validate({"type": "int", "minValue": 1.5, "maxValue": 4})
        assert (changes.minValue, changes.maxValue) == (None, 4)

    def test_the_schema_offers_nullable_numbers(self):
        for model in (AttributeSpec, ClassModificationChanges):
            props = model.model_json_schema()["properties"]
            assert {"type": "number"} in props["minValue"]["anyOf"] and {"type": "null"} in props["minValue"]["anyOf"]
            assert "maxValue" in props

    def test_helpers(self):
        assert numeric_kind("Integer") == "int" and numeric_kind("Double") == "float"
        assert numeric_kind("str") is None and numeric_kind(None) is None
        assert clean_value_range("int", 0.0, 130) == (0, 130)
        assert clean_value_range("bool", 0, 1) == (None, None)
        assert clean_value_range("float", float("nan"), float("inf")) == (None, None)


# ---------------------------------------------------------------------------
# Compact encoding
# ---------------------------------------------------------------------------

class TestCompactEncoding:
    @pytest.mark.parametrize("raw, low, high", [
        ("age: int [0..130]", 0, 130),
        ("age: int [18..]", 18, None),
        ("age: int [..100]", None, 100),
        ("balance: int [-5..5]", -5, 5),
        ("+ age: int [0..130]", 0, 130),
        ("age : int [ 0 .. 130 ]", 0, 130),
    ])
    def test_the_range_suffix_is_read(self, raw, low, high):
        attribute = _parse_attribute(raw, False)
        assert (attribute.name, attribute.type) == ("age", "int") or attribute.name == "balance"
        assert (attribute.minValue, attribute.maxValue) == (low, high)

    def test_a_float_range(self):
        attribute = _parse_attribute("rating: float [0.5..4.5]", False)
        assert (attribute.minValue, attribute.maxValue) == (0.5, 4.5)

    def test_the_range_goes_with_the_other_decorations(self):
        attribute = _parse_attribute("- /capacity: int = 2 [1..8] ?", False)
        assert (attribute.visibility, attribute.isDerived, attribute.isOptional) == ("private", True, True)
        assert attribute.defaultValue == "2"
        assert (attribute.minValue, attribute.maxValue) == (1, 8)

    def test_markers_after_the_range(self):
        optional = _parse_attribute("age: int [0..130]?", False)
        assert optional.isOptional is True and (optional.minValue, optional.maxValue) == (0, 130)
        identifier = _parse_attribute("code: int [1..999]!", False)
        assert identifier.isExternalId is True and (identifier.minValue, identifier.maxValue) == (1, 999)

    def test_a_plain_attribute_has_no_range(self):
        attribute = _parse_attribute("age: int", False)
        assert (attribute.minValue, attribute.maxValue) == (None, None)

    def test_the_range_is_dropped_on_a_non_numeric_type(self):
        attribute = _parse_attribute("name: str [1..50]", False)
        assert attribute.type == "str"
        assert (attribute.minValue, attribute.maxValue) == (None, None)

    def test_a_fractional_bound_on_an_int_is_dropped(self):
        attribute = _parse_attribute("age: int [1.5..9]", False)
        assert (attribute.minValue, attribute.maxValue) == (None, 9)

    def test_an_empty_range_is_cut_off_and_gives_no_bound(self):
        attribute = _parse_attribute("age: int [..]", False)
        assert attribute.type == "int"
        assert (attribute.minValue, attribute.maxValue) == (None, None)

    def test_the_rules_describe_the_range(self):
        assert "[min..max]" in COMPACT_ENCODING_RULES
        assert "[18..]" in COMPACT_ENCODING_RULES and "[..100]" in COMPACT_ENCODING_RULES
        assert "[min..max]" in CompactClassSpec.model_json_schema()["properties"]["a"]["description"]

    def test_the_expansion_carries_the_range_to_the_canonical_spec(self):
        compact = CompactSystemClassSpec(
            name="People",
            classes=[CompactClassSpec(n="Person", a=["age: int [0..130]", "name: str"], m=[], k="")],
            rels=[], ocl=[],
        )
        spec = expand_compact_spec(compact)
        age, name = spec.classes[0].attributes
        assert (age.minValue, age.maxValue) == (0, 130)
        assert (name.minValue, name.maxValue) == (None, None)

    def test_the_range_survives_a_relationship_free_round_trip_dump(self):
        compact = CompactSystemClassSpec(
            name="Hotel",
            classes=[CompactClassSpec(n="Room", a=["capacity: int [..8]"], m=[], k="")], rels=[], ocl=[])
        dumped = expand_compact_spec(compact).model_dump()
        assert dumped["classes"][0]["attributes"][0]["maxValue"] == 8
        assert dumped["classes"][0]["attributes"][0]["minValue"] is None


# ---------------------------------------------------------------------------
# What the model description and the class metadata show
# ---------------------------------------------------------------------------

def _model(**attribute):
    return {
        "elements": {
            "c1": {"id": "c1", "name": "Person", "type": "Class", "owner": None},
            "a1": {"id": "a1", "name": "age", "type": "ClassAttribute", "owner": "c1",
                   "attributeType": "int", **attribute},
            "a2": {"id": "a2", "name": "name", "type": "ClassAttribute", "owner": "c1",
                   "attributeType": "str"},
        },
        "relationships": {},
    }


class TestModelDescription:
    @pytest.mark.parametrize("attribute, shown", [
        ({"minValue": 0, "maxValue": 130}, "age: int [0..130]"),
        ({"minValue": 18}, "age: int [18..]"),
        ({"maxValue": 100}, "age: int [..100]"),
        ({"minValue": 0}, "age: int [0..]"),
        ({"minValue": 0.0, "maxValue": 130.0}, "age: int [0..130]"),
        ({}, "age: int"),
    ])
    def test_the_attribute_line_shows_the_range(self, attribute, shown):
        summary = _summary(_model(**attribute))
        assert shown in summary
        assert "name: str" in summary

    def test_no_range_shows_on_another_type(self):
        assert value_range_suffix({"attributeType": "str", "minValue": 1}) == ""
        assert value_range_suffix({"attributeType": "int"}) == ""
        assert value_range_suffix({"attributeType": "int", "minValue": True}) == ""
        assert value_range_suffix({"attributeType": "float", "minValue": 0.5, "maxValue": 2}) == " [0.5..2]"


def _summary(model):
    return "\n".join(_summarize_class_diagram(model))


class TestClassMetadata:
    def test_an_extracted_attribute_carries_the_bounds_it_has(self):
        metadata = extract_class_metadata(_model(minValue=0, maxValue=130))
        age, name = metadata[0]["attributes"]
        assert (age["minValue"], age["maxValue"]) == (0, 130)
        assert "minValue" not in name and "maxValue" not in name

    def test_an_attribute_without_a_range_has_neither_key(self):
        age = extract_class_metadata(_model())[0]["attributes"][0]
        assert "minValue" not in age and "maxValue" not in age

    def test_a_bound_on_a_non_numeric_attribute_is_not_carried(self):
        model = _model()
        model["elements"]["a2"].update(minValue=1)
        name = extract_class_metadata(model)[0]["attributes"][1]
        assert "minValue" not in name

    def test_a_class_the_agent_adds_carries_its_ranges(self):
        added = added_class_metadata([{
            "action": "add_class",
            "target": {"className": "Room"},
            "changes": {"className": "Room", "attributes": [
                {"name": "capacity", "type": "int", "minValue": 1, "maxValue": 8},
                {"name": "label", "type": "str"},
            ]},
        }])
        capacity, label = added[0]["attributes"]
        assert (capacity["minValue"], capacity["maxValue"]) == (1, 8)
        assert "minValue" not in label


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_a_plain_bound_is_a_range_not_ocl(self):
        for prompt in (class_prompts.MODIFY_SYSTEM_PROMPT_CLASS, class_prompts.SYSTEM_GENERATION_PROMPT):
            assert "minValue" in prompt and "maxValue" in prompt
            assert "NOT AN OCL" in prompt or "NOT AN OCL RULE" in prompt
        assert "'age: int [18..]'" in class_prompts.SYSTEM_GENERATION_PROMPT
        assert "value range" in class_prompts.reasoning_prompt("a hotel")

    def test_the_old_ocl_range_example_is_gone(self):
        assert "positiveBalance: self.balance >= 0" not in class_prompts.SYSTEM_GENERATION_PROMPT

    def test_the_modify_prompt_shows_the_edit(self):
        assert "changes.minValue=18" in class_prompts.MODIFY_SYSTEM_PROMPT_CLASS


# ---------------------------------------------------------------------------
# The handler's guard
# ---------------------------------------------------------------------------

@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


def _people(**age):
    elements = {
        "c-person": {"id": "c-person", "name": "Person", "type": "Class", "owner": None},
        "a-age": {"id": "a-age", "name": "age", "type": "ClassAttribute", "owner": "c-person",
                  "attributeType": "int", **age},
        "a-nick": {"id": "a-nick", "name": "nickname", "type": "ClassAttribute", "owner": "c-person",
                   "attributeType": "str"},
        "a-score": {"id": "a-score", "name": "score", "type": "ClassAttribute", "owner": "c-person",
                    "attributeType": "float"},
    }
    return {"elements": elements, "relationships": {}}


def _modify(handler, ops, model, request="age must be at least 18"):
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
    def test_a_range_on_an_int_attribute_is_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=18)], _people())
        assert result["action"] == "modify_model"
        assert _changes(result) == [("age", {"minValue": 18})]

    def test_both_bounds_are_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=0, maxValue=130)], _people())
        assert _changes(result) == [("age", {"minValue": 0, "maxValue": 130})]

    def test_a_fractional_bound_on_a_float_is_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "score", minValue=0.5)], _people())
        assert _changes(result) == [("score", {"minValue": 0.5})]

    def test_a_range_on_a_str_attribute_is_not_set_and_the_reply_says_so(self, handler):
        result = _modify(handler, [_op("modify_attribute", "nickname", minValue=1, maxValue=5)], _people())
        assert result["action"] == "assistant_message"
        assert "only int and float attributes have a value range" in result["message"]
        assert "**nickname** in **Person**" in result["message"]

    def test_a_fractional_bound_on_a_stored_int_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=1.5)], _people())
        assert result["action"] == "assistant_message"
        assert "whole-number" in result["message"]

    def test_a_minimum_above_the_stored_maximum_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=50)], _people(maxValue=10))
        assert result["action"] == "assistant_message"
        assert "above the maximum it already has" in result["message"]

    def test_a_minimum_below_the_stored_maximum_is_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=5)], _people(maxValue=10))
        assert _changes(result) == [("age", {"minValue": 5})]

    def test_the_other_changes_of_the_op_stay_when_the_range_is_refused(self, handler):
        result = _modify(handler, [_op("modify_attribute", "nickname", minValue=1, isOptional=True)], _people())
        assert _changes(result) == [("nickname", {"isOptional": True})]
        assert "only int and float attributes have a value range" in result["message"]

    def test_the_valid_ops_of_a_batch_stay(self, handler):
        result = _modify(handler, [
            _op("modify_attribute", "nickname", minValue=1),
            _op("modify_attribute", "age", minValue=18),
        ], _people())
        assert _changes(result) == [("age", {"minValue": 18})]
        assert "only int and float attributes have a value range" in result["message"]

    def test_the_same_range_again_changes_nothing(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=18)], _people(minValue=18))
        assert result["action"] == "assistant_message"
        assert "already has those values, so nothing changed." in result["message"]

    def test_a_new_attribute_keeps_its_range(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Person"},
            "changes": {"name": "height", "type": "int", "minValue": 50, "maxValue": 250},
        }], _people())
        assert _changes(result)[0][1] == {"name": "height", "type": "int", "minValue": 50, "maxValue": 250}

    def test_a_new_untyped_attribute_loses_its_range(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Person"},
            "changes": {"name": "height", "minValue": 50},
        }], _people())
        assert "minValue" not in _changes(result)[0][1]
        assert "only int and float attributes have a value range" in result["message"]
