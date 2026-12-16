"""Optional value range (``minValue`` / ``maxValue``) of int and float attributes.

BESSER's B-UML ``Property`` carries an inclusive range on int and float
attributes only (whole numbers on an int). The agent reads ranges in the model
it is shown, and sets them instead of writing a plain bound as an OCL
invariant: the schemas, the compact encoding, the model description, the class
metadata and the handler's guard are pinned here.
"""

import logging

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from prompts import class_diagram as class_prompts
from schemas import AttributeSpec, ClassModificationChanges, ClassModificationResponse, SystemClassSpec
from schemas.class_diagram import clean_value_range, numeric_kind
from schemas.compact_class_diagram import (
    COMPACT_ENCODING_RULES,
    CompactClassSpec,
    CompactSystemClassSpec,
    _parse_attribute,
    expand_compact_spec,
)
from execution.model_operations import _elements_from_result
from utilities.class_metadata import added_class_metadata, extract_class_metadata
from utilities.model_context import _summarize_class_diagram, detailed_model_summary, value_range_suffix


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
        assert numeric_kind(5) is None and numeric_kind(["int"]) is None
        assert clean_value_range({"x": 1}, 0, 1) == (None, None)
        assert clean_value_range("float", float("nan"), float("inf")) == (None, None)
        assert clean_value_range("int", 0, 10 ** 400) == (0, 10 ** 400)


# ---------------------------------------------------------------------------
# Compact encoding
# ---------------------------------------------------------------------------

class TestCompactEncoding:
    @pytest.mark.parametrize("raw, name, low, high", [
        ("age: int [0..130]", "age", 0, 130),
        ("age: int [18..]", "age", 18, None),
        ("age: int [..100]", "age", None, 100),
        ("balance: int [-5..5]", "balance", -5, 5),
        ("+ age: int [0..130]", "age", 0, 130),
        ("age : int [ 0 .. 130 ]", "age", 0, 130),
    ])
    def test_the_range_suffix_is_read(self, raw, name, low, high):
        attribute = _parse_attribute(raw, False)
        assert (attribute.name, attribute.type) == (name, "int")
        assert (attribute.minValue, attribute.maxValue) == (low, high)

    @pytest.mark.parametrize("raw, default, optional", [
        ("age: int = 5 [0..130]", "5", False),
        ("age: int [0..130] = 5", "5", False),
        ("age: int [0..130] = -5", "-5", False),
        ("age: int [0..130] = 5 ?", "5", True),
        ("age: int [0..130]? = 5", "5", True),
    ])
    def test_the_range_is_read_on_either_side_of_the_default(self, raw, default, optional):
        attribute = _parse_attribute(raw, False)
        assert (attribute.name, attribute.type, attribute.defaultValue) == ("age", "int", default)
        assert (attribute.minValue, attribute.maxValue) == (0, 130)
        assert attribute.isOptional is optional

    def test_brackets_inside_a_default_are_not_a_range(self):
        attribute = _parse_attribute("note: str = [1..5] stars", False)
        assert (attribute.type, attribute.defaultValue) == ("str", "[1..5] stars")
        attribute = _parse_attribute("level: int = 3 (of [1..5]) [1..5]", False)
        assert (attribute.type, attribute.defaultValue) == ("int", "3 (of [1..5])")
        assert (attribute.minValue, attribute.maxValue) == (1, 5)

    @pytest.mark.parametrize("raw, default", [
        ("tags: str = [1..5]", "[1..5]"),
        ("span: str = from [1..]", "from [1..]"),
        ("items: list = [..]", "[..]"),
        ("note: str = [..5] ?", "[..5]"),
    ])
    def test_a_default_that_ends_in_brackets_stays_whole_on_a_type_without_a_range(self, raw, default):
        attribute = _parse_attribute(raw, False)
        assert attribute.defaultValue == default
        assert (attribute.minValue, attribute.maxValue) == (None, None)

    @pytest.mark.parametrize("raw", ["stock: BigInteger = 5 [0..9]", "stock: int?\t= 5 [0..9]", "stock: int!\n= 5 [0..9]"])
    def test_a_range_after_the_default_is_read_for_every_spelling_of_a_numeric_type(self, raw):
        attribute = _parse_attribute(raw, False)
        assert (attribute.defaultValue, attribute.minValue, attribute.maxValue) == ("5", 0, 9)

    def test_a_marker_before_the_type_does_not_keep_the_range_in_the_default(self):
        assert _parse_attribute("x: !int = 5 [0..9]", False).defaultValue == "5"

    @pytest.mark.parametrize("raw, low, high", [
        ("ratio: float [1e-05..1]", 1e-05, 1),
        ("ratio: float [-1E3..1.5e+3]", -1000, 1500),
    ])
    def test_a_bound_with_an_exponent_is_read(self, raw, low, high):
        attribute = _parse_attribute(raw, False)
        assert (attribute.name, attribute.type) == ("ratio", "float")
        assert (attribute.minValue, attribute.maxValue) == (low, high)

    def test_a_dropped_range_of_a_generated_attribute_is_logged(self, caplog):
        with caplog.at_level(logging.WARNING, logger="schemas.class_diagram"):
            attribute = _parse_attribute("rating: int [1..5.5]", False)
        assert (attribute.minValue, attribute.maxValue) == (1, None)
        [record] = caplog.records
        assert "5.5" in record.getMessage() and "int" in record.getMessage()

    def test_a_kept_range_is_not_logged(self, caplog):
        with caplog.at_level(logging.WARNING, logger="schemas.class_diagram"):
            _parse_attribute("age: int [0.0..130.0]", False)
            _parse_attribute("name: str", False)
            _parse_attribute("score: float [0.5..]", False)
        assert caplog.records == []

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

    @pytest.mark.parametrize("attribute, suffix", [
        ({"attributeType": "Integer", "minValue": 0}, " [0..]"),
        ({"attributeType": "double", "minValue": 0.5, "maxValue": 2}, " [0.5..2]"),
        ({"attributeType": "int", "minValue": 5, "maxValue": 1}, ""),
        ({"attributeType": "int", "minValue": 1.5}, ""),
        ({"attributeType": "float", "minValue": float("inf")}, ""),
        ({"attributeType": "int", "minValue": "abc", "maxValue": 9}, " [..9]"),
    ])
    def test_the_suffix_follows_the_schema_rule(self, attribute, suffix):
        low, high = clean_value_range(
            attribute["attributeType"], attribute.get("minValue"), attribute.get("maxValue"))
        assert value_range_suffix(attribute) == suffix
        assert (low is None and high is None) == (suffix == "")

    @pytest.mark.parametrize("stored_type", [5, ["int"], {"x": 1}])
    def test_a_stored_type_that_is_not_text_is_described_without_a_range(self, stored_type, handler):
        model = _model(attributeType=stored_type, minValue=1)
        assert value_range_suffix(model["elements"]["a1"]) == ""
        assert f"age: {stored_type}" in detailed_model_summary(model, "ClassDiagram")
        assert "name: str" in _summary(model)
        attributes, _, _ = handler._class_members("Person", model)
        assert {"name": "age", "visibility": "public", "type": stored_type} in attributes

    def test_the_parser_reads_back_a_small_bound_as_printed(self):
        stored = {"attributeType": "float", "minValue": 0.00001, "maxValue": 1}
        attribute = _parse_attribute("ratio: float" + value_range_suffix(stored), False)
        assert (attribute.name, attribute.type) == ("ratio", "float")
        assert (attribute.minValue, attribute.maxValue) == (1e-05, 1)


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

    @pytest.mark.parametrize("bad", ["abc", "", "18", [1], {"v": 1}])
    def test_a_stored_bound_that_is_not_a_number_is_dropped(self, bad, caplog):
        with caplog.at_level(logging.WARNING, logger="schemas.class_diagram"):
            [person] = extract_class_metadata(_model(minValue=bad, maxValue=130))
        age = next(a for a in person["attributes"] if a["name"] == "age")
        assert "minValue" not in age and age["maxValue"] == 130
        assert len(caplog.records) == 1 and repr(bad) in caplog.records[0].getMessage()
        assert _summary(_model(minValue=bad, maxValue=130)).count("age: int [..130]") == 1

    def test_a_generated_class_becomes_elements_with_its_ranges(self):
        elements = _elements_from_result({"systemSpec": {"classes": [{"className": "Room", "attributes": [
            {"name": "capacity", "type": "int", "minValue": 0, "maxValue": 8},
            {"name": "price", "type": "float", "minValue": 0.5},
            {"name": "label", "type": "str", "minValue": 1, "maxValue": 5},
            {"name": "floor", "type": "int", "minValue": 9, "maxValue": 1},
            {"name": "beds", "type": "int"},
        ]}]}})
        ranges = {e["name"]: {k: e[k] for k in ("minValue", "maxValue") if k in e}
                  for e in elements.values() if e["type"] == "ClassAttribute"}
        assert ranges == {
            "capacity": {"minValue": 0, "maxValue": 8},
            "price": {"minValue": 0.5},
            "label": {},
            "floor": {},
            "beds": {},
        }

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
            assert "NOT AN OCL" in prompt
        assert "'age: int [18..]'" in class_prompts.SYSTEM_GENERATION_PROMPT
        assert "value range" in class_prompts.reasoning_prompt("a hotel")

    def test_the_constraints_field_does_not_ask_for_a_range_as_ocl(self):
        description = SystemClassSpec.model_fields["constraints"].description
        assert "value ranges" not in description
        assert "minValue / maxValue, not a constraint" in description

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

    @pytest.mark.parametrize("stored", [{"maxValue": True}, {"maxValue": 1.5}, {"maxValue": float("-inf")}])
    def test_a_stored_bound_that_is_not_usable_does_not_refuse_a_range(self, handler, stored):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=50)], _people(**stored))
        assert _changes(result) == [("age", {"minValue": 50})]

    def test_a_bound_is_not_the_same_as_a_stored_flag(self, handler):
        result = _modify(handler, [_op("modify_attribute", "age", minValue=1)], _people(minValue=True))
        assert _changes(result) == [("age", {"minValue": 1})]

    @pytest.mark.parametrize("type_name", ["BigInteger", "INT", "real"])
    def test_a_range_on_a_type_the_editor_does_not_store_as_int_or_float_is_not_set(self, handler, type_name):
        op = {"action": "add_attribute", "target": {"className": "Person"},
              "changes": {"name": "stock", "type": type_name, "minValue": 0, "maxValue": 9}}
        result = _modify(handler, [op], _people())
        assert "only int and float attributes have a value range" in result["message"]
        assert all("minValue" not in (m.get("changes") or {}) for m in _ops(result))

    @pytest.mark.parametrize("type_name", ["Integer", "long", "Double", "BigDecimal"])
    def test_a_range_on_a_type_the_editor_stores_as_int_or_float_is_applied(self, handler, type_name):
        op = {"action": "add_attribute", "target": {"className": "Person"},
              "changes": {"name": "stock", "type": type_name, "minValue": 0, "maxValue": 9}}
        changes = _ops(_modify(handler, [op], _people()))[0]["changes"]
        assert (changes["minValue"], changes["maxValue"]) == (0, 9)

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


# ---------------------------------------------------------------------------
# Refactorings that move an attribute
# ---------------------------------------------------------------------------

def _ranged(person_type="Class"):
    """Person (age 0..130, score from 0.5, nickname) and its subclasses Guest and Staff."""
    model = _people(minValue=0, maxValue=130)
    elements = model["elements"]
    elements["c-person"]["type"] = person_type
    elements["a-score"]["minValue"] = 0.5
    for cid, name in (("c-guest", "Guest"), ("c-staff", "Staff")):
        elements[cid] = {"id": cid, "name": name, "type": "Class", "owner": None}
        model["relationships"][f"g-{cid}"] = {
            "id": f"g-{cid}", "type": "ClassInheritance",
            "source": {"element": cid}, "target": {"element": "c-person"}}
    return model


def _range_of(attribute):
    return {k: attribute[k] for k in ("minValue", "maxValue") if attribute.get(k) is not None}


class TestRefactoringsKeepTheRange:
    def test_extract_class_moves_the_range_with_the_attribute(self, handler):
        result = _modify(handler, [{
            "action": "extract_class",
            "target": {"className": "Person", "attributeName": "age, score, nickname"},
            "changes": {"className": "Profile"},
        }], _people(minValue=0, maxValue=130), "extract age, score and nickname into Profile")
        [added] = [m for m in _ops(result) if m["action"] == "add_class"]
        assert {a["name"]: _range_of(a) for a in added["changes"]["attributes"]} == {
            "age": {"minValue": 0, "maxValue": 130}, "score": {}, "nickname": {}}

    def test_merge_classes_moves_the_range_with_the_attribute(self, handler):
        model = _ranged()
        result = _modify(handler, [{
            "action": "merge_classes", "target": {"className": "Person"}, "changes": {"name": "Guest"},
        }], model, "merge Person into Guest")
        added = {m["changes"]["name"]: _range_of(m["changes"])
                 for m in _ops(result) if m["action"] == "add_attribute"}
        assert added == {"age": {"minValue": 0, "maxValue": 130}, "nickname": {}, "score": {"minValue": 0.5}}

    def test_a_pushed_down_attribute_keeps_its_range(self, handler):
        result = _modify(
            handler, [{"action": "remove_element", "target": {"className": "Guest", "attributeName": "age"}}],
            _ranged("AbstractClass"), "Guests no longer have an age. Remove the age attribute from Guest.")
        ops = _ops(result)
        assert [(m["action"], m["target"]["className"]) for m in ops] == [
            ("remove_element", "Person"), ("add_attribute", "Staff")]
        assert ops[1]["changes"]["type"] == "int"
        assert _range_of(ops[1]["changes"]) == {"minValue": 0, "maxValue": 130}
