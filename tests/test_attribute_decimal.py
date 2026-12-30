"""Optional precision and scale (``precision`` / ``scale``) of float attributes.

BESSER's B-UML ``Property`` carries a (precision, scale) pair on float attributes only:
the precision is a whole number of at least 1, the scale a whole number from 0 to the
precision, a scale needs a precision, and a precision alone means scale 0. The agent
reads the pair in the model it is shown and sets it instead of writing a digit limit as
an OCL invariant: the schemas, the compact encoding (``price: float(10,2)``), the model
description, the class metadata, the prompts and the handler's guard are pinned here.
"""

import logging

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from execution.model_operations import _elements_from_result
from prompts import class_diagram as class_prompts
from schemas import AttributeSpec, ClassModificationChanges, ClassModificationResponse
from schemas.class_diagram import clean_decimal, is_float_type, split_decimal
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
    def test_the_pair_is_optional(self):
        spec = AttributeSpec(name="price", type="float")
        assert (spec.precision, spec.scale) == (None, None)
        changes = ClassModificationChanges.model_validate({"name": "price"})
        assert (changes.precision, changes.scale) == (None, None)

    @pytest.mark.parametrize("type_name", ["float", "Float", "double"])
    def test_a_float_attribute_keeps_its_pair(self, type_name):
        spec = AttributeSpec(name="price", type=type_name, precision=10, scale=2)
        assert (spec.precision, spec.scale) == (10, 2)

    def test_a_precision_alone_is_kept(self):
        spec = AttributeSpec(name="price", type="float", precision=10)
        assert (spec.precision, spec.scale) == (10, None)

    @pytest.mark.parametrize("type_name", ["int", "str", "bool", "Date", "Customer", None])
    def test_a_pair_on_another_type_is_dropped(self, type_name):
        spec = AttributeSpec(name="x", type=type_name, precision=10, scale=2)
        assert (spec.precision, spec.scale) == (None, None)

    @pytest.mark.parametrize("precision, scale, kept", [
        (0, None, (None, None)),
        (-3, 1, (None, None)),
        (5, 6, (5, None)),
        (5, -1, (5, None)),
        (None, 2, (None, None)),
        (5, 0, (5, 0)),
        (5, 5, (5, 5)),
    ])
    def test_a_pair_that_does_not_fit_is_dropped(self, precision, scale, kept):
        spec = AttributeSpec(name="price", type="float", precision=precision, scale=scale)
        assert (spec.precision, spec.scale) == kept

    def test_modify_attribute_keeps_the_pair_it_sets(self):
        changes = ClassModificationChanges.model_validate({"precision": 10, "scale": 2})
        assert (changes.precision, changes.scale) == (10, 2)

    def test_a_change_to_a_non_float_type_carries_no_pair(self):
        changes = ClassModificationChanges.model_validate({"type": "int", "precision": 10, "scale": 2})
        assert (changes.precision, changes.scale) == (None, None)

    def test_zero_in_a_change_removes_the_pair(self):
        assert ClassModificationChanges.model_validate({"precision": 0}).precision == 0

    # The prompt shows the pair inside the type ('price: float(10,2)'), so an answer can too.
    @pytest.mark.parametrize("schema", [AttributeSpec, ClassModificationChanges])
    @pytest.mark.parametrize("answer, type_name, pair", [
        ({"type": "float(10,2)"}, "float", (10, 2)),
        ({"type": "float ( 10 , 2 )"}, "float", (10, 2)),
        ({"type": "float(10)"}, "float", (10, None)),
        ({"type": "Float(8,3)"}, "Float", (8, 3)),
        ({"type": "float(10,2)", "precision": 12}, "float", (12, 2)),
        ({"type": "int(5)"}, "int(5)", (None, None)),
    ])
    def test_a_pair_written_in_the_type_is_split_off(self, schema, answer, type_name, pair):
        spec = schema.model_validate({"name": "price", **answer})
        assert (spec.type, spec.precision, spec.scale) == (type_name, *pair)

    def test_the_schema_offers_nullable_integers(self):
        properties = AttributeSpec.model_json_schema()["properties"]
        for key in ("precision", "scale"):
            assert {"type": "integer"} in properties[key]["anyOf"]
            assert {"type": "null"} in properties[key]["anyOf"]

    def test_helpers(self):
        assert is_float_type("float") and is_float_type(" Float ") and not is_float_type("int")
        assert not is_float_type(None)
        assert clean_decimal("float", 10, 2) == (10, 2)
        assert clean_decimal("float", 10, None) == (10, None)
        assert clean_decimal("float", None, None) == (None, None)
        assert clean_decimal("int", 10, 2) == (None, None)
        assert clean_decimal("float", True, None) == (None, None)
        assert clean_decimal("float", 2.5, None) == (None, None)
        assert clean_decimal("float", "10", None) == (None, None)
        assert split_decimal("float(10,2)") == ("float", 10, 2)
        assert split_decimal("float(10)") == ("float", 10, None)
        assert split_decimal("str(10)") == ("str(10)", None, None)
        assert split_decimal(None) == (None, None, None)

    def test_a_dropped_pair_is_logged(self, caplog):
        with caplog.at_level(logging.WARNING):
            AttributeSpec(name="age", type="int", precision=5)
        assert any("[Decimal]" in r.getMessage() for r in caplog.records)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            AttributeSpec(name="price", type="float", precision=5, scale=2)
            AttributeSpec(name="price", type="float")
        assert not caplog.records


# ---------------------------------------------------------------------------
# Compact encoding
# ---------------------------------------------------------------------------

class TestCompactEncoding:
    @pytest.mark.parametrize("raw, name, pair", [
        ("price: float(10,2)", "price", (10, 2)),
        ("+ price: float(10,2)", "price", (10, 2)),
        ("price : float ( 10 , 2 )", "price", (10, 2)),
        ("price: float(10)", "price", (10, None)),
        ("price: float(10,2)?", "price", (10, 2)),
        ("price: float(10,2) = 9.5", "price", (10, 2)),
        ("price: float(10,2) [0..]", "price", (10, 2)),
    ])
    def test_the_pair_is_read(self, raw, name, pair):
        attribute = _parse_attribute(raw, False)
        assert attribute.name == name
        assert attribute.type == "float"
        assert (attribute.precision, attribute.scale) == pair

    def test_the_pair_goes_with_the_other_decorations(self):
        attribute = _parse_attribute("-price: float(10,2) = 9.5?", False)
        assert (attribute.visibility, attribute.type) == ("private", "float")
        assert (attribute.precision, attribute.scale) == (10, 2)
        assert attribute.defaultValue == "9.5" and attribute.isOptional

    def test_a_plain_attribute_has_no_pair(self):
        attribute = _parse_attribute("price: float", False)
        assert (attribute.precision, attribute.scale) == (None, None)

    def test_a_pair_on_another_type_is_not_read(self):
        attribute = _parse_attribute("age: int(5,2)", False)
        assert (attribute.precision, attribute.scale) == (None, None)
        assert attribute.type == "int(5,2)"

    def test_the_rules_describe_the_pair(self):
        assert "'price: float(10,2)'" in COMPACT_ENCODING_RULES

    def test_the_pair_survives_the_expansion_to_the_canonical_spec(self):
        compact = CompactSystemClassSpec(
            name="Shop",
            classes=[CompactClassSpec(n="Item", a=["price: float(10,2)", "weight: float(6)", "note: str"], m=[], k="")],
            rels=[], ocl=[])
        attributes = expand_compact_spec(compact).model_dump()["classes"][0]["attributes"]
        assert [(a["precision"], a["scale"]) for a in attributes] == [(10, 2), (6, None), (None, None)]


# ---------------------------------------------------------------------------
# What the model description and the class metadata show
# ---------------------------------------------------------------------------

def _model(**attribute):
    return {
        "elements": {
            "c1": {"id": "c1", "name": "Product", "type": "Class", "owner": None},
            "a1": {"id": "a1", "name": "price", "type": "ClassAttribute", "owner": "c1",
                   "attributeType": "float", **attribute},
            "a2": {"id": "a2", "name": "stock", "type": "ClassAttribute", "owner": "c1",
                   "attributeType": "int"},
        },
        "relationships": {},
    }


def _summary(model):
    return "\n".join(_summarize_class_diagram(model))


class TestModelDescription:
    @pytest.mark.parametrize("attribute, shown", [
        ({"precision": 10, "scale": 2}, "price: float(10,2)"),
        ({"precision": 10, "scale": 0}, "price: float(10,0)"),
        ({"precision": 10}, "price: float(10)"),
        ({}, "price: float"),
    ])
    def test_the_attribute_line_shows_the_pair(self, attribute, shown):
        summary = _summary(_model(**attribute))
        assert shown in summary
        assert "stock: int" in summary

    def test_no_pair_shows_on_another_type_or_a_bad_value(self):
        assert attribute_type_text({"precision": 5}, "int") == "int"
        assert attribute_type_text({"precision": 0}, "float") == "float"
        assert attribute_type_text({"precision": True}, "float") == "float"
        assert attribute_type_text({"precision": "5"}, "float") == "float"
        assert attribute_type_text({"scale": 2}, "float") == "float"
        assert attribute_type_text({"precision": 5, "scale": 9}, "float") == "float(5)"
        assert attribute_type_text({"precision": 5, "scale": 2}, "float") == "float(5,2)"

    def test_the_parser_reads_back_what_the_description_prints(self):
        printed = attribute_type_text({"precision": 10, "scale": 2}, "float")
        attribute = _parse_attribute(f"price: {printed}", False)
        assert (attribute.precision, attribute.scale) == (10, 2)


class TestClassMetadata:
    def test_an_extracted_attribute_carries_its_pair(self):
        classes = extract_class_metadata(_model(precision=10, scale=2))
        attrs = {a["name"]: a for c in classes for a in c["attributes"]}
        assert (attrs["price"]["precision"], attrs["price"]["scale"]) == (10, 2)
        assert "precision" not in attrs["stock"] and "scale" not in attrs["stock"]

    def test_an_attribute_without_a_pair_has_no_key(self):
        classes = extract_class_metadata(_model())
        assert all("precision" not in a and "scale" not in a for c in classes for a in c["attributes"])

    def test_a_stored_pair_that_is_not_usable_is_dropped(self):
        for bad in (0, -1, "many", True):
            classes = extract_class_metadata(_model(precision=bad, scale=1))
            attrs = {a["name"]: a for c in classes for a in c["attributes"]}
            assert "precision" not in attrs["price"] and "scale" not in attrs["price"]

    def test_a_generated_class_becomes_elements_with_its_pairs(self):
        elements = _elements_from_result({"systemSpec": {"classes": [{"className": "Item", "attributes": [
            {"name": "price", "type": "float", "precision": 10, "scale": 2},
            {"name": "qty", "type": "int", "precision": 10, "scale": 2},
            {"name": "note", "type": "str"},
        ]}]}})
        pairs = {e["name"]: (e.get("precision"), e.get("scale"))
                 for e in elements.values() if e["type"] == "ClassAttribute"}
        assert pairs == {"price": (10, 2), "qty": (None, None), "note": (None, None)}

    def test_a_class_the_agent_adds_carries_its_pairs(self):
        added = added_class_metadata([{
            "action": "add_class",
            "target": {"className": "Item"},
            "changes": {"className": "Item", "attributes": [
                {"name": "price", "type": "float", "precision": 10, "scale": 2},
                {"name": "note", "type": "str"},
            ]},
        }])
        attrs = {a["name"]: a for c in added for a in c["attributes"]}
        assert (attrs["price"]["precision"], attrs["price"]["scale"]) == (10, 2)
        assert "precision" not in attrs["note"] and "scale" not in attrs["note"]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_stated_digits_are_a_pair_not_ocl(self):
        rules = class_prompts.CLASS_KEY_RULES_BLOCK
        assert "PRECISION AND SCALE" in rules and "changes.precision" in rules and "NOT AN OCL INVARIANT" in rules

    def test_the_generation_prompt_names_the_compact_form(self):
        assert "'price: float(10,2)'" in class_prompts.DECIMAL_RULE_GENERATION
        assert class_prompts.DECIMAL_RULE_GENERATION in class_prompts.SYSTEM_GENERATION_PROMPT

    def test_the_modify_prompt_shows_the_edit(self):
        prompt = class_prompts.MODIFY_SYSTEM_PROMPT_CLASS
        assert "changes.precision=10, changes.scale=2" in prompt
        assert "changes.precision=0" in prompt


# ---------------------------------------------------------------------------
# The handler's guard
# ---------------------------------------------------------------------------

@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


def _products(**price):
    elements = {
        "c-product": {"id": "c-product", "name": "Product", "type": "Class", "owner": None},
        "a-price": {"id": "a-price", "name": "price", "type": "ClassAttribute", "owner": "c-product",
                    "attributeType": "float", **price},
        "a-stock": {"id": "a-stock", "name": "stock", "type": "ClassAttribute", "owner": "c-product",
                    "attributeType": "int"},
        "a-label": {"id": "a-label", "name": "label", "type": "ClassAttribute", "owner": "c-product",
                    "attributeType": "str"},
    }
    return {"elements": elements, "relationships": {}}


def _modify(handler, ops, model, request="the price has up to 10 digits, 2 after the point"):
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def _op(action, attribute, **changes):
    return {"action": action, "target": {"className": "Product", "attributeName": attribute}, "changes": changes}


def _ops(result):
    mods = result.get("modifications")
    return mods if isinstance(mods, list) else ([result["modification"]] if result.get("modification") else [])


def _changes(result):
    return [(m["target"].get("attributeName"), {k: v for k, v in (m.get("changes") or {}).items() if v is not None})
            for m in _ops(result)]


class TestHandlerGuard:
    def test_a_pair_on_a_float_attribute_is_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=10, scale=2)], _products())
        assert result["action"] == "modify_model"
        assert _changes(result) == [("price", {"precision": 10, "scale": 2})]

    def test_a_precision_alone_is_applied(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=10)], _products())
        assert _changes(result) == [("price", {"precision": 10})]

    def test_a_pair_on_an_int_attribute_is_not_set_and_the_reply_says_so(self, handler):
        result = _modify(handler, [_op("modify_attribute", "stock", precision=5, scale=2)], _products())
        assert _ops(result) == []
        assert "only float attributes have a precision and scale" in result["message"]

    def test_a_pair_with_a_change_to_a_non_float_type_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", type="str", precision=5)], _products())
        assert _changes(result) == [("price", {"type": "str"})]

    def test_the_other_changes_of_the_op_stay_when_the_pair_is_refused(self, handler):
        result = _modify(
            handler, [_op("modify_attribute", "stock", precision=5, isOptional=True)], _products())
        assert _changes(result) == [("stock", {"isOptional": True})]
        assert "only float attributes have a precision and scale" in result["message"]

    def test_a_scale_without_a_precision_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", scale=2, isOptional=True)], _products())
        assert _changes(result) == [("price", {"isOptional": True})]
        assert "needs a precision" in result["message"]

    def test_a_scale_uses_the_stored_precision(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", scale=2)], _products(precision=10))
        assert _changes(result) == [("price", {"scale": 2})]

    def test_a_scale_above_the_stored_precision_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", scale=12, isOptional=True)],
                         _products(precision=10))
        assert _changes(result) == [("price", {"isOptional": True})]
        assert "from 0 to the precision" in result["message"]

    def test_a_scale_above_the_precision_of_the_op_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=4, scale=6, isOptional=True)],
                         _products())
        assert _changes(result) == [("price", {"isOptional": True})]
        assert "from 0 to the precision" in result["message"]

    def test_a_precision_below_the_stored_scale_is_not_set(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=1, isOptional=True)],
                         _products(precision=10, scale=4))
        assert _changes(result) == [("price", {"isOptional": True})]
        assert "would be above it" in result["message"]

    def test_zero_removes_the_pair_and_the_reply_says_so(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=0)], _products(precision=10, scale=2))
        assert _changes(result) == [("price", {"precision": 0})]
        assert "The precision and scale of **price** in **Product** were removed." in result["message"]

    def test_zero_without_a_pair_to_remove_changes_nothing(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=0)], _products())
        assert _ops(result) == []
        assert "nothing changed" in result["message"] and "removed" not in result["message"]

    def test_the_valid_ops_of_a_batch_stay(self, handler):
        result = _modify(handler, [
            _op("modify_attribute", "stock", precision=5),
            _op("modify_attribute", "price", precision=10, scale=2),
        ], _products())
        assert _changes(result) == [("price", {"precision": 10, "scale": 2})]

    def test_the_same_pair_again_changes_nothing(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=10, scale=2)],
                         _products(precision=10, scale=2))
        assert _ops(result) == []
        assert "already has those values" in result["message"]

    def test_a_different_pair_is_a_change(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=12, scale=4)],
                         _products(precision=10, scale=2))
        assert _changes(result) == [("price", {"precision": 12, "scale": 4})]

    def test_a_new_attribute_keeps_its_pair(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Product"},
            "changes": {"name": "cost", "type": "float", "precision": 12, "scale": 4},
        }], _products())
        assert _changes(result)[0][1] == {"name": "cost", "type": "float", "precision": 12, "scale": 4}

    def test_a_pair_written_in_the_type_reaches_the_editor_as_a_pair(self, handler):
        """The editor got the type 'float(10,2)', and the backend refused the diagram."""
        result = _modify(handler, [
            _op("modify_attribute", "price", type="float(10,2)"),
            {"action": "add_attribute", "target": {"className": "Product"},
             "changes": {"name": "cost", "type": "float(8,3)"}},
            {"action": "add_class", "target": {"className": "Invoice"},
             "changes": {"className": "Invoice", "attributes": [{"name": "amount", "type": "float(12,4)"}]}},
        ], _products())
        modified, added, invoice = (changes for _, changes in _changes(result))
        assert (modified["precision"], modified["scale"]) == (10, 2) and modified.get("type", "float") == "float"
        assert (added["type"], added["precision"], added["scale"]) == ("float", 8, 3)
        amount = next(a for a in invoice["attributes"] if a["name"] == "amount")
        assert (amount["type"], amount["precision"], amount["scale"]) == ("float", 12, 4)

    def test_a_new_int_attribute_loses_its_pair(self, handler):
        result = _modify(handler, [{
            "action": "add_attribute", "target": {"className": "Product"},
            "changes": {"name": "count", "type": "int", "precision": 5, "scale": 2},
        }], _products())
        # The schema already drops a pair that comes with a non-float type.
        assert _changes(result)[0][1] == {"name": "count", "type": "int"}


# ---------------------------------------------------------------------------
# Refactorings that move an attribute
# ---------------------------------------------------------------------------

class TestRefactoringsKeepThePair:
    def test_extract_class_moves_the_pair_with_the_attribute(self, handler):
        result = _modify(handler, [{
            "action": "extract_class",
            "target": {"className": "Product", "attributeName": "price, stock"},
            "changes": {"className": "Pricing"},
        }], _products(precision=10, scale=2), "extract price and stock into Pricing")
        [added] = [m for m in _ops(result) if m["action"] == "add_class"]
        assert {a["name"]: (a.get("precision"), a.get("scale")) for a in added["changes"]["attributes"]} == {
            "price": (10, 2), "stock": (None, None)}
