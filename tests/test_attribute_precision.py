"""``precision`` (digits in all) and ``scale`` (digits after the point) of float attributes.

Both are optional whole numbers: precision at least 1, scale from 0 to precision, no scale without a
precision, and no other type carries them. An attribute without them is sent exactly as before, so the
keys are left out, never null. ``precision: 0`` in an edit removes both.
"""

import pytest

from diagram_handlers.types import class_diagram_handler
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from execution.model_operations import _elements_from_result
from schemas import AttributeSpec, ClassModificationChanges, ClassModificationResponse, SystemClassSpec
from schemas.class_diagram import digits_problem, split_digits
from schemas.compact_class_diagram import CompactClassSpec, CompactSystemClassSpec, _parse_attribute
from schemas.compact_class_modification import CompactClassModificationResponse, expand_compact_modifications
from utilities.model_context import attribute_type_text


@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


def _model(**price):
    return {"elements": {
        "c": {"id": "c", "name": "Product", "type": "Class", "owner": None},
        "p": {"id": "p", "name": "price", "type": "ClassAttribute", "owner": "c", "attributeType": "float", **price},
        "n": {"id": "n", "name": "name", "type": "ClassAttribute", "owner": "c", "attributeType": "str"},
        "s": {"id": "s", "name": "stock", "type": "ClassAttribute", "owner": "c", "attributeType": "int"},
    }, "relationships": {}}


def _op(action, attribute, **changes):
    target = {"className": "Product"}
    if action == "modify_attribute":
        target["attributeName"] = attribute
    else:
        changes["name"] = attribute
    return {"action": action, "target": target, "changes": changes}


def _modify(handler, ops, model, request="the price has at most 10 digits, 2 of them after the point"):
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def _ops(result):
    mods = result.get("modifications")
    return mods if isinstance(mods, list) else ([result["modification"]] if result.get("modification") else [])


def _changes(result):
    return [{k: v for k, v in m["changes"].items() if v is not None} for m in _ops(result)]


def _create(handler, *attributes, kind=""):
    spec = CompactSystemClassSpec(
        name="Shop", rels=[], ocl=[], classes=[CompactClassSpec(n="Product", a=list(attributes), m=[], k=kind)])
    handler.predict_two_pass_structured = lambda *a, **k: spec
    result = handler.generate_complete_system("a product with a price")
    return result, {a["name"]: a for a in result["systemSpec"]["classes"][0]["attributes"]}


class TestTheRule:
    @pytest.mark.parametrize("type_name, precision, scale, problem", [
        ("float", None, None, None), ("str", None, None, None),
        ("float", 10, 2, None), ("Decimal", 10, None, None), ("float", 10, 0, None), ("float", 3, 3, None),
        ("str", 10, 2, "type"), ("int", 10, None, "type"), (None, 10, 2, "type"),
        ("float", None, 2, "total"), ("float", 0, None, "fit"), ("float", 2, 3, "fit"), ("float", 10, -1, "fit"),
        ("float", True, None, "fit"), ("float", "10", "2", "fit"), ("float", 10, "2", "fit"),
    ])
    def test_which_pairs_fit(self, type_name, precision, scale, problem):
        assert digits_problem(type_name, precision, scale) == problem

    @pytest.mark.parametrize("written, read", [
        ("float(10,2)", ("float", 10, 2)), ("decimal( 10 , 2 )", ("decimal", 10, 2)), ("float(10)", ("float", 10, None)),
        ("str(10,2)", ("str", 10, 2)), ("str(10)", ("str(10)", None, None)), ("int(5)", ("int(5)", None, None)),
        ("Money(10,2)", ("Money(10,2)", None, None)), ("float", ("float", None, None)), (None, (None, None, None)),
    ])
    def test_digits_written_in_the_type(self, written, read):
        assert split_digits(written) == read


class TestUnsetDigitsAreNotWritten:
    def test_an_attribute_and_a_change_without_digits_have_no_keys(self):
        for spec in (AttributeSpec(name="price", type="float"), ClassModificationChanges(name="price")):
            assert not {"precision", "scale"} & set(spec.model_dump())

    def test_set_digits_are_written(self):
        dumped = AttributeSpec(name="price", type="float", precision=10, scale=0).model_dump()
        assert (dumped["precision"], dumped["scale"]) == (10, 0)


class TestNewDiagram:
    def test_stated_digits(self, handler):
        result, attributes = _create(handler, "price: float(10,2)", "weight: float(6)")
        assert (attributes["price"]["type"], attributes["price"]["precision"], attributes["price"]["scale"]) == ("float", 10, 2)
        assert attributes["weight"]["precision"] == 6 and "scale" not in attributes["weight"]
        assert "digits" not in result["message"]

    def test_nobody_asked(self, handler):
        _, attributes = _create(handler, "price: float", "name: str(50)")
        assert all(not {"precision", "scale"} & set(a) for a in attributes.values())

    @pytest.mark.parametrize("written, told", [
        ("price: float(2,10)", "at least 1 digit in all"),
        ("price: float(39,2)", "at most 38 digits in all, 30 of them after the point"),
        ("price: float(38,31)", "at most 38 digits in all, 30 of them after the point"),
        ("price: str(10,2)", "only float attributes have a number of digits"),
        ("price: int(10,2)", "only float attributes have a number of digits"),
    ])
    def test_a_wrong_pair_is_left_out_with_a_sentence(self, handler, written, told):
        result, attributes = _create(handler, written)
        assert not {"precision", "scale"} & set(attributes["price"])
        assert "**price** in **Product**" in result["message"] and told in result["message"]

    def test_zero_of_both_in_the_long_form_is_none(self, handler, monkeypatch):
        monkeypatch.setattr(class_diagram_handler, "COMPACT_SPEC_ENABLED", False)
        spec = SystemClassSpec.model_validate({"classes": [{"className": "Product", "attributes": [
            {"name": "name", "type": "str", "precision": 0, "scale": 0},
            {"name": "price", "type": "float", "precision": 0, "scale": 0}]}]})
        handler.predict_two_pass_structured = lambda *a, **k: spec
        result = handler.generate_complete_system("a product with a name and a price")
        assert "digits" not in result["message"]
        assert all(not {"precision", "scale"} & set(a) for a in result["systemSpec"]["classes"][0]["attributes"])

    def test_with_a_range_and_a_default(self):
        for written in ("price: float(10,2) [0..] = 5", "price: float(10,2) = 5 [0..]", "price: float(10,2)! [0..]"):
            read = _parse_attribute(written, False)
            assert (read.type, read.precision, read.scale, read.minValue) == ("float", 10, 2, 0)

    def test_the_created_class_is_known_with_its_digits_in_the_same_turn(self):
        elements = _elements_from_result({"systemSpec": {"classes": [{"className": "Product", "attributes": [
            {"name": "price", "type": "float", "precision": 10, "scale": 2},
            {"name": "name", "type": "str", "precision": 10}]}]}})
        read = {e["name"]: (e.get("precision"), e.get("scale")) for e in elements.values() if e["type"] == "ClassAttribute"}
        assert read == {"price": (10, 2), "name": (None, None)}


class TestEdit:
    def test_an_existing_attribute(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=10, scale=2)], _model())
        assert _changes(result) == [{"precision": 10, "scale": 2}]
        assert "at most 10 digits, 2 of them after the point" in result["message"]

    def test_a_new_attribute_and_a_new_class(self, handler):
        model = _model()
        del model["elements"]["p"]
        result = _modify(handler, [
            _op("add_attribute", "price", type="float(10,2)"),
            {"action": "add_class", "target": {}, "changes": {"className": "Offer", "attributes": [
                {"name": "rebate", "type": "float", "precision": 5, "scale": 2}, {"name": "label", "type": "str"}]}},
        ], model)
        price, offer = _changes(result)
        assert price == {"name": "price", "type": "float", "precision": 10, "scale": 2}
        rebate, label = offer["attributes"]
        assert (rebate["precision"], rebate["scale"]) == (5, 2)
        assert not {"precision", "scale"} & set(label)

    def test_the_total_alone_means_none_after_the_point_and_the_reply_says_so(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=8)], _model())
        assert _changes(result) == [{"precision": 8}]
        assert "at most 8 digits, none of them after the point" in result["message"]

    def test_one_number_is_judged_with_the_other_the_attribute_has(self, handler):
        stored = _model(precision=10, scale=2)
        assert _changes(_modify(handler, [_op("modify_attribute", "price", scale=4)], stored)) == [{"scale": 4}]
        result = _modify(handler, [_op("modify_attribute", "price", precision=12)], stored)
        assert _changes(result) == [{"precision": 12, "scale": 2}]
        assert _ops(_modify(handler, [_op("modify_attribute", "price", scale=11)], stored)) == []
        assert _ops(_modify(handler, [_op("modify_attribute", "price", precision=1)], stored)) == []

    def test_more_digits_than_a_database_holds_are_refused_with_a_sentence(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=1000, scale=2)], _model())
        assert _ops(result) == [] and "at most 38 digits in all" in result["message"]
        assert _changes(_modify(handler, [_op("modify_attribute", "price", precision=38, scale=30)], _model())) == [
            {"precision": 38, "scale": 30}]

    def test_a_larger_number_that_is_already_there_does_not_block_the_other_one(self, handler):
        stored = _model(precision=50, scale=2)
        assert _changes(_modify(handler, [_op("modify_attribute", "price", scale=4)], stored)) == [{"scale": 4}]

    def test_remove_the_limit(self, handler):
        for asked in ({"precision": 0}, {"precision": 0, "scale": 0}):
            result = _modify(handler, [_op("modify_attribute", "price", **asked)], _model(precision=10, scale=2), "remove the limit")
            assert _changes(result) == [{"precision": 0}]
            assert "no limit on its digits" in result["message"]

    @pytest.mark.parametrize("attribute", ["price", "stock"])
    def test_nothing_to_remove(self, handler, attribute):
        result = _modify(handler, [_op("modify_attribute", attribute, precision=0)], _model(), "remove the limit")
        assert _ops(result) == [] and result["message"]

    def test_a_change_of_something_else_does_not_speak_of_the_digits(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", isOptional=True)], _model(precision=10, scale=2), "price is optional")
        assert _changes(result) == [{"isOptional": True}]

    @pytest.mark.parametrize("attribute, changes, told", [
        ("name", {"precision": 10, "scale": 2}, "is `str`: only float attributes"),
        ("stock", {"precision": 10}, "is `int`: only float attributes"),
        ("price", {"scale": 2}, "how many digits it has in all"),
        ("price", {"precision": 2, "scale": 5}, "at least 1 digit in all"),
        ("price", {"precision": -1}, "at least 1 digit in all"),
    ])
    def test_a_wrong_pair_is_refused_and_the_rest_of_the_edit_stays(self, handler, attribute, changes, told):
        refused = _modify(handler, [_op("modify_attribute", attribute, **changes)], _model())
        assert _ops(refused) == [] and told in refused["message"]
        partly = _modify(handler, [_op("modify_attribute", attribute, isOptional=True, **changes)], _model())
        assert _changes(partly) == [{"isOptional": True}] and told in partly["message"]

    @pytest.mark.parametrize("attribute, sent", [("name", []), ("price", [{"precision": 10, "scale": 2}])])
    def test_an_edit_that_names_no_class_is_judged_by_the_attribute(self, handler, attribute, sent):
        operation = _op("modify_attribute", attribute, precision=10, scale=2)
        del operation["target"]["className"]
        result = _modify(handler, [operation], _model())
        assert _changes(result) == sent
        assert sent or "is `str`: only float attributes" in result["message"]

    def test_the_digits_come_with_the_type_they_need(self, handler):
        together = _modify(handler, [_op("modify_attribute", "stock", type="Decimal", precision=10, scale=2)], _model())
        assert _changes(together) == [{"type": "float", "precision": 10, "scale": 2}]
        in_two = _modify(handler, [
            _op("modify_attribute", "stock", type="float"), _op("modify_attribute", "stock", precision=10, scale=2)], _model())
        assert _changes(in_two)[-1] == {"precision": 10, "scale": 2}

    def test_a_new_attribute_without_a_type_is_a_float(self, handler):
        result = _modify(handler, [_op("add_attribute", "rebate", precision=5, scale=2)], _model())
        assert _changes(result) == [{"name": "rebate", "type": "float", "precision": 5, "scale": 2}]

    def test_the_same_digits_again(self, handler):
        result = _modify(handler, [_op("modify_attribute", "price", precision=10, scale=2)], _model(precision=10, scale=2))
        assert _ops(result) == [] and "already has those values" in result["message"]

    def test_the_short_answer_form(self):
        expanded, problems = expand_compact_modifications(CompactClassModificationResponse.model_validate({"modifications": [{
            "action": "modify_attribute",
            "target": [{"field": "className", "value": "Product"}, {"field": "attributeName", "value": "price"}],
            "changes": [{"field": "precision", "value": "10"}, {"field": "scale", "value": "2"}]}]}))
        assert not problems
        assert (expanded.modifications[0].changes.precision, expanded.modifications[0].changes.scale) == (10, 2)


class TestAMovedAttributeKeepsItsDigits:
    def test_extract_class(self, handler):
        result = _modify(handler, [{
            "action": "extract_class", "target": {"className": "Product", "attributeName": "price"},
            "changes": {"className": "Offer"}}], _model(precision=10, scale=2), "extract price into Offer")
        [added] = [m for m in _ops(result) if m["action"] == "add_class"]
        [price] = [a for a in added["changes"]["attributes"] if a["name"] == "price"]
        assert (price["precision"], price["scale"]) == (10, 2)


def test_the_model_the_assistant_reads_shows_the_digits_as_it_writes_them():
    assert attribute_type_text({"precision": 10, "scale": 2}, "float") == "float(10,2)"
    assert attribute_type_text({"precision": 10}, "float") == "float(10)"
    for unusable in ({}, {"scale": 2}, {"precision": 2, "scale": 3}, {"precision": "10"}):
        assert attribute_type_text(unusable, "float") == "float"
    assert attribute_type_text({"precision": 10, "scale": 2}, "str") == "str"
