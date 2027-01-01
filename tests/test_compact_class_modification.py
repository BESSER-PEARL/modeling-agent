"""Compact class edits: the encoding matches the canonical schema, expands to it, and is smaller."""

import json
from typing import get_args

import pytest
from openai.lib._pydantic import to_strict_json_schema

from schemas import ClassModificationResponse
from schemas.class_diagram import ClassModification, ClassModificationChanges, ClassModificationTarget
from prompts.class_diagram import COMPACT_EDIT_ENCODING_RULES
from schemas.compact_class_modification import (
    CompactChangeField,
    CompactClassModification,
    CompactClassModificationResponse,
    CompactTargetField,
    expand_compact_modifications,
)
from utilities.model_context import attribute_marks


def op(action, target=None, changes=None, attributes=(), methods=()):
    """One compact edit; target and changes are given as {field: value}."""
    return {
        "action": action,
        "target": [{"field": f, "value": v} for f, v in (target or {}).items()],
        "changes": [{"field": f, "value": v} for f, v in (changes or {}).items()],
        "attributes": list(attributes),
        "methods": list(methods),
    }


def expand(*ops):
    return expand_compact_modifications(CompactClassModificationResponse(modifications=list(ops)))


def changes_of(compact_op):
    response, problems = expand(compact_op)
    assert problems == []
    return response.modifications[0].changes


def size(value):
    """Characters of *value* as it is sent. Measured in tokens (o200k_base) the saving is the
    same or larger: 218 -> 79 for one added attribute, 3,943 -> 884 for the schema. Characters
    need no tokenizer file, so the test runs without network."""
    return len(value if isinstance(value, str) else json.dumps(value))


def literals(model, field):
    return list(get_args(model.model_fields[field].annotation))


def test_actions_equal_the_canonical_ones():
    assert literals(CompactClassModification, "action") == literals(ClassModification, "action")


def test_target_fields_equal_the_canonical_ones():
    assert literals(CompactTargetField, "field") == list(ClassModificationTarget.model_fields)


def test_change_fields_equal_the_canonical_scalar_ones():
    lists = {"attributes", "methods", "parameters"}
    assert literals(CompactChangeField, "field") == [f for f in ClassModificationChanges.model_fields if f not in lists]


OCL = "context Order inv positive: self.total >= 0 and self.lines->forAll(l | l.price = l.unit * l.count)"
CODE = "    def total(self):\n        rate = {'a': 1}\n        return rate['a']\n"

ROUND_TRIPS = {
    "add_class": (
        op("add_class", changes={"className": "Order", "isAbstract": "false"},
           attributes=["code: str!", "age: int [18..]", "name: str(50)", "/total: float", "note: str?",
                       "- secret: str", "status: OrderStatus = PENDING"],
           methods=["# pay(amount: float, on: date) -> bool", "close()"]),
        {"action": "add_class", "target": {}, "changes": {
            "className": "Order", "isAbstract": False,
            "attributes": [
                {"name": "code", "type": "str", "isExternalId": True},
                {"name": "age", "type": "int", "minValue": 18},
                {"name": "name", "type": "str", "maxLength": 50},
                {"name": "total", "type": "float", "isDerived": True},
                {"name": "note", "type": "str", "isOptional": True},
                {"name": "secret", "type": "str", "visibility": "private"},
                {"name": "status", "type": "OrderStatus", "defaultValue": "PENDING"},
            ],
            "methods": [
                {"name": "pay", "returnType": "bool", "visibility": "protected",
                 "parameters": [{"name": "amount", "type": "float"}, {"name": "on", "type": "date"}]},
                {"name": "close", "returnType": "void"},
            ]}},
    ),
    "add_class_enumeration": (
        op("add_class", changes={"className": "Status", "isEnumeration": "True"}, attributes=["OPEN", "CLOSED: str"]),
        {"action": "add_class", "target": {}, "changes": {
            "className": "Status", "isEnumeration": True, "attributes": [{"name": "OPEN"}, {"name": "CLOSED"}]}},
    ),
    "add_enum": (
        op("add_enum", {"className": "Order", "attributeName": "status"}, {"className": "Status"},
           attributes=["OPEN", "CLOSED: str"]),
        {"action": "add_enum", "target": {"className": "Order", "attributeName": "status"},
         "changes": {"className": "Status", "attributes": [{"name": "OPEN"}, {"name": "CLOSED"}]}},
    ),
    "modify_class": (
        op("modify_class", {"className": "Order"}, {"name": "Purchase", "isAbstract": "true"}),
        {"action": "modify_class", "target": {"className": "Order"},
         "changes": {"name": "Purchase", "isAbstract": True}},
    ),
    "add_attribute_range": (
        op("add_attribute", {"className": "User"},
           {"name": "score", "type": "float", "minValue": "-0.5", "maxValue": "10", "isOptional": "TRUE",
            "isDerived": "false", "isExternalId": "true", "isId": "true", "visibility": "private",
            "defaultValue": "1.5"}),
        {"action": "add_attribute", "target": {"className": "User"}, "changes": {
            "name": "score", "type": "float", "minValue": -0.5, "maxValue": 10, "isOptional": True,
            "isDerived": False, "isExternalId": True, "isId": True, "visibility": "private",
            "defaultValue": "1.5"}},
    ),
    "add_attribute_length": (
        op("add_attribute", {"className": "User"}, {"name": "email", "type": "str", "maxLength": "50"}),
        {"action": "add_attribute", "target": {"className": "User"},
         "changes": {"name": "email", "type": "str", "maxLength": 50}},
    ),
    "modify_attribute_rename": (
        op("modify_attribute", {"className": "User", "attributeName": "mail"}, {"name": "email"}),
        {"action": "modify_attribute", "target": {"className": "User", "attributeName": "mail"},
         "changes": {"name": "email"}},
    ),
    "modify_attribute_clear_default": (
        op("modify_attribute", {"className": "User", "attributeName": "role"}, {"defaultValue": ""}),
        {"action": "modify_attribute", "target": {"className": "User", "attributeName": "role"},
         "changes": {"defaultValue": ""}},
    ),
    "modify_attribute_remove_length": (
        op("modify_attribute", {"className": "User", "attributeName": "email"}, {"maxLength": "0"}),
        {"action": "modify_attribute", "target": {"className": "User", "attributeName": "email"},
         "changes": {"maxLength": 0}},
    ),
    "modify_attribute_nothing_set": (
        op("modify_attribute", {"className": "User", "attributeName": "email"}),
        {"action": "modify_attribute", "target": {"className": "User", "attributeName": "email"}, "changes": {}},
    ),
    "add_method": (
        op("add_method", {"className": "Order"}, {"name": "total", "returnType": "float", "code": CODE,
                                                  "implementationType": "code"},
           methods=["total(rate: float, on: date) -> float"]),
        {"action": "add_method", "target": {"className": "Order"}, "changes": {
            "name": "total", "returnType": "float", "code": CODE, "implementationType": "code",
            "parameters": [{"name": "rate", "type": "float"}, {"name": "on", "type": "date"}]}},
    ),
    "add_method_string_only": (
        op("add_method", {"className": "Order"}, methods=["- total(rate: float) -> float"]),
        {"action": "add_method", "target": {"className": "Order"}, "changes": {
            "name": "total", "returnType": "float", "visibility": "private",
            "parameters": [{"name": "rate", "type": "float"}]}},
    ),
    "modify_method_parameters": (
        op("modify_method", {"className": "Order", "methodName": "total"}, methods=["total(rate: int)"]),
        {"action": "modify_method", "target": {"className": "Order", "methodName": "total"},
         "changes": {"parameters": [{"name": "rate", "type": "int"}]}},
    ),
    "modify_method_clear_parameters": (
        op("modify_method", {"className": "Order", "methodName": "total"}, methods=["total()"]),
        {"action": "modify_method", "target": {"className": "Order", "methodName": "total"},
         "changes": {"parameters": []}},
    ),
    "modify_method_keeps_parameters": (
        op("modify_method", {"className": "Order", "methodName": "total"}, {"name": "sum", "returnType": "int"}),
        {"action": "modify_method", "target": {"className": "Order", "methodName": "total"},
         "changes": {"name": "sum", "returnType": "int"}},
    ),
    "add_relationship": (
        op("add_relationship", {"sourceClass": "Order", "targetClass": "User"},
           {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1",
            "name": "places", "roleName": "customer"}),
        {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "User"}, "changes": {
            "relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1",
            "name": "places", "roleName": "customer"}},
    ),
    "modify_relationship": (
        op("modify_relationship", {"sourceClass": "Order", "targetClass": "User", "relationshipName": "places"},
           {"targetMultiplicity": "1..*"}),
        {"action": "modify_relationship",
         "target": {"sourceClass": "Order", "targetClass": "User", "relationshipName": "places"},
         "changes": {"targetMultiplicity": "1..*"}},
    ),
    "remove_class": (
        op("remove_element", {"className": "Order"}),
        {"action": "remove_element", "target": {"className": "Order"}},
    ),
    "remove_attribute": (
        op("remove_element", {"className": "Order", "attributeName": "note"}),
        {"action": "remove_element", "target": {"className": "Order", "attributeName": "note"}},
    ),
    "remove_relationship": (
        op("remove_element", {"sourceClass": "Order", "targetClass": "User"}),
        {"action": "remove_element", "target": {"sourceClass": "Order", "targetClass": "User"}},
    ),
    "remove_all_relationships": (
        op("remove_element", {"sourceClass": "Order", "targetClass": "User", "removeAll": "true"}),
        {"action": "remove_element", "target": {"sourceClass": "Order", "targetClass": "User", "removeAll": True}},
    ),
    "remove_constraint": (
        op("remove_element", {"className": "Order", "constraintName": "positive"}),
        {"action": "remove_element", "target": {"className": "Order", "constraintName": "positive"}},
    ),
    "add_ocl_constraint": (
        op("add_ocl_constraint", {"className": "Order"}, {"constraint": OCL, "text": "Rule: total = sum of lines"}),
        {"action": "add_ocl_constraint", "target": {"className": "Order"},
         "changes": {"constraint": OCL, "text": "Rule: total = sum of lines"}},
    ),
    "extract_class": (
        op("extract_class", {"className": "User"}, {"className": "Address"}, attributes=["street", "city"]),
        {"action": "extract_class", "target": {"className": "User"},
         "changes": {"className": "Address", "attributes": [{"name": "street"}, {"name": "city"}]}},
    ),
    "split_class": (
        op("split_class", {"className": "User"}, {"className": "Admin", "relationshipType": "Inheritance"},
           attributes=["level"]),
        {"action": "split_class", "target": {"className": "User"}, "changes": {
            "className": "Admin", "relationshipType": "Inheritance", "attributes": [{"name": "level"}]}},
    ),
    "merge_classes": (
        op("merge_classes", {"className": "Client"}, {"name": "Customer"}),
        {"action": "merge_classes", "target": {"className": "Client"}, "changes": {"name": "Customer"}},
    ),
    "promote_attribute": (
        op("promote_attribute", {"className": "User", "attributeName": "address"}, {"className": "Address"},
           attributes=["street: str", "zip: str(10)"]),
        {"action": "promote_attribute", "target": {"className": "User", "attributeName": "address"}, "changes": {
            "className": "Address",
            "attributes": [{"name": "street", "type": "str"}, {"name": "zip", "type": "str", "maxLength": 10}]}},
    ),
}


@pytest.mark.parametrize("compact, canonical", ROUND_TRIPS.values(), ids=ROUND_TRIPS)
def test_expands_to_the_canonical_edit(compact, canonical):
    response, problems = expand(compact)
    assert problems == []
    assert response.model_dump() == ClassModificationResponse(modifications=[canonical]).model_dump()


def test_the_round_trips_cover_every_action():
    assert {canonical["action"] for _, canonical in ROUND_TRIPS.values()} == set(literals(ClassModification, "action"))


GOOD = op("modify_attribute", {"className": "User", "attributeName": "mail"}, {"name": "email"})


@pytest.mark.parametrize("bad, named", [
    (op("add_attribute", {"className": "User"}, {"name": "age", "type": "int", "minValue": "abc"}),
     ["add_attribute", "User", "age", "minValue", "abc"]),
    (op("modify_attribute", {"className": "User", "attributeName": "age"}, {"isId": "maybe"}),
     ["modify_attribute", "User", "age", "isId", "maybe"]),
    (op("add_relationship", {"sourceClass": "A", "targetClass": "B"}, {"relationshipType": "Friendship"}),
     ["add_relationship", "A", "B", "relationshipType", "Friendship"]),
    (op("remove_element", {"className": "User", "removeAll": "some"}), ["remove_element", "User", "removeAll", "some"]),
    (op("modify_class", {"className": "User"}, {"name": "A" * 31}), ["modify_class", "User", "longer than 30"]),
    (op("add_attribute", {"className": "User"}, attributes=["age: int"]), ["add_attribute", "User", "attributes"]),
    (op("add_method", {"className": "User"}, methods=["a()", "b()"]), ["add_method", "User", "methods"]),
    (op("modify_method", {"className": "User", "methodName": "pay"}, methods=["rate: float"]),
     ["modify_method", "pay", "methods"]),
])
def test_a_bad_edit_is_left_out_and_named(bad, named):
    response, problems = expand(GOOD, bad, GOOD)
    assert [m.changes.name for m in response.modifications] == ["email", "email"]
    assert len(problems) == 1
    assert problems[0].startswith("Modification 2 (") and problems[0].endswith(".") and "\n" not in problems[0]
    assert [word for word in named if word not in problems[0]] == []


def test_no_edit_left():
    bad = op("add_attribute", {"className": "User"}, {"name": "age", "minValue": "abc"})
    response, problems = expand(bad, bad)
    assert response is None
    assert len(problems) == 2


def test_null_or_empty_leaves_a_field_as_it_is():
    changes = changes_of(op(
        "modify_attribute", {"className": "User", "attributeName": "age"},
        {"name": "null", "type": "", "minValue": "null", "isId": "", "defaultValue": "null", "maxValue": "9"}))
    assert changes.model_dump(exclude_none=True) == {"maxValue": 9}


def test_the_last_value_of_a_field_wins():
    edit = op("modify_attribute", {"className": "User", "attributeName": "age"})
    edit["changes"] = [{"field": "minValue", "value": v} for v in ("abc", "1", "18")]
    assert changes_of(edit).minValue == 18


TOKEN_CASES = {
    "one_attribute": ["add_attribute_length"],
    "class_link_range": ["class", "add_relationship", "range"],
}
TOKEN_EDITS = {
    **ROUND_TRIPS,
    "class": (
        op("add_class", changes={"className": "Order"}, attributes=["number: str!", "date: date", "total: float"]),
        {"action": "add_class", "target": {}, "changes": {"className": "Order", "attributes": [
            {"name": "number", "type": "str", "isExternalId": True}, {"name": "date", "type": "date"},
            {"name": "total", "type": "float"}]}},
    ),
    "range": (
        op("modify_attribute", {"className": "User", "attributeName": "age"}, {"minValue": "18", "maxValue": "120"}),
        {"action": "modify_attribute", "target": {"className": "User", "attributeName": "age"},
         "changes": {"minValue": 18, "maxValue": 120}},
    ),
}


@pytest.mark.parametrize("names", TOKEN_CASES.values(), ids=TOKEN_CASES)
def test_the_compact_answer_is_at_most_40_percent(names):
    edits = [TOKEN_EDITS[name] for name in names]
    compact = CompactClassModificationResponse(modifications=[c for c, _ in edits])
    canonical = ClassModificationResponse(modifications=[c for _, c in edits])
    response, problems = expand_compact_modifications(compact)
    assert problems == [] and response.model_dump() == canonical.model_dump()
    assert size(compact.model_dump()) <= 0.4 * size(canonical.model_dump())


def test_the_strict_schema_is_accepted_and_small():
    schema = to_strict_json_schema(CompactClassModificationResponse)
    edit = schema["$defs"]["CompactClassModification"]
    assert edit["required"] == ["action", "target", "changes", "attributes", "methods"]
    assert "default" not in json.dumps(schema).replace("defaultValue", "")
    assert size(schema) < 0.3 * size(to_strict_json_schema(ClassModificationResponse))


def test_the_full_example_of_the_rules_is_a_valid_edit():
    line = next(x for x in COMPACT_EDIT_ENCODING_RULES.splitlines() if '{"action"' in x)
    changes = changes_of(json.loads(line[line.index("{"):]))
    assert changes.model_dump(exclude_none=True) == {"name": "age", "type": "int", "minValue": 18}


def test_the_encoding_rules_are_short():
    assert size(COMPACT_EDIT_ENCODING_RULES) < 2000


@pytest.mark.parametrize("action, field, written, read", [
    ("add_relationship", "relationshipType", "composition", "Composition"),
    ("modify_attribute", "visibility", "Private", "private"),
    ("modify_method", "implementationType", "Code", "code"),
])
def test_an_allowed_word_is_read_in_any_case(action, field, written, read):
    assert getattr(changes_of(op(action, {"className": "Order"}, {field: written})), field) == read


@pytest.mark.parametrize("marks", [
    {"isId": True},
    {"isId": True, "isOptional": True, "isExternalId": True, "defaultValue": "x", "visibility": "private"},
    {"defaultValue": "/items/{id}"},
])
def test_an_attribute_is_read_as_the_summary_writes_it(marks):
    """The model copies the notation it sees; '{id}' was read as part of the type and the class refused."""
    prefix, suffix = attribute_marks(marks)
    read = changes_of(op("add_class", None, {"className": "Book"}, [f"{prefix}isbn: str{suffix}"])).attributes[0]
    assert (read.name, read.type) == ("isbn", "str")
    assert {k: getattr(read, k) for k in marks} == marks and read.isId is marks.get("isId", False)


def test_the_range_after_the_primary_key_is_kept():
    read = changes_of(op("add_class", None, {"className": "Seat"}, ["number: int {id} [1..90] = 5"])).attributes[0]
    assert (read.isId, read.type, read.minValue, read.maxValue, read.defaultValue) == (True, "int", 1, 90, "5")


def test_a_comma_inside_a_type_does_not_split_the_parameters():
    changes = changes_of(op("add_method", {"className": "Order"}, None, methods=["put(m: Dict[str, int], x: float)"]))
    assert [(p.name, p.type) for p in changes.parameters] == [("m", "Dict[str, int]"), ("x", "float")]


@pytest.mark.parametrize("params", [
    [("sep", "str = ','"), ("n", "int = 1")],
    [("msg", 'str = "it\'s, ok"'), ("s", "str = it's"), ("n", "int")],
    [("m", 'dict = {"a": 1, "b": 2}'), ("t", "tuple = (1, (2, 3))")],
])
def test_a_comma_inside_a_default_is_part_of_it(params):
    changes = changes_of(op("add_method", {"className": "Order"}, None, methods=[f"join({', '.join(f'{n}: {t}' for n, t in params)}) -> str"]))
    assert [(p.name, p.type) for p in changes.parameters] == params
