"""Identifier flags in ``modify_attribute`` (modeling-agent #121).

"Make the id attributes identifiers" was confirmed but never applied:
``ClassModificationChanges`` had no ``isId`` / ``isExternalId``, Pydantic
dropped the flag without an error, and the reply still said "Updated attribute
**id** in **Book**." for an op with nothing to apply.
"""

import pytest

from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from schemas import AttributeSpec, ClassModificationChanges, ClassModificationResponse


@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


def _library(**flags):
    """Book(id: int, isbn: str, subtitle: str) and Author(id: int, name: str).
    *flags* maps an attribute element id to the flags it stores."""
    elements = {
        "c-book": {"id": "c-book", "name": "Book", "type": "Class", "owner": None},
        "a-bid": {"id": "a-bid", "name": "id", "type": "ClassAttribute", "owner": "c-book",
                  "attributeType": "int"},
        "a-isbn": {"id": "a-isbn", "name": "isbn", "type": "ClassAttribute", "owner": "c-book",
                   "attributeType": "str"},
        "a-sub": {"id": "a-sub", "name": "subtitle", "type": "ClassAttribute", "owner": "c-book",
                  "attributeType": "str"},
        "c-author": {"id": "c-author", "name": "Author", "type": "Class", "owner": None},
        "a-aid": {"id": "a-aid", "name": "id", "type": "ClassAttribute", "owner": "c-author",
                  "attributeType": "int"},
        "a-name": {"id": "a-name", "name": "name", "type": "ClassAttribute", "owner": "c-author",
                   "attributeType": "str"},
    }
    for eid, values in flags.items():
        elements[eid].update(values)
    return {"elements": elements, "relationships": {}}


def _modify(handler, ops, model, request="make the id attributes identifiers"):
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def _op(cls, attr, **changes):
    return {"action": "modify_attribute", "target": {"className": cls, "attributeName": attr},
            "changes": changes}


def _ops(result):
    mods = result.get("modifications")
    return mods if isinstance(mods, list) else ([result["modification"]] if result.get("modification") else [])


def _changes(result):
    return [(m["target"]["className"], m["target"]["attributeName"],
             {k: v for k, v in (m.get("changes") or {}).items() if v is not None})
            for m in _ops(result)]


class TestSchema:
    def test_modify_attribute_keeps_the_identifier_flags(self):
        changes = ClassModificationChanges.model_validate({"isId": True, "isExternalId": False})
        assert changes.isId is True
        assert changes.isExternalId is False

    def test_flags_are_unset_unless_given(self):
        changes = ClassModificationChanges.model_validate({"name": "code"})
        assert changes.isId is None and changes.isExternalId is None

    def test_a_new_attribute_can_be_the_primary_key(self):
        assert AttributeSpec(name="id", type="int", isId=True).isId is True
        assert AttributeSpec(name="title", type="str").isId is False


class TestIdentifierIsApplied:
    def test_the_id_attributes_become_identifiers(self, handler):
        """The live request: one op per class, each kept with its flag."""
        result = _modify(handler, [_op("Book", "id", isId=True), _op("Author", "id", isId=True)],
                         _library())

        assert result["action"] == "modify_model"
        assert _changes(result) == [("Book", "id", {"isId": True}), ("Author", "id", {"isId": True})]

    def test_a_natural_key_is_set(self, handler):
        result = _modify(handler, [_op("Book", "isbn", isExternalId=True)], _library(),
                         request="books are identified by their isbn")

        assert _changes(result) == [("Book", "isbn", {"isExternalId": True})]
        assert "Updated attribute **isbn** in **Book**" in result["message"]

    def test_false_clears_the_flag(self, handler):
        result = _modify(handler, [_op("Book", "isbn", isExternalId=False)],
                         _library(**{"a-isbn": {"isExternalId": True}}),
                         request="isbn is not the identifier any more")

        assert _changes(result) == [("Book", "isbn", {"isExternalId": False})]

    def test_an_attribute_that_already_is_the_identifier_changes_nothing(self, handler):
        result = _modify(handler, [_op("Book", "id", isId=True)],
                         _library(**{"a-bid": {"isId": True}}))

        assert result["action"] == "assistant_message"
        assert "**id** in **Book** already has those values, so nothing changed." in result["message"]
        assert "Updated attribute" not in result["message"]


class TestNothingToChange:
    """The wider guard: an edit with nothing in it is reported, not confirmed."""

    def test_an_edit_with_no_change_is_not_confirmed(self, handler):
        result = _modify(handler, [_op("Book", "id")], _library())

        assert result["action"] == "assistant_message"
        assert "Updated attribute" not in result["message"]
        assert "nothing changed" in result["message"]
        assert "**id** in **Book**" in result["message"]

    def test_an_empty_edit_is_dropped_from_a_batch_and_noted(self, handler):
        result = _modify(handler, [_op("Book", "id"), _op("Book", "subtitle", isOptional=True)],
                         _library())

        assert _changes(result) == [("Book", "subtitle", {"isOptional": True})]
        reply, note = result["message"].split("\n\n")
        assert "subtitle" in reply and "**id**" not in reply
        assert "**id** in **Book**" in note and "nothing changed" in note


class TestOneIdentifierPerClass:
    """BESSER allows one is_id per class, and an identifier is never optional."""

    def test_moving_the_primary_key_clears_the_old_one(self, handler):
        result = _modify(handler, [_op("Book", "isbn", isId=True)],
                         _library(**{"a-bid": {"isId": True}}), request="make isbn the primary key")

        assert _changes(result) == [("Book", "isbn", {"isId": True}), ("Book", "id", {"isId": False})]
        assert "**id** is no longer the primary key of **Book**" in result["message"]

    def test_an_old_key_the_batch_already_clears_gets_no_second_op(self, handler):
        result = _modify(handler, [_op("Book", "id", isId=False), _op("Book", "isbn", isId=True)],
                         _library(**{"a-bid": {"isId": True}}))

        assert _changes(result) == [("Book", "id", {"isId": False}), ("Book", "isbn", {"isId": True})]
        # The reply says what the two edits do; the guard's own note about a key it cleared is absent.
        assert "is no longer the primary key of" not in result["message"]

    def test_another_class_keeps_its_primary_key(self, handler):
        result = _modify(handler, [_op("Book", "id", isId=True)],
                         _library(**{"a-aid": {"isId": True}}))

        assert _changes(result) == [("Book", "id", {"isId": True})]

    @pytest.mark.parametrize("flag", ["isId", "isExternalId"])
    def test_an_optional_attribute_made_an_identifier_becomes_required(self, handler, flag):
        result = _modify(handler, [_op("Book", "subtitle", **{flag: True})],
                         _library(**{"a-sub": {"isOptional": True}}))

        assert _changes(result) == [("Book", "subtitle", {flag: True, "isOptional": False})]
        assert "**subtitle** in **Book** is now required" in result["message"]

    def test_clearing_the_identifier_lets_it_become_optional(self, handler):
        """The same op drops the identifier mark, so optional is allowed."""
        result = _modify(handler, [_op("Book", "isbn", isExternalId=False, isOptional=True)],
                         _library(**{"a-isbn": {"isExternalId": True}}))

        assert _changes(result) == [("Book", "isbn", {"isExternalId": False, "isOptional": True})]
        assert "I kept" not in result["message"]


class TestANewAttributeKeepsTheRules:
    def _add(self, **changes):
        return {"action": "add_attribute", "target": {"className": "Book"},
                "changes": {"name": "code", "type": "str", **changes}}

    def test_a_new_primary_key_clears_the_old_one(self, handler):
        result = _modify(handler, [self._add(isId=True)], _library(**{"a-bid": {"isId": True}}),
                         request="add a code attribute as the primary key of Book")

        assert [m["action"] for m in _ops(result)] == ["add_attribute", "modify_attribute"]
        assert _changes(result)[1] == ("Book", "id", {"isId": False})
        assert "**id** is no longer the primary key of **Book**" in result["message"]

    def test_a_new_identifier_is_not_optional(self, handler):
        result = _modify(handler, [self._add(isExternalId=True, isOptional=True)], _library())

        changes = _ops(result)[0]["changes"]
        assert changes["isExternalId"] is True and not changes.get("isOptional")
        assert "**code** in **Book** is required" in result["message"]

    def test_a_plain_new_attribute_is_left_alone(self, handler):
        result = _modify(handler, [self._add(isOptional=True)], _library(**{"a-bid": {"isId": True}}))

        assert _changes(result) == [("Book", None, {"name": "code", "type": "str", "isOptional": True})]
