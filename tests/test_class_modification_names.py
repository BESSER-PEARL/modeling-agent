"""Tests for the class-diagram modification placeholder-leak fix.

Covers the bug where the LLM hallucinates a placeholder string into
``target.className`` for an ``add_class`` operation (e.g.
``RolePermissionAssociationClassNamePlaceholderHere``), and the related
"ChatbotHandlerClassNamePlaceholder" case.

Asserts:
- A placeholder-laden ``target.className`` is cleaned (nulled).
- ``add_class`` resolves the real name from ``changes.className``.
- Self-consistency: a real name in only one of target/changes is preserved.
- No surviving name contains "placeholder".
- Placeholder attribute names are dropped.
- An association-class request yields a clean linking-class name and a clear
  success message.
"""

import pytest

from schemas.class_diagram import (
    ClassModification,
    ClassModificationChanges,
    ClassModificationResponse,
    _clean_name,
    _is_placeholder,
)
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _no_placeholder_anywhere(obj) -> bool:
    """Recursively assert no string value contains 'placeholder'."""
    if isinstance(obj, str):
        return "placeholder" not in obj.lower()
    if isinstance(obj, dict):
        return all(_no_placeholder_anywhere(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_no_placeholder_anywhere(v) for v in obj)
    return True


@pytest.fixture
def handler():
    return ClassDiagramHandler(llm=None)


# ---------------------------------------------------------------------------
# _is_placeholder / _clean_name primitives
# ---------------------------------------------------------------------------

class TestPlaceholderDetection:
    @pytest.mark.parametrize("value", [
        "RolePermissionAssociationClassNamePlaceholderHere",
        "ChatbotHandlerClassNamePlaceholder",
        "PlaceholderHere",
        "ClassNameHere",
        "NameHere",
        "YourClassName",
        "NewClassName",
        "<ClassName>",
    ])
    def test_detects_placeholder(self, value):
        assert _is_placeholder(value) is True

    @pytest.mark.parametrize("value", [
        "Todo", "User", "Order", "Item", "Box", "Permission",
    ])
    def test_does_not_flag_real_class_names(self, value):
        assert _is_placeholder(value) is False

    @pytest.mark.parametrize("value", [
        "RolePermission", "User", "Order", "Payment", "Enrollment",
    ])
    def test_clean_name_keeps_real_names(self, value):
        assert _clean_name(value) == value

    @pytest.mark.parametrize("value", [None, ""])
    def test_clean_name_empty_stays_falsy(self, value):
        assert not _clean_name(value)

    def test_clean_name_nulls_placeholder(self):
        assert _clean_name("RolePermissionAssociationClassNamePlaceholderHere") is None
        assert _clean_name("ChatbotHandlerClassNamePlaceholder") is None

    def test_clean_name_strips_json_artifacts_then_keeps_real(self):
        assert _clean_name("User},") == "User"


# ---------------------------------------------------------------------------
# Schema-level add_class resolution
# ---------------------------------------------------------------------------

class TestAddClassNameResolution:
    def test_live_bug_payload_is_cleaned(self):
        """The exact observed payload: junk in target, real name in changes."""
        m = ClassModification(
            action="add_class",
            target={"className": "RolePermissionAssociationClassNamePlaceholderHere"},
            changes={
                "className": "RolePermission",
                "attributes": [
                    {"name": "roleId", "type": "String"},
                    {"name": "permissionId", "type": "String"},
                ],
            },
        )
        assert m.target.className is None
        assert m.changes.className == "RolePermission"
        assert _no_placeholder_anywhere(m.model_dump())

    def test_name_only_in_target_is_promoted(self):
        """Self-consistency: real name only in target → resolved into changes."""
        m = ClassModification(
            action="add_class",
            target={"className": "Invoice"},
            changes={"attributes": [{"name": "total", "type": "float"}]},
        )
        assert m.changes.className == "Invoice"
        assert m.target.className is None

    def test_name_only_in_changes_is_kept(self):
        m = ClassModification(
            action="add_class",
            target={},
            changes={"className": "Customer"},
        )
        assert m.changes.className == "Customer"
        assert m.target.className is None

    def test_chatbot_handler_placeholder_everywhere_is_nulled(self):
        """Long placeholder (>30 chars) in BOTH fields must not raise and must null."""
        m = ClassModification(
            action="add_class",
            target={"className": "ChatbotHandlerClassNamePlaceholder"},
            changes={"className": "ChatbotHandlerClassNamePlaceholder"},
        )
        assert m.changes.className is None
        assert m.target.className is None
        assert _no_placeholder_anywhere(m.model_dump())

    def test_placeholder_attribute_is_dropped(self):
        m = ClassModification(
            action="add_class",
            target={},
            changes={
                "className": "Foo",
                "attributes": [
                    {"name": "PlaceHolderName"},
                    {"name": "realAttr"},
                ],
            },
        )
        names = [a.name for a in m.changes.attributes]
        assert names == ["realAttr"]
        assert _no_placeholder_anywhere(m.model_dump())

    def test_non_add_class_keeps_target_class(self):
        """add_attribute and friends must keep target.className intact."""
        m = ClassModification(
            action="add_attribute",
            target={"className": "User", "attributeName": "email"},
            changes={"type": "String"},
        )
        assert m.target.className == "User"

    def test_changes_className_placeholder_nulled_before_length_check(self):
        """A placeholder >30 chars in changes.className must not raise."""
        c = ClassModificationChanges(className="RolePermissionAssociationClassNamePlaceholderHere")
        assert c.className is None

    def test_full_response_no_placeholder_survives(self):
        resp = ClassModificationResponse(modifications=[
            {
                "action": "add_class",
                "target": {"className": "SomethingClassNamePlaceholderHere"},
                "changes": {"className": "RolePermission"},
            },
            {
                "action": "add_relationship",
                "target": {"sourceClass": "Role", "targetClass": "RolePermission"},
                "changes": {"relationshipType": "Association"},
            },
        ])
        assert _no_placeholder_anywhere(resp.model_dump())
        assert resp.modifications[0].changes.className == "RolePermission"
        assert resp.modifications[0].target.className is None


# ---------------------------------------------------------------------------
# Handler-level success message
# ---------------------------------------------------------------------------

class TestModificationMessage:
    """The reply describes every op of the batch, add_class by its real name."""

    _ADD_PAYMENT = {"action": "add_class", "target": {"className": None},
                    "changes": {"className": "Payment",
                                "attributes": [{"name": "amount", "type": "float"}]}}

    def test_plain_add_class_message_uses_real_name(self, handler):
        result = _modify_with(handler, [
            {"action": "add_class", "target": {"className": None},
             "changes": {"className": "Invoice", "attributes": [{"name": "total", "type": "float"}]}},
        ], _shop_model(), "add an Invoice class")
        assert result["message"] == (
            "Added the **Invoice** class with attributes: `total`.\n\n"
            "**Invoice** is not linked to another class yet."
        )

    def test_batch_reply_names_every_change(self, handler):
        """Adding Payment and deleting Product replied only 'Added the **Payment**
        class ... (applied 3 changes total).': the deletion went unmentioned."""
        result = _modify_with(handler, [
            self._ADD_PAYMENT,
            {"action": "remove_element", "target": {"className": "Product"}},
            {"action": "modify_class", "target": {"className": "Order"},
             "changes": {"name": "Purchase"}},
        ], _shop_model(), "add a Payment class, delete Product and rename Order to Purchase")
        msg = result["message"]
        assert "**Payment**" in msg
        assert "Removed **Product**" in msg
        assert "**Order**" in msg

    def test_extract_reply_is_kept(self, handler):
        """extract_class replied 'Added the **Address** class ...', hiding that
        street and city were removed from Customer."""
        model = _shop_model()
        model["elements"].update({
            "a-street": {"id": "a-street", "name": "street", "type": "ClassAttribute",
                         "owner": "c-cust", "attributeType": "str"},
            "a-city": {"id": "a-city", "name": "city", "type": "ClassAttribute",
                       "owner": "c-cust", "attributeType": "str"},
        })
        result = _modify_with(handler, [
            {"action": "extract_class", "target": {"className": "Customer", "attributeName": "street, city"},
             "changes": {"className": "Address", "attributes": [
                 {"name": "street", "type": "str"}, {"name": "city", "type": "str"}]}},
        ], model, "extract the address of Customer")
        assert result["message"].startswith("Extracted **Address** out of **Customer**")

    def test_earlier_association_class_question_does_not_change_the_reply(self, handler):
        """After 'what is an association class?' in the history, adding Invoice
        replied 'Created a linking class **Invoice** ... with foreign-key attributes'."""
        request = "add an Invoice class"
        enriched = f"Recent conversation context:\nUser: what is an association class?\n\n{request}"
        parsed = ClassModificationResponse.model_validate({"modifications": [
            {"action": "add_class", "target": {"className": None}, "changes": {"className": "Invoice"}},
        ]})
        handler.predict_structured = lambda *a, **k: parsed
        result = handler.generate_modification(enriched, _shop_model(), raw_request=request)
        assert "linking class" not in result["message"].lower()
        assert "**Invoice**" in result["message"]

    def test_message_never_contains_placeholder(self, handler):
        result = _modify_with(handler, [
            {"action": "add_class", "target": {"className": "FooClassNamePlaceholderHere"},
             "changes": {"className": "FooClassNamePlaceholder"}},
            self._ADD_PAYMENT,
        ], _shop_model(), "add a Foo class")
        assert "placeholder" not in result["message"].lower()


# ---------------------------------------------------------------------------
# Association-class request end-to-end (schema → linking class name)
# ---------------------------------------------------------------------------

class TestAssociationClassRequest:
    def test_linking_class_gets_clean_name(self):
        """Schema resolves a clean linking-class name from a junk-target payload."""
        resp = ClassModificationResponse(modifications=[
            {"action": "add_class",
             "target": {"className": "RolePermissionAssociationClassNamePlaceholderHere"},
             "changes": {"className": "RolePermission",
                         "attributes": [{"name": "roleId", "type": "String"},
                                        {"name": "permissionId", "type": "String"}]}},
            {"action": "add_relationship",
             "target": {"sourceClass": "Role", "targetClass": "RolePermission"},
             "changes": {"relationshipType": "Association"}},
            {"action": "add_relationship",
             "target": {"sourceClass": "RolePermission", "targetClass": "Permission"},
             "changes": {"relationshipType": "Association"}},
        ])
        add_cls = resp.modifications[0]
        assert add_cls.changes.className == "RolePermission"
        assert not _is_placeholder(add_cls.changes.className)
        assert _no_placeholder_anywhere(resp.model_dump())


# ---------------------------------------------------------------------------
# A class rename drops only its own relationship echoes
# ---------------------------------------------------------------------------

def _shop_model():
    return {
        "elements": {
            "c-cust": {"id": "c-cust", "name": "Customer", "type": "Class", "owner": None},
            "c-order": {"id": "c-order", "name": "Order", "type": "Class", "owner": None},
            "c-prod": {"id": "c-prod", "name": "Product", "type": "Class", "owner": None},
        },
        "relationships": {
            "r-places": {"id": "r-places", "type": "ClassBidirectional", "name": "places",
                         "source": {"element": "c-cust", "role": "customer", "multiplicity": "1"},
                         "target": {"element": "c-order", "role": "orders", "multiplicity": "*"}},
            "r-items": {"id": "r-items", "type": "ClassBidirectional", "name": "contains",
                        "source": {"element": "c-order", "role": "order", "multiplicity": "*"},
                        "target": {"element": "c-prod", "role": "products", "multiplicity": "1"}},
        },
    }


def _modify_with(handler, ops, model, request):
    parsed = ClassModificationResponse.model_validate({"modifications": ops})
    handler.predict_structured = lambda *a, **k: parsed
    return handler.generate_modification(request, model)


def _mods(result):
    return result.get("modifications") or [result["modification"]]


class TestRenameKeepsRelationshipEdits:
    _RENAME = {"action": "modify_class", "target": {"className": "Customer"},
               "changes": {"name": "Client"}}

    def test_unrelated_multiplicity_edit_survives_a_rename(self, handler):
        """'rename Customer to Client and make Order-Product 0..*' applied the
        rename, silently dropped the multiplicity change and replied 'Updated **Customer**.'"""
        result = _modify_with(handler, [
            self._RENAME,
            {"action": "modify_relationship",
             "target": {"sourceClass": "Order", "targetClass": "Product"},
             "changes": {"targetMultiplicity": "0..*"}},
        ], _shop_model(), "rename Customer to Client and make Order-Product 0..*")
        rel_mods = [m for m in _mods(result) if m["action"] == "modify_relationship"]
        assert len(rel_mods) == 1
        assert rel_mods[0]["changes"]["targetMultiplicity"] == "0..*"

    def test_relationship_echo_of_the_rename_is_dropped(self, handler):
        result = _modify_with(handler, [
            self._RENAME,
            {"action": "modify_relationship",
             "target": {"sourceClass": "Customer", "targetClass": "Order"},
             "changes": {"name": "ClientOrder"}},
        ], _shop_model(), "rename Customer to Client")
        assert [m["action"] for m in _mods(result)] == ["modify_class"]

    def test_a_relationship_rename_asked_with_the_class_rename_survives(self, handler):
        """'rename Customer to Client and rename the link between Client and
        Order to submits' applied only the class rename: 'Updated **Customer**.'"""
        result = _modify_with(handler, [
            self._RENAME,
            {"action": "modify_relationship",
             "target": {"sourceClass": "Client", "targetClass": "Order"},
             "changes": {"name": "submits"}},
        ], _shop_model(), "rename Customer to Client and rename the link between Client and Order to submits")
        rel_mods = [m for m in _mods(result) if m["action"] == "modify_relationship"]
        assert [m["changes"]["name"] for m in rel_mods] == ["submits"]

    def test_multiplicity_edit_on_the_renamed_class_survives(self, handler):
        result = _modify_with(handler, [
            self._RENAME,
            {"action": "modify_relationship",
             "target": {"sourceClass": "Customer", "targetClass": "Order"},
             "changes": {"targetMultiplicity": "1..*"}},
        ], _shop_model(), "rename Customer to Client; a client places at least one order")
        assert "modify_relationship" in [m["action"] for m in _mods(result)]
