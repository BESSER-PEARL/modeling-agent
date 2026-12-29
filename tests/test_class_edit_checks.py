"""The edits of a class diagram are checked against the model before they are sent.

Each test gives the handler the answer a model could write and reads what is
sent to the editor, the reply, and how often the model was asked.
"""

from itertools import permutations

import pytest

from diagram_handlers.core.base_handler import BaseDiagramHandler, LLMPredictionError, ModelRefusal
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from prompts import class_diagram as class_prompts
from schemas.class_diagram import ClassModificationResponse
from schemas.compact_class_modification import CompactClassModificationResponse

COMPACT = CompactClassModificationResponse


def _failed_with(cause):
    error = LLMPredictionError("Structured parse failed")
    error.__cause__ = cause
    return error


def shop():
    """Customer (name, email, age), Order (number, total, status), Product, the
    enumeration OrderStatus, and Customer 1 -- 0..* Order named "places"."""
    elements, relationships = {}, {}

    def add(cid, name, attributes, kind="Class"):
        elements[cid] = {"id": cid, "name": name, "type": kind, "owner": None}
        for i, (attr, type_) in enumerate(attributes):
            aid = f"{cid}-a{i}"
            elements[aid] = {
                "id": aid, "type": "ClassAttribute", "owner": cid, "attributeType": type_,
                "name": attr if kind == "Enumeration" else f"+ {attr}: {type_}",
            }

    add("c1", "Customer", [("name", "str"), ("email", "str"), ("age", "int")])
    add("c2", "Order", [("number", "str"), ("total", "float"), ("status", "OrderStatus")])
    add("c3", "Product", [("name", "str"), ("first-name", "str")])
    add("e1", "OrderStatus", [("PENDING", ""), ("SHIPPED", "")], kind="Enumeration")
    relationships["r1"] = {
        "id": "r1", "type": "ClassBidirectional", "name": "places",
        "source": {"element": "c1", "multiplicity": "1", "role": "customer"},
        "target": {"element": "c2", "multiplicity": "0..*", "role": "orders"},
    }
    return {"version": "3.0.0", "type": "ClassDiagram", "elements": elements, "relationships": relationships}


class _EnforcingProvider:
    """A provider that enforces the schema (strict structured outputs)."""

    def supports_structured_outputs(self) -> bool:
        return True


def edit(request, *answers, model=None, strict=False):
    """``(reply, calls)``: the handler's reply to *request* when the model writes
    *answers* in turn; *calls* are the ``(prompt, schema, system prompt)`` it was asked with.
    *strict*: the provider enforces the schema, as OpenAI structured outputs do."""
    handler = ClassDiagramHandler(llm=None)
    calls = []
    patches = pytest.MonkeyPatch()
    if strict:
        patches.setattr(BaseDiagramHandler, "llm_provider", property(lambda self: _EnforcingProvider()))

    def predict(prompt, schema, **kwargs):
        calls.append((prompt, schema, kwargs.get("system_prompt")))
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        compact = schema is CompactClassModificationResponse and answer and "field" in str(answer[0])
        try:
            return (schema if compact else ClassModificationResponse)(modifications=answer)
        except ValueError as exc:  # what predict_structured makes of an answer outside the schema
            raise LLMPredictionError("Structured parse failed") from exc

    handler.predict_structured = predict
    try:
        reply = handler.generate_modification(request, shop() if model is None else model, raw_request=request)
    finally:
        patches.undo()
    return reply, calls


def ops(reply):
    """The edits sent, without the fields that are not set."""
    mods = reply.get("modifications") or ([reply["modification"]] if reply.get("modification") else [])
    return [
        {k: ({a: b for a, b in v.items() if b not in (None, [], False)} if isinstance(v, dict) else v)
         for k, v in m.items() if v is not None}
        for m in mods
    ]


ADD_PHONE = {"action": "add_attribute", "target": {"className": "Customer"}, "changes": {"name": "phone", "type": "str"}}
ADD_INVOICE = {"action": "add_class", "target": {}, "changes": {
    "className": "Invoice", "attributes": [{"name": "number", "type": "str"}]}}
LINK_INVOICE = {"action": "add_relationship", "target": {"sourceClass": "Invoice", "targetClass": "Order"},
                "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..1", "targetMultiplicity": "1"}}


class TestRightEditsAreLeftAlone:
    def test_a_right_edit_is_sent_as_written_with_one_call(self):
        reply, calls = edit("add phone to Customer", [ADD_PHONE])
        assert ops(reply) == [ADD_PHONE]
        assert len(calls) == 1

    def test_a_class_added_earlier_in_the_batch_can_be_filled_and_linked(self):
        more = {"action": "add_attribute", "target": {"className": "Invoice"}, "changes": {"name": "total", "type": "float"}}
        reply, calls = edit("add an invoice for each order", [ADD_INVOICE, more, LINK_INVOICE])
        assert [o["action"] for o in ops(reply)] == ["add_class", "add_attribute", "add_relationship"]
        assert len(calls) == 1

    def test_an_empty_diagram_takes_a_first_class(self):
        empty = {"elements": {}, "relationships": {}}
        reply, calls = edit("add an invoice", [ADD_INVOICE], model=empty)
        assert [o["action"] for o in ops(reply)] == ["add_class"]
        assert len(calls) == 1

    def test_an_attribute_may_use_an_enumeration_added_after_it(self):
        use = {"action": "add_attribute", "target": {"className": "Order"}, "changes": {"name": "priority", "type": "Priority"}}
        enum = {"action": "add_class", "target": {}, "changes": {
            "className": "Priority", "isEnumeration": True, "attributes": [{"name": "LOW"}, {"name": "HIGH"}]}}
        reply, calls = edit("orders get a priority, low or high", [use, enum])
        assert len(ops(reply)) == 2 and len(calls) == 1

    def test_a_link_or_a_member_the_batch_removes_can_be_added_anew(self):
        unlink = {"action": "remove_element", "target": {"sourceClass": "Customer", "targetClass": "Order"}}
        relink = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Customer"},
                  "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "0..1"}}
        drop = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "age"}}
        again = {"action": "add_attribute", "target": {"className": "Customer"}, "changes": {"name": "age", "type": "float"}}
        reply, calls = edit("replace the link between Customer and Order and retype age", [unlink, relink, drop, again])
        assert [o["action"] for o in ops(reply)] == ["remove_element", "add_relationship", "remove_element", "add_attribute"]
        assert len(calls) == 1

    def test_an_existing_name_that_is_no_identifier_is_still_found(self):
        rename = {"action": "modify_attribute", "target": {"className": "Product", "attributeName": "first-name"},
                  "changes": {"name": "first name"}}
        reply, _ = edit("fix the name first-name of Product", [rename])
        sent = ops(reply)[0]
        assert sent["target"]["attributeName"] == "first-name"
        assert sent["changes"]["name"] == "firstName"


class TestRepairs:
    @pytest.mark.parametrize("written, read", [("many", "0..*"), ("N", "0..*"), ("1..n", "1..*"), ("*", "0..*"), ("0..1", "0..1")])
    def test_a_multiplicity_is_read_like_one_of_a_new_diagram(self, written, read):
        change = {"action": "modify_relationship", "target": {"sourceClass": "Customer", "targetClass": "Order"},
                  "changes": {"targetMultiplicity": written}}
        reply, _ = edit("an order side change", [change])
        assert ops(reply)[0]["changes"]["targetMultiplicity"] == read

    def test_a_multiplicity_the_edit_does_not_set_stays_unset(self):
        change = {"action": "modify_relationship", "target": {"sourceClass": "Customer", "targetClass": "Order"},
                  "changes": {"targetMultiplicity": "1..*"}}
        reply, _ = edit("x", [change])
        assert "sourceMultiplicity" not in ops(reply)[0]["changes"]

    def test_a_new_association_without_multiplicities_invents_no_mandatory_end(self):
        """The editor's default made "connect Order to Product" exactly one order per product."""
        link = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Product"},
                "changes": {"relationshipType": "Association"}}
        reply, _ = edit("connect Order to Product", [link])
        changes = ops(reply)[0]["changes"]
        assert (changes["sourceMultiplicity"], changes["targetMultiplicity"]) == ("0..*", "0..*")
        assert reply["message"] == "Added an association **Order** (0..*) → **Product** (0..*)."

    def test_a_multiplicity_the_model_gives_for_a_new_link_is_kept(self):
        link = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Product"},
                "changes": {"relationshipType": "Association", "targetMultiplicity": "1"}}
        reply, _ = edit("x", [link])
        changes = ops(reply)[0]["changes"]
        assert (changes["sourceMultiplicity"], changes["targetMultiplicity"]) == ("0..*", "1")

    def test_new_names_become_identifiers_and_the_reply_names_them(self):
        new = {"action": "add_class", "target": {}, "changes": {
            "className": "Delivery Note", "attributes": [{"name": "issued on", "type": "date"}]}}
        reply, _ = edit("add a delivery note", [new])
        changes = ops(reply)[0]["changes"]
        assert changes["className"] == "DeliveryNote"
        assert changes["attributes"][0]["name"] == "issuedOn"
        assert "**DeliveryNote**" in reply["message"] and "`issuedOn`" in reply["message"]

    def test_a_name_with_accents_added_by_an_edit_gets_plain_letters(self):
        new = {"action": "add_class", "target": {}, "changes": {
            "className": "Élève", "attributes": [{"name": "prénom", "type": "str"}]}}
        more = {"action": "add_attribute", "target": {"className": "Customer"}, "changes": {"name": "numéro", "type": "str"}}
        reply, _ = edit("ajoute une classe Élève", [new, more])
        sent = ops(reply)
        assert sent[0]["changes"]["className"] == "Eleve" and sent[0]["changes"]["attributes"][0]["name"] == "prenom"
        assert sent[1]["changes"]["name"] == "numero"

    def test_the_edits_after_a_respelled_class_follow_its_new_name(self):
        """Seen with a stand-in model: add_class Élève, then a link from Élève, cost a second call."""
        new = {"action": "add_class", "target": {}, "changes": {"className": "Élève", "attributes": [{"name": "prénom", "type": "str"}]}}
        link = {"action": "add_relationship", "target": {"sourceClass": "Élève", "targetClass": "Customer"},
                "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1"}}
        rule = {"action": "add_ocl_constraint", "target": {"className": "Élève"},
                "changes": {"constraint": "context Élève inv named: self.prenom <> ''"}}
        reply, calls = edit("ajoute une classe Élève liée aux clients", [new, link, rule])
        sent = ops(reply)
        assert len(calls) == 1 and [o["action"] for o in sent] == ["add_class", "add_relationship", "add_ocl_constraint"]
        assert sent[1]["target"]["sourceClass"] == "Eleve"
        assert sent[2]["changes"]["constraint"].startswith("context Eleve inv named")

    def test_a_name_said_with_accents_finds_what_is_stored_with_plain_letters(self):
        """After Élève was stored as Eleve, an edit that still said Élève was refused."""
        model = shop()
        model["elements"]["c9"] = {"id": "c9", "name": "Eleve", "type": "Class", "owner": None}
        model["elements"]["c9-a0"] = {"id": "c9-a0", "name": "+ capacite: int", "type": "ClassAttribute",
                                       "owner": "c9", "attributeType": "int"}
        change = {"action": "modify_attribute", "target": {"className": "Élève", "attributeName": "capacité"},
                  "changes": {"minValue": 1}}
        link = {"action": "add_relationship", "target": {"sourceClass": "Élève", "targetClass": "Customer"},
                "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1"}}
        reply, calls = edit("la capacité d'un Élève est au moins 1", [change, link], model=model)
        sent = ops(reply)
        assert len(calls) == 1 and [o["action"] for o in sent] == ["modify_attribute", "add_relationship"]
        assert sent[0]["target"] == {"className": "Eleve", "attributeName": "capacite"}
        assert sent[1]["target"]["sourceClass"] == "Eleve"

    def test_a_value_of_an_enumeration_keeps_its_spelling(self):
        value = {"action": "add_attribute", "target": {"className": "OrderStatus"}, "changes": {"name": "ON_HOLD"}}
        reply, _ = edit("add ON_HOLD to OrderStatus", [value])
        assert ops(reply)[0]["changes"]["name"] == "ON_HOLD"
        assert reply["message"] == "Added value **ON_HOLD** to **OrderStatus**."


    def test_values_given_as_a_new_enumeration_go_to_the_one_the_diagram_has(self):
        """Seen with a stand-in model: add_enum OrderStatus [REFUNDED], which the editor skips whole."""
        again = {"action": "add_enum", "target": {}, "changes": {
            "className": "OrderStatus", "attributes": [{"name": "SHIPPED"}, {"name": "REFUNDED"}]}}
        reply, calls = edit("add a REFUNDED value to OrderStatus", [again])
        assert ops(reply) == [{"action": "add_attribute", "target": {"className": "OrderStatus"}, "changes": {"name": "REFUNDED"}}]
        assert reply["message"].startswith("Added value **REFUNDED** to **OrderStatus**.")
        assert "already has the value **SHIPPED**" in reply["message"]
        assert len(calls) == 1


class TestWrongPartsAreAskedAgain:
    LINK = {"action": "add_relationship", "target": {"sourceClass": "Invoice", "targetClass": "Order"},
            "changes": {"relationshipType": "Association"}}

    def test_a_link_to_a_class_that_does_not_exist_is_not_sent(self):
        reply, calls = edit("link orders to their invoice", [self.LINK])
        assert ops(reply) == []
        assert "no class **Invoice**" in reply["message"]
        assert len(calls) == 2

    def test_the_second_call_gets_only_the_wrong_part_and_shares_its_beginning(self):
        reply, calls = edit("add a phone and link orders to their invoice", [ADD_PHONE, self.LINK], [ADD_INVOICE, LINK_INVOICE])
        first, second = calls[0][0], calls[1][0]
        assert second.startswith(first)
        tail = second[len(first):]
        assert "no class **Invoice**" in tail and '"phone"' in tail
        assert calls[0][2] == calls[1][2]  # the system prompt is the same bytes
        assert [o["action"] for o in ops(reply)] == ["add_attribute", "add_class", "add_relationship"]
        assert "phone" in reply["message"] and "Invoice" in reply["message"]

    def test_an_edit_the_model_repeats_is_sent_once(self):
        reply, _ = edit("add a phone and link orders to their invoice", [ADD_PHONE, self.LINK],
                        [ADD_PHONE, ADD_INVOICE, LINK_INVOICE])
        assert [o["action"] for o in ops(reply)] == ["add_attribute", "add_class", "add_relationship"]
        assert "already has" not in reply["message"]

    def test_when_the_second_call_fails_the_right_part_is_still_sent(self):
        reply, calls = edit("add a phone and link orders to their invoice", [ADD_PHONE, self.LINK],
                            LLMPredictionError("provider down"))
        assert ops(reply) == [ADD_PHONE]
        assert "no class **Invoice**" in reply["message"]
        assert len(calls) == 2

    def test_an_attribute_typed_by_a_class_is_asked_again_as_a_relationship(self):
        typed = {"action": "add_attribute", "target": {"className": "Order"}, "changes": {"name": "product", "type": "Product"}}
        link = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Product"},
                "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1"}}
        reply, calls = edit("an order has a product", [typed], [link])
        assert [o["action"] for o in ops(reply)] == ["add_relationship"]
        assert "need a relationship" in calls[1][0]

    def test_a_type_the_diagram_does_not_have_is_not_sent(self):
        typed = {"action": "modify_attribute", "target": {"className": "Order", "attributeName": "total"},
                 "changes": {"type": "Currency"}}
        reply, calls = edit("make the total a currency", [typed])
        assert ops(reply) == [] and len(calls) == 2
        assert "**Currency**" in reply["message"]

    def test_a_member_for_a_class_that_does_not_exist_is_not_sent(self):
        member = {"action": "add_attribute", "target": {"className": "Invoice"}, "changes": {"name": "number", "type": "str"}}
        reply, calls = edit("add a number to Invoice", [member], [ADD_INVOICE])
        assert [o["action"] for o in ops(reply)] == ["add_class"]
        assert len(calls) == 2

    def test_a_constraint_that_is_not_ocl_is_not_sent(self):
        rule = {"action": "add_ocl_constraint", "target": {"className": "Order"}, "changes": {"constraint": "total is positive"}}
        reply, calls = edit("totals are positive", [rule])
        assert ops(reply) == [] and len(calls) == 2

    def test_an_edit_that_sets_nothing_is_not_reported_as_done(self):
        """Seen with a stand-in model: modify_class OrderLine with no change, answered "Updated OrderLine"."""
        empty = {"action": "modify_class", "target": {"className": "Customer"}, "changes": {}}
        reply, calls = edit("rename Customer to Order", [empty])
        assert ops(reply) == [] and len(calls) == 2
        assert "sets nothing" in reply["message"] and "Updated" not in reply["message"]

    @staticmethod
    def _with_reset(signature):
        model = shop()
        model["elements"]["c2-m0"] = {"id": "c2-m0", "type": "ClassMethod", "owner": "c2", "name": signature}
        return model

    @pytest.mark.parametrize("strict, answer", [
        (True, {"action": "modify_method", "changes": [], "attributes": [], "methods": ["reset()"], "target": [
            {"field": "className", "value": "Order"}, {"field": "methodName", "value": "reset"}]}),
        (False, {"action": "modify_method", "target": {"className": "Order", "methodName": "reset"},
                 "changes": {"parameters": []}}),
    ])
    def test_the_parameters_of_a_method_can_be_removed(self, strict, answer):
        """"reset takes no parameters" was refused as an edit that sets nothing."""
        reply, calls = edit("reset takes no parameters", [answer], model=self._with_reset("+ reset(force: bool)"), strict=strict)
        assert reply["modification"]["changes"]["parameters"] == [] and len(calls) == 1
        assert "no parameters" in reply["message"]

        # The method has none already: this edit sets nothing.
        reply, calls = edit("reset takes no parameters", [answer], model=self._with_reset("+ reset()"), strict=strict)
        assert ops(reply) == [] and "sets nothing" in reply["message"]

    @pytest.mark.parametrize("changes", [{}, {"parameters": None}])
    def test_an_edit_of_a_method_that_sets_nothing_keeps_its_parameters(self, changes):
        empty = {"action": "modify_method", "target": {"className": "Order", "methodName": "reset"}, "changes": changes}
        reply, _ = edit("change reset", [empty], model=self._with_reset("+ reset(force: bool)"))
        assert ops(reply) == [] and "sets nothing" in reply["message"]

    def test_a_class_renamed_to_its_own_name_is_not_reported_as_done(self):
        """Seen with a stand-in model for "rename OrderLine to Order", where Order exists."""
        same = {"action": "modify_class", "target": {"className": "Product"}, "changes": {"name": "Product"}}
        clash = {"action": "modify_class", "target": {"className": "Product"}, "changes": {"name": "Order"}}
        reply, calls = edit("rename Product to Order", [same], [clash])
        assert ops(reply) == [] and len(calls) == 2
        assert reply["message"] == "The diagram already has a class **Order**, so I did not rename **Product** to it."

    def test_a_name_the_model_made_up_is_asked_again(self):
        slip = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "telephone"}}
        right = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "email"}}
        reply, calls = edit("drop the mail address of customers", [slip], [right])
        assert ops(reply) == [right] and len(calls) == 2


class TestAConstraintIsReplaced:
    def _model(self):
        model = shop()
        model["elements"]["o1"] = {"id": "o1", "type": "ClassOCLConstraint", "owner": None, "name": "",
                                   "constraint": "context Order inv positiveTotal: self.total > 0"}
        return model

    NEW = {"action": "add_ocl_constraint", "target": {"className": "Order"},
           "changes": {"constraint": "context Order inv positiveTotal: self.total >= 0"}}

    def test_a_constraint_given_under_an_existing_name_replaces_the_old_one(self):
        reply, calls = edit("totals may be zero", [self.NEW], model=self._model())
        sent = ops(reply)
        assert [o["action"] for o in sent] == ["remove_element", "add_ocl_constraint"]
        assert sent[0]["target"] == {"className": "Order", "constraintName": "positiveTotal"}
        assert "Removed OCL constraint **positiveTotal**" in reply["message"] and len(calls) == 1

    def test_a_constraint_under_a_new_name_is_only_added(self):
        other = {"action": "add_ocl_constraint", "target": {"className": "Order"},
                 "changes": {"constraint": "context Order inv numbered: self.number <> ''"}}
        reply, _ = edit("orders have a number", [other], model=self._model())
        assert [o["action"] for o in ops(reply)] == ["add_ocl_constraint"]

    def test_a_removal_the_model_wrote_itself_is_not_doubled(self):
        gone = {"action": "remove_element", "target": {"className": "Order", "constraintName": "positiveTotal"}}
        reply, _ = edit("totals may be zero", [gone, self.NEW], model=self._model())
        assert [o["action"] for o in ops(reply)] == ["remove_element", "add_ocl_constraint"]


class TestDefaults:
    def _default(self, attribute, value, klass="Order"):
        return {"action": "modify_attribute", "target": {"className": klass, "attributeName": attribute},
                "changes": {"defaultValue": value}}

    @pytest.mark.parametrize("klass, attribute, value", [
        ("Customer", "age", "18"), ("Order", "total", "0.5"), ("Order", "number", "N/A"),
        ("Order", "status", "PENDING"), ("Order", "status", "OrderStatus.SHIPPED"),
    ])
    def test_a_default_that_fits_the_type_is_sent(self, klass, attribute, value):
        reply, calls = edit("x", [self._default(attribute, value, klass)])
        assert ops(reply)[0]["changes"].get("defaultValue", "") == value and len(calls) == 1

    @pytest.mark.parametrize("klass, attribute, value", [
        ("Customer", "age", "young"), ("Customer", "age", "1.5"), ("Order", "status", "CANCELLED"),
    ])
    def test_a_default_that_does_not_fit_is_not_sent(self, klass, attribute, value):
        reply, calls = edit("x", [self._default(attribute, value, klass)])
        assert ops(reply) == [] and len(calls) == 2
        assert f"its default cannot be **{value}**" in reply["message"]

    def test_a_value_of_an_enumeration_is_spelled_as_the_enumeration_spells_it(self):
        reply, _ = edit("new orders are pending", [self._default("status", "pending")])
        assert ops(reply)[0]["changes"]["defaultValue"] == "PENDING"

    def test_a_new_attribute_with_its_default_is_checked_against_its_own_type(self):
        new = {"action": "add_attribute", "target": {"className": "Order"},
               "changes": {"name": "paid", "type": "bool", "defaultValue": "no"}}
        reply, calls = edit("x", [new])
        assert len(calls) == 2 and "defaultValue" not in ops(reply)[0]["changes"]
        assert reply["message"].endswith(
            "**Order.paid** is of type **bool**, so its default cannot be **no**; I left that default out.")


class TestAnEditIsTurnedToTheStoredDirection:
    """The link is stored Customer (1, role customer) -> Order (0..*, role orders), named places."""

    def _change(self, source, dest, name=None, **changes):
        target = {"sourceClass": source, "targetClass": dest, **({"relationshipName": name} if name else {})}
        return {"action": "modify_relationship", "target": target, "changes": changes}

    def test_multiplicities_written_from_the_other_side_land_on_the_right_ends(self):
        """"An order may have no customer", answered Order -> Customer: the customer end becomes 0..1."""
        reply, _ = edit("an order may have no customer",
                        [self._change("Order", "Customer", sourceMultiplicity="0..*", targetMultiplicity="0..1")])
        sent = ops(reply)[0]
        assert (sent["target"]["sourceClass"], sent["target"]["targetClass"]) == ("Customer", "Order")
        assert sent["changes"] == {"sourceMultiplicity": "0..1", "targetMultiplicity": "0..*"}
        assert reply["message"].endswith(": Customer 0..1, Order 0..*.")

    def test_one_multiplicity_written_from_the_other_side_too(self):
        reply, _ = edit("x", [self._change("Order", "Customer", targetMultiplicity="0..1")])
        assert ops(reply)[0]["changes"] == {"sourceMultiplicity": "0..1"}

    def test_an_edit_in_the_stored_direction_is_left_as_written(self):
        written = self._change("Customer", "Order", targetMultiplicity="1..*", roleName="purchases")
        reply, _ = edit("x", [written])
        assert ops(reply)[0]["changes"] == {"targetMultiplicity": "1..*", "roleName": "purchases"}

    def test_a_role_written_from_the_other_side_does_not_rename_the_wrong_end(self):
        """It used to rename the end at Order, although the model wrote the end at Customer."""
        reply, _ = edit("x", [self._change("Order", "Customer", roleName="buyer")])
        assert ops(reply) == []
        assert "at **Customer** (**customer**) cannot be renamed by chat yet" in reply["message"]

    def test_the_source_end_has_a_field_of_its_own_and_is_never_sent(self):
        """Without a field for it the model had no way to say "the end at Customer"; the
        editor cannot apply it yet, so it is told, not sent, and costs one call."""
        reply, calls = edit("x", [self._change("Customer", "Order", sourceRole="buyer", targetMultiplicity="1..*")])
        assert ops(reply)[0]["changes"] == {"targetMultiplicity": "1..*"}
        assert "at **Customer** (**customer**) cannot be renamed by chat yet" in reply["message"]
        reply, calls = edit("x", [self._change("Order", "Customer", sourceRole="purchases")])
        assert ops(reply)[0]["changes"] == {"roleName": "purchases"} and len(calls) == 1

    def test_an_edit_that_set_nothing_is_forgotten_once_the_end_is_named(self):
        """Seen with a stand-in model: an empty edit first, then the role written from the other side."""
        empty = self._change("Customer", "Order")
        reply, calls = edit("x", [empty], [self._change("Order", "Customer", roleName="buyer")])
        assert len(calls) == 2 and ops(reply) == []
        assert "sets nothing" not in reply["message"] and "cannot be renamed by chat yet" in reply["message"]

    def test_the_name_of_the_link_does_not_choose_the_end(self):
        """Seen with a stand-in model: the link is named after the role of its target end,
        and naming the link sent the new role to that end although the edit was written
        towards the other one."""
        model = shop()
        model["relationships"]["r1"]["name"] = "orders"   # the link's name is its target role
        reply, _ = edit("x", [self._change("Order", "Customer", name="orders", roleName="buyer")], model=model)
        assert ops(reply) == [] and "at **Customer**" in reply["message"]

    def test_the_end_the_model_names_by_its_role_is_the_one_meant(self):
        reply, _ = edit("x", [self._change("Customer", "Order", name="customer", roleName="buyer")])
        assert ops(reply) == [] and "at **Customer**" in reply["message"]
        reply, _ = edit("x", [self._change("Order", "Customer", name="orders", roleName="purchases")])
        assert ops(reply)[0]["changes"] == {"roleName": "purchases"}
        assert ops(reply)[0]["target"]["sourceClass"] == "Customer"

    def test_a_kind_with_a_direction_is_added_in_the_direction_asked_for(self):
        """"Make Order a part of Customer" on Customer -> Order made Customer the part."""
        reply, _ = edit("x", [self._change("Order", "Customer", relationshipType="Composition")])
        removed, added = ops(reply)
        assert removed["action"] == "remove_element" and removed["target"]["relationshipId"] == "r1"
        assert added["action"] == "add_relationship"
        assert (added["target"]["sourceClass"], added["target"]["targetClass"]) == ("Order", "Customer")
        assert added["changes"]["relationshipType"] == "Composition"
        assert (added["changes"]["sourceMultiplicity"], added["changes"]["targetMultiplicity"]) == ("0..*", "1")
        # The end at Customer keeps its role; the one at Order cannot be named on a new link, and the reply says so.
        assert (added["changes"]["name"], added["changes"]["roleName"]) == ("places", "customer")
        assert "The end at **Order** lost its name **orders**" in reply["message"]

    def test_a_composition_that_cannot_hold_the_other_way_round_changes_in_place(self):
        """Found by a replay: "make Customer a part of Order" on Order (many) -> Customer (one). The
        link was removed, added the way asked, turned back by the composition guard, and had lost
        both end names; the reply named one."""
        model = shop()
        model["relationships"]["r1"] = {
            "id": "r1", "type": "ClassBidirectional", "name": "places",
            "source": {"element": "c2", "multiplicity": "0..*", "role": "orders"},
            "target": {"element": "c1", "multiplicity": "1", "role": "customer"}}
        reply, _ = edit("x", [self._change("Customer", "Order", relationshipType="Composition")], model=model)
        sent = ops(reply)
        assert [o["action"] for o in sent] == ["modify_relationship"]
        assert (sent[0]["target"]["sourceClass"], sent[0]["target"]["targetClass"]) == ("Order", "Customer")
        assert sent[0]["changes"] == {"relationshipType": "Composition"}
        assert "**Customer** is the whole of this composition and **Order** its part" in reply["message"]
        assert "lost its name" not in reply["message"]

    def test_a_link_of_a_class_to_itself_is_not_turned(self):
        model = shop()
        model["relationships"]["r2"] = {
            "id": "r2", "type": "ClassBidirectional", "name": "refers",
            "source": {"element": "c1", "multiplicity": "0..1", "role": "referrer"},
            "target": {"element": "c1", "multiplicity": "0..*", "role": "referred"}}
        written = self._change("Customer", "Customer", name="refers", sourceMultiplicity="1", targetMultiplicity="0..*")
        reply, _ = edit("x", [written], model=model)
        assert ops(reply)[0]["changes"] == {"sourceMultiplicity": "1", "targetMultiplicity": "0..*"}


class TestAMemberIsLookedForOnItsOwnClass:
    """Customer has name, email, age; Product has name and first-name; Order has number, total, status."""

    def test_removing_what_only_another_class_has_removes_nothing(self):
        """"Remove the number from Customer": the editor would match nothing or, by part of a name, the wrong row."""
        gone = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "number"}}
        reply, calls = edit("remove the number from Customer", [gone])
        assert ops(reply) == [] and len(calls) == 1
        assert reply["message"] == "**Customer** has no **number** field to remove."

    def test_the_reply_names_the_close_one_instead_of_deleting_it(self):
        model = shop()
        model["elements"]["c1-a0"]["name"] = "+ fullName: str"
        gone = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "name"}}
        reply, _ = edit("remove the name from Customer", [gone], model=model)
        assert ops(reply) == []
        assert reply["message"] == (
            "**Customer** has no **name** field to remove. It has **fullName**: say so if you meant that one.")

    def test_a_rename_of_what_the_class_lacks_is_refused_too(self):
        rename = {"action": "modify_attribute", "target": {"className": "Customer", "attributeName": "total"},
                  "changes": {"name": "sum"}}
        reply, _ = edit("rename total of Customer to sum", [rename])
        assert ops(reply) == [] and "**Customer** has no **total** field to update." in reply["message"]

    def test_an_inherited_member_and_one_added_in_the_batch_are_found(self):
        model = shop()
        model["elements"]["c9"] = {"id": "c9", "name": "Company", "type": "Class", "owner": None}
        model["relationships"]["g1"] = {"id": "g1", "type": "ClassInheritance",
                                        "source": {"element": "c9"}, "target": {"element": "c1"}}
        add = {"action": "add_attribute", "target": {"className": "Company"}, "changes": {"name": "vat", "type": "str"}}
        change = {"action": "modify_attribute", "target": {"className": "Company", "attributeName": "vat"},
                  "changes": {"isOptional": True}}
        reply, _ = edit("add an optional vat to Company", [add, change], model=model)
        assert [o["action"] for o in ops(reply)] == ["add_attribute", "modify_attribute"]


class TestWhatTheUserIsToldWithoutASecondCall:
    def test_a_missing_element_the_user_named_costs_one_call(self):
        gone = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "fax"}}
        reply, calls = edit("remove fax from Customer and add a phone", [ADD_PHONE, gone])
        assert ops(reply) == [ADD_PHONE]
        assert "fax" in reply["message"]
        assert len(calls) == 1

    def test_an_attribute_the_class_has_is_not_added_again(self):
        again = {"action": "add_attribute", "target": {"className": "Customer"}, "changes": {"name": "email", "type": "str"}}
        reply, calls = edit("add email to Customer", [again])
        assert ops(reply) == [] and len(calls) == 1
        assert reply["message"] == "**Customer** already has the attribute **email**, so I did not add it again."

    def test_a_second_identical_link_is_not_added(self):
        again = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Customer"},
                 "changes": {"relationshipType": "Association"}}
        reply, calls = edit("connect Order and Customer", [again])
        assert ops(reply) == [] and len(calls) == 1
        assert "already linked by an association (places)" in reply["message"]

    def test_a_second_link_with_its_own_name_is_added(self):
        billed = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Customer"},
                  "changes": {"relationshipType": "Association", "name": "billedTo"}}
        reply, _ = edit("an order is also billed to a customer", [billed])
        assert [o["action"] for o in ops(reply)] == ["add_relationship"]

    def test_a_class_that_is_abstract_is_not_made_abstract_again(self):
        model = shop()
        model["elements"]["c1"]["type"] = "AbstractClass"
        make = {"action": "modify_class", "target": {"className": "Customer"}, "changes": {"isAbstract": True}}
        reply, calls = edit("make Customer abstract", [make], model=model)
        assert ops(reply) == [] and len(calls) == 1
        assert reply["message"] == "**Customer** is already abstract, so nothing changed."
        reply, _ = edit("make Order abstract", [{**make, "target": {"className": "Order"}}], model=model)
        assert reply["message"] == "Updated **Order**: now abstract."

    def test_a_class_is_not_renamed_to_the_name_of_another(self):
        rename = {"action": "modify_class", "target": {"className": "Product"}, "changes": {"name": "Order"}}
        reply, calls = edit("rename Product to Order", [rename])
        assert ops(reply) == [] and len(calls) == 1
        assert "already has a class **Order**" in reply["message"]

    @pytest.mark.parametrize("child, parent", [("Order", "Order")])
    def test_a_class_does_not_inherit_from_itself(self, child, parent):
        loop = {"action": "add_relationship", "target": {"sourceClass": child, "targetClass": parent},
                "changes": {"relationshipType": "Inheritance"}}
        reply, _ = edit("x", [loop])
        assert ops(reply) == []

    def test_inheritance_does_not_close_a_circle_within_a_batch(self):
        up = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Product"},
              "changes": {"relationshipType": "Inheritance"}}
        down = {"action": "add_relationship", "target": {"sourceClass": "Product", "targetClass": "Order"},
                "changes": {"relationshipType": "Inheritance"}}
        reply, _ = edit("x", [up, down])
        assert len(ops(reply)) == 1


class TestTheReplySaysWhatChanged:
    def test_what_an_attribute_became(self):
        change = {"action": "modify_attribute", "target": {"className": "Customer", "attributeName": "age"},
                  "changes": {"isOptional": True, "minValue": 18, "maxValue": 130}}
        reply, _ = edit("x", [change])
        assert reply["message"] == "Updated attribute **age** in **Customer**: optional, from 18 to 130."

    def test_a_default_set_and_cleared(self):
        on = {"action": "modify_attribute", "target": {"className": "Order", "attributeName": "number"}, "changes": {"defaultValue": "N/A"}}
        reply, _ = edit("x", [on])
        assert reply["message"].endswith("default N/A.")

    def test_what_a_class_became(self):
        change = {"action": "modify_class", "target": {"className": "Customer"}, "changes": {"isAbstract": True}}
        reply, _ = edit("x", [change])
        assert reply["message"] == "Updated **Customer**: now abstract."

    def test_the_ends_of_a_changed_relationship(self):
        change = {"action": "modify_relationship", "target": {"sourceClass": "Customer", "targetClass": "Order"},
                  "changes": {"targetMultiplicity": "1..*"}}
        reply, _ = edit("x", [change])
        assert reply["message"].endswith(": Order 1..*.")

    def test_a_new_relationship_with_its_kind_and_ends(self):
        link = {"action": "add_relationship", "target": {"sourceClass": "Order", "targetClass": "Product"},
                "changes": {"relationshipType": "Association", "sourceMultiplicity": "0..*", "targetMultiplicity": "1..*", "name": "items"}}
        reply, _ = edit("x", [link])
        assert reply["message"] == "Added an association **Order** (0..*) → **Product** (1..*), named **items**."

    def test_the_reply_follows_a_relationship_a_guard_turned_round(self):
        """The reply used to name Customer → Order while Order → Customer was sent."""
        link = {"action": "add_relationship", "target": {"sourceClass": "Customer", "targetClass": "Order"},
                "changes": {"relationshipType": "Association", "name": "favourite", "sourceMultiplicity": "1", "targetMultiplicity": "0..*"}}
        reply, _ = edit("x", [link])
        sent = ops(reply)[0]
        first_line = reply["message"].split("\n")[0]
        assert f"**{sent['target']['sourceClass']}**" in first_line.split("→")[0]
        assert sent["changes"]["name"] in first_line

    def test_a_removed_class_names_the_relationships_that_go_with_it(self):
        gone = {"action": "remove_element", "target": {"className": "Order"}}
        reply, _ = edit("delete Order", [gone])
        assert reply["message"].startswith("Removed **Order** and its 1 relationship (with **Customer**).")

    def test_an_enumeration_and_its_use_are_both_named(self):
        """A refactoring step used to write the whole reply and hide the other edits."""
        enum = {"action": "add_enum", "target": {}, "changes": {
            "className": "PaymentMethod", "isEnumeration": True, "attributes": [{"name": "CARD"}, {"name": "CASH"}]}}
        reply, _ = edit("add an enumeration PaymentMethod and a phone", [enum, ADD_PHONE])
        assert "PaymentMethod" in reply["message"] and "**phone**" in reply["message"]


class TestAClassLeftAlone:
    def test_a_new_class_without_a_link_is_said_and_not_linked_on_a_guess(self):
        reply, calls = edit("add an invoice", [ADD_INVOICE])
        assert [o["action"] for o in ops(reply)] == ["add_class"]
        assert reply["message"].endswith("**Invoice** is not linked to another class yet.")
        assert len(calls) == 1

    def test_a_new_class_linked_in_the_same_answer_gets_no_such_sentence(self):
        reply, _ = edit("add an invoice for each order", [ADD_INVOICE, LINK_INVOICE])
        assert "not linked" not in reply["message"]

    def test_the_first_class_of_a_diagram_and_an_enumeration_get_none(self):
        reply, _ = edit("add an invoice", [ADD_INVOICE], model={"elements": {}, "relationships": {}})
        assert "not linked" not in reply["message"]
        enum = {"action": "add_class", "target": {}, "changes": {
            "className": "Priority", "isEnumeration": True, "attributes": [{"name": "LOW"}]}}
        reply, _ = edit("add a priority", [enum])
        assert "not linked" not in reply["message"]


class TestCompactAnswers:
    COMPACT_PHONE = {"action": "add_attribute", "target": [{"field": "className", "value": "Customer"}],
                     "changes": [{"field": "name", "value": "phone"}, {"field": "type", "value": "str"}]}

    def test_a_provider_that_enforces_the_schema_is_asked_in_the_compact_form(self):
        reply, calls = edit("add phone to Customer", [self.COMPACT_PHONE], strict=True)
        assert calls[0][1] is CompactClassModificationResponse
        assert calls[0][2] == class_prompts.MODIFY_SYSTEM_PROMPT_CLASS_COMPACT
        assert ops(reply) == [ADD_PHONE]

    def test_a_model_that_only_reads_the_schema_keeps_the_long_form(self):
        """In JSON mode a model leaves unset keys out by itself; the long form is the shorter answer there."""
        reply, calls = edit("add phone to Customer", [ADD_PHONE])
        assert calls[0][1] is ClassModificationResponse
        assert calls[0][2] == class_prompts.MODIFY_SYSTEM_PROMPT_CLASS
        assert ops(reply) == [ADD_PHONE]

    def test_the_compact_form_can_be_switched_off(self, monkeypatch):
        from diagram_handlers.types import class_diagram_handler

        monkeypatch.setattr(class_diagram_handler, "COMPACT_SPEC_ENABLED", False)
        _, calls = edit("add phone to Customer", [ADD_PHONE], strict=True)
        assert calls[0][1] is ClassModificationResponse

    def test_an_edit_that_cannot_be_read_is_asked_again_and_the_rest_is_kept(self):
        unreadable = {"action": "modify_attribute",
                      "target": [{"field": "className", "value": "Customer"}, {"field": "attributeName", "value": "age"}],
                      "changes": [{"field": "minValue", "value": "eighteen"}]}
        fixed = [{"action": "modify_attribute", "target": {"className": "Customer", "attributeName": "age"}, "changes": {"minValue": 18}}]
        reply, calls = edit("add a phone; customers are adults", [self.COMPACT_PHONE, unreadable], fixed, strict=True)
        assert len(calls) == 2 and "was left out" in calls[1][0]
        assert [o["action"] for o in ops(reply)] == ["add_attribute", "modify_attribute"]
        assert "could not read" not in reply["message"]

    def test_a_part_that_stays_unreadable_is_told(self):
        unreadable = {"action": "modify_attribute",
                      "target": [{"field": "className", "value": "Customer"}, {"field": "attributeName", "value": "age"}],
                      "changes": [{"field": "minValue", "value": "eighteen"}]}
        reply, calls = edit("add a phone; customers are adults", [self.COMPACT_PHONE, unreadable], [unreadable], strict=True)
        assert ops(reply) == [ADD_PHONE]
        assert [schema for _, schema, _ in calls] == [COMPACT, COMPACT, ClassModificationResponse]
        assert reply["message"].endswith("I could not read one part of the change, so I left it out.")

    BAD_AGE = {"action": "modify_attribute",
               "target": [{"field": "className", "value": "Customer"}, {"field": "attributeName", "value": "age"}],
               "changes": [{"field": "minValue", "value": "eighteen"}]}

    @pytest.mark.parametrize("unreadable", [
        [BAD_AGE], [{"action": "add_attribute", "target": "field: Customer"}],
    ])
    def test_an_answer_that_cannot_be_read_is_asked_once_in_the_long_form(self, unreadable):
        link = {"action": "add_relationship", "target": {"sourceClass": "Invoice", "targetClass": "Order"},
                "changes": {"relationshipType": "Association"}}
        reply, calls = edit("link orders to invoices", unreadable, [link], [ADD_INVOICE, link], strict=True)
        # At most three calls: compact, long, correction; and each form with its own rules.
        assert [(schema, system) for _, schema, system in calls] == [
            (COMPACT, class_prompts.MODIFY_SYSTEM_PROMPT_CLASS_COMPACT),
            (ClassModificationResponse, class_prompts.MODIFY_SYSTEM_PROMPT_CLASS),
            (ClassModificationResponse, class_prompts.MODIFY_SYSTEM_PROMPT_CLASS),
        ]
        assert [o["action"] for o in ops(reply)] == ["add_class", "add_relationship"]
        assert "could not read" not in reply["message"]

    @pytest.mark.parametrize("failure", [ModelRefusal("openai"), _failed_with(ConnectionError("down"))])
    def test_a_refusal_or_an_outage_is_not_asked_again_in_the_long_form(self, failure):
        _, calls = edit("add phone to Customer", failure, [ADD_PHONE], strict=True)
        assert len(calls) == 1


class TestWhatWasToldStaysTold:
    LINK = {"action": "add_relationship", "target": {"sourceClass": "Invoice", "targetClass": "Order"},
            "changes": {"relationshipType": "Association"}}
    AGAIN = {"action": "add_attribute", "target": {"className": "Customer"}, "changes": {"name": "email", "type": "str"}}

    def test_a_note_of_the_first_answer_survives_the_correction(self):
        reply, calls = edit("add email to customers and link orders to invoices", [self.AGAIN, self.LINK], [ADD_INVOICE, LINK_INVOICE])
        assert len(calls) == 2
        assert "already has the attribute **email**" in reply["message"]
        assert "no class **Invoice**" not in reply["message"]

    def test_a_part_the_second_answer_leaves_out_is_still_told(self):
        slip = {"action": "remove_element", "target": {"className": "Customer", "attributeName": "telephone"}}
        reply, calls = edit("drop the phone of customers and link orders to invoices", [slip, self.LINK], [ADD_INVOICE, LINK_INVOICE])
        assert len(calls) == 2
        assert "telephone" in reply["message"]
        assert [o["action"] for o in ops(reply)] == ["add_class", "add_relationship"]


class TestTheRequestSharesItsBeginning:
    """What comes before the part that changes with every message is the same bytes."""

    def test_two_messages_on_one_model_share_the_model(self):
        _, first = edit("add phone to Customer", [ADD_PHONE])
        _, second = edit("Recent messages:\n  user: add phone to Customer\n\nmake the age optional", [ADD_PHONE])
        shared = first[0][0][: first[0][0].index("Modify the class diagram:")]
        assert "Customer" in shared and "OrderStatus" in shared
        assert second[0][0].startswith(shared)
        assert first[0][2] == second[0][2]

    def test_a_page_edit_puts_the_app_before_the_history(self):
        from prompts import gui as gui_prompts

        one = gui_prompts.modification_request("", "- Home: hero", "## Home / hero\n<section>X</section>", "add a table")
        two = gui_prompts.modification_request(
            "Recent messages:\n  user: add a table\n\n", "- Home: hero", "## Home / hero\n<section>X</section>",
            "make it blue", "The user has the page \"Home\" open.")
        shared = one[: one.index("User Request:")]
        assert "<section>X</section>" in shared
        assert two.startswith(shared)


def _change(action, target=None, **changes):
    return {"action": action, "target": target or {}, **({"changes": changes} if changes else {})}


_ENDS = {"sourceClass": "Customer", "targetClass": "Order"}
_NEW_LINK = {"relationshipType": "Association", "sourceMultiplicity": "0..1", "targetMultiplicity": "0..*"}


class TestALinkIsReplaced:
    """The removal was not seen by the edit after it, so the diagram lost the old link and never got the new one."""

    @pytest.mark.parametrize("removal, named", [
        ({**_ENDS, "relationshipName": "Association"}, False),
        ({**_ENDS, "relationshipName": "places"}, True),
        ({"className": "Customer", "relationshipName": "places"}, True),
        ({"relationshipName": "places"}, True),
        ({"className": "Order", "removeAll": True}, False),
    ])
    def test_the_new_link_is_sent_after_the_removal(self, removal, named):
        model = shop()
        if not named:
            model["relationships"]["r1"].update(name="", source={"element": "c1"}, target={"element": "c2"})
        new = _change("add_relationship", dict(_ENDS), **_NEW_LINK, **({"name": "places"} if named else {}))
        reply, calls = edit("replace the link", [_change("remove_element", removal), new], model=model)
        assert [o["action"] for o in ops(reply)] == ["remove_element", "add_relationship"]
        assert len(calls) == 1 and "already linked" not in reply["message"]

    def test_the_name_a_renamed_link_had_is_free(self):
        rename = _change("modify_relationship", {**_ENDS, "relationshipName": "places"}, name="buys")
        again = _change("add_relationship", dict(_ENDS), name="places", **_NEW_LINK)
        reply, _ = edit("rename places to buys, then add a new places link", [rename, again])
        assert [o["action"] for o in ops(reply)] == ["modify_relationship", "add_relationship"]

    def test_inheritance_is_replaced_too(self):
        turn = [_change("remove_element", dict(_ENDS)),
                _change("add_relationship", {"sourceClass": "Order", "targetClass": "Customer"}, relationshipType="Inheritance")]
        model = shop()
        model["relationships"]["r1"]["type"] = "ClassInheritance"
        reply, _ = edit("turn the inheritance round", turn, model=model)
        assert [o["action"] for o in ops(reply)] == ["remove_element", "add_relationship"]


class TestNamesThatAreRespelled:
    def test_values_the_second_answer_repeats_are_not_added_twice(self):
        level = _change("add_class", className="Level", isEnumeration=True, attributes=[{"name": "Très basse"}, {"name": "Hoch"}])
        wrong = _change("add_attribute", {"className": "Customer"}, name="level", type="Foo")
        right = _change("add_attribute", {"className": "Customer"}, name="level", type="Level", defaultValue="Très basse")
        reply, _ = edit("add a level to customers", [level, wrong], [level, right])
        assert [o["action"] for o in ops(reply)] == ["add_class", "add_attribute"]
        assert ops(reply)[1]["changes"]["defaultValue"] == "Très basse"
        assert "already" not in reply["message"]

    def test_a_rule_follows_the_attribute_it_reads(self):
        """The rule may come before the attribute, and a quoted text is no name."""
        rule = _change("add_ocl_constraint", {"className": "Customer"},
                       constraint="context Customer inv adult: self.âge >= 18 or self.name = 'âge'")
        age = _change("add_attribute", {"className": "Customer"}, name="âge", type="int")
        model = shop()
        del model["elements"]["c1-a2"]
        for edits in ([age, rule], [rule, age]):
            reply, _ = edit("customers have an âge of at least 18", edits, model=model)
            sent = next(o for o in ops(reply) if o["action"] == "add_ocl_constraint")
            assert sent["changes"]["constraint"].endswith("self.age >= 18 or self.name = 'âge'")

    def test_two_names_of_another_script_stay_two(self):
        reply, _ = edit("x", [_change("add_class", className="Заказ VIP"), _change("add_class", className="Клиент VIP")])
        assert [o["changes"]["className"] for o in ops(reply)] == ["ЗаказVIP", "КлиентVIP"]


def test_a_method_may_have_the_name_of_an_attribute():
    total = _change("add_method", {"className": "Order"}, name="total", returnType="float")
    reply, _ = edit("add a method total() to Order", [total])
    assert [o["action"] for o in ops(reply)] == ["add_method"]
    again = _change("add_class", className="Order", methods=[{"name": "total", "returnType": "float"}])
    reply, _ = edit("add a method total() to Order", [again])
    assert [o["action"] for o in ops(reply)] == ["add_method"]


class TestTheSecondAnswerIsCombinedWithTheFirst:
    INVOICE_LINK = _change("add_relationship", {"sourceClass": "Invoice", "targetClass": "Order"}, relationshipType="Association")
    AMOUNT = _change("add_attribute", {"className": "Invoice"}, name="amount", type="float")

    @pytest.mark.parametrize("refused", [INVOICE_LINK, AMOUNT])
    def test_a_refused_edit_is_tried_again_once_its_class_is_there(self, refused):
        reply, calls = edit("orders have invoices", [refused], [ADD_INVOICE])
        assert [o["action"] for o in ops(reply)] == ["add_class", refused["action"]] and len(calls) == 2
        assert "There is no class" not in reply["message"]

    def test_a_refused_edit_that_stays_wrong_is_told_with_its_new_reason(self):
        money = _change("add_attribute", {"className": "Invoice"}, name="amount", type="Money")
        reply, _ = edit("invoices have an amount of money", [money], [ADD_INVOICE])
        assert [o["action"] for o in ops(reply)] == ["add_class"]
        assert "**Money**" in reply["message"] and "There is no class" not in reply["message"]

    def test_a_refused_edit_the_second_answer_writes_otherwise_is_not_sent_twice(self):
        typed = _change("add_attribute", {"className": "Order"}, name="priority", type="Priority", defaultValue="HIGH")
        level = _change("add_class", className="Priority", isEnumeration=True, attributes=[{"name": "HIGH"}])
        better = _change("add_attribute", {"className": "Order"}, name="priority", type="Priority")
        reply, _ = edit("orders have a priority", [typed], [level, better])
        assert [o["action"] for o in ops(reply)] == ["add_class", "add_attribute"]

    @pytest.mark.parametrize("again", ["issues", "pays"])
    def test_two_links_between_the_same_classes_are_two_edits(self, again):
        """The one the second answer left out was neither sent nor told."""
        links = {name: _change("add_relationship", {"sourceClass": "Customer", "targetClass": "Invoice"},
                               relationshipType="Association", name=name) for name in ("issues", "pays")}
        reply, _ = edit("customers issue and pay invoices", list(links.values()), [ADD_INVOICE, links[again]])
        # As when one answer holds all three (the second link is turned, to keep the names of the ends unique).
        first = [links.pop(again), *links.values()]
        assert ops(reply) == ops(edit("customers issue and pay invoices", [ADD_INVOICE, *first])[0])
        assert len(ops(reply)) == 3

    @pytest.mark.parametrize("refused, answered, sent", [
        (["kind"], ["customerKind"], ["customerKind"]),  # the same attribute under a better name
        (["kind", "formerKind"], ["kind"], ["kind", "formerKind"]),  # two attributes of one enumeration
    ])
    def test_an_attribute_of_the_new_enumeration_is_added_under_one_name(self, refused, answered, sent):
        kind = _change("add_class", className="CustomerKind", isEnumeration=True, attributes=[{"name": "PRIVATE"}])

        def typed(name):
            return _change("add_attribute", {"className": "Customer"}, name=name, type="CustomerKind")
        reply, _ = edit("customers have a kind", [typed(n) for n in refused], [kind, *map(typed, answered)])
        assert [o["changes"].get("name") for o in ops(reply)[1:]] == sent
        assert "does not have" not in reply["message"]

    def test_the_reply_does_not_say_that_a_replaced_edit_is_missing(self):
        slip = _change("add_attribute", {"className": "Customers"}, name="phone", type="str")
        reply, _ = edit("add a phone", [slip], [ADD_PHONE])
        assert ops(reply) == [ADD_PHONE] and "Customers" not in reply["message"]

    def test_one_edit_stands_for_one_refused_edit(self):
        slips = [_change("add_attribute", {"className": name}, name="phone", type="str") for name in ("Suppliers", "Customers")]
        reply, _ = edit("add a phone", slips, [ADD_PHONE])
        assert ops(reply) == [ADD_PHONE]
        assert "**Suppliers**" in reply["message"] and "Customers" not in reply["message"]

    @pytest.mark.parametrize("change", [
        _change("modify_class", {"className": "Customer"}, name="Client"),
        _change("add_class", className="Élève"),
    ])
    def test_a_second_answer_may_say_the_name_a_kept_edit_changed(self, change):
        old = change["changes"].get("className") or "Customer"
        phone = _change("add_attribute", {"className": old}, name="phone", type="str")
        reply, _ = edit("change it and add a phone", [change, {**phone, "changes": {"name": "phone", "type": "Tel"}}], [phone])
        assert [o["action"] for o in ops(reply)] == [change["action"], "add_attribute"]
        assert ops(reply)[1]["target"]["className"] in ("Client", "Eleve")

    def test_a_rename_the_second_answer_repeats_is_not_reported(self):
        rename = _change("modify_class", {"className": "Customer"}, name="Client")
        wrong = _change("add_attribute", {"className": "Client"}, name="phone", type="Tel")
        right = _change("add_attribute", {"className": "Client"}, name="phone", type="str")
        reply, _ = edit("rename Customer to Client and add a phone", [rename, wrong], [rename, right])
        assert [o["action"] for o in ops(reply)] == ["modify_class", "add_attribute"]
        assert "could not tell" not in reply["message"]

    def test_a_kept_class_the_second_answer_writes_again_only_gains_members(self):
        fuller = _change("add_class", className="Invoice", attributes=[
            {"name": "number", "type": "str"}, {"name": "amount", "type": "float"}])
        lost = _change("add_attribute", {"className": "Payment"}, name="sum", type="float")
        payment = _change("add_class", className="Payment", attributes=[{"name": "sum", "type": "float"}])
        reply, _ = edit("invoices and payments", [ADD_INVOICE, lost], [fuller, payment])
        sent = ops(reply)
        assert [o["action"] for o in sent] == ["add_class", "add_attribute", "add_class"]
        assert sent[1]["target"]["className"] == "Invoice" and sent[1]["changes"]["name"] == "amount"
        assert "already" not in reply["message"]


def test_an_answer_without_edits_is_not_a_step_that_was_done_already():
    reply, _ = edit("add email to Customer", [])
    assert ops(reply) == [] and "nothingToDo" not in reply
    reply, _ = edit("add email to Customer", [_change("add_attribute", {"className": "Customer"}, name="email", type="str")])
    assert reply["nothingToDo"] is True


class TestAFormOfAnExistingName:
    @pytest.mark.parametrize("said, change", [
        ("Customers", _change("modify_class", {"className": "Customers"}, name="Client")),
        ("Customers", _change("remove_element", {"className": "Customers", "attributeName": "age"})),
        ("emails", _change("remove_element", {"className": "Customer", "attributeName": "emails"})),
    ])
    def test_a_name_in_another_form_is_asked_again(self, said, change):
        right = {**change, "target": {**change["target"], "className": "Customer"}}
        if said == "emails":
            right["target"]["attributeName"] = "email"
        reply, calls = edit(f"change the {said} of the customer", [change], [right])
        assert ops(reply) == [right] and len(calls) == 2

    def test_a_member_of_a_class_that_does_not_exist_is_not_reported_as_removed(self):
        gone = _change("remove_element", {"className": "Supplier", "attributeName": "age"})
        reply, calls = edit("remove the age of Supplier", [gone])
        assert ops(reply) == [] and len(calls) == 1
        assert "couldn't find **Supplier**" in reply["message"]


def _with(*extra, link=None, default=None):
    """The shop with more elements ``(id, name, kind, owner)``; *link*: a class Order is linked to; *default*: of Order.status."""
    model = shop()
    for eid, name, kind, owner in extra:
        model["elements"][eid] = {"id": eid, "name": name, "type": kind, "owner": owner}
    if link:
        model["relationships"]["r2"] = {"id": "r2", "type": "ClassBidirectional", "name": "",
                                        "source": {"element": "c2"}, "target": {"element": link}}
    if default:
        model["elements"]["c2-a2"]["defaultValue"] = default
    return model


def _sent(reply, action, name=None):
    """The one edit of that action (and member or class name) that is sent."""
    found = [o for o in ops(reply) if o["action"] == action and name in (
        None, o.get("changes", {}).get("name"), o.get("changes", {}).get("className"), o["target"].get("attributeName"))]
    assert len(found) == 1, ops(reply)
    return found[0]


class TestAClassBecomesAnEnumerationAndIsUsed:
    LEVEL = ("c9", "Level", "Class", None)
    EDITS = [
        _change("modify_class", {"className": "Level"}, isEnumeration=True),
        _change("add_attribute", {"className": "Level"}, name="LOW"),
        _change("remove_element", {"sourceClass": "Order", "targetClass": "Level"}),
        _change("add_attribute", {"className": "Order"}, name="level", type="Level", defaultValue="low"),
    ]

    @pytest.mark.parametrize("edits", permutations(EDITS))
    def test_every_edit_is_sent_whatever_their_order(self, edits):
        """The attribute was refused, "has the class Level as its type", and its link was gone."""
        reply, calls = edit("make Level an enumeration and use it", list(edits), model=_with(self.LEVEL, link="c9"))
        assert [o["action"] for o in ops(reply)] == [e["action"] for e in edits] and len(calls) == 1
        assert _sent(reply, "add_attribute", "level")["changes"] == {"name": "level", "type": "Level", "defaultValue": "LOW"}
        assert "has the class" not in reply["message"] and "Added value **LOW** to **Level**." in reply["message"]

    @pytest.mark.parametrize("turned", [False, True])
    def test_an_attribute_that_exists_and_a_class_that_is_new_can_use_it_too(self, turned):
        edits = [self.EDITS[0], _change("modify_attribute", {"className": "Order", "attributeName": "number"}, type="Level"),
                 _change("add_class", className="Task", attributes=[{"name": "level", "type": "Level"}])]
        reply, calls = edit("x", edits[::-1] if turned else edits, model=_with(self.LEVEL))
        assert len(ops(reply)) == 3 and len(calls) == 1

    def test_the_type_of_a_class_that_stays_one_is_still_refused(self):
        reply, calls = edit("x", [self.EDITS[3], self.EDITS[2]], model=_with(self.LEVEL, link="c9"))
        assert [o["action"] for o in ops(reply)] == ["remove_element"] and len(calls) == 2
        assert "has the class **Level** as its type" in reply["message"]


class TestARepeatedNameInANewClass:
    @pytest.mark.parametrize("names, kept", [
        (["plate", "color", "plate"], ["plate", "color"]),
        (["total price", "total-price"], ["totalPrice"]),
        (["totalPrice", "total price"], ["totalPrice"]),
    ])
    def test_an_attribute_is_added_once_and_the_reply_says_so(self, names, kept):
        reply, calls = edit("add a car", [_change("add_class", className="Car", attributes=[{"name": n, "type": "str"} for n in names])])
        assert [a["name"] for a in ops(reply)[0]["changes"]["attributes"]] == kept and len(calls) == 1
        assert f"**Car** was to get the attribute **{kept[0]}** more than once, so I added it once." in reply["message"]
        assert reply["message"].splitlines()[0].count("`") == 2 * len(kept)

    def test_a_method_is_added_once(self):
        car = _change("add_class", className="Car", methods=[{"name": "start"}, {"name": "start", "returnType": "int"}])
        reply, _ = edit("add a car", [car])
        assert len(ops(reply)[0]["changes"]["methods"]) == 1 and "the method **start** more than once" in reply["message"]

    @pytest.mark.parametrize("action", ["add_class", "add_enum"])
    @pytest.mark.parametrize("names, kept", [
        (["S", "M", "S"], ["S", "M"]), (["on hold", "ON_HOLD", "on hold"], ["on hold", "ON_HOLD"]), (["A+", "A-", "A+"], ["A+", "A-"]),
    ])
    def test_a_value_is_added_once(self, action, names, kept):
        size = _change(action, className="Size", isEnumeration=True, attributes=[{"name": n} for n in names])
        reply, _ = edit("add sizes", [size])
        assert [a["name"] for a in ops(reply)[0]["changes"]["attributes"]] == kept
        assert f"the value **{kept[0]}** more than once" in reply["message"]
        assert reply["message"].splitlines()[0].endswith(", ".join(f"`{n}`" for n in kept) + ".")

    @pytest.mark.parametrize("edits", [
        [_change("add_attribute", {"className": "OrderStatus"}, name=n) for n in ("Pending", "New")],
        [_change("add_class", className="OrderStatus", isEnumeration=True, attributes=[{"name": "Pending"}, {"name": "New"}])],
        [_change("add_enum", {}, className="OrderStatus", isEnumeration=True, attributes=[{"name": "Pending"}, {"name": "New"}])],
    ])
    def test_a_value_that_differs_only_in_case_is_there_already(self, edits):
        """The editor skips it without a word; the reply said "Added value Pending"."""
        reply, calls = edit("Orders can also be Pending or New", edits)
        assert ops(reply) == [_change("add_attribute", {"className": "OrderStatus"}, name="New")] and len(calls) == 1
        assert "**OrderStatus** already has the value **PENDING**" in reply["message"]
        assert "Pending" not in reply["message"]

    @pytest.mark.parametrize("name", ["In-Progress", "inprogress"])
    def test_a_value_whose_identifier_differs_only_in_case_is_there_too(self, name):
        reply, _ = edit("x", [_change("add_attribute", {"className": "OrderStatus"}, name=n) for n in ("inProgress", name)])
        assert [o["changes"]["name"] for o in ops(reply)] == ["inProgress"] and "already has the value" in reply["message"]

    @pytest.mark.parametrize("edits", [
        [_change("add_attribute", {"className": "OrderStatus"}, name="Pending"),
         _change("modify_attribute", {"className": "Order", "attributeName": "status"}, defaultValue="Pending")],
        [_change("add_class", className="OrderStatus", isEnumeration=True, attributes=[{"name": "Pending"}, {"name": "New"}]),
         _change("add_attribute", {"className": "Customer"}, name="last", type="OrderStatus", defaultValue="Pending")],
        [_change("add_class", className="Customer2", attributes=[{"name": "last", "type": "OrderStatus", "defaultValue": "Pending"}]),
         _change("add_attribute", {"className": "OrderStatus"}, name="Pending")],
    ])
    def test_a_default_is_spelled_as_the_diagram_has_the_value(self, edits):
        """BESSER's generators stop at a default that is no value of the enumeration."""
        reply, _ = edit("x", edits)
        holders = [a for o in ops(reply) for a in (o["changes"], *o["changes"].get("attributes", []))]
        assert [a["defaultValue"] for a in holders if "defaultValue" in a] == ["PENDING"]

    def test_a_value_added_to_an_enumeration_of_the_same_answer_is_called_a_value(self):
        reply, _ = edit("x", [_change("add_class", className="Size", isEnumeration=True, attributes=[{"name": "S"}]),
                              _change("add_attribute", {"className": "Size"}, name="M")])
        assert "Added value **M** to **Size**." in reply["message"]

    def test_a_value_added_later_is_stored_with_its_blank(self):
        reply, _ = edit("x", [_change("add_attribute", {"className": "OrderStatus"}, name="on hold")])
        assert ops(reply)[0]["changes"]["name"] == "on hold"


def _grades(*values):
    """The shop with the enumeration Grade of *values* and Customer.grade of that type."""
    model = _with(("e2", "Grade", "Enumeration", None), *((f"v{i}", v, "ClassAttribute", "e2") for i, v in enumerate(values)))
    model["elements"]["c1-g"] = {
        "id": "c1-g", "type": "ClassAttribute", "owner": "c1", "attributeType": "Grade", "name": "+ grade: Grade"}
    return model


class TestAValueWithASign:
    """A+ was compared as A: the reply said that Grade has it already, and it was never added."""

    BLOOD = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
    CASES = [  # what the enumeration has, what is added
        (["A", "B", "C"], ["A+", "A-"]), (["B", "C"], ["A+", "A-"]), (["B", "C"], ["A+", "A", "A-"]),
        (["Unknown"], BLOOD), (["Unknown"], BLOOD[::-1]), (["A", "B", "AB", "O"], BLOOD),
        (["C", "Java"], ["C++", "C#"]), (["Java", "Python"], ["C++", "C#"]), (["Java", "Python"], ["C#", "C++"]),
        (["C", "Java"], ["c++"]), (["NA", "OK"], ["N/A"]), (["15"], ["1-5"]), (["_15"], ["1-5"]), (["_1", "_2"], ["1.5"]),
    ]

    @staticmethod
    def _add(name, owner="Grade"):
        return _change("add_attribute", {"className": owner}, name=name)

    @pytest.mark.parametrize("has, names", CASES)
    def test_it_is_added_as_written(self, has, names):
        again = _change("add_class", className="Grade", isEnumeration=True, attributes=[{"name": n} for n in names])
        for edits in ([self._add(n) for n in names], [again]):
            reply, calls = edit("x", edits, model=_grades(*has))
            assert ops(reply) == [self._add(n) for n in names] and len(calls) == 1
            assert "already" not in reply["message"]
            assert all(f"Added value **{n}** to **Grade**." in reply["message"] for n in names)

    @pytest.mark.parametrize("has, names", CASES)
    def test_it_is_added_one_request_after_the_other(self, has, names):
        for i, name in enumerate(names):
            reply, _ = edit("x", [self._add(name)], model=_grades(*has, *names[:i]))
            assert ops(reply) == [self._add(name)] and "already" not in reply["message"]

    def test_only_what_is_new_is_added_when_the_enumeration_is_written_again(self):
        again = _change("add_class", className="Grade", isEnumeration=True, attributes=[{"name": n} for n in ("C", "A+", "D")])
        reply, _ = edit("x", [again], model=_grades("A", "B", "C"))
        assert ops(reply) == [self._add("A+"), self._add("D")]

    def test_a_correction_that_repeats_it_adds_it_once(self):
        wrong = _change("add_attribute", {"className": "Customer"}, name="level", type="Foo")
        right = _change("add_attribute", {"className": "Customer"}, name="level", type="Grade", defaultValue="A+")
        for has in (("A", "B"), ("B", "C")):
            reply, calls = edit("x", [self._add("A+"), wrong], [self._add("A+"), self._add("A-"), right], model=_grades(*has))
            assert len(calls) == 2 and [o["changes"]["name"] for o in ops(reply)] == ["A+", "A-", "level"]
            assert ops(reply)[-1]["changes"]["defaultValue"] == "A+"

    @pytest.mark.parametrize("has, names", CASES)
    def test_a_default_is_set_to_the_value_as_written(self, has, names):
        for name in names:
            default = _change("modify_attribute", {"className": "Customer", "attributeName": "grade"}, defaultValue=name)
            added = [self._add(n) for n in names]
            for edits in ([*added, default], [default, *added]):
                reply, calls = edit("x", edits, model=_grades(*has))
                assert len(ops(reply)) == len(names) + 1 and len(calls) == 1
                assert [o["changes"]["defaultValue"] for o in ops(reply) if o["action"] == "modify_attribute"] == [name]

    @pytest.mark.parametrize("has, name, stored", [
        (["A", "A+"], "A+", "A+"), (["A", "A_"], "A-", "A_"), (["C", "C++"], "c++", "C++"), (["OPEN", "PAID"], "Paid", "PAID"),
        (["OPEN", "IN_PROGRESS"], "In Progress", "IN_PROGRESS"),
    ])
    def test_the_same_value_is_still_there_already(self, has, name, stored):
        default = _change("modify_attribute", {"className": "Customer", "attributeName": "grade"}, defaultValue=name)
        reply, _ = edit("x", [self._add(name), default], model=_grades(*has))
        assert [o["changes"] for o in ops(reply)] == [{"defaultValue": stored}]
        assert f"**Grade** already has the value **{stored}**, so I did not add it again." in reply["message"]


class TestTheValuesOfANewEnumeration:
    """+1 and -1 became one value _1 and C# became C: BESSER took the diagram, and the wrong values went into the code."""

    SETS = [["+1", "-1"], ["16:9", "16:10", "4:3"], ["Java", "Python", "C#", "JavaScript"], ["C++"], ["A+", "A-", "B", "C"],
            ["0-17", "18-64", "65+"], ["m", "M"], ["1-5", "15"], ["1.5", "Yes!", "- low", "On hold", "Annulé"]]
    KEPT_APART = [names for names in SETS if names != ["m", "M"]]  # the editor adds no value to an enumeration in another case

    @staticmethod
    def _enumeration(action, names, strict, name="Level"):
        if not strict:
            return _change(action, className=name, isEnumeration=True, attributes=[{"name": n} for n in names])
        return {"action": action, "target": [], "attributes": names, "changes": [
            {"field": "className", "value": name}, {"field": "isEnumeration", "value": "true"}]}

    @staticmethod
    def _edit(action, target, strict, **changes):
        if not strict:
            return _change(action, target, **changes)
        return {"action": action, "target": [{"field": k, "value": v} for k, v in target.items()],
                "changes": [{"field": k, "value": v} for k, v in changes.items()]}

    def _add(self, names, strict, owner="Level"):
        return [self._edit("add_attribute", {"className": owner}, strict, name=n) for n in names]

    @staticmethod
    def _stored(reply, owner="Level"):
        """The values the editor puts in *owner*, in the order in which the edits give them."""
        return [n for o in ops(reply) for n in (
            [a["name"] for a in o["changes"].get("attributes", [])] if o["changes"].get("className") == owner
            else [o["changes"]["name"]] if o["action"] == "add_attribute" and o["target"].get("className") == owner else [])]

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("action", ["add_class", "add_enum"])
    @pytest.mark.parametrize("names", SETS)
    def test_they_are_stored_as_written(self, names, action, strict):
        reply, calls = edit("x", [self._enumeration(action, names, strict)], strict=strict)
        assert self._stored(reply) == names and len(calls) == 1
        assert ", ".join(f"`{n}`" for n in names) in reply["message"] and "once" not in reply["message"]

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("names", SETS)
    def test_they_can_be_added_in_edits_of_their_own(self, names, strict):
        first = self._enumeration("add_class", [], strict)
        reply, calls = edit("x", [first, *self._add(names, strict)], strict=strict)
        assert self._stored(reply) == names and len(calls) == 1 and "already" not in reply["message"]
        assert all(f"**{n}**" in reply["message"] or f"`{n}`" in reply["message"] for n in names)

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("names", KEPT_APART)
    def test_an_enumeration_of_the_diagram_written_again_gets_them(self, names, strict):
        reply, _ = edit("x", [self._enumeration("add_class", names, strict, "Grade")], model=_grades("OTHER"), strict=strict)
        assert self._stored(reply, "Grade") == names and "already" not in reply["message"]

    @pytest.mark.parametrize("names", SETS)
    def test_a_class_turned_into_the_enumeration_gets_them(self, names):
        model = _with(("c9", "Level", "Class", None))
        reply, _ = edit("x", [self._enumeration("add_class", names, True)], model=model, strict=True)
        assert self._stored(reply) == (names if names != ["m", "M"] else ["m"])

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("names", SETS)
    def test_a_default_is_the_value_as_it_is_stored(self, names, strict):
        for name in names:
            new = self._enumeration("add_class", names, strict)
            use = self._edit("add_attribute", {"className": "Order"}, strict, name="level", type="Level", defaultValue=name)
            empty = [self._enumeration("add_class", [], strict), *self._add(names, strict), use]
            for edits in ([new, use], [use, new], empty):
                reply, calls = edit("x", edits, strict=strict)
                assert _sent(reply, "add_attribute", "level")["changes"]["defaultValue"] == name and len(calls) == 1
            later = self._edit("modify_attribute", {"className": "Customer", "attributeName": "grade"}, strict, defaultValue=name)
            reply, calls = edit("x", [later], model=_grades(*names), strict=strict)
            assert [o["changes"] for o in ops(reply)] == [{"defaultValue": name}] and len(calls) == 1

    def test_a_default_that_is_another_value_is_still_refused(self):
        later = _change("modify_attribute", {"className": "Customer", "attributeName": "grade"}, defaultValue="1")
        reply, _ = edit("x", [later], model=_grades("+1", "-1"))
        assert ops(reply) == [] and "its default cannot be **1**" in reply["message"]

    @pytest.mark.parametrize("old", ["-1", "16:9", "1.5", "C#"])
    def test_a_default_follows_the_value_that_gets_the_name_besser_asks_for(self, old):
        model = _grades(old, "B")
        model["elements"]["c1-g"]["defaultValue"] = old
        rename = _change("modify_attribute", {"className": "Grade", "attributeName": old}, name="NEW_NAME")
        reply, _ = edit("x", [rename], model=model)
        assert [o["changes"] for o in ops(reply)] == [{"name": "NEW_NAME"}, {"defaultValue": "NEW_NAME"}]

    def test_a_value_of_the_second_answer_that_differs_in_a_sign_is_added(self):
        wrong = _change("add_attribute", {"className": "Customer"}, name="level", type="Foo")
        right = _change("add_attribute", {"className": "Customer"}, name="level", type="Level", defaultValue="-1")
        first = [self._enumeration("add_class", [], False), *self._add(["+1"], False), wrong]
        reply, _ = edit("x", first, [*self._add(["+1", "-1"], False), right])
        assert self._stored(reply) == ["+1", "-1"] and "already" not in reply["message"]


class TestAnEnumerationUnderTheNameOfAClass:
    """The editor skips a class that is there already; the reply said "Created enumeration"."""

    LEVEL = ("c9", "Level", "Class", None)
    USED = {"className": "Order", "attributeName": "number"}

    @pytest.mark.parametrize("action, target", [("add_enum", USED), ("add_enum", {}), ("add_class", {})])
    def test_a_free_class_becomes_the_enumeration(self, action, target):
        level = _change(action, target, className="Level", isEnumeration=True, attributes=[{"name": "LOW"}, {"name": "HIGH"}])
        reply, calls = edit("x", [level], model=_with(self.LEVEL))
        sent = ops(reply)
        assert sent[0] == _change("modify_class", {"className": "Level"}, isEnumeration=True)
        assert [o["changes"] for o in sent[1:3]] == [{"name": "LOW"}, {"name": "HIGH"}]
        assert [o["changes"] for o in sent[3:]] == ([{"type": "Level"}] if target else [])
        assert "Created" not in reply["message"] and "Updated **Level**: now an enumeration." in reply["message"]
        assert len(calls) == 1

    def test_its_attributes_stay_values_as_they_are_spelled(self):
        """The editor skips Low where the class has LOW, so only Top is new and the default is LOW."""
        edits = [_change("add_class", className="Level", isEnumeration=True, attributes=[{"name": n} for n in ("Low", "Top")]),
                 _change("add_attribute", {"className": "Order"}, name="level", type="Level", defaultValue="Low")]
        reply, _ = edit("x", edits, model=_with(self.LEVEL, ("a9", "LOW", "ClassAttribute", "c9")))
        assert [o["changes"] for o in ops(reply)] == [
            {"isEnumeration": True}, {"name": "Top"}, {"name": "level", "type": "Level", "defaultValue": "LOW"}]
        assert "**Level** already has the value **LOW**" in reply["message"] and "Added value **Low**" not in reply["message"]

    @pytest.mark.parametrize("turned", [False, True])
    def test_a_class_whose_link_the_batch_removes_is_free(self, turned):
        edits = [_change("add_enum", className="Level", attributes=[{"name": "LOW"}]),
                 _change("remove_element", {"sourceClass": "Order", "targetClass": "Level"})]
        reply, _ = edit("x", edits[::-1] if turned else edits, model=_with(self.LEVEL, link="c9"))
        assert sorted(o["action"] for o in ops(reply)) == ["add_attribute", "modify_class", "remove_element"]

    @pytest.mark.parametrize("model, has", [
        (_with(LEVEL, link="c9"), "a relationship with **Order**"),
        (_with(LEVEL, ("a9", "+ rank: int", "ClassAttribute", "c9")), "the attribute **rank**"),
        (_with(LEVEL, ("m9", "+ next(): int", "ClassMethod", "c9")), "the method **next**"),
    ])
    def test_a_class_in_use_stays_one_and_the_reply_says_why(self, model, has):
        reply, calls = edit("x", [_change("add_enum", className="Level", attributes=[{"name": "LOW"}])], model=model)
        assert ops(reply) == [] and len(calls) == 2
        assert reply["message"] == (
            f"**Level** is a class of the diagram with {has}, which an enumeration cannot have, so I did not make it one.")

    def test_a_class_under_the_name_of_an_enumeration_is_not_reported_as_added(self):
        reply, _ = edit("x", [_change("add_class", className="OrderStatus", attributes=[{"name": "code", "type": "str"}])])
        assert ops(reply) == [] and "**OrderStatus** is an enumeration of the diagram" in reply["message"]


class TestTheDefaultOfAMethodParameter:
    """A default travels behind the type, ``float = 0.1``; the check took the whole text for a type and wrote ``any``."""

    DISCOUNT = "+ applyDiscount(rate: float = 0.1, s: OrderStatus = PENDING, note = \"a, b\"): float"
    METHOD = {"className": "Order", "methodName": "applyDiscount"}

    @staticmethod
    def _compact(action, *methods, **pairs):
        fields = [{"field": k, "value": v} for k, v in pairs.items()]
        on_class = action == "add_class"
        return {"action": action, "target": fields, "changes": fields if on_class else [], "methods": list(methods)}

    def _model(self, **row):
        model = _with(("m1", self.DISCOUNT, "ClassMethod", "c2"))
        model["elements"]["m1"].update(row)
        return model

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("action", ["add_method", "add_class"])
    def test_a_new_method_keeps_it(self, action, strict):
        if strict:
            change = self._compact(action, "applyDiscount(rate: float = 0.1, qty: BigInteger = 1) -> float",
                                   className="Order" if action == "add_method" else "Cart")
        else:
            method = {"name": "applyDiscount", "returnType": "float", "parameters": [
                {"name": "rate", "type": "float = 0.1"}, {"name": "qty", "type": "BigInteger = 1"}]}
            change = (_change(action, {"className": "Order"}, **method) if action == "add_method"
                      else _change(action, className="Cart", methods=[method]))
        reply, calls = edit("x", [change], strict=strict)
        changes = ops(reply)[0]["changes"]
        assert [p["type"] for p in changes.get("methods", [changes])[0]["parameters"]] == ["float = 0.1", "int = 1"]
        assert "no type" not in reply["message"] and len(calls) == 1

    @pytest.mark.parametrize("strict, rate, status", [
        (True, "float = 0.1", "OrderStatus = PENDING"), (False, "float = 0.1", "OrderStatus = PENDING"), (False, "float", "OrderStatus")])
    def test_adding_a_parameter_keeps_those_of_the_others(self, strict, rate, status):
        if strict:
            change = self._compact("modify_method", f"applyDiscount(rate: {rate}, s: {status}, code: str) -> float", **self.METHOD)
        else:
            change = _change("modify_method", self.METHOD, parameters=[
                {"name": "rate", "type": rate}, {"name": "s", "type": status}, {"name": "code", "type": "str"}])
        reply, _ = edit("applyDiscount also takes a code", [change], model=self._model(), strict=strict)
        assert [p["type"] for p in ops(reply)[0]["changes"]["parameters"]] == ["float = 0.1", "OrderStatus = PENDING", "str"]
        assert "(rate: float = 0.1, s: OrderStatus = PENDING, code: str)" in reply["message"]

    def test_a_default_can_be_taken_away(self):
        without = [{"name": "rate", "type": "float"}, {"name": "s", "type": "OrderStatus"}]
        model = _with(("m1", "+ applyDiscount(rate: float = 0.1, s: OrderStatus): float", "ClassMethod", "c2"))
        reply, _ = edit("rate has no default", [_change("modify_method", self.METHOD, parameters=without)], model=model)
        assert ops(reply)[0]["changes"]["parameters"] == without

    def test_deleting_an_enumeration_changes_only_the_parameter_of_that_type(self):
        gone = _change("remove_element", {"className": "OrderStatus"})
        reply, _ = edit("delete OrderStatus", [gone], model=self._model())
        assert _sent(reply, "modify_method")["changes"]["parameters"] == [
            {"name": "rate", "type": "float = 0.1"}, {"name": "s", "type": "any"}, {"name": 'note = "a, b"'}]
        assert "no type **OrderStatus**, and its default **PENDING** went with it" in reply["message"]

    @pytest.mark.parametrize("before, after", [
        ('a: int, msg: str = "it\'s"', 'n: int = 1'),
        ('m: dict = {"a": 1, "b": 2}', 't = {"a": 1}'),
        ("x: Money = it's", "y: str = (, z: List[str]"),
        ('sep: str = "\\",", n: int', "end: str = '\"'"),
    ])
    @pytest.mark.parametrize("name, fields", [("+ f({}, s: OrderStatus, {}): str", False), ("+ f({}, s: OrderStatus, {}): str", True)])
    def test_deleting_an_enumeration_leaves_the_rest_of_the_signature_as_it_is(self, before, after, name, fields):
        model = self._model(name=name.format(before, after), signatureInFields=fields)
        reply, _ = edit("delete OrderStatus", [_change("remove_element", {"className": "OrderStatus"})], model=model)
        sent = _sent(reply, "modify_method")["changes"]
        texts = [f"{p['name']}: {p['type']}" if p.get("type") else p["name"] for p in sent["parameters"]]
        if fields:  # there the editor keeps the defaults itself
            assert "is still" not in reply["message"] and [p["type"] for p in sent["parameters"] if p["name"] == "s"] == ["any"]
            assert [t for t in texts if t.split(":")[0] in ("a", "msg", "n", "m", "x", "y")] == [
                t for t in ("a: int", "msg: str", "m: dict", "x: Money", "n: int", "y: str") if t in f"{before}, {after}"]
        else:
            assert ", ".join(texts) == f"{before}, s: any, {after}" and sent["returnType"] == "str"
        assert reply["message"].count("is of type **any**") == 1

    def test_a_method_saved_in_fields_gets_the_type_alone(self):
        """There the editor keeps the default itself and stores the whole text as the type, which BESSER refuses."""
        change = _change("modify_method", self.METHOD, parameters=[
            {"name": "rate", "type": "float = 0.1"}, {"name": "s", "type": "OrderStatus = PENDING"}, {"name": "n", "type": "int = 1"}])
        reply, _ = edit("x", [change], model=self._model(signatureInFields=True))
        assert [p["type"] for p in ops(reply)[0]["changes"]["parameters"]] == ["float", "OrderStatus", "int"]
        assert "The default of the parameter **n** of **Order.applyDiscount** is still empty" in reply["message"]
        assert "**rate** of" not in reply["message"]

    def test_a_method_saved_in_fields_keeps_the_defaults_the_reply_does_not_claim_gone(self):
        model = self._model(signatureInFields=True)
        reply, _ = edit("rate has no default", [_change("modify_method", self.METHOD, parameters=[
            {"name": "rate", "type": "float"}, {"name": "s", "type": "OrderStatus = PENDING"}, {"name": "note", "type": "str"}])],
            model=self._model(name=self.DISCOUNT.replace("note =", "note: str ="), signatureInFields=True))
        assert "**rate** of **Order.applyDiscount** is still **0.1**" in reply["message"]
        reply, _ = edit("delete OrderStatus", [_change("remove_element", {"className": "OrderStatus"})], model=model)
        assert _sent(reply, "modify_method")["changes"]["parameters"] == [
            {"name": "rate", "type": "float"}, {"name": "s", "type": "any"}, {"name": "note"}]
        assert "went with it" not in reply["message"] and "is still" not in reply["message"]


class TestANewClassWithAWrongPart:
    LINK = _change("add_relationship", {"sourceClass": "Task", "targetClass": "Product"}, relationshipType="Association",
                   sourceMultiplicity="0..*", targetMultiplicity="1")
    TO_CUSTOMER = _change("add_relationship", {"sourceClass": "Task", "targetClass": "Customer"}, relationshipType="Association",
                          sourceMultiplicity="0..*", targetMultiplicity="1")

    @staticmethod
    def _task(**attribute):
        return _change("add_class", className="Task", attributes=[{"name": "title", "type": "str"}, attribute])

    @pytest.mark.parametrize("second", [LLMPredictionError("provider down"), []])
    def test_a_link_that_is_sent_after_all_is_not_refused_in_the_reply(self, second):
        reply, _ = edit("add tasks", [self._task(name="prio", type="int", defaultValue="high"), self.LINK], second)
        assert [o["action"] for o in ops(reply)] == ["add_class", "add_relationship"]
        assert "I left that default out" in reply["message"] and "There is no class" not in reply["message"]

    @pytest.mark.parametrize("second", [[TO_CUSTOMER], None, LLMPredictionError("provider down")])
    def test_a_class_goes_in_without_the_attribute_typed_by_a_class(self, second):
        first = [self._task(name="owner", type="Customer"), self.LINK]
        reply, calls = edit("add tasks with an owner", first, second or first)
        sent = ops(reply)
        assert [a["name"] for a in _sent(reply, "add_class", "Task")["changes"]["attributes"]] == ["title"]
        assert sent[0]["action"] == "add_class"
        links = [o for o in sent if o["action"] == "add_relationship"]
        assert self.LINK in links and (self.TO_CUSTOMER in links) is (second == [self.TO_CUSTOMER]) and len(calls) == 2
        assert "**Task.owner** has the class **Customer** as its type" in reply["message"]
        assert "I left that attribute out" in reply["message"] and "There is no class" not in reply["message"]


class TestADefaultOfANewEnumeration:
    USE = _change("add_attribute", {"className": "Order"}, name="priority", type="Priority", defaultValue="URGENT")
    ENUM = _change("add_class", className="Priority", isEnumeration=True, attributes=[{"name": "LOW"}, {"name": "HIGH"}])
    REASON = "**Order.priority** is of type **Priority**, so its default cannot be **URGENT**; I left that default out."

    @pytest.mark.parametrize("edits", [[USE, ENUM], [ENUM, USE]])
    @pytest.mark.parametrize("second", [None, [USE], LLMPredictionError("provider down"),
                                        [_change("add_attribute", {"className": "Order"}, name="note", type="str")]])
    def test_a_default_that_does_not_fit_is_left_out_with_the_reason(self, edits, second):
        reply, calls = edit("orders get a priority", edits, second or edits)
        assert _sent(reply, "add_attribute", "priority")["changes"] == {"name": "priority", "type": "Priority"}
        assert self.REASON in reply["message"] and "default URGENT" not in reply["message"] and len(calls) == 2

    @pytest.mark.parametrize("edits", [[USE, ENUM], [ENUM, USE]])
    @pytest.mark.parametrize("better, value", [
        (_change("add_attribute", {"className": "Order"}, name="priority", type="Priority", defaultValue="HIGH"), "HIGH"),
        (_change("modify_attribute", {"className": "Order", "attributeName": "priority"}, defaultValue="HIGH"), "HIGH"),
        (_change("add_attribute", {"className": "Priority"}, name="URGENT"), "URGENT"),
    ])
    def test_the_second_answer_can_give_a_better_one(self, edits, better, value):
        reply, _ = edit("orders get a priority", edits, [better])
        assert _sent(reply, "add_attribute", "priority")["changes"]["defaultValue"] == value
        assert all(o["action"] != "modify_attribute" for o in ops(reply)) and "cannot be" not in reply["message"]

    def test_each_default_of_a_new_class_is_named(self):
        task = _change("add_class", className="Task", attributes=[
            {"name": "done", "type": "bool", "defaultValue": "no"}, {"name": "state", "type": "OrderStatus", "defaultValue": "NEW"}])
        reply, _ = edit("add tasks", [task])
        assert [a.get("defaultValue") for a in ops(reply)[0]["changes"]["attributes"]] == [None, None]
        assert "cannot be **no**" in reply["message"] and "cannot be **NEW**" in reply["message"]


class TestWhatTheEditsLeaveBehind:
    """An edit of one element makes another one invalid: BESSER refuses the whole diagram for it."""

    RENAME = _change("modify_attribute", {"className": "OrderStatus", "attributeName": "PENDING"}, name="NEW")
    STATUS = {"className": "Order", "attributeName": "status"}

    def test_a_default_follows_its_renamed_value(self):
        reply, _ = edit("rename PENDING to NEW", [self.RENAME], model=_with(default="PENDING"))
        assert ops(reply) == [self.RENAME, _change("modify_attribute", self.STATUS, defaultValue="NEW")]
        assert "Updated attribute **status** in **Order**: default NEW." in reply["message"]

    @pytest.mark.parametrize("turned", [False, True])
    def test_a_default_set_in_the_same_batch_follows_too(self, turned):
        edits = [self.RENAME, _change("modify_attribute", self.STATUS, defaultValue="PENDING")]
        reply, calls = edit("x", edits[::-1] if turned else edits)
        assert _sent(reply, "modify_attribute", "status")["changes"] == {"defaultValue": "NEW"} and len(calls) == 1

    def test_the_default_of_a_removed_value_goes_with_it(self):
        gone = _change("remove_element", {"className": "OrderStatus", "attributeName": "PENDING"})
        reply, _ = edit("remove PENDING", [gone], model=_with(default="PENDING"))
        assert reply["modifications"][1]["changes"] == {"defaultValue": ""}
        assert "had the default **PENDING**, which does not fit **OrderStatus** any more" in reply["message"]

    @pytest.mark.parametrize("type_name, default", [("int", ""), ("str", None), ("OrderStatus", None)])
    def test_a_default_the_new_type_cannot_have_goes(self, type_name, default):
        change = _change("modify_attribute", self.STATUS, type=type_name, isOptional=True)
        reply, _ = edit("x", [change], model=_with(default="PENDING"))
        assert reply["modification"]["changes"].get("defaultValue") == default
        assert ("had the default" in reply["message"]) is (default == "")

    def test_an_edit_elsewhere_leaves_a_default_alone(self):
        reply, _ = edit("add phone to Customer", [ADD_PHONE], model=_with(default="CANCELLED"))
        assert ops(reply) == [ADD_PHONE]

    def test_what_used_a_deleted_enumeration_gets_a_type_that_exists(self):
        model = _with(("m1", "+ move(to: OrderStatus = PENDING, n: int): OrderStatus", "ClassMethod", "c2"),
                      ("m2", "+ close(): bool", "ClassMethod", "c2"))
        gone = _change("remove_element", {"className": "OrderStatus"})
        reply, _ = edit("delete OrderStatus", [gone], model=model)
        assert ops(reply) == [
            gone, _change("modify_attribute", self.STATUS, type="str"),
            _change("modify_method", {"className": "Order", "methodName": "move"}, returnType="any",
                    parameters=[{"name": "to", "type": "any"}, {"name": "n", "type": "int"}])]
        assert "**Order.status** was of type **OrderStatus**, which is gone, so it holds text now." in reply["message"]

    def test_a_deleted_enumeration_that_is_replaced_keeps_its_users(self):
        reply, _ = edit("x", [_change("remove_element", {"className": "OrderStatus"}),
                              _change("add_class", className="OrderStatus", isEnumeration=True, attributes=[{"name": "PENDING"}])],
                        model=_with(default="PENDING"))
        assert [o["action"] for o in ops(reply)] == ["remove_element", "add_class"]

    @pytest.mark.parametrize("method", [
        _change("add_method", {"className": "Order"}, name="load", returnType="List[str]",
                parameters=[{"name": "data", "type": "Dict[str, int]"}, {"name": "of", "type": "customer"}]),
        _change("add_class", className="Import", methods=[{"name": "load", "returnType": "List[str]", "parameters": [
            {"name": "data", "type": "Dict[str, int]"}, {"name": "of", "type": "customer"}]}]),
    ])
    def test_a_type_no_method_can_have_becomes_any_and_is_told(self, method):
        reply, calls = edit("x", [method])
        changes = ops(reply)[0]["changes"]
        load = changes["methods"][0] if "methods" in changes else changes
        assert [p["type"] for p in load["parameters"]] == ["any", "Customer"] and load["returnType"] == "any"
        assert "**data** of" in reply["message"] and "no type **Dict[str, int]**" in reply["message"] and len(calls) == 1

    def test_the_old_name_of_a_renamed_method_is_free(self):
        model = _with(("m1", "+ total(): float", "ClassMethod", "c2"))
        reply, _ = edit("x", [_change("modify_method", {"className": "Order", "methodName": "total"}, name="sum"),
                              _change("add_method", {"className": "Order"}, name="total", returnType="int")], model=model)
        assert [o["action"] for o in ops(reply)] == ["modify_method", "add_method"]
