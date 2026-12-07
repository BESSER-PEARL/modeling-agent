"""Design flaws of a generated class diagram and GUI that each cost the code
agent turns or shipped a visible defect (one free-tier session):

* one enumeration mixing literal styles (``reviewer``, ``PCMember``);
* a three-column grid nested in each column of another three-column grid,
  one card each, so every card rendered ~50 px wide;
* two attributes of one class flagged as the identifier, while the classes
  with an obvious identifier had none (the flags form ONE combined key);
* a shortcut association beside a path that already reaches the same class,
  bookkeeping timestamps as required data, a metric card filtered on the
  current year as a literal, several controls opening the same dialog and
  menus listing the pages in a different order per page (prompt rules).

Neutral examples only.
"""

import diagram_handlers.types.class_diagram_handler as handler_mod
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from prompts import class_diagram as class_prompts
from schemas.class_diagram import AttributeSpec
from schemas.compact_class_diagram import (
    COMPACT_ENCODING_RULES,
    CompactClassSpec,
    CompactRelationshipSpec,
    CompactSystemClassSpec,
)
from schemas.requirements import RealizationSpec

GEN_PROMPT = class_prompts.SYSTEM_GENERATION_PROMPT
REASONING = class_prompts.reasoning_prompt("an order system")


# ---------------------------------------------------------------------------
# Enumeration literals: one naming style per enumeration
# ---------------------------------------------------------------------------

def _enum_spec(literals, default=None, constraints=()):
    return {
        "classes": [
            {"className": "Priority", "isEnumeration": True,
             "attributes": [{"name": n} for n in literals]},
            {"className": "Ticket", "attributes": [
                {"name": "priority", "type": "Priority", "defaultValue": default}]},
        ],
        "relationships": [],
        "constraints": list(constraints),
    }


def _literals(spec):
    return [a["name"] for a in spec["classes"][0]["attributes"]]


class TestEnumLiteralStyle:
    def test_mixed_styles_become_upper_snake_case(self):
        spec = _enum_spec(["low", "Medium", "veryHigh", "URGENT", "PCReview"], default="veryHigh")
        renamed = ClassDiagramHandler(None)._unify_enum_literal_style(spec, "")
        assert _literals(spec) == ["LOW", "MEDIUM", "VERY_HIGH", "URGENT", "PC_REVIEW"]
        assert spec["classes"][1]["attributes"][0]["defaultValue"] == "VERY_HIGH"
        assert renamed == {"Priority": {
            "low": "LOW", "Medium": "MEDIUM", "veryHigh": "VERY_HIGH", "PCReview": "PC_REVIEW"}}

    def test_one_style_is_left_alone(self):
        handler = ClassDiagramHandler(None)
        for literals in (["Low", "Medium", "High"], ["low", "veryHigh"], ["LOW", "VERY_HIGH"]):
            spec = _enum_spec(literals)
            assert handler._unify_enum_literal_style(spec, "") == {}
            assert _literals(spec) == literals

    def test_a_literal_a_rule_names_is_left_alone(self):
        rule = "context Ticket inv notLow: self.priority <> Priority::low"
        spec = _enum_spec(["low", "Medium"], constraints=[{"context": "Ticket", "expression": rule}])
        handler = ClassDiagramHandler(None)
        assert handler._unify_enum_literal_style(spec, handler._member_references(spec)) == {}
        assert _literals(spec) == ["low", "Medium"]

    def test_colliding_literals_are_left_alone(self):
        spec = _enum_spec(["veryHigh", "VERY_HIGH"])
        assert ClassDiagramHandler(None)._unify_enum_literal_style(spec, "") == {}
        assert _literals(spec) == ["veryHigh", "VERY_HIGH"]

    def test_through_generation_with_its_realization(self, monkeypatch):
        compact = CompactSystemClassSpec(
            name="Helpdesk",
            classes=[
                CompactClassSpec(n="Priority", a=["low", "Medium", "veryHigh"], m=[], k="enum"),
                CompactClassSpec(n="Ticket", a=["title: str", "priority: Priority"], m=[], k=""),
            ],
            rels=[], ocl=[],
            realizations=[RealizationSpec(requirement="R1", elements=["Priority.veryHigh"])],
        )
        monkeypatch.setattr(handler_mod, "COMPACT_SPEC_ENABLED", True)
        monkeypatch.setattr(handler_mod, "extract_requirements", lambda handler, text: [
            {"id": "R1", "kind": "data", "text": "A ticket can be very high priority"}])
        monkeypatch.setattr(handler_mod, "extraction_model", lambda handler: "model")
        handler = ClassDiagramHandler(None)
        monkeypatch.setattr(handler, "predict_two_pass_structured", lambda **kw: compact)

        result = handler.generate_complete_system(
            "a helpdesk", raw_request="a helpdesk", record_requirements=True)

        enum = next(c for c in result["systemSpec"]["classes"] if c["className"] == "Priority")
        assert [a["name"] for a in enum["attributes"]] == ["LOW", "MEDIUM", "VERY_HIGH"]
        assert result["realizations"] == [{"requirement": "R1", "elements": [
            {"type": "EnumerationLiteral", "name": "VERY_HIGH", "owner": "Priority"}]}]


# ---------------------------------------------------------------------------
# The external-identifier flag: the flagged attributes form one key
# ---------------------------------------------------------------------------

class TestExternalIdMeaning:
    def test_prompt_says_the_flags_form_one_key(self):
        assert ("The flagged attributes of a class TOGETHER form its key, so flag ONE "
                "attribute per class") in GEN_PROMPT
        assert "two flags make the values unique only as a pair" in GEN_PROMPT

    def test_prompt_flags_the_identifier_the_domain_plainly_uses(self):
        assert "else the attribute its domain plainly identifies it by" in GEN_PROMPT

    def test_prompt_sends_further_uniqueness_to_an_invariant(self):
        assert "A further attribute that must be unique ON ITS OWN is not flagged" in GEN_PROMPT
        assert "Customer.allInstances()->isUnique(username)" in GEN_PROMPT

    def test_reasoning_plans_one_identifier(self):
        assert "Plan isExternalId on that ONE attribute" in REASONING

    def test_schemas_describe_the_combined_key(self):
        assert "together form its key" in AttributeSpec.model_fields["isExternalId"].description
        assert "together form its key" in CompactClassSpec.model_fields["a"].description
        assert "usually one per class" in COMPACT_ENCODING_RULES
        assert "its value must be unique" not in AttributeSpec.model_fields["isExternalId"].description


# ---------------------------------------------------------------------------
# Prompt rules: shortcut links, bookkeeping timestamps
# ---------------------------------------------------------------------------

class TestClassPromptRules:
    def test_no_shortcut_link_beside_a_path(self):
        assert "NO SHORTCUT LINKS" in GEN_PROMPT
        assert "Add a direct link only when the two may legitimately differ" in GEN_PROMPT
        assert "plan no direct link between them unless the two may differ" in REASONING

    def test_timestamps_are_not_asked_for(self):
        assert "include timestamps" not in GEN_PROMPT
        assert "(timestamps," not in GEN_PROMPT
        assert ("No record-keeping timestamps (createdAt, updatedAt) unless the user asks "
                "for them") in GEN_PROMPT
