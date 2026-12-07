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

from prompts import class_diagram as class_prompts
from schemas.class_diagram import AttributeSpec
from schemas.compact_class_diagram import COMPACT_ENCODING_RULES, CompactClassSpec

GEN_PROMPT = class_prompts.SYSTEM_GENERATION_PROMPT
REASONING = class_prompts.reasoning_prompt("an order system")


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
