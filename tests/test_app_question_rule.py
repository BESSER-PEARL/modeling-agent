"""A question about the generated app is answered in the chat, never a run.

"How do I run this app on my computer?" after a Spec-Driven run was routed to an
edit run: 16 turns, 0.35 USD, reported as "updated, never started" (production
run 8140b439, 2 December 2026). The rule lives in the section of the rulebook
that defines the generation route; the scoreboard rows in
tests/routing_eval/cases/change_target.jsonl measure it against the model.
"""

from prompts.classifier import SYSTEM_PROMPT


def _generation_section() -> str:
    return SYSTEM_PROMPT.split("# 2. generation_intent")[1].split("# 3.")[0]


def test_the_generation_section_says_a_question_is_answered():
    [rule] = [line for line in _generation_section().splitlines() if line.startswith("QUESTIONS:")]
    assert "modeling_help_intent" in rule
    assert "never generation_intent" in rule


def test_a_request_worded_as_a_question_stays_a_request():
    [rule] = [line for line in _generation_section().splitlines() if line.startswith("QUESTIONS:")]
    assert "worded as a question" in rule


def test_a_question_whether_the_app_offers_a_feature_asks_for_it():
    # "can ppl sign in with google on it now" after a run was answered in the chat
    # (rule-smart-followup-02, 0 of 2 on Claude Haiku) once the rule covered every question.
    [rule] = [line for line in _generation_section().splitlines() if line.startswith("QUESTIONS:")]
    assert "offers a feature" in rule and "FOLLOW-UP" in rule
