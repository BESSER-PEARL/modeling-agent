"""Tests for the confirmation flow helper functions."""

import pytest
import sys
from unittest.mock import MagicMock, patch


# Optionally stub out the besser.agent / baf module hierarchies when the
# real packages aren't installed locally. ``setdefault`` is not enough here:
# it leaves the (mocked) entry in sys.modules for the rest of the pytest
# run, which poisons later test files that legitimately need the real
# ``protocol`` / ``session_helpers`` / ``baf.core`` modules.
#
# Only inject a stub when the import genuinely fails — that way a developer
# with the real packages installed gets the real packages, and a developer
# without them still gets the test to collect.
def _stub_if_missing(mod_name):
    try:
        __import__(mod_name)
    except ImportError:
        # Walk the dotted path so that intermediate packages (e.g. ``baf``
        # for ``baf.core.session``) also exist as importable mock modules.
        parts = mod_name.split('.')
        for i in range(1, len(parts) + 1):
            sub = '.'.join(parts[:i])
            sys.modules.setdefault(sub, MagicMock())


for _name in (
    'besser.agent.core.session',
    'baf.core.session',
    'protocol.adapters',
    'conversation.session_helpers',
):
    _stub_if_missing(_name)

from app.confirmation import (
    keyword_matches,
    REPLACE_KEYWORDS,
    KEEP_KEYWORDS,
    CANCEL_KEYWORDS,
    NEW_TAB_KEYWORDS,
)
from utilities.model_utils import model_has_elements
from app import confirmation
from common import pending_dialogs
from common.pending_dialogs import PENDING_COMPLETE_SYSTEM
from common.session_keys import UNIFIED_CLASSIFICATION
from routing.unified_classifier import UnifiedClassification
from tests.conftest import FakeSession, make_v2_payload


# =============================================================================
# keyword_matches — whole-word keywords
# =============================================================================


class TestKeywordMatchesWholeWord:
    """Keywords in _WHOLE_WORD_KEYWORDS ('no', 'yes', 'add', 'keep') use \\b matching."""

    def test_no_standalone(self):
        assert keyword_matches("no", "no") is True

    def test_no_in_sentence(self):
        assert keyword_matches("no", "no thanks") is True

    def test_no_does_not_match_inside_word(self):
        assert keyword_matches("no", "nothing") is False

    def test_no_does_not_match_note(self):
        assert keyword_matches("no", "please note this") is False

    def test_no_does_not_match_another(self):
        assert keyword_matches("no", "another option") is False

    def test_no_does_not_match_innovation(self):
        assert keyword_matches("no", "innovation is key") is False

    def test_yes_standalone(self):
        assert keyword_matches("yes", "yes") is True

    def test_yes_in_sentence(self):
        assert keyword_matches("yes", "yes please") is True

    def test_yes_does_not_match_eyes(self):
        assert keyword_matches("yes", "close your eyes") is False

    def test_add_standalone(self):
        assert keyword_matches("add", "add it") is True

    def test_add_does_not_match_address(self):
        assert keyword_matches("add", "update address") is False

    def test_add_does_not_match_added(self):
        assert keyword_matches("add", "I added it") is False

    def test_keep_standalone(self):
        assert keyword_matches("keep", "keep it") is True

    def test_keep_does_not_match_keeper(self):
        assert keyword_matches("keep", "the keeper") is False

    def test_keep_does_not_match_keeping(self):
        assert keyword_matches("keep", "keeping track") is False

    def test_no_case_sensitive(self):
        # The function does not lowercase internally — the caller does.
        # "No" should not match with \bno\b because 'N' != 'n'.
        assert keyword_matches("no", "No way") is False

    def test_yes_at_end_of_sentence(self):
        assert keyword_matches("yes", "I think yes") is True

    def test_no_with_punctuation(self):
        assert keyword_matches("no", "no, I don't want that") is True


# =============================================================================
# keyword_matches — partial-match (substring) keywords
# =============================================================================


class TestKeywordMatchesPartial:
    """All keywords now use whole-word/whole-phrase boundary matching.

    Reconciled to feature behavior (commit 7161fdd, a [BLOCKER] safety fix):
    keyword_matches() used to substring-match, which read 'replace' inside
    'do not replace' and let stray edit verbs cause silent data loss during a
    pending confirmation. It's now always \\b-bounded regex matching — there
    is no longer a distinct "_WHOLE_WORD_KEYWORDS" subset (that set was
    removed entirely), so words like "replacement"/"cancellation" no longer
    match their shorter root keyword.
    """

    def test_replace_standalone(self):
        assert keyword_matches("replace", "replace") is True

    def test_replace_in_sentence(self):
        assert keyword_matches("replace", "please replace it") is True

    def test_replace_as_substring(self):
        # Whole-word match: "replace" inside "replacement" no longer matches
        # (this is the exact false positive the [BLOCKER] fix eliminated).
        assert keyword_matches("replace", "replacement needed") is False

    def test_cancel_standalone(self):
        assert keyword_matches("cancel", "cancel") is True

    def test_cancel_in_sentence(self):
        assert keyword_matches("cancel", "I want to cancel") is True

    def test_cancel_as_substring(self):
        # Whole-word match: "cancel" inside "cancellation" no longer matches.
        assert keyword_matches("cancel", "cancellation") is False

    def test_overwrite_match(self):
        assert keyword_matches("overwrite", "overwrite the old model") is True

    def test_merge_match(self):
        assert keyword_matches("merge", "merge them together") is True

    def test_new_one_match(self):
        assert keyword_matches("new one", "start a new one") is True

    def test_never_mind_match(self):
        assert keyword_matches("never mind", "never mind that") is True

    def test_start_fresh_match(self):
        assert keyword_matches("start fresh", "let's start fresh") is True

    def test_no_match_for_unrelated(self):
        assert keyword_matches("replace", "hello world") is False

    def test_cancel_no_match(self):
        assert keyword_matches("cancel", "hello") is False


# =============================================================================
# model_has_elements
# =============================================================================


class TestModelHasElements:
    """Tests for model_has_elements()."""

    def test_none_returns_false(self):
        assert model_has_elements(None) is False

    def test_empty_dict_returns_false(self):
        assert model_has_elements({}) is False

    def test_dict_without_elements_key_returns_false(self):
        assert model_has_elements({"relationships": {}}) is False

    def test_dict_with_empty_elements_returns_false(self):
        assert model_has_elements({"elements": {}}) is False

    def test_dict_with_non_dict_elements_returns_false(self):
        assert model_has_elements({"elements": []}) is False
        assert model_has_elements({"elements": "not a dict"}) is False
        assert model_has_elements({"elements": 42}) is False

    def test_dict_with_populated_elements_returns_true(self):
        assert model_has_elements({
            "elements": {
                "cls-1": {"id": "cls-1", "name": "User", "type": "Class"},
            }
        }) is True

    def test_dict_with_multiple_elements_returns_true(self):
        assert model_has_elements({
            "elements": {
                "cls-1": {"id": "cls-1", "name": "User"},
                "cls-2": {"id": "cls-2", "name": "Order"},
            }
        }) is True

    def test_non_dict_input_returns_false(self):
        assert model_has_elements("not a dict") is False
        assert model_has_elements(123) is False
        assert model_has_elements([]) is False

    def test_elements_none_returns_false(self):
        assert model_has_elements({"elements": None}) is False


# =============================================================================
# Keyword lists are non-empty
# =============================================================================


class TestKeywordListsNonEmpty:
    """Ensure the keyword lists are defined and populated."""

    def test_replace_keywords_non_empty(self):
        assert isinstance(REPLACE_KEYWORDS, list)
        assert len(REPLACE_KEYWORDS) > 0

    def test_keep_keywords_non_empty(self):
        assert isinstance(KEEP_KEYWORDS, list)
        assert len(KEEP_KEYWORDS) > 0

    def test_cancel_keywords_non_empty(self):
        assert isinstance(CANCEL_KEYWORDS, list)
        assert len(CANCEL_KEYWORDS) > 0

    def test_new_tab_keywords_non_empty(self):
        assert isinstance(NEW_TAB_KEYWORDS, list)
        assert len(NEW_TAB_KEYWORDS) > 0

    def test_replace_keywords_are_strings(self):
        assert all(isinstance(k, str) for k in REPLACE_KEYWORDS)

    def test_keep_keywords_are_strings(self):
        assert all(isinstance(k, str) for k in KEEP_KEYWORDS)

    def test_cancel_keywords_are_strings(self):
        assert all(isinstance(k, str) for k in CANCEL_KEYWORDS)

    def test_new_tab_keywords_are_strings(self):
        assert all(isinstance(k, str) for k in NEW_TAB_KEYWORDS)

    def test_known_replace_keywords_present(self):
        assert "replace" in REPLACE_KEYWORDS
        assert "yes" in REPLACE_KEYWORDS

    def test_known_keep_keywords_present(self):
        assert "keep" in KEEP_KEYWORDS
        # 'no' moved to the WEAK tier (short-message-only) and 'add' was
        # removed outright: both consumed real pivot messages like
        # "no, just add an email attribute to Customer" as a KEEP answer,
        # discarding the user's actual instruction.
        from app.confirmation import _WEAK_KEEP_KEYWORDS, _WEAK_KEEP_MAX_WORDS
        assert "no" not in KEEP_KEYWORDS
        assert "add" not in KEEP_KEYWORDS
        assert "no" in _WEAK_KEEP_KEYWORDS
        assert _WEAK_KEEP_MAX_WORDS <= 5

    def test_known_cancel_keywords_present(self):
        assert "cancel" in CANCEL_KEYWORDS

    def test_known_new_tab_keywords_present(self):
        assert "new tab" in NEW_TAB_KEYWORDS


# =============================================================================
# The destructive-edit question applies only on a click or a bare yes
# =============================================================================

_DELETING_PLAN = {"action": "modify_model", "modifications": [{"action": "remove_class"}]}


def _answer_destructive(message, verdict, session=None):
    """Answer an open 'this change would remove most of your model' question.
    Returns (handled, payloads, messages, session)."""
    if session is None:
        session = FakeSession(make_v2_payload(message))
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {
            "destructive_modify": True, "diagram_type": "ClassDiagram",
            "precomputed_payload": _DELETING_PLAN,
        })
    else:
        session.event = FakeSession(make_v2_payload(message)).event
    session.set(UNIFIED_CLASSIFICATION, verdict)
    payloads, messages = [], []
    with patch.object(confirmation, "reply_payload", lambda _s, p: payloads.append(p)), \
         patch.object(confirmation, "reply_message", lambda _s, m: messages.append(m)):
        handled = confirmation.handle_pending_system_confirmation(session)
    return handled, payloads, messages, session


def _verdict(answer, intent="modify_model_intent"):
    return UnifiedClassification(
        intent=intent, reason="stub", pending_flow_action="answer", pending_flow_answer=answer)


class TestDestructiveConfirmation:
    @pytest.mark.parametrize("message", ["confirm", "Yes", "ok!", "oui", "ja", "sí", "yes ok"])
    def test_a_click_or_a_bare_yes_applies_the_plan(self, message):
        handled, payloads, _messages, session = _answer_destructive(message, _verdict("confirm"))
        assert handled
        assert payloads == [_DELETING_PLAN]
        assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)

    @pytest.mark.parametrize("message, answer", [
        ("nee, net läschen", "confirm"),                 # a refusal the classifier misread
        ("replace the Book class by Novel", "replace"),  # 'replace' is no answer to this question
        ("yes go ahead, delete them", "confirm"),        # long: re-asked, not re-planned
    ])
    def test_anything_else_asks_again_with_the_buttons(self, message, answer):
        """A refusal read as 'confirm' (or 'replace') applied the deleting plan;
        'yes, delete them all' with a modify intent re-planned the edit instead."""
        handled, payloads, messages, session = _answer_destructive(message, _verdict(answer))
        assert handled
        assert _DELETING_PLAN not in payloads and messages == []
        assert [a["prompt"] for a in payloads[0]["suggestedActions"]] == ["confirm", "cancel"]
        assert pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)

    def test_a_second_unclear_reply_cancels(self):
        _, _, _, session = _answer_destructive("yes go ahead, delete them", _verdict("confirm"))
        handled, payloads, messages, session = _answer_destructive(
            "sure, do it", _verdict("confirm"), session)
        assert handled and payloads == []
        assert messages and "no changes" in messages[0].lower()
        assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)

    def test_the_classifier_can_cancel_a_yes(self):
        handled, payloads, messages, session = _answer_destructive("ok", _verdict("cancel"))
        assert handled and payloads == []
        assert "no changes" in messages[0].lower()
        assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
