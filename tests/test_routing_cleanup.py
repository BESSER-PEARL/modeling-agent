"""Behavioral pins for the intent-routing cleanup (architecture review).

Covers the composition-level behaviors the per-guard unit tests never did:

  * Confirmation pivots: a long "no, just add an email attribute…" typed at
    the replace/keep prompt is a NEW REQUEST, not a keep answer (the old
    KEEP_KEYWORDS contained 'no' and 'add', so the pivot was swallowed and
    the user's instruction discarded). A short "no" still answers keep.
  * Config-flow suppression: while a REAL generator config flow is pending
    (e.g. Django project-name Q&A), answer-shaped verdicts (decline /
    fallback / generation) stay in generation_state instead of routing away
    and orphaning the flow; a clear pivot to modify/create still routes.
  * Structured smart-gen recency: a completed smart generation sets
    LAST_SMART_GEN_AT, and the classifier renders a structured
    'RECENT SMART GENERATION' line from it (no reply-copy grepping).
  * Registry sync: the two _DETERMINISTIC_GENERATOR_TYPES Literals (unified
    classifier vs dispatch schema) must stay identical.
"""
import time
import types
from dataclasses import replace as _dc_replace  # noqa: F401
from typing import get_args

from unittest.mock import patch, MagicMock

import pytest

from app import confirmation
from app.confirmation import handle_pending_system_confirmation
from conversation.session_helpers import json_intent_matches
from common.session_keys import (
    LAST_SMART_GEN_AT,
    UNIFIED_CLASSIFICATION,
)
from common.pending_dialogs import (
    PENDING_COMPLETE_SYSTEM,
    PENDING_GENERATOR_TYPE,
)
from routing.unified_classifier import UnifiedClassification, _build_user_block
from protocol.types import AssistantRequest, WorkspaceContext

from tests.conftest import FakeSession
from common import pending_dialogs


def _uc(intent, flow_action=None, flow_answer=None):
    return UnifiedClassification(
        intent=intent, reason="stub",
        pending_flow_action=flow_action, pending_flow_answer=flow_answer,
    )


def _req(message):
    return AssistantRequest(
        message=message,
        context=WorkspaceContext(active_diagram_type="ClassDiagram"),
    )


# ---------------------------------------------------------------------
# Confirmation pivots (KEEP_KEYWORDS two-tier fix)
# ---------------------------------------------------------------------

_PENDING = {
    "operation": {},
    "default_mode": "complete_system",
    "operation_request": "create a shop system",
    "can_add_tab": False,
}


class TestConfirmationPivots:
    def _run(self, message):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, dict(_PENDING))
        executed = {}
        with patch.object(confirmation, "parse_assistant_request",
                          return_value=_req(message)), \
             patch.object(confirmation, "reply_message"), \
             patch.object(confirmation, "reply_payload"), \
             patch.object(confirmation, "execute_model_operation",
                          side_effect=lambda **kw: executed.update(kw) or None):
            handled = handle_pending_system_confirmation(session)
        return handled, executed, session

    def test_long_pivot_with_no_and_add_is_a_new_request(self):
        handled, executed, session = self._run(
            "no, just add an email attribute to Customer")
        assert handled is False              # falls through to normal routing
        assert executed == {}                # stored create NOT executed
        assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)  # pending cleared

    def test_short_no_still_answers_keep(self):
        handled, executed, session = self._run("no")
        assert handled is True
        assert executed.get("_replace_existing") is False  # keep-mode

    def test_explicit_keep_negation_still_keeps(self):
        # Longer than the weak-tier gate, but contains the explicit 'keep'.
        handled, executed, session = self._run(
            "no, keep my model, do not replace it")
        assert handled is True
        assert executed.get("_replace_existing") is False

    def _run_with_verdict(self, message, uc):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, dict(_PENDING))
        session.set(UNIFIED_CLASSIFICATION, uc)
        executed = {}
        with patch.object(confirmation, "parse_assistant_request",
                          return_value=_req(message)),              patch.object(confirmation, "reply_message"),              patch.object(confirmation, "reply_payload"),              patch.object(confirmation, "execute_model_operation",
                          side_effect=lambda **kw: executed.update(kw) or None):
            handled = handle_pending_system_confirmation(session)
        return handled, executed, session

    def test_modify_intent_verdict_beats_keep_answer_label(self):
        """Marathon 4/4 destructive bug: the classifier labelled 'add a
        Member class' at the replace/keep prompt as answer='keep' while its
        own intent verdict said modify — and KEEP resumed the stashed create,
        burying the user's edit. The intent verdict must win: pivot."""
        for msg in ("add a Member class",
                    "actually just add a Member class to my current model"):
            handled, executed, session = self._run_with_verdict(
                msg, _uc("modify_model_intent", "answer", "keep"))
            assert handled is False, msg     # falls through to modify routing
            assert executed == {}, msg       # stored create NOT executed
            assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM), msg

    def test_plain_keep_answer_still_honored(self):
        handled, executed, session = self._run_with_verdict(
            "keep it", _uc("fallback_intent", "answer", "keep"))
        assert handled is True
        assert executed.get("_replace_existing") is False

    def test_replace_answer_still_honored(self):
        handled, executed, session = self._run_with_verdict(
            "replace it", _uc("create_complete_system_intent", "answer", "replace"))
        assert handled is True
        assert executed.get("_replace_existing") is True


# ---------------------------------------------------------------------
# Config-flow suppression in json_intent_matches
# ---------------------------------------------------------------------

class TestPendingFlowGate:
    """ActiveFlow: while a question is pending, the CLASSIFIER decides
    answer-vs-new-request (with the question in its context). Answers and
    no-verdict stay in the asking state; an explicit new_request routes
    normally — so pivots can never land in the wrong state."""

    def _session(self, pending, uc):
        session = FakeSession()
        if pending is not None:
            pending_dialogs.put(session, PENDING_GENERATOR_TYPE, pending)
        if uc is not None:
            session.set(UNIFIED_CLASSIFICATION, uc)
        return session

    def test_answer_stays_in_the_asking_state(self):
        """'no docker' mid-config → verdict answer → stays for the flow."""
        session = self._session(
            "django", _uc("decline_intent", "answer", "other_answer"))
        assert json_intent_matches(
            session, {"intent_name": "decline_intent"}) is False

    def test_no_verdict_stays_conservatively(self):
        session = self._session("django", None)
        assert json_intent_matches(
            session, {"intent_name": "modify_model_intent"}) is False

    def test_new_request_routes_normally(self):
        """'add a Payment class' mid-config → new_request → routes to modify."""
        session = self._session(
            "django", _uc("modify_model_intent", "new_request"))
        assert json_intent_matches(
            session, {"intent_name": "modify_model_intent"}) is True

    def test_new_request_verdict_frees_replace_confirmations_too(self):
        """The 'add Death to PetStatus' class of bug: a modify typed at the
        replace/keep prompt routes to modify_model_state — never trapped."""
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {"operation_request": "create x"})
        session.set(UNIFIED_CLASSIFICATION,
                    _uc("modify_model_intent", "new_request"))
        assert json_intent_matches(
            session, {"intent_name": "modify_model_intent"}) is True

    def test_answer_at_replace_confirmation_stays(self):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {"operation_request": "create x"})
        session.set(UNIFIED_CLASSIFICATION,
                    _uc("fallback_intent", "answer", "replace"))
        assert json_intent_matches(
            session, {"intent_name": "modify_model_intent"}) is False

    def test_awaiting_selection_without_verdict_suppresses(self):
        session = self._session("_awaiting_selection", _uc("modify_model_intent"))
        assert json_intent_matches(
            session, {"intent_name": "modify_model_intent"}) is False

    def test_no_pending_flow_matches_normally(self):
        session = self._session(None, _uc("modify_model_intent"))
        assert json_intent_matches(
            session, {"intent_name": "modify_model_intent"}) is True
        assert json_intent_matches(
            session, {"intent_name": "create_complete_system_intent"}) is False


class TestPendingFlowContext:
    """_pending_flow_context derives the pending question from the existing
    session keys (no storage migration) with the preamble's precedence."""

    def test_kinds_and_precedence(self):
        from routing.unified_classifier import _pending_flow_context
        from common.pending_dialogs import (
            PENDING_GUI_CHOICE,
            PENDING_SMART_GEN_INSTRUCTIONS,
        )
        s = FakeSession()
        assert _pending_flow_context(s) is None
        pending_dialogs.put(s, PENDING_GENERATOR_TYPE, "django")
        assert _pending_flow_context(s)["kind"] == "generator_config"
        pending_dialogs.put(s, PENDING_GENERATOR_TYPE, "_awaiting_selection")
        assert _pending_flow_context(s)["kind"] == "generator_menu"
        pending_dialogs.put(s, PENDING_SMART_GEN_INSTRUCTIONS, "build x")
        assert _pending_flow_context(s)["kind"] == "smart_confirm"
        pending_dialogs.put(s, PENDING_COMPLETE_SYSTEM, {"can_add_tab": True})
        flow = _pending_flow_context(s)
        assert flow["kind"] == "replace_confirm"
        assert "new_tab" in flow["valid_answers"]
        pending_dialogs.put(s, PENDING_COMPLETE_SYSTEM, {"destructive_modify": True})
        assert _pending_flow_context(s)["kind"] == "destructive_confirm"
        pending_dialogs.put(s, PENDING_GUI_CHOICE, {"remaining_operations": []})
        assert _pending_flow_context(s)["kind"] == "gui_choice"  # highest

    def test_user_block_renders_pending_question(self):
        flow = {"kind": "replace_confirm",
                "question": "Replace it, keep it, or cancel?",
                "valid_answers": ["replace", "keep", "cancel"]}
        block = _build_user_block(_req("add a Payment class"), None,
                                  pending_flow=flow)
        assert "PENDING QUESTION" in block
        assert "Replace it, keep it, or cancel?" in block
        assert "replace, keep, cancel" in block


class TestVerdictPrimaryConfirmation:
    """handle_pending_system_confirmation consumes the classifier verdict
    first; keywords remain only as the LLM-outage fallback."""

    def _run(self, message, uc):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, dict(_PENDING))
        if uc is not None:
            session.set(UNIFIED_CLASSIFICATION, uc)
        executed = {}
        with patch.object(confirmation, "parse_assistant_request",
                          return_value=_req(message)), \
             patch.object(confirmation, "reply_message"), \
             patch.object(confirmation, "reply_payload"), \
             patch.object(confirmation, "execute_model_operation",
                          side_effect=lambda **kw: executed.update(kw) or None):
            handled = handle_pending_system_confirmation(session)
        return handled, executed, session

    def test_verdict_new_request_abandons(self):
        handled, executed, session = self._run(
            "can you add Death to the PetStatus enum",
            _uc("modify_model_intent", "new_request"))
        assert handled is False
        assert executed == {}
        assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)

    def test_verdict_keep_wins_over_keyword_noise(self):
        # Long negated phrasing the keyword path needed guards for — the
        # classifier just says keep.
        handled, executed, _ = self._run(
            "hmm no rather not, I prefer keeping what I already built",
            _uc("fallback_intent", "answer", "keep"))
        assert handled is True
        assert executed.get("_replace_existing") is False

    def test_verdict_replace_executes_replace(self):
        handled, executed, _ = self._run(
            "sure, wipe it and start over",
            _uc("fallback_intent", "answer", "replace"))
        assert handled is True
        assert executed.get("_replace_existing") is True

    def test_no_verdict_falls_back_to_keywords(self):
        handled, executed, _ = self._run("replace", None)
        assert handled is True
        assert executed.get("_replace_existing") is True

    def test_classifier_error_falls_back_to_keywords(self):
        error = UnifiedClassification(intent="fallback_intent", reason="[classifier-error] down")
        handled, executed, _ = self._run("keep", error)
        assert handled is True
        assert executed.get("_replace_existing") is False

    @pytest.mark.parametrize("message, uc", [
        ("yes, but first tell me what happens to my Book class",
         _uc("create_complete_system_intent", "answer", "other_answer")),
        ("can I start fresh later instead?",
         _uc("create_complete_system_intent", "answer", "other_answer")),
        ("yes", _uc("create_complete_system_intent", "answer", "confirm")),
        ("new tab", _uc("create_complete_system_intent", "answer", "new_tab")),  # no tab left
        ("fresh one please", _uc("create_complete_system_intent")),
    ])
    def test_an_unusable_verdict_asks_again(self, message, uc):
        """'yes, but first tell me what happens to my Book class' (verdict
        other_answer) fell to the keywords, and 'yes' replaced the model."""
        payloads = []
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, dict(_PENDING))
        session.set(UNIFIED_CLASSIFICATION, uc)
        execute = MagicMock()
        with patch.object(confirmation, "parse_assistant_request", return_value=_req(message)), \
             patch.object(confirmation, "reply_message"), \
             patch.object(confirmation, "reply_payload", lambda _s, p: payloads.append(p)), \
             patch.object(confirmation, "execute_model_operation", execute):
            handled = handle_pending_system_confirmation(session)
        assert handled is True
        assert not execute.called
        assert [a["prompt"] for a in payloads[0]["suggestedActions"]] == ["replace", "keep"]
        assert pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)


# ---------------------------------------------------------------------
# Structured smart-gen recency signal
# ---------------------------------------------------------------------

class TestSmartGenRecencySignal:
    def test_result_handler_sets_timestamp(self):
        from codegen.generation_handler import _handle_frontend_event
        session = FakeSession()
        request = types.SimpleNamespace(
            action="frontend_event", message="",
            raw_payload={
                "eventType": "generator_result", "ok": True,
                "metadata": {"smart": True, "costUsd": 0.1},
            },
        )
        _handle_frontend_event(request, session)
        ts = session.get(LAST_SMART_GEN_AT)
        assert isinstance(ts, float) and (time.time() - ts) < 5

    def test_user_block_renders_structured_line(self):
        block = _build_user_block(_req("add auth to it"), None,
                                  recent_smart_gen=True)
        assert "RECENT SMART GENERATION" in block

    def test_user_block_omits_line_without_signal(self):
        block = _build_user_block(_req("add auth to it"), None)
        assert "RECENT SMART GENERATION" not in block


# ---------------------------------------------------------------------
# Generator-registry sync
# ---------------------------------------------------------------------

class TestGeneratorRegistrySync:
    def test_deterministic_generator_literals_identical(self):
        from routing.unified_classifier import (
            _DETERMINISTIC_GENERATOR_TYPES as unified_lit,
        )
        from codegen.smart_generation_handler import (
            _DETERMINISTIC_GENERATOR_TYPES as dispatch_lit,
        )
        assert set(get_args(unified_lit)) == set(get_args(dispatch_lit)), (
            "the classifier's generator list and the dispatch schema's list "
            "have drifted — update both (they carry 'must stay in sync' "
            "comments) or extract a shared registry"
        )


# ---------------------------------------------------------------------
# Adversarial-review fixes (post-cleanup)
# ---------------------------------------------------------------------

class _CountingProvider:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def parse(self, *, messages, schema, temperature, max_tokens):
        self.calls += 1
        return self.result


class TestSyntheticSubRequestClassification:
    """A compound "create X and generate Y" plan dispatches a synthetic
    'generate django' sub-request that SHARES the original message's cached
    create verdict. Adapting that verdict routed the generation back into
    modeling (recursion); the cache must only be trusted for GENERATION
    verdicts — anything else re-classifies the sub-request's own text."""

    def test_non_generation_cache_triggers_fresh_classification(self, monkeypatch):
        import codegen.generation_handler as gen_mod
        from codegen.generation_handler import (
            _get_classification_from_cache_or_classify,
        )
        session = FakeSession()
        session.set(UNIFIED_CLASSIFICATION, _uc("create_complete_system_intent"))
        provider = _CountingProvider(UnifiedClassification(
            intent="generation_intent", generation_route="deterministic",
            generator_type="django", reason="fresh sub-request verdict",
        ))
        monkeypatch.setattr(gen_mod, "_get_llm_provider", lambda: provider,
                            raising=False)
        result = _get_classification_from_cache_or_classify(
            session, _req("generate django"))
        assert provider.calls == 1            # fresh classify, not the cache
        assert result.route == "deterministic"
        assert result.generator_type == "django"

    def test_create_verdict_with_noise_route_goes_to_modeling(self, monkeypatch):
        """The LLM fills generation_route='other' even on CREATE verdicts —
        that noise must not hijack the route (regression: the mismatch
        rebuild got the 'didn't catch a code-generation request' reply)."""
        from codegen.generation_handler import _classification_to_legacy
        noisy = UnifiedClassification(
            intent="create_complete_system_intent",
            generation_route="other",       # schema noise, not a real verdict
            reason="user wants a new class diagram",
        )
        assert _classification_to_legacy(noisy).route == "modeling"

    def test_generation_cache_is_used_without_llm_call(self, monkeypatch):
        import codegen.generation_handler as gen_mod
        from codegen.generation_handler import (
            _get_classification_from_cache_or_classify,
        )
        session = FakeSession()
        session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
            intent="generation_intent", generation_route="deterministic",
            generator_type="sql", reason="cached"))
        provider = _CountingProvider(None)
        monkeypatch.setattr(gen_mod, "_get_llm_provider", lambda: provider,
                            raising=False)
        result = _get_classification_from_cache_or_classify(
            session, _req("generate sql"))
        assert provider.calls == 0
        assert result.generator_type == "sql"


class TestConfigFlowCancel:
    """Declining / cancelling mid config-collection must EXIT the flow —
    previously the reply looped the prompt and the third attempt auto-filled
    defaults and generated the very thing the user was refusing."""

    def _run(self, message, cached_intent=None):
        from codegen.generation_handler import handle_generation_request
        from common.pending_dialogs import CONFIG_PROMPT_ATTEMPTS
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 2)
        if cached_intent:
            session.set(UNIFIED_CLASSIFICATION, _uc(cached_intent))
        result = handle_generation_request(session, _req(message))
        return result, session

    def test_explicit_cancel_exits_the_flow(self):
        result, session = self._run("cancel")
        assert "cancelled" in result["message"].lower()
        assert not pending_dialogs.get(session, PENDING_GENERATOR_TYPE)

    def test_decline_verdict_exits_the_flow(self):
        result, session = self._run("nah forget this whole thing",
                                    cached_intent="decline_intent")
        assert "cancelled" in result["message"].lower()
        assert not pending_dialogs.get(session, PENDING_GENERATOR_TYPE)

    def test_config_answer_continues_the_flow(self):
        # A real config answer must NOT be treated as a cancel. (Needs a class
        # model in context or the prerequisite check ends the flow first.)
        from codegen.generation_handler import handle_generation_request
        from common.pending_dialogs import CONFIG_PROMPT_ATTEMPTS
        model = {"elements": {"c1": {"type": "Class", "name": "Book"}},
                 "relationships": {}}
        request = AssistantRequest(
            message="project_name=shop",
            context=WorkspaceContext(
                active_diagram_type="ClassDiagram", active_model=model,
                project_snapshot={"name": "P",
                                  "diagrams": {"ClassDiagram": [{"model": model}]}},
            ),
        )
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, CONFIG_PROMPT_ATTEMPTS, 0)
        result = handle_generation_request(session, request)
        # Continues the flow: either re-prompts for the missing fields
        # (pending kept) or, once satisfied, triggers the generator.
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) or (
            result.get("action") == "trigger_generator")
        assert "cancelled" not in (result.get("message") or "").lower()


class TestPendingStashInterjections:
    """Interjections at the smart-gen confirmation ("Do you want to
    continue?") must not silently kill the prepared run with a wrong reply."""

    def _session_with_stash(self, cached_intent):
        import time as _t
        from common.pending_dialogs import (
            PENDING_SMART_GEN_INSTRUCTIONS,
            PENDING_SMART_GEN_PROVIDER,
            PENDING_SMART_GEN_TIMESTAMP,
        )
        session = FakeSession()
        pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "build a shop app")
        pending_dialogs.put(session, PENDING_SMART_GEN_PROVIDER, "anthropic")
        pending_dialogs.put(session, PENDING_SMART_GEN_TIMESTAMP, _t.time())
        session.set(UNIFIED_CLASSIFICATION, _uc(cached_intent))
        return session

    def test_out_of_scope_interjection_answers_and_keeps_stash(self):
        from codegen.generation_handler import handle_generation_request
        from conversation.reply_copy import OUT_OF_SCOPE_REDIRECT
        from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS
        session = self._session_with_stash("out_of_scope_intent")
        result = handle_generation_request(session, _req("draw me a cat"))
        assert result["message"] == OUT_OF_SCOPE_REDIRECT
        assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)  # stash survives

    def test_verdict_confirm_never_fires_the_spend(self):
        """The Spec-Driven Agent SPENDS a run, so an LLM verdict of
        'confirm' must NOT fire it — confirmation stays exact-phrase/button
        only. (Regression: "fast", meant for the GUI choice, was read
        as an eager confirm and fired an unwanted run.)"""
        from codegen.generation_handler import handle_generation_request
        session = self._session_with_stash("generation_intent")
        uc = session.get(UNIFIED_CLASSIFICATION)
        session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
            intent="generation_intent", generation_route="smart",
            refined_instructions="build a shop app", reason="stub",
            pending_flow_action="answer", pending_flow_answer="confirm"))
        result = handle_generation_request(session, _req("fast"))
        assert result.get("action") != "trigger_smart_generator"

    def test_verdict_cancel_still_cancels(self):
        from codegen.generation_handler import handle_generation_request
        from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS
        session = self._session_with_stash("generation_intent")
        session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
            intent="generation_intent", reason="stub",
            pending_flow_action="answer", pending_flow_answer="cancel"))
        result = handle_generation_request(session, _req("hmm rather not actually"))
        assert "cancelled" in (result.get("message") or "").lower()
        assert not pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)

    def test_decline_at_confirmation_cancels_cleanly(self):
        from codegen.generation_handler import handle_generation_request
        from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS
        session = self._session_with_stash("decline_intent")
        result = handle_generation_request(session, _req("nah, I am good"))
        assert "cancelled" in result["message"].lower()
        assert not pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)


class TestErrorFallbackMarker:
    """_safe_fallback tags ERROR fallbacks so the generation adapter can show
    the resilient generator MENU on outages while a DELIBERATE none-fit
    verdict gets the clarify reply."""

    def test_safe_fallback_is_tagged(self):
        from routing.unified_classifier import classify_message
        result = classify_message(_req("generate django"), llm_provider=None)
        assert result.intent == "fallback_intent"
        assert result.reason.startswith("[classifier-error]")

    def test_adapter_menu_on_error_but_other_on_deliberate(self):
        from codegen.generation_handler import _classification_to_legacy
        error = UnifiedClassification(
            intent="fallback_intent", reason="[classifier-error] LLM down")
        assert _classification_to_legacy(error).route == "deterministic"
        deliberate = UnifiedClassification(
            intent="fallback_intent", reason="none of the intents fit")
        assert _classification_to_legacy(deliberate).route == "other"


class TestMismatchRegenFixes:
    """Regressions: (a) the mismatch rebuild prompt must skip
    the replace/keep re-ask (context-only models hit it and derailed the
    resume); (b) a TYPED "Update model + generate" label must act like the
    button instead of looping the mismatch question."""

    def test_regen_prompt_matcher(self):
        from execution.model_operations import _matches_regen_prompt
        from common.pending_dialogs import MISMATCH_REGEN_PENDING
        session = FakeSession()
        req = _req("Create a class diagram   for a SHOE store")
        assert _matches_regen_prompt(session, req) is False  # nothing stashed
        pending_dialogs.put(session, MISMATCH_REGEN_PENDING, "create a class diagram for a shoe store")
        assert _matches_regen_prompt(session, req) is True   # case/space-insensitive
        assert _matches_regen_prompt(session, _req("create a class diagram for a hat store")) is False

    def test_typed_label_dispatches_stashed_rebuild(self):
        import codegen.generation_handler as gh
        from common.pending_dialogs import MISMATCH_REGEN_PENDING
        session = FakeSession()
        pending_dialogs.put(session, MISMATCH_REGEN_PENDING, "create a class diagram for a shoe store")
        req = _req("Update model + generate")
        dispatched = {}
        import execution
        with patch.object(execution, "execute_planned_operations",
                          side_effect=lambda **kw: dispatched.update(kw)):
            result = gh.handle_generation_request(session, req)
        assert result is None
        assert dispatched.get("default_mode") == "complete_system"
        # The request now carries the REBUILD prompt, not the label text.
        assert dispatched["request"].message == "create a class diagram for a shoe store"

    def test_label_without_stash_is_untouched(self):
        import codegen.generation_handler as gh
        assert "update model + generate" in gh._MISMATCH_LABEL_ALIASES
        session = FakeSession()  # no stash
        req = _req("Update model + generate")
        import execution
        with patch.object(execution, "execute_planned_operations") as ep:
            gh.handle_generation_request(session, req)
        ep.assert_not_called()


class TestBareAnswerTokensNeverPivot:
    """Regression: the classifier stamped the literal answers
    'replace'/'confirm' with modify_model_intent; the pivot guard then
    abandoned the confirmation and EXECUTED the word 'confirm' as a modify
    request — destructive re-plan, re-block, endless re-ask. A bare answer
    token is always an ANSWER."""

    def _run_with_verdict(self, message, uc):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, dict(_PENDING))
        session.set(UNIFIED_CLASSIFICATION, uc)
        executed = {}
        with patch.object(confirmation, "parse_assistant_request",
                          return_value=_req(message)), \
             patch.object(confirmation, "reply_message"), \
             patch.object(confirmation, "reply_payload"), \
             patch.object(confirmation, "execute_model_operation",
                          side_effect=lambda **kw: executed.update(kw) or None):
            handled = handle_pending_system_confirmation(session)
        return handled, executed, session

    def test_bare_replace_is_consumed_as_replace(self):
        handled, executed, _ = self._run_with_verdict(
            "replace", _uc("modify_model_intent", "answer", "replace"))
        assert handled is True
        assert executed.get("_replace_existing") is True

    def test_bare_confirm_applies_the_destructive_edit(self):
        session = FakeSession()
        plan = {"action": "modify_model"}
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {
            "destructive_modify": True, "precomputed_payload": plan})
        session.set(UNIFIED_CLASSIFICATION, _uc("modify_model_intent", "answer", "confirm"))
        payloads = []
        with patch.object(confirmation, "parse_assistant_request", return_value=_req("confirm")), \
             patch.object(confirmation, "reply_payload", lambda _s, p: payloads.append(p)):
            assert handle_pending_system_confirmation(session) is True
        assert payloads == [plan]

    def test_real_modify_pivot_still_pivots(self):
        handled, executed, session = self._run_with_verdict(
            "add a Member class", _uc("modify_model_intent", "answer", "keep"))
        assert handled is False
        assert executed == {}
        assert not pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
