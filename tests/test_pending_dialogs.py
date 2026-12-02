"""Pending dialogs live in one session variable and resume in one order.

Several dialogs can be open at once: the domain-mismatch "Update model +
generate" chain keeps its Spec-Driven stash while the rebuild asks
replace-or-keep, and a "design X and generate Y" plan keeps its paused
generator while the model step asks the same. ``PRECEDENCE`` decides which one
a message is checked against first, for the resume handlers and for the
question the classifier is shown alike.
"""

import pathlib
import re
import threading
import time
from unittest.mock import patch

import pytest

from app import confirmation
from common import pending_dialogs
from common.pending_dialogs import (
    PENDING_COMPLETE_SYSTEM,
    PENDING_GENERATOR_CONFIG,
    PENDING_GENERATOR_TYPE,
    PENDING_GUI_CHOICE,
    PENDING_SMART_GEN_INSTRUCTIONS,
    PLAN_GENERATION_CONFIRM_FLAG,
)
from common.session_keys import PENDING_DIALOGS
from routing.unified_classifier import _pending_flow_context

from tests.conftest import FakeSession

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def _open_all(session):
    pending_dialogs.put(session, PENDING_GUI_CHOICE, {"operation_request": "screens"})
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {"can_add_tab": True})
    pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "build x")
    pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
    pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {PLAN_GENERATION_CONFIRM_FLAG: True})


class TestStore:
    def test_every_slot_lives_under_one_session_key(self):
        session = FakeSession()
        _open_all(session)
        assert list(session._store) == [PENDING_DIALOGS]
        assert session.get(PENDING_GUI_CHOICE) is None  # a slot is not a session key

    def test_put_none_and_clear_remove_a_slot(self):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "sql")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {})
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, None)
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None
        assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) == {}
        pending_dialogs.clear(session, PENDING_GENERATOR_CONFIG, PENDING_GUI_CHOICE)
        assert session.get(PENDING_DIALOGS) == {}

    def test_falsy_values_are_kept(self):
        session = FakeSession()
        pending_dialogs.put(session, pending_dialogs.CONFIG_PROMPT_ATTEMPTS, 0)
        assert pending_dialogs.get(session, pending_dialogs.CONFIG_PROMPT_ATTEMPTS) == 0

    def test_concurrent_puts_from_plan_threads_all_land(self):
        class SlowSetSession(FakeSession):
            # Widens the read-modify-write window so unlocked puts overwrite each other.
            def set(self, key, value):
                time.sleep(0.001)
                super().set(key, value)

        session = SlowSetSession()
        slots = [f"slot{i}" for i in range(50)]
        threads = [threading.Thread(target=pending_dialogs.put, args=(session, s, True)) for s in slots]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(pending_dialogs.get(session, s) for s in slots)


class TestPrecedence:
    def test_order(self):
        assert pending_dialogs.PRECEDENCE == (
            pending_dialogs.GUI_CHOICE,
            pending_dialogs.SYSTEM_CONFIRMATION,
            pending_dialogs.SMART_GEN,
            pending_dialogs.GENERATOR,
        )

    def test_current_is_the_first_open_dialog(self):
        session = FakeSession()
        _open_all(session)
        expected = [
            (pending_dialogs.GUI_CHOICE, PENDING_GUI_CHOICE, "gui_choice"),
            (pending_dialogs.SYSTEM_CONFIRMATION, PENDING_COMPLETE_SYSTEM, "replace_confirm"),
            (pending_dialogs.SMART_GEN, PENDING_SMART_GEN_INSTRUCTIONS, "smart_confirm"),
            (pending_dialogs.GENERATOR, PENDING_GENERATOR_TYPE, "generate_confirm"),
        ]
        for kind, slot, question in expected:
            assert pending_dialogs.current(session).kind == kind
            # the classifier is asked about the same dialog the handlers resume
            assert _pending_flow_context(session)["kind"] == question
            pending_dialogs.put(session, slot, None)
        assert pending_dialogs.current(session) is None
        assert _pending_flow_context(session) is None

    def test_classifier_is_not_shown_the_generator_question_for_another_kind(self):
        session = FakeSession()
        pending_dialogs.put(session, "pending_new_kind", {"x": 1})
        with patch.object(pending_dialogs, "PRECEDENCE", pending_dialogs.PRECEDENCE + ("new_kind",)), \
                patch.dict(pending_dialogs._DIALOG_SLOT, {"new_kind": "pending_new_kind"}):
            assert pending_dialogs.current(session).kind == "new_kind"
            assert _pending_flow_context(session) is None

    def test_an_empty_smart_gen_stash_is_not_open(self):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "")
        assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)
        assert pending_dialogs.current(session) is None

    def test_resume_tries_open_dialogs_in_order_until_one_consumes(self):
        session = FakeSession()
        _open_all(session)
        calls = []

        def handler(kind, consumes):
            def run(s):
                calls.append(kind)
                return consumes
            return run

        handlers = {
            pending_dialogs.GUI_CHOICE: handler("gui", False),
            pending_dialogs.SYSTEM_CONFIRMATION: handler("system", False),
            pending_dialogs.SMART_GEN: handler("smart", True),
            pending_dialogs.GENERATOR: handler("generator", True),
        }
        with patch.dict(confirmation.RESUME_HANDLERS, handlers):
            assert confirmation.resume_pending(session) is True
        assert calls == ["gui", "system", "smart"]

    def test_resume_skips_closed_dialogs(self):
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        called = []
        handlers = {k: (lambda s, k=k: called.append(k) or False) for k in pending_dialogs.PRECEDENCE}
        with patch.dict(confirmation.RESUME_HANDLERS, handlers):
            assert confirmation.resume_pending(session) is False
        assert called == [pending_dialogs.GENERATOR]


def test_src_never_reads_a_slot_as_a_session_key():
    """A slot read with ``session.get`` is always None: the slot is not a key."""
    names = [n for n in dir(pending_dialogs) if n.isupper() and n not in (
        "PRECEDENCE", "GUI_CHOICE", "SYSTEM_CONFIRMATION", "SMART_GEN", "GENERATOR",
        "PLAN_GENERATION_CONFIRM_FLAG", "PLAN_PAUSED_GENERATION_OP_KEY", "AI_DESIGN_FAILED",
        "PENDING_DIALOGS")]
    pattern = re.compile(r"\.(get|set|delete)\(\s*(?:pending_dialogs\.)?(" + "|".join(names) + r")\b")
    assert pattern.search("session.get(PENDING_GUI_CHOICE)")
    assert pattern.search("session.set(pending_dialogs.PENDING_GUI_CHOICE, x)")
    offenders = [
        f"{path.relative_to(SRC)}:{n}"
        for path in SRC.rglob("*.py") if path.name != "pending_dialogs.py"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert offenders == []


def test_a_generator_result_callback_leaves_the_open_questions_alone():
    """A generation finishing while 'replace or keep?' (or the screen question)
    was open closed it, so the user's next click found no question."""
    from common.pending_dialogs import PENDING_WEBAPP_GENERATE
    from protocol.adapters import parse_assistant_request
    from tests.conftest import make_v2_payload

    session = FakeSession(make_v2_payload("", action="frontend_event"))
    assert parse_assistant_request(session).action == "frontend_event"
    pending_dialogs.put(session, PENDING_GUI_CHOICE, {"operation_request": "screens"})
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {"can_add_tab": True})
    pending_dialogs.put(session, PENDING_WEBAPP_GENERATE, True)

    assert confirmation.resume_pending(session) is False
    assert pending_dialogs.get(session, PENDING_GUI_CHOICE)
    assert pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)
    assert pending_dialogs.get(session, PENDING_WEBAPP_GENERATE) is True


def test_a_failed_replace_keeps_the_question_it_invites_the_user_to_answer():
    """After a crash the reply says 'try again by saying replace, keep or new
    tab', but the question had been closed, so that answer had nothing to answer."""
    from common.session_keys import UNIFIED_CLASSIFICATION
    from routing.unified_classifier import UnifiedClassification
    from tests.conftest import make_v2_payload

    session = FakeSession(make_v2_payload("replace"))
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {"operation": {}, "message": "create a shop"})
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="create_complete_system_intent", reason="stub",
        pending_flow_action="answer", pending_flow_answer="replace"))
    messages = []

    def crash(**_kwargs):
        raise RuntimeError("handler crashed")

    with patch.object(confirmation, "execute_model_operation", crash), \
         patch.object(confirmation, "reply_message", lambda _s, m: messages.append(m)):
        assert confirmation.handle_pending_system_confirmation(session) is True
    assert "replace" in messages[0]
    assert pending_dialogs.get(session, PENDING_COMPLETE_SYSTEM)


@pytest.mark.parametrize("answer, can_add_tab", [("replace", False), ("new_tab", True)])
def test_a_replace_answer_does_not_revive_an_old_spec_driven_card(answer, can_add_tab):
    """A 3-hour-old Spec-Driven stash came back after 'replace' (even when the
    rebuild failed) as 'Model rebuilt and ready. Run?' for the old request."""
    from common.pending_dialogs import PENDING_SMART_GEN_TIMESTAMP
    from common.session_keys import UNIFIED_CLASSIFICATION
    from routing.unified_classifier import UnifiedClassification
    from tests.conftest import make_v2_payload

    session = FakeSession(make_v2_payload(answer.replace("_", " ")))
    stale = time.time() - 3 * 3600
    pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "build the library app")
    pending_dialogs.put(session, PENDING_SMART_GEN_TIMESTAMP, stale)
    pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {
        "operation": {}, "message": "create a hotel booking system", "can_add_tab": can_add_tab})
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="create_complete_system_intent", reason="stub",
        pending_flow_action="answer", pending_flow_answer=answer))
    payloads = []

    with patch.object(confirmation, "execute_model_operation", lambda **_kw: None), \
         patch.object(confirmation, "reply_payload", lambda _s, p: payloads.append(p)), \
         patch.object(confirmation, "reply_message"):
        assert confirmation.handle_pending_system_confirmation(session) is True
    assert payloads == []
    assert pending_dialogs.get(session, PENDING_SMART_GEN_TIMESTAMP) == stale


# ── A dialog belongs to the conversation that opened it ───────────────

_DELETING_PLAN = {"action": "modify_model", "modifications": [{"action": "remove_class"}]}


def _turn_request(message, conversation):
    from protocol.types import AssistantRequest, WorkspaceContext

    return AssistantRequest(
        message=message, session_id=conversation,
        context=WorkspaceContext(active_diagram_type="ClassDiagram"),
    )


def _preamble(session, request, verdict):
    from app import state_bodies as sb
    from common.session_keys import UNIFIED_CLASSIFICATION

    payloads = []
    session.set(UNIFIED_CLASSIFICATION, verdict)
    with patch.object(sb, "parse_assistant_request", return_value=request), \
         patch.object(confirmation, "parse_assistant_request", return_value=request), \
         patch.object(sb, "remember_repo_recap"), \
         patch.object(sb, "handle_file_attachments", return_value=False), \
         patch.object(confirmation, "reply_payload", lambda _s, p: payloads.append(p)), \
         patch.object(confirmation, "reply_message", lambda _s, m: payloads.append(m)), \
         patch.object(sb, "reply_message", lambda _s, m: payloads.append(m)):
        result = sb._common_preamble(session)
    return result, payloads


def _confirm_verdict():
    from routing.unified_classifier import UnifiedClassification

    return UnifiedClassification(
        intent="modify_model_intent", reason="stub",
        pending_flow_action="answer", pending_flow_answer="confirm",
    )


class TestConversationScope:
    def _open_destructive_edit(self, conversation):
        session = FakeSession()
        _preamble(session, _turn_request("delete most classes", conversation), _confirm_verdict())
        pending_dialogs.put(session, PENDING_COMPLETE_SYSTEM, {
            "destructive_modify": True, "diagram_type": "ClassDiagram",
            "precomputed_payload": _DELETING_PLAN,
        })
        return session

    def test_a_yes_in_another_project_does_not_apply_the_stored_edit(self):
        """A destructive edit asked in project 1 was applied to project 2's canvas
        when the user switched projects (new sessionId) and typed 'yes'."""
        session = self._open_destructive_edit("conv-project-1")
        result, payloads = _preamble(session, _turn_request("yes", "conv-project-2"), _confirm_verdict())

        assert _DELETING_PLAN not in payloads
        assert result is not None  # handled as a message of the new conversation
        assert pending_dialogs.current(session) is None

    def test_the_same_conversation_still_answers_its_dialog(self):
        session = self._open_destructive_edit("conv-project-1")
        result, payloads = _preamble(session, _turn_request("yes", "conv-project-1"), _confirm_verdict())

        assert result is None
        assert payloads == [_DELETING_PLAN]

    def test_a_turn_without_a_session_id_keeps_the_dialog(self):
        """A spoken turn carries no sessionId; it must not drop the question it answers."""
        session = self._open_destructive_edit("conv-project-1")
        result, payloads = _preamble(session, _turn_request("yes", None), _confirm_verdict())

        assert result is None
        assert payloads == [_DELETING_PLAN]

    def test_the_classifier_is_not_shown_the_other_conversations_question(self):
        """The classifier judged a new chat's first 'ok' against a question
        the user never saw there."""
        from app import state_bodies as sb
        from common.session_keys import LAST_SUGGESTED_PROMPTS

        session = self._open_destructive_edit("conv-project-1")
        session.set(LAST_SUGGESTED_PROMPTS, ["confirm", "cancel"])
        seen = []

        def _classify(s, request, provider, preset):
            seen.append(pending_dialogs.current(s))
            return _confirm_verdict()

        with patch.object(sb, "parse_assistant_request", return_value=_turn_request("ok", "conv-new-chat")), \
             patch.object(sb, "get_or_classify", side_effect=_classify):
            sb._ensure_unified_classification(session)

        assert seen == [None]
        assert not session.get(LAST_SUGGESTED_PROMPTS)

    def test_a_card_left_in_another_conversation_gives_back_the_request_it_replaced(self, monkeypatch):
        """'also add a spa module' stayed remembered for the project after the user
        switched projects with its Spec-Driven card still open, so the next run
        there built a spa the user never confirmed."""
        import codegen.generation_handler as gen_mod
        from protocol.types import AssistantRequest
        from utilities.original_request import original_request_for_project, remember_original_request

        hotel = "A hotel booking app where guests reserve rooms."
        monkeypatch.setattr(gen_mod, "_active_project_id", lambda s: "proj-1")
        # The Spec-Driven dialogs moved to generation_dialogs (re-exported by the handler).
        monkeypatch.setattr("codegen.generation_dialogs._active_project_id", lambda s: "proj-1")
        session = FakeSession()
        remember_original_request(session, hotel, "proj-1")
        confirmation.follow_conversation(session, AssistantRequest(message="hi", session_id="conv-project-1"))
        gen_mod._build_smart_gen_confirmation(
            session, "Add a spa booking module.", "anthropic",
            user_message="also add a spa booking module with therapists",
        )
        assert "spa booking" in original_request_for_project(session, "proj-1")

        confirmation.follow_conversation(session, AssistantRequest(message="hi", session_id="conv-project-2"))

        assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)
        assert original_request_for_project(session, "proj-1") == hotel
