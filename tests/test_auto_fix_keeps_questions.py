"""The editor's own ``[auto-fix]`` request leaves the user's open questions as they are.

The repair is written by the editor right after a change, often while the
assistant waits for an answer. It used to count as a new request, which
closed the question and dropped a paused generation and the queued steps.
"""
import copy

import pytest

import execution.model_operations as mo
from app import confirmation, state_bodies
from common import pending_dialogs as pd
from common.session_keys import LAST_SUGGESTED_PROMPTS, UNIFIED_CLASSIFICATION
from conversation.reply_copy import AUTO_FIX_UNFIXED
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from protocol.adapters import parse_assistant_request
from routing.unified_classifier import UnifiedClassification, classify_message
from tests.conftest import FakeLLM, make_session
from tests.test_auto_fix_reply import AUTO_FIX, FIXED, MODEL

SLOTS = {
    pd.PENDING_GUI_CHOICE: {"operation_request": "library", "operation": {},
                            "remaining_operations": [{"diagramType": "StateMachineDiagram"}]},
    pd.PENDING_WEBAPP_GENERATE: True,
    pd.PENDING_COMPLETE_SYSTEM: {"message": "m", "diagram_type": "StateMachineDiagram", "operation": {},
                                 "remaining_operations": [{"diagramType": "ObjectDiagram"}]},
    pd.PENDING_GENERATOR_TYPE: "django",
    pd.PENDING_GENERATOR_CONFIG: {pd.PLAN_GENERATION_CONFIRM_FLAG: True, "project_name": "x"},
}
DELETE_ALL = ('{"modifications": [{"action": "remove_element", "target": {"className": "Brand"}},'
              ' {"action": "remove_element", "target": {"className": "Product"}}]}')


@pytest.fixture
def turn(monkeypatch):
    """Run the modify state on *message* with *slots* open; returns the session and what was sent."""
    def _turn(message, slots, llm_output=FIXED, verdict=None):
        sent = []
        handler = ClassDiagramHandler(FakeLLM(llm_output))
        monkeypatch.setattr(mo.ctx, "diagram_factory",
                            type("Factory", (), {"get_handler": lambda self, _t: handler})())
        monkeypatch.setattr(mo, "reply_progress", lambda *a, **k: None)
        for module in (mo, confirmation, state_bodies):
            monkeypatch.setattr(module, "reply_payload", lambda _s, payload: sent.append(payload))
            monkeypatch.setattr(module, "reply_message", lambda _s, text: sent.append(
                {"action": "assistant_message", "message": text}))
        session = make_session(message, project_snapshot={
            "id": "p1", "currentDiagramIndices": {"ClassDiagram": 0},
            "diagrams": {"ClassDiagram": [{"id": "d1", "title": "T", "model": copy.deepcopy(MODEL)}]}})
        for slot, value in copy.deepcopy(slots).items():
            pd.put(session, slot, value)
        session.set(LAST_SUGGESTED_PROMPTS, ["replace", "keep"])
        verdict = verdict or classify_message(parse_assistant_request(session), object())
        session.set(UNIFIED_CLASSIFICATION, verdict)
        monkeypatch.setattr(state_bodies, "get_or_classify", lambda *a, **k: verdict)
        state_bodies.modify_modeling_body(session)
        return session, sent
    return _turn


def _open(session):
    return {slot: pd.get(session, slot) for slot in SLOTS if pd.get(session, slot)}


def test_a_repair_is_applied_and_every_question_stays_open(turn):
    session, sent = turn(AUTO_FIX, SLOTS)
    assert [r["action"] for r in sent] == ["modify_model"]
    assert _open(session) == SLOTS
    assert not pd.set_aside_now()


@pytest.mark.parametrize("slot", list(SLOTS))
def test_each_question_alone_stays_open(turn, slot):
    session, sent = turn(AUTO_FIX, {slot: SLOTS[slot]})
    assert sent[-1]["action"] == "modify_model"
    assert _open(session) == {slot: SLOTS[slot]}


def test_the_buttons_of_the_question_still_count_as_clicks(turn):
    session, _ = turn(AUTO_FIX, SLOTS)
    assert session.get(LAST_SUGGESTED_PROMPTS)[:2] == ["replace", "keep"]


def test_a_repair_that_deletes_much_is_not_applied_over_an_open_question(turn):
    session, sent = turn(AUTO_FIX, SLOTS, DELETE_ALL)
    assert sent == [{"action": "assistant_message", "message": AUTO_FIX_UNFIXED}]
    assert _open(session) == SLOTS


def test_a_repair_that_deletes_much_still_asks_when_nothing_is_open(turn):
    session, sent = turn(AUTO_FIX, {}, DELETE_ALL)
    assert "**Confirm** to go ahead" in sent[-1]["message"]
    assert pd.get(session, pd.PENDING_COMPLETE_SYSTEM)["destructive_modify"] is True


def test_a_request_the_user_typed_still_closes_the_questions(turn):
    session, sent = turn("remove the name of Brand", SLOTS, verdict=UnifiedClassification(
        intent="modify_model_intent", pending_flow_action="new_request", target_diagram_type="ClassDiagram", reason="r"))
    assert sent[-1]["action"] == "modify_model"
    assert _open(session) == {}


def test_questions_are_restored_when_the_turn_fails():
    session = make_session("x")
    pd.put(session, pd.PENDING_GENERATOR_TYPE, "django")
    with pytest.raises(RuntimeError):
        with pd.set_aside(session):
            assert pd.current(session) is None and pd.set_aside_now()
            raise RuntimeError
    assert pd.get(session, pd.PENDING_GENERATOR_TYPE) == "django"
