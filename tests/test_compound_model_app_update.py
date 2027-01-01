"""A model change and an app update asked for in one message: the edit is
applied, then the app update is offered in the same turn.

Recorded case (event_registration on experimental, 2026-12-09 10:05 UTC): the
project had a generated app. "Change the model: every venue must have a
capacity, so make Venue.capacity required. Then update the generated app." was
classified modify_model_intent (reason: "... then asks to update the generated
app"), but the verdict had no field for the second half: the reply was only
"Updated attribute **capacity** in **Venue**." The user had to ask again
("Update the generated app with this model change.") to get "I'll update your
existing app ..." with the "Update the app" button.
"""

import uuid
from unittest.mock import MagicMock

import pytest

import execution.model_operations as modeling
import execution.planning as planning
from app import confirmation
from codegen import generation_handler as generation
from common import pending_dialogs
from common.session_keys import UNIFIED_CLASSIFICATION
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from orchestrator import plan_assistant_operations
from protocol.adapters import parse_assistant_request
from protocol.types import AssistantRequest
from routing.unified_classifier import UnifiedClassification, _post_validate
from schemas import ClassModificationResponse

from tests.conftest import FakeSession


MESSAGE = (
    "Change the model: every venue must have a capacity, so make Venue.capacity "
    "required. Then update the generated app."
)

CLASS_MODEL = {
    "version": "3.0.0", "type": "ClassDiagram", "relationships": {},
    "elements": {
        "cls-venue": {"id": "cls-venue", "name": "Venue", "type": "Class", "owner": None,
                      "attributes": ["attr-name", "attr-capacity"], "methods": []},
        "attr-name": {"id": "attr-name", "name": "name", "type": "ClassAttribute",
                      "owner": "cls-venue", "attributeType": "str"},
        "attr-capacity": {"id": "attr-capacity", "name": "capacity", "type": "ClassAttribute",
                          "owner": "cls-venue", "attributeType": "int", "isOptional": True},
    },
}

# The class step's edit, as its LLM call returned it ("Updated attribute capacity in Venue").
MAKE_CAPACITY_REQUIRED = {
    "action": "modify_attribute",
    "target": {"className": "Venue", "attributeName": "capacity"},
    "changes": {"isOptional": False},
}


def _verdict(**fields):
    """The live verdict, through the classifier's own schema and completion."""
    verdict = {
        "intent": "modify_model_intent", "target_diagram_type": "ClassDiagram",
        "model_disposition": "extend_existing", "reply_language": "en",
        "reason": "The user explicitly requests a required capacity attribute on Venue in the "
                  "existing model, then asks to update the generated app.",
        **fields,
    }
    return _post_validate(UnifiedClassification(**verdict), MESSAGE)


DELETE_VENUE = {"action": "remove_element", "target": {"className": "Venue"}, "changes": None}


def _session(message=MESSAGE):
    """The editor still holds the project's last run: an update edits that app."""
    return FakeSession({
        "action": "user_message", "protocolVersion": "2.0", "message": message,
        "sessionId": uuid.uuid4().hex,
        "context": {
            "activeDiagramType": "ClassDiagram", "activeDiagramId": "cd1", "activeModel": CLASS_MODEL,
            "projectSnapshot": {"id": "proj-1", "diagrams": {
                "ClassDiagram": [{"id": "cd1", "model": CLASS_MODEL}]}},
            "lastGeneration": {"runId": "run-1", "expired": False,
                               "request": "An event registration app."},
        },
    })


@pytest.fixture
def run_turn(monkeypatch):
    """Run the turn as modify_modeling_body does; returns (session, payloads sent in order)."""
    classes = ClassDiagramHandler(llm=None)
    edits = [MAKE_CAPACITY_REQUIRED]
    classes.predict_structured = lambda *a, **k: ClassModificationResponse.model_validate(
        {"modifications": edits})
    factory = MagicMock()
    factory.get_handler.return_value = classes
    monkeypatch.setattr(modeling.ctx, "diagram_factory", factory)
    payloads = []
    for module in (modeling, planning, confirmation):
        monkeypatch.setattr(module, "reply_payload", lambda _s, payload: payloads.append(payload))
        monkeypatch.setattr(module, "reply_message", lambda _s, text: payloads.append({"message": text}))
    monkeypatch.setattr(modeling, "reply_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(planning, "_report_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(modeling, "build_workspace_context_block", lambda *args, **kwargs: "")

    def run(edit=MAKE_CAPACITY_REQUIRED, **verdict):
        edits[:] = [edit]
        session = _session()
        session.set(UNIFIED_CLASSIFICATION, _verdict(**verdict))
        planning.execute_planned_operations(session, parse_assistant_request(session), "modify_model")
        return session, payloads

    return run


def test_the_edit_is_applied_and_the_app_update_offered_in_the_same_turn(run_turn):
    session, payloads = run_turn(then_generate="smart")

    edit, offer = payloads
    assert edit["action"] == "modify_model"
    assert edit["message"] == "Updated attribute **capacity** in **Venue**: required."
    assert offer["action"] == "assistant_message"
    assert offer["message"].startswith("I'll update your existing app to make that change.")
    assert offer["suggestedActions"] == [
        {"label": "Update the app", "prompt": "continue with the generation"}]
    # The brief is the user's message when the verdict wrote none.
    assert pending_dialogs.get(session, pending_dialogs.PENDING_SMART_GEN_INSTRUCTIONS) == MESSAGE

    # The button starts the run, as after the second message of the live case.
    run = generation.handle_generation_request(
        session, AssistantRequest(message="continue with the generation"))
    assert run["action"] == "trigger_smart_generator"


def test_the_verdicts_brief_is_the_runs_brief(run_turn):
    session, _payloads = run_turn(
        then_generate="smart", refined_instructions="Make Venue.capacity required in the app.")
    assert (pending_dialogs.get(session, pending_dialogs.PENDING_SMART_GEN_INSTRUCTIONS)
            == "Make Venue.capacity required in the app.")


def test_a_model_edit_alone_offers_no_app_update(run_turn):
    """BESSER-PEARL/BESSER#747: a modeling reply offers a run only when the
    message asked for one."""
    session, payloads = run_turn()
    assert [p.get("action") for p in payloads] == ["modify_model"]
    assert not pending_dialogs.get(session, pending_dialogs.PENDING_SMART_GEN_INSTRUCTIONS)


def test_a_failed_edit_offers_no_app_update(run_turn, monkeypatch):
    monkeypatch.setattr(planning, "execute_model_operation", MagicMock(return_value=modeling.FAILED))
    session, payloads = run_turn(then_generate="smart")
    assert payloads == []
    assert not pending_dialogs.get(session, pending_dialogs.PENDING_SMART_GEN_INSTRUCTIONS)


@pytest.mark.parametrize("intent", ["create_complete_system_intent", "generation_intent"])
def test_smart_after_the_model_is_for_a_model_edit_only(intent):
    """A create plan keeps its own web-app and generator pauses."""
    verdict = _post_validate(UnifiedClassification(
        intent=intent, target_diagram_type="ClassDiagram", then_generate="smart", reason="r"), MESSAGE)
    assert verdict.then_generate is None


def test_the_plan_has_no_generation_step_for_the_app_update():
    """The update is offered after the plan, never run as one of its steps."""
    request = AssistantRequest(message=MESSAGE)
    ops = plan_assistant_operations(request, "modify_model", targets=["ClassDiagram"], then_generate="smart")
    assert [op["type"] for op in ops] == ["model"]


# ---------------------------------------------------------------------------
# The edit waits for a confirmation
# ---------------------------------------------------------------------------

def _answer(session, message, **verdict):
    session.event = _session(message).event
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="modify_model_intent", pending_flow_action="answer", pending_flow_answer=message,
        states_requirements=False, reason="r", **verdict))
    assert confirmation.handle_pending_system_confirmation(session) is True


_CARD_SLOTS = (
    pending_dialogs.PENDING_SMART_GEN_INSTRUCTIONS, pending_dialogs.PENDING_SMART_GEN_ORIGINAL_REQUEST,
    pending_dialogs.PENDING_SMART_GEN_MODE, pending_dialogs.PENDING_SMART_GEN_REMEMBER_NEWEST,
)


@pytest.mark.parametrize("verdict", [
    {"refined_instructions": "Remove the venues from the app."},
    {"start_over": True},
])
def test_a_confirmed_destructive_edit_still_offers_the_app_update(run_turn, verdict):
    """'delete everything except Book and update the app': after 'confirm' the
    classes were removed and the app update was never mentioned again."""
    direct, payloads = run_turn(then_generate="smart", **verdict)
    expected = payloads[-1]
    del payloads[:]

    session, payloads = run_turn(edit=DELETE_VENUE, then_generate="smart", **verdict)
    assert [a["prompt"] for a in payloads[-1]["suggestedActions"]] == ["confirm", "cancel"]
    _answer(session, "confirm")

    assert [p["action"] for p in payloads[1:]] == ["modify_model", "assistant_message"]
    assert payloads[-1] == expected
    for slot in _CARD_SLOTS:
        assert pending_dialogs.get(session, slot) == pending_dialogs.get(direct, slot)


def test_a_cancelled_destructive_edit_offers_no_app_update(run_turn):
    session, payloads = run_turn(edit=DELETE_VENUE, then_generate="smart")
    _answer(session, "cancel")
    assert "no changes" in payloads[-1]["message"]
    assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


def test_the_app_update_waits_for_the_last_question_of_the_plan(run_turn, monkeypatch):
    """The step queued behind the question asks one of its own."""
    session, payloads = run_turn(edit=DELETE_VENUE, then_generate="smart")
    question = pending_dialogs.get(session, pending_dialogs.PENDING_COMPLETE_SYSTEM)
    pending_dialogs.put(session, pending_dialogs.PENDING_COMPLETE_SYSTEM, {
        **question, "remaining_operations": [{"type": "model", "diagramType": "StateMachineDiagram"}]})

    def ask(session, **kwargs):
        pending_dialogs.put(session, pending_dialogs.PENDING_COMPLETE_SYSTEM, {
            "destructive_modify": True, "precomputed_payload": {"action": "modify_model"}})

    monkeypatch.setattr(confirmation, "execute_model_operation", ask)
    _answer(session, "confirm")
    assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)

    _answer(session, "confirm")
    assert pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


def test_a_failed_step_after_the_confirmed_edit_offers_no_app_update(run_turn, monkeypatch):
    session, payloads = run_turn(edit=DELETE_VENUE, then_generate="smart")
    question = pending_dialogs.get(session, pending_dialogs.PENDING_COMPLETE_SYSTEM)
    pending_dialogs.put(session, pending_dialogs.PENDING_COMPLETE_SYSTEM, {
        **question, "remaining_operations": [{"type": "model", "diagramType": "StateMachineDiagram"}]})
    monkeypatch.setattr(confirmation, "execute_model_operation", lambda **kwargs: modeling.FAILED)
    _answer(session, "confirm")
    assert not pending_dialogs.is_open(session, pending_dialogs.SMART_GEN)


HAS_CAPACITY = {"action": "add_attribute", "target": {"className": "Venue"}, "changes": {"name": "capacity", "type": "int"}}


@pytest.mark.parametrize("there", [
    HAS_CAPACITY,
    {"action": "modify_attribute", "target": {"className": "Venue", "attributeName": "capacity"}, "changes": {"type": "int"}},
    {"action": "add_class", "target": {}, "changes": {"className": "Venue", "attributes": [{"name": "capacity", "type": "int"}]}},
])
def test_an_edit_that_is_there_already_does_not_cancel_the_app_update(run_turn, there):
    _session, (edit, offer) = run_turn(there, then_generate="smart")
    assert "already" in edit["message"] and "nothingToDo" not in edit
    assert offer["message"].startswith("I'll update your existing app")


def test_an_edit_that_could_not_be_made_still_cancels_it(run_turn):
    missing = {"action": "remove_element", "target": {"className": "Venue", "attributeName": "street"}, "changes": None}
    _session, payloads = run_turn(missing, then_generate="smart")
    assert len(payloads) == 1 and "couldn't" in payloads[0]["message"]


def test_an_edit_that_is_there_already_still_asks_about_the_paused_generation(run_turn, monkeypatch):
    monkeypatch.setattr(modeling, "_paused_generator", lambda *a: "django")
    _session, payloads = run_turn(HAS_CAPACITY)
    assert "continue with generating your" in payloads[0]["message"] and payloads[0]["suggestedActions"]
