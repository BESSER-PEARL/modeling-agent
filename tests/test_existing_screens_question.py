"""A new design of screens asks before it takes the place of the screens there are.

The question of the other diagrams was never asked: screens hold ``pages``, not
``elements``, so a project full of them counted as empty.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import execution.model_operations as modeling
from app import confirmation
from common import pending_dialogs
from common.pending_dialogs import PENDING_COMPLETE_SYSTEM, PENDING_GUI_CHOICE, PENDING_WEBAPP_GENERATE
from common.session_keys import UNIFIED_CLASSIFICATION
from protocol.types import AssistantRequest, WorkspaceContext
from tests.conftest import MINIMAL_CLASS_MODEL, FakeSession
from utilities.model_utils import model_has_elements

GUI = "GUINoCodeDiagram"
OP = {"type": "model", "diagramType": GUI, "mode": "complete_system", "request": "Design the screens"}
NEXT_OP = {"type": "model", "diagramType": "StateMachineDiagram", "mode": "complete_system", "request": "And a state machine"}


def _page(*parts):
    return {"name": "Home", "frames": [{"component": {"type": "wrapper", "components": list(parts)}}]}


SCREENS = {"pages": [_page({"type": "text", "content": "Hello"}), _page()]}
NO_SCREENS = {"pages": [_page()]}


class _Chat:
    """The model step and the dialogs behind it, with the design itself faked."""

    def __init__(self, monkeypatch, screens=SCREENS):
        self.session, self.sent, self.built = FakeSession(), [], []
        self.screens = screens
        handler = MagicMock()
        handler.generate_complete_system.side_effect = self._design
        monkeypatch.setattr(modeling.ctx, "diagram_factory", MagicMock(get_handler=lambda _t: handler))
        monkeypatch.setattr(modeling, "build_workspace_context_block", lambda *a, **k: "")
        for module in (modeling, confirmation):
            monkeypatch.setattr(module, "reply_payload", lambda _s, payload: self.sent.append(payload))
            monkeypatch.setattr(module, "reply_message", lambda _s, text: self.sent.append({"action": "text", "message": text}))
        monkeypatch.setattr(modeling, "reply_progress", lambda *a, **k: None)
        monkeypatch.setattr(confirmation, "emit_webapp_generate_prompt", lambda _s: self.sent.append({"action": "offer app"}))
        monkeypatch.setattr(confirmation, "parse_assistant_request", lambda _s: self.request)

    def _design(self, *args, **kwargs):
        self.built.append(kwargs)
        return {"action": "inject_complete_system", "diagramType": GUI, "model": {"pages": []}, "message": "Built"}

    def _hear(self, message, **verdict):
        self.sent.clear()
        self.request = AssistantRequest(message=message, context=WorkspaceContext(
            active_diagram_type="ClassDiagram",
            project_snapshot={"id": "p1", "diagrams": {
                "ClassDiagram": [{"id": "c1", "title": "Shop", "model": MINIMAL_CLASS_MODEL}],
                GUI: [{"id": "g1", "title": "Screens", "model": self.screens}],
            }},
        ))
        fields = dict(intent="create_complete_system_intent", target_diagram_type=GUI, model_disposition=None,
                      pending_flow_action=None, pending_flow_answer=None, reason="r")
        self.session.set(UNIFIED_CLASSIFICATION, SimpleNamespace(**{**fields, **verdict}))

    def ask(self, message="Design the screens", operation=None, **verdict):
        self._hear(message, **verdict)
        return modeling.execute_model_operation(self.session, self.request, dict(operation or OP), "complete_system")

    def answer(self, message, answer):
        self._hear(message, pending_flow_action="answer", pending_flow_answer=answer)
        assert confirmation.resume_pending(self.session)

    @property
    def actions(self):
        return [payload["action"] for payload in self.sent]

    @property
    def asks_how(self):
        return any("How would you like me to create your screens" in p.get("message", "") for p in self.sent)


@pytest.fixture
def chat(monkeypatch):
    return _Chat(monkeypatch)


@pytest.mark.parametrize("model, some", [
    (SCREENS, True), (NO_SCREENS, False), ({"pages": []}, False), ({"pages": [{"name": "Home"}]}, False),
])
def test_screens_count_once_a_page_has_something_on_it(model, some):
    assert model_has_elements(model) is some


def test_existing_screens_are_not_replaced_without_asking(chat):
    assert chat.ask() is None

    (question,) = chat.sent
    assert "you already have screens (2 pages)" in question["message"]
    assert [a["label"] for a in question["suggestedActions"]] == [
        "Replace existing", "Cancel — keep my screens", "Create in a new diagram tab"]
    assert pending_dialogs.get(chat.session, PENDING_GUI_CHOICE) is None


def test_first_screens_are_not_asked_about(monkeypatch):
    chat = _Chat(monkeypatch, screens=NO_SCREENS)
    chat.ask()
    assert chat.asks_how and len(chat.sent) == 1


def test_a_clear_request_to_replace_them_needs_no_question(chat):
    chat.ask("Throw my screens away and design new ones", model_disposition="replace_existing")
    assert chat.asks_how

    chat.answer("Experimental AI design", "llm")
    assert len(chat.built) == 1
    assert chat.sent[-1]["replaceExisting"] is True


def test_replacing_something_else_does_not_give_up_the_screens(chat):
    chat.ask(model_disposition="replace_existing", target_diagram_type="ClassDiagram")
    assert "you already have screens" in chat.sent[0]["message"]


def test_replace_goes_on_to_the_question_how_and_then_to_the_pages(chat):
    chat.ask()
    chat.answer("replace", "replace")
    assert chat.asks_how and pending_dialogs.get(chat.session, PENDING_COMPLETE_SYSTEM) is None

    chat.answer("Basic CRUD pages", "auto")
    assert chat.actions == ["auto_generate_gui"]


def test_cancel_leaves_them_alone(chat):
    pending_dialogs.put(chat.session, PENDING_WEBAPP_GENERATE, True)
    chat.ask()
    chat.answer("cancel", "cancel")

    assert "unchanged" in chat.sent[0]["message"] and not chat.built
    assert pending_dialogs.current(chat.session) is None
    assert pending_dialogs.get(chat.session, PENDING_WEBAPP_GENERATE) is None


@pytest.mark.parametrize("asked_for_tab", [True, False])
@pytest.mark.parametrize("label, how", [("Basic CRUD pages", "auto"), ("Experimental AI design", "llm")])
def test_a_new_tab_keeps_the_old_screens(chat, asked_for_tab, label, how):
    if asked_for_tab:
        chat.ask("Design other screens in a new tab", model_disposition="new_tab")
    else:
        chat.ask()
        chat.answer("new tab", "new_tab")
    assert chat.asks_how

    chat.answer(label, how)
    if how == "auto":
        assert chat.actions == ["create_diagram_tab", "auto_generate_gui"]
    else:
        assert chat.sent[-1]["createNewTab"] is True


def test_a_choice_made_in_the_first_message_is_not_asked_again(chat):
    chat.ask("Basic CRUD pages", operation={**OP, "request": "Create basic CRUD pages for the shop"})
    chat.answer("replace", "replace")
    assert chat.actions == ["auto_generate_gui"]


def test_listed_screens_are_designed_right_after_the_answer(chat):
    pending_dialogs.put(chat.session, PENDING_WEBAPP_GENERATE, True)
    chat.ask(operation={**OP, modeling.SCREENS_LISTED_OP_KEY: True})
    chat.answer("replace", "replace")

    assert len(chat.built) == 1 and not chat.asks_how
    assert chat.actions[-1] == "offer app"


def test_a_screenshot_is_asked_about_too_and_reaches_the_design(chat):
    chat.ask(operation={**OP, "images": ["data:image/png;base64,AAAA"]})
    assert not chat.built

    chat.answer("replace", "replace")
    assert chat.built[0]["images"] == ["data:image/png;base64,AAAA"]


def test_the_rest_of_the_plan_waits_for_both_answers(chat, monkeypatch):
    resumed = []
    monkeypatch.setattr(confirmation, "_resume_remaining_ops", lambda _s, ops, *a, **k: resumed.append(ops))
    chat.ask()
    pending = pending_dialogs.get(chat.session, PENDING_COMPLETE_SYSTEM)
    pending_dialogs.put(chat.session, PENDING_COMPLETE_SYSTEM, {
        **pending, "remaining_operations": [NEXT_OP], "original_message": "Screens and a state machine"})

    chat.answer("replace", "replace")
    assert chat.asks_how and not resumed

    chat.answer("Basic CRUD pages", "auto")
    assert resumed == [[NEXT_OP]]


@pytest.mark.parametrize("disposition, tab", [("replace_existing", False), ("new_tab", True)])
def test_a_settled_step_that_waits_for_another_question_is_not_asked_again(chat, disposition, tab):
    with pending_dialogs.one_per_plan():
        assert pending_dialogs.may_open("another dialog")
        queued = chat.ask(model_disposition=disposition)
    assert isinstance(queued, modeling.Deferred)

    chat.ask("replace", operation=queued.operation)
    assert chat.asks_how
    assert pending_dialogs.get(chat.session, PENDING_GUI_CHOICE)["_create_new_tab"] is tab
