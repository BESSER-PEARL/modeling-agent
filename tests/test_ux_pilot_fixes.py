"""Focused tests for UX fixes: new-diagram-tab wording, the AI-Generated
screen-creation suggestion, and the clickable API-key link.

These exercise the exact user-facing strings and routing, without requiring a
live LLM (the classifier path is bypassed; the keyword
fallback and the message builders are pure).
"""

from unittest.mock import MagicMock, patch

import pytest

import time

import execution.model_operations as mo
from app import confirmation
from common.session_keys import (
    LAST_SMART_GEN_AT,
    LAST_SMART_GEN_PROJECT_ID,
    SMART_GEN_ARMED_PROJECT_ID,
    UNIFIED_CLASSIFICATION,
)
from common.pending_dialogs import PENDING_GUI_CHOICE
from codegen.generation_handler import _build_smart_gen_confirmation
from tests.conftest import FakeSession, make_session
from common import pending_dialogs


# ---------------------------------------------------------------------------
# The AI-Generated screen-creation suggestion
# ---------------------------------------------------------------------------

_CLASS_DIAGRAM = {"elements": {"c1": {"type": "Class", "name": "Product"}}}


def _emit_gui_choice():
    """Drive execute_model_operation to the GUI generation-mode choice and
    return the payload it emits (message + suggestedActions)."""
    session = FakeSession()
    request = MagicMock()
    request.message = "create a web app for my classes"
    operation = {
        "diagramType": "GUINoCodeDiagram",
        "mode": "complete_system",
        "request": "create a web app for my classes",
    }
    captured = []
    with patch.object(mo, "resolve_class_diagram", return_value=_CLASS_DIAGRAM), \
         patch.object(mo, "reply_payload", side_effect=lambda _s, p: captured.append(p)):
        result = mo.execute_model_operation(
            session=session,
            request=request,
            operation=operation,
            default_mode="complete_system",
            _skip_existing_check=True,
        )
    assert result is None  # a GUI-choice prompt was stored
    assert len(captured) == 1
    return captured[0]


def test_gui_choice_ai_generated_suggestion_sends_human_phrase():
    payload = _emit_gui_choice()
    actions = payload.get("suggestedActions") or []
    labels = {a["label"]: a["prompt"] for a in actions}

    # The AI option is surfaced as "Experimental AI design" and its
    # prompt is the SAME human-meaningful phrase — never the opaque "llm".
    assert "Experimental AI design" in labels
    assert labels["Experimental AI design"] == "Experimental AI design"
    assert all(a["prompt"] != "llm" for a in actions)

    # The deterministic option is preserved.
    assert labels.get("Basic CRUD pages") == "Basic CRUD pages"


def test_gui_choice_message_has_no_preselection():
    payload = _emit_gui_choice()
    # Exactly two options, presented as an equal choice — no default/preselected
    # flag on either one.
    actions = payload.get("suggestedActions") or []
    assert len(actions) == 2
    for a in actions:
        assert set(a.keys()) == {"label", "prompt"}


def _route_gui_choice(answer: str, verdict=None):
    """Drive handle_pending_gui_choice with a pending GUI choice and a given
    answer. Without ``verdict`` no UNIFIED_CLASSIFICATION is set (keyword
    fallback); with one, the classifier's pending-flow answer is stubbed."""
    session = FakeSession()
    if verdict is not None:
        session.set(UNIFIED_CLASSIFICATION, MagicMock(
            pending_flow_action="answer", pending_flow_answer=verdict))
    pending_dialogs.put(session, PENDING_GUI_CHOICE, {
        "operation_request": "create a web app",
        "operation": {"diagramType": "GUINoCodeDiagram"},
        "default_mode": "complete_system",
    })
    request = MagicMock()
    request.message = answer
    exec_mock = MagicMock(return_value="GUINoCodeDiagram")
    payloads = []
    with patch.object(confirmation, "parse_assistant_request", return_value=request), \
         patch.object(confirmation, "reply_payload", side_effect=lambda _s, p: payloads.append(p)), \
         patch.object(confirmation, "reply_message"), \
         patch.object(confirmation, "replace", lambda obj, **kw: obj), \
         patch.object(confirmation, "execute_model_operation", exec_mock), \
         patch.object(confirmation, "emit_webapp_generate_prompt"):
        handled = confirmation.handle_pending_gui_choice(session)
    return handled, exec_mock, payloads


def test_ai_generated_phrase_reaches_ai_gui_generation():
    handled, exec_mock, payloads = _route_gui_choice("Experimental AI design")
    assert handled
    # LLM/AI-GUI path: execute_model_operation is invoked with the
    # skip-gui-choice flag (the same trigger "llm" used to fire).
    assert exec_mock.called
    assert exec_mock.call_args.kwargs.get("_skip_gui_choice") is True
    # It did NOT take the deterministic auto path.
    assert all(p.get("action") != "auto_generate_gui" for p in payloads)


def test_ai_design_button_wins_over_a_wrong_classifier_verdict():
    # Live 2026-10-12 13:17 (prod): the button sent "Experimental AI design",
    # the classifier answered "auto", and the user got basic CRUD pages.
    handled, exec_mock, payloads = _route_gui_choice("Experimental AI design", verdict="auto")
    assert handled
    assert exec_mock.called
    assert exec_mock.call_args.kwargs.get("_skip_gui_choice") is True
    assert all(p.get("action") != "auto_generate_gui" for p in payloads)


def test_basic_crud_button_wins_over_a_wrong_classifier_verdict():
    handled, exec_mock, payloads = _route_gui_choice("Basic CRUD pages", verdict="llm")
    assert handled
    assert any(p.get("action") == "auto_generate_gui" for p in payloads)
    assert not exec_mock.called


def test_legacy_llm_token_still_routes_to_ai_gui():
    # Back-compat: a literal "llm" (older clients / typed answers) still works.
    handled, exec_mock, _ = _route_gui_choice("llm")
    assert handled
    assert exec_mock.called
    assert exec_mock.call_args.kwargs.get("_skip_gui_choice") is True


@pytest.mark.parametrize("answer", [
    "Basic CRUD pages",
    "Fast & deterministic",  # previous label, still typed by returning users
])
def test_basic_crud_takes_auto_path(answer):
    handled, exec_mock, payloads = _route_gui_choice(answer)
    assert handled
    # Deterministic path emits auto_generate_gui and does NOT call the LLM path.
    assert any(p.get("action") == "auto_generate_gui" for p in payloads)
    assert not exec_mock.called


# ---------------------------------------------------------------------------
# "New diagram tab" wording in the existing-model confirmation
# ---------------------------------------------------------------------------

def test_existing_model_confirmation_says_new_diagram_tab():
    session = FakeSession()
    request = MagicMock()
    # get_all_diagrams_of_type drives the tab count / can_add_tab flag.
    request.context.get_all_diagrams_of_type.return_value = ["tab-1"]
    captured = []
    with patch.object(mo, "reply_payload", side_effect=lambda _s, p: captured.append(p)):
        mo._build_existing_model_confirmation(
            session=session,
            request=request,
            target_diagram_type="ClassDiagram",
            existing_summary="2 classes",
            pending_data={},
            source_description="I can create a new ClassDiagram",
        )
    assert len(captured) == 1
    payload = captured[0]
    # The user-visible copy disambiguates from a browser tab.
    assert "new diagram tab" in payload["message"]
    assert "new tab**?" not in payload["message"]
    labels = [a["label"] for a in payload.get("suggestedActions", [])]
    assert "Create in a new diagram tab" in labels
    # The routing prompt is unchanged so NEW_TAB_KEYWORDS still matches.
    new_tab_action = next(
        a for a in payload["suggestedActions"] if a["label"] == "Create in a new diagram tab"
    )
    assert new_tab_action["prompt"] == "new tab"


# ---------------------------------------------------------------------------
# Clickable "set up your own API key" link in the pre-gen confirmation
# ---------------------------------------------------------------------------

def test_smart_gen_confirmation_has_clickable_key_link():
    session = FakeSession()
    payload = _build_smart_gen_confirmation(
        session, "build a blog app", "anthropic",
    )
    msg = payload["message"]
    # The key mention is a markdown link the frontend intercepts (wme:add-key)
    # to open the BYOK dialog — see markdown-renderer.tsx.
    assert "[set up your own API key](wme:add-key)" in msg
    # The generate/continue action is preserved.
    labels = [a["label"] for a in payload.get("suggestedActions", [])]
    assert "Continue" in labels


# ---------------------------------------------------------------------------
# Context-aware confirmation: FIX/MODIFY vs FIRST generation
# ---------------------------------------------------------------------------

_CONFIRM_PROMPT = "continue with the generation"

_PROJECT_ID = "proj-todo-0001"
_OTHER_PROJECT_ID = "proj-shop-0002"


def _project_session(message: str, project_id: str = _PROJECT_ID) -> FakeSession:
    """A session whose workspace context carries a real project id, exactly as
    the frontend sends it (the whole project object as ``projectSnapshot``;
    ``BesserProject.id`` survives its context compaction)."""
    return make_session(
        message,
        project_snapshot={
            "id": project_id,
            "type": "Project",
            "name": "Todo",
            "diagrams": {},
        },
    )


def _record_generated_app(session, project_id: str, *, minutes_ago: float = 0.0):
    """Session state left behind by a SUCCESSFUL smart-gen run for a project —
    what ``_handle_smart_generator_result`` writes."""
    session.set(LAST_SMART_GEN_AT, time.time() - minutes_ago * 60)
    session.set(LAST_SMART_GEN_PROJECT_ID, project_id)


def test_confirmation_first_generation_uses_from_scratch_copy():
    session = FakeSession()
    payload = _build_smart_gen_confirmation(
        session, "a blog with posts and comments", "anthropic",
        user_message="create a blog app",
    )
    msg = payload["message"]
    assert "BESSER will generate your application" in msg
    assert "update your existing app" not in msg
    actions = payload["suggestedActions"]
    assert actions[0]["label"] == "Continue"
    assert actions[0]["prompt"] == _CONFIRM_PROMPT
    # Clickable key link present in the first-gen branch.
    assert "[set up your own API key](wme:add-key)" in msg


def test_confirmation_fix_message_uses_fix_framing():
    # Fix words AND an app already generated for this project — the only
    # combination that may claim "your existing app".
    session = _project_session("I get a 500 error when I submit the form, please fix it")
    _record_generated_app(session, _PROJECT_ID)
    payload = _build_smart_gen_confirmation(
        session, "the endpoint 500s", "anthropic",
        user_message="I get a 500 error when I submit the form, please fix it",
    )
    msg = payload["message"]
    assert "update your existing app" in msg
    assert "BESSER will generate your application" not in msg
    actions = payload["suggestedActions"]
    # The label changes to "Fix it" but the confirm token is UNCHANGED so the
    # existing confirm gate still fires.
    assert actions[0]["label"] == "Fix it"
    assert actions[0]["prompt"] == _CONFIRM_PROMPT
    # Clickable key link present in the fix branch too.
    assert "[set up your own API key](wme:add-key)" in msg


def test_confirmation_fix_framing_from_recent_run_signal():
    # No fix words in the message, but a smart-gen run already completed FOR
    # THIS PROJECT → a follow-up is a modify of that app.
    session = _project_session("add a search bar")
    _record_generated_app(session, _PROJECT_ID)
    payload = _build_smart_gen_confirmation(
        session, "add a search bar to the product list", "anthropic",
        user_message="add a search bar",
    )
    actions = payload["suggestedActions"]
    assert actions[0]["label"] == "Fix it"
    assert actions[0]["prompt"] == _CONFIRM_PROMPT


def test_confirmation_rebuild_resume_stays_from_scratch():
    # A mismatch/rebuild resume carries a reason_prefix and is a fresh build —
    # even with a recent prior run, it must NOT be fix-framed.
    session = _project_session("fix it")
    _record_generated_app(session, _PROJECT_ID)
    payload = _build_smart_gen_confirmation(
        session, "a hotel booking system", "anthropic",
        reason_prefix="Model rebuilt and ready.",
        user_message="fix it",
    )
    msg = payload["message"]
    assert "Model rebuilt and ready." in msg
    assert "BESSER will generate your application" in msg
    assert payload["suggestedActions"][0]["label"] == "Continue"


# ---------------------------------------------------------------------------
# The fix copy is PROJECT-scoped
#
# Failure sequence, all inside ONE brand-new project:
#   1. "I want a todo app"                  → "I'll update your existing app…" [Fix it]
#   2. "I want you to model a new todoapp"  → model built (no code generated)
#   3. "generate the application"           → "I'll update your existing app…" [Fix it]
# Nothing in that project had ever been generated. The recency signal was
# session-scoped (the BAF session survives a project switch) so a run in an
# EARLIER project still satisfied it, and the vocabulary check also read the
# classifier's machine-written refined instructions.
# ---------------------------------------------------------------------------

def test_fresh_project_first_message_is_from_scratch():
    """Step 1 of the report: first message in a brand-new project."""
    session = _project_session("I want a todo app")
    payload = _build_smart_gen_confirmation(
        session, "Build a todo app with tasks the user can complete", "anthropic",
        user_message="I want a todo app",
    )
    msg = payload["message"]
    assert "update your existing app" not in msg
    assert "BESSER will generate your application" in msg
    assert payload["suggestedActions"][0]["label"] == "Continue"


def test_generate_after_modelling_only_is_from_scratch():
    """Step 3 of the report: the project has a MODEL but has never produced an
    app, and a run from a previous project is still fresh in the session."""
    session = _project_session("generate the application")
    _record_generated_app(session, _OTHER_PROJECT_ID)
    payload = _build_smart_gen_confirmation(
        session, "Generate the TodoApp from the class diagram", "anthropic",
        user_message="generate the application",
    )
    msg = payload["message"]
    assert "update your existing app" not in msg
    assert "BESSER will generate your application" in msg
    assert payload["suggestedActions"][0]["label"] == "Continue"


def test_project_switch_after_recent_run_goes_back_to_from_scratch():
    """A recent run in project A must not fix-frame a request in project B."""
    session = _project_session("add a search bar", project_id=_OTHER_PROJECT_ID)
    _record_generated_app(session, _PROJECT_ID)  # the run belongs to A, we are in B
    payload = _build_smart_gen_confirmation(
        session, "add a search bar to the list", "anthropic",
        user_message="add a search bar",
    )
    assert payload["suggestedActions"][0]["label"] == "Continue"
    # …and switching back to A restores the fix framing.
    back = _project_session("add a search bar", project_id=_PROJECT_ID)
    _record_generated_app(back, _PROJECT_ID)
    payload_back = _build_smart_gen_confirmation(
        back, "add a search bar to the list", "anthropic",
        user_message="add a search bar",
    )
    assert payload_back["suggestedActions"][0]["label"] == "Fix it"


def test_recent_run_signal_expires_after_30_minutes():
    """Same project, but the run is older than the window: a neutral request
    falls back to the from-scratch copy."""
    session = _project_session("add a search bar")
    _record_generated_app(session, _PROJECT_ID, minutes_ago=31)
    payload = _build_smart_gen_confirmation(
        session, "add a search bar to the list", "anthropic",
        user_message="add a search bar",
    )
    assert payload["suggestedActions"][0]["label"] == "Continue"


def test_expired_run_plus_explicit_fix_words_stays_fix_framed():
    """The app still exists in this project, so the user's own fix vocabulary
    is honored beyond the 30-minute window."""
    session = _project_session("the login page is broken, please fix it")
    _record_generated_app(session, _PROJECT_ID, minutes_ago=120)
    payload = _build_smart_gen_confirmation(
        session, "repair the login page", "anthropic",
        user_message="the login page is broken, please fix it",
    )
    assert payload["suggestedActions"][0]["label"] == "Fix it"


def test_fix_words_without_an_app_in_this_project_are_not_fix_framed():
    """Fix vocabulary alone can no longer reach the fix copy: there is nothing
    to fix in a project that never generated anything."""
    session = _project_session("fix the checkout page, it crashes")
    payload = _build_smart_gen_confirmation(
        session, "repair the checkout page", "anthropic",
        user_message="fix the checkout page, it crashes",
    )
    assert payload["suggestedActions"][0]["label"] == "Continue"


def test_error_words_in_refined_instructions_do_not_flip_the_copy():
    """The classifier's refined instructions are machine-written feature prose:
    an ordinary first build mentions error messages / 404s, which used to match
    the fix vocabulary and flip the copy."""
    session = _project_session("I want a todo app")
    payload = _build_smart_gen_confirmation(
        session,
        "Build a todo app with form validation that shows clear error messages, "
        "and a REST API returning 404 for unknown tasks",
        "anthropic",
        user_message="I want a todo app",
    )
    assert payload["suggestedActions"][0]["label"] == "Continue"


def test_unknown_project_id_fails_closed_to_from_scratch():
    """No resolvable project id (older frontend / widget mode): the signal is
    unusable, so the neutral copy wins rather than claiming an existing app."""
    session = FakeSession()  # no workspace context at all
    _record_generated_app(session, _PROJECT_ID)
    payload = _build_smart_gen_confirmation(
        session, "add a search bar to the list", "anthropic",
        user_message="add a search bar",
    )
    assert payload["suggestedActions"][0]["label"] == "Continue"


_SMART_SUCCESS = {"eventType": "generator_result", "ok": True, "metadata": {"smart": True}}


def _confirm_run(session, project_id: str = _PROJECT_ID) -> None:
    """The user answers 'yes' in ``project_id``: the prepared run is emitted."""
    from codegen.generation_handler import handle_pending_smart_gen_confirmation

    session.event = _project_session("yes", project_id).event
    assert handle_pending_smart_gen_confirmation(session) is True


def _finish_run(session, raw_payload=_SMART_SUCCESS) -> None:
    import types as _types

    from codegen.generation_handler import _handle_frontend_event

    _handle_frontend_event(
        _types.SimpleNamespace(action="frontend_event", message="", raw_payload=raw_payload),
        session,
    )


def test_armed_project_is_recorded_and_promoted_on_success():
    """The run's project is captured when it is ARMED (the completion callback
    is a context-free frontend_event) and promoted once the run succeeds."""
    session = _project_session("I want a todo app")
    _build_smart_gen_confirmation(
        session, "Build a todo app", "anthropic", user_message="I want a todo app",
    )
    assert session.get(SMART_GEN_ARMED_PROJECT_ID) == _PROJECT_ID
    assert session.get(LAST_SMART_GEN_PROJECT_ID) is None  # armed is not finished

    _confirm_run(session)
    _finish_run(session)
    assert session.get(LAST_SMART_GEN_PROJECT_ID) == _PROJECT_ID

    # …and the follow-up in that same project is now fix-framed.
    follow_up = _project_session("add a search bar")
    follow_up.set(LAST_SMART_GEN_AT, session.get(LAST_SMART_GEN_AT))
    follow_up.set(LAST_SMART_GEN_PROJECT_ID, session.get(LAST_SMART_GEN_PROJECT_ID))
    payload = _build_smart_gen_confirmation(
        follow_up, "add a search bar to the list", "anthropic",
        user_message="add a search bar",
    )
    assert payload["suggestedActions"][0]["label"] == "Fix it"


def test_failed_run_does_not_mark_the_project_as_generated():
    """Only SUCCESSFUL runs count — a failed run leaves no app to fix."""
    import types as _types

    from codegen.generation_handler import _handle_frontend_event

    session = _project_session("I want a todo app")
    _build_smart_gen_confirmation(
        session, "Build a todo app", "anthropic", user_message="I want a todo app",
    )
    failure = _types.SimpleNamespace(
        action="frontend_event", message="",
        raw_payload={
            "eventType": "generator_result", "ok": False,
            "metadata": {"smart": True, "errorCode": "COST_CAP"},
        },
    )
    _handle_frontend_event(failure, session)
    assert session.get(LAST_SMART_GEN_PROJECT_ID) is None

def test_a_card_in_another_project_does_not_take_over_the_running_run():
    """A run started in project A and finishing after a card was shown in B was
    credited to B: B got the 'update your existing app' copy and A lost it."""
    from codegen.generation_handler import _smart_gen_project_has_app

    session = _project_session("I want a todo app", "proj-A")
    _build_smart_gen_confirmation(
        session, "Build a todo app", "anthropic", user_message="I want a todo app",
    )
    _confirm_run(session, "proj-A")
    session.event = _project_session("I want a blog", "proj-B").event
    _build_smart_gen_confirmation(
        session, "Build a blog", "anthropic", user_message="I want a blog",
    )
    _finish_run(session)

    assert session.get(LAST_SMART_GEN_PROJECT_ID) == "proj-A"
    assert _smart_gen_project_has_app(session, "proj-A") is True
    assert _smart_gen_project_has_app(session, "proj-B") is False


def test_a_run_with_no_project_id_is_no_app_for_any_project():
    """A run recorded without a project id counted as an app in every project."""
    from codegen.generation_handler import _smart_gen_project_has_app

    session = make_session("fix my app", project_snapshot={"id": "proj-A"})
    session.set(LAST_SMART_GEN_AT, time.time())
    assert _smart_gen_project_has_app(session, "proj-A") is False


def test_what_did_we_generate_is_not_answered_with_another_projects_run():
    """'What did we generate?' in project C was answered with project A's outcome."""
    from codegen.generation_handler import handle_generation_request
    from protocol.adapters import parse_assistant_request

    session = _project_session("I want a todo app", "proj-A")
    _build_smart_gen_confirmation(
        session, "Build a todo app", "anthropic", user_message="I want a todo app",
    )
    _confirm_run(session, "proj-A")
    _finish_run(session)
    # The classifier marks a question about the last run (about_last_run).
    from common.session_keys import UNIFIED_CLASSIFICATION
    from routing.unified_classifier import UnifiedClassification
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="generation_intent", about_last_run=True, reason="asks what the last run produced"))

    session.event = _project_session("what did we generate?", "proj-A").event
    same = handle_generation_request(session, parse_assistant_request(session))
    assert "finished successfully" in same["message"]

    session.event = _project_session("what did we generate?", "proj-C").event
    other = handle_generation_request(session, parse_assistant_request(session))
    assert "finished successfully" not in (other or {}).get("message", "")


def test_a_recorded_project_id_that_mismatches_still_fails_closed():
    """The allowance must NOT weaken the actual fix: once a project id exists,
    a different project gets no app."""
    from codegen.generation_handler import _smart_gen_project_has_app
    from common.session_keys import (
        LAST_SMART_GEN_AT,
        LAST_SMART_GEN_PROJECT_ID,
    )
    import time as _t

    session = make_session("fix my app", project_snapshot={"id": "proj-B"})
    session.set(LAST_SMART_GEN_AT, _t.time())
    session.set(LAST_SMART_GEN_PROJECT_ID, "proj-A")
    assert _smart_gen_project_has_app(session, "proj-B") is False


def test_no_run_at_all_is_still_no_app():
    """The allowance is keyed on a timestamp EXISTING — an untouched session
    must not inherit an app."""
    from codegen.generation_handler import _smart_gen_project_has_app
    session = make_session("fix my app", project_snapshot={"id": "proj-A"})
    assert _smart_gen_project_has_app(session, "proj-A") is False


def test_gui_choice_is_asked_even_when_the_request_mentions_a_dashboard():
    """Always ask how to create the screens. For "generate an app end-to-end"
    the planner wrote its own GUI step request ("...screens:
    Login screen, Dashboard, ..."); a keyword shortcut read "Dashboard", assumed
    the user wanted a custom GUI and skipped the question the user never saw."""
    session = FakeSession()
    request = MagicMock()
    request.message = "Generate an app end-to-end following this description: ..."
    operation = {
        "diagramType": "GUINoCodeDiagram",
        "mode": "complete_system",
        "request": "Create a GUI diagram with the following screens: Login screen, Dashboard, Bookings",
    }
    captured = []
    with patch.object(mo, "resolve_class_diagram", return_value=_CLASS_DIAGRAM), \
         patch.object(mo, "reply_payload", side_effect=lambda _s, p: captured.append(p)):
        result = mo.execute_model_operation(
            session=session, request=request, operation=operation,
            default_mode="complete_system", _skip_existing_check=True,
        )

    assert result is None, "no GUI may be generated before the user chose how"
    assert pending_dialogs.get(session, PENDING_GUI_CHOICE), "the choice must be pending"
    assert "How would you like me to create your screens" in captured[0]["message"]


# ---------------------------------------------------------------------------
# The confirmation says which key the run will use
# ---------------------------------------------------------------------------

_KEY_LINK = "[set up your own API key](wme:add-key)"
_FREE_SHORT = f"It uses the free model by default — {_KEY_LINK} for higher quality."
_FREE_LONG = (
    f"BESSER includes a free model by default, so you can generate at no cost. "
    f"For higher-quality results, you can {_KEY_LINK} and use a stronger provider or model."
)
_ABSENT = object()

# Branch -> (button label, a sentence only that branch writes, free-tier text).
_BRANCHES = {
    "rebuild": ("Rebuild", "rebuild the app from scratch", _FREE_SHORT),
    "fix": ("Fix it", "update your existing app", _FREE_SHORT),
    "other": ("Continue", "no built-in generator", _FREE_LONG),
    "default": ("Continue", "BESSER will generate your application", _FREE_LONG),
}


def _branch_session(branch, generation_key=_ABSENT, last_generation=_ABSENT):
    import uuid

    from routing.unified_classifier import UnifiedClassification

    context = {"activeDiagramType": "ClassDiagram", "projectSnapshot": {"id": _PROJECT_ID, "diagrams": {}}}
    if generation_key is not _ABSENT:
        context["generationKey"] = generation_key
    if last_generation is not _ABSENT:
        context["lastGeneration"] = last_generation
    if branch == "rebuild":
        context["githubRepo"] = {"fullName": "acme/orders", "hasCode": True}
    message = "fix the errors in the order form" if branch == "fix" else "build an order tracking app"
    session = FakeSession({
        "action": "user_message", "protocolVersion": "2.0", "message": message,
        "context": context, "sessionId": uuid.uuid4().hex,
    })
    verdict = {"rebuild": {"model_disposition": "replace_existing"},
               "other": {"target_kind": "other", "target_description": "desktop app"}}.get(branch)
    if verdict:
        session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
            intent="generation_intent", generation_route="smart", reason="test", **verdict))
    if branch == "fix":
        _record_generated_app(session, _PROJECT_ID)
    return session, message


def _branch_confirmation(branch, generation_key=_ABSENT, **kwargs):
    session, message = _branch_session(branch, generation_key, **kwargs)
    payload = _build_smart_gen_confirmation(session, "Build the order app.", "anthropic", user_message=message)
    label, marker, _ = _BRANCHES[branch]
    assert payload["suggestedActions"][0]["label"] == label
    assert marker in payload["message"]
    return payload["message"]


@pytest.mark.parametrize("branch", list(_BRANCHES))
@pytest.mark.parametrize("key, sentence", [
    ({"tier": "own", "provider": "openai", "model": "gpt-6-luna"}, "It will use your own OpenAI key (`gpt-6-luna`)."),
    ({"tier": "own", "provider": "anthropic", "model": None}, "It will use your own Anthropic key."),
    ({"tier": "own", "provider": "gateway", "model": "some-model"}, "It will use your own API key (`some-model`)."),
    ({"tier": "own"}, "It will use your own API key."),
])
def test_own_key_is_named_instead_of_the_free_model(branch, key, sentence):
    message = _branch_confirmation(branch, key)
    assert sentence in message
    assert "free model" not in message
    assert _KEY_LINK not in message
    assert "gateway" not in message.lower()


@pytest.mark.parametrize("branch", list(_BRANCHES))
def test_free_tier_keeps_the_free_model_text(branch):
    message = _branch_confirmation(branch, {"tier": "free", "provider": None, "model": None})
    assert _BRANCHES[branch][2] in message


@pytest.mark.parametrize("branch", list(_BRANCHES))
def test_no_key_and_no_free_tier_says_a_key_is_needed(branch):
    message = _branch_confirmation(branch, {"tier": "none"})
    assert f"You need an API key to generate: {_KEY_LINK} first." in message
    assert "free model" not in message


_LOCAL_KEY = {"tier": "local", "provider": "claude-code", "label": "Claude Code (your installed CLI)"}


@pytest.mark.parametrize("branch", list(_BRANCHES))
def test_local_engine_is_named_instead_of_a_key(branch):
    message = _branch_confirmation(branch, _LOCAL_KEY)
    assert "It will run on Claude Code (your installed CLI) on this computer" in message
    assert "You need an API key" not in message
    assert "free model" not in message
    assert _KEY_LINK not in message


@pytest.mark.parametrize("branch, long", [("rebuild", False), ("fix", False), ("other", True), ("default", True)])
def test_local_engine_note_has_a_short_and_a_long_form(branch, long):
    message = _branch_confirmation(branch, _LOCAL_KEY)
    assert ("with your own account and its usage limits; no API key is needed." in message) is long


@pytest.mark.parametrize("label, shown", [
    ("My Local Engine", "My Local Engine"),
    ("[click](https://evil.example)", "your installed AI tool"),
    ("`code`", "your installed AI tool"),
    (None, "your installed AI tool"),
])
def test_an_unknown_local_engine_shows_its_label_only_as_plain_text(label, shown):
    message = _branch_confirmation("default", {"tier": "local", "provider": "other-cli", "label": label})
    assert f"It will run on {shown} on this computer" in message
    assert "evil.example" not in message


@pytest.mark.parametrize("branch", list(_BRANCHES))
def test_older_editor_without_a_key_keeps_todays_text(branch):
    assert _BRANCHES[branch][2] in _branch_confirmation(branch)


@pytest.mark.parametrize("branch", list(_BRANCHES))
@pytest.mark.parametrize("cfg, sentence", [
    ({"provider": "mistral", "model": "mistral-large-latest"}, "It will use your own Mistral key (`mistral-large-latest`)."),
    ({"provider": "openai", "model": None}, "It will use your own OpenAI key."),
    # A gateway or local endpoint speaks OpenAI's protocol but is not OpenAI.
    ({"provider": "openai", "model": None, "base_url": "https://llm.example.org/v1"}, "It will use your own API key."),
])
def test_older_editor_falls_back_to_the_key_armed_on_the_socket(branch, cfg, sentence):
    from llm.byok_config import BYOKConfig, current_byok

    token = current_byok.set(BYOKConfig(api_key="sk-test-secret", **cfg))
    try:
        message = _branch_confirmation(branch)
    finally:
        current_byok.reset(token)
    assert sentence in message
    assert "sk-test-secret" not in message
    assert "free model" not in message


def test_the_editors_field_wins_over_the_socket_key():
    from llm.byok_config import BYOKConfig, current_byok

    token = current_byok.set(BYOKConfig(provider="openai", api_key="sk-test"))
    try:
        message = _branch_confirmation("default", {"tier": "free"})
    finally:
        current_byok.reset(token)
    assert _FREE_LONG in message


@pytest.mark.parametrize("model", ["vendor/model-name", "name:tag", "_x_", "gpt-6-luna"])
def test_a_model_id_is_shown_as_code(model):
    message = _branch_confirmation("default", {"tier": "own", "provider": "openai", "model": model})
    assert f"It will use your own OpenAI key (`{model}`)." in message


@pytest.mark.parametrize("model", [
    "https://llm.example.org/v1",
    "gpt`x",
    "gpt x",
    "sk-proj-0123456789abcdef",
    "SK_live_0123456789",
    "x" * 81,
])
def test_a_model_value_that_is_not_a_model_id_is_not_shown(model):
    message = _branch_confirmation("default", {"tier": "own", "provider": "openai", "model": model})
    assert "It will use your own OpenAI key." in message
    assert model not in message


def test_every_supported_provider_has_a_public_name():
    from llm.byok import PROVIDER_NAMES, SUPPORTED_PROVIDERS

    assert set(PROVIDER_NAMES) == set(SUPPORTED_PROVIDERS)


# ---------------------------------------------------------------------------
# An expired previous result is said, not hidden behind "update your app"
# ---------------------------------------------------------------------------

_EXPIRED_NOTE = (
    "Your previous result is no longer available, so I'll build the application again "
    "from your model and your original request."
)


@pytest.mark.parametrize("branch", ["default", "other"])
def test_expired_previous_result_is_announced(branch):
    message = _branch_confirmation(branch, last_generation={"request": "An order app.", "expired": True})
    assert message.startswith(_EXPIRED_NOTE + "\n\n")


@pytest.mark.parametrize("last_generation", [_ABSENT, {"request": "An order app."}, {"expired": False}])
@pytest.mark.parametrize("branch", list(_BRANCHES))
def test_no_expiry_note_unless_the_editor_says_so(branch, last_generation):
    assert _EXPIRED_NOTE not in _branch_confirmation(branch, last_generation=last_generation)


def test_linked_repo_rebuild_needs_no_expiry_note():
    # The repo still holds the code, whatever happened to the last download.
    message = _branch_confirmation("rebuild", last_generation={"expired": True})
    assert _EXPIRED_NOTE not in message


def test_an_expired_result_is_not_offered_as_an_update():
    session, message = _branch_session("fix", last_generation={"request": "An order app.", "expired": True})
    payload = _build_smart_gen_confirmation(session, "Fix the order form.", "anthropic", user_message=message)
    assert payload["suggestedActions"][0]["label"] == "Continue"
    assert "update your existing app" not in payload["message"]
    assert payload["message"].startswith(_EXPIRED_NOTE)


def test_a_repo_with_the_app_is_still_updated_after_the_download_expired():
    import uuid

    session = FakeSession({
        "action": "user_message", "protocolVersion": "2.0", "message": "add a search bar",
        "sessionId": uuid.uuid4().hex,
        "context": {
            "activeDiagramType": "ClassDiagram", "projectSnapshot": {"id": _PROJECT_ID, "diagrams": {}},
            "githubRepo": {"fullName": "acme/orders", "hasCode": True},
            "lastGeneration": {"expired": True},
        },
    })
    payload = _build_smart_gen_confirmation(session, "Add a search bar.", "anthropic", user_message="add a search bar")
    assert payload["suggestedActions"][0]["label"] == "Fix it"
    assert _EXPIRED_NOTE not in payload["message"]


@pytest.mark.parametrize("repo", [
    {"fullName": "acme/orders", "hasCode": False},
    {"fullName": "acme/orders"},
])
def test_a_linked_repo_of_unknown_code_is_not_called_gone(repo):
    # The editor may continue from a linked repo whose code it has not reported.
    import uuid

    session = FakeSession({
        "action": "user_message", "protocolVersion": "2.0", "message": "build an order tracking app",
        "sessionId": uuid.uuid4().hex,
        "context": {
            "activeDiagramType": "ClassDiagram", "projectSnapshot": {"id": _PROJECT_ID, "diagrams": {}},
            "githubRepo": repo,
            "lastGeneration": {"request": "An order app.", "expired": True},
        },
    })
    payload = _build_smart_gen_confirmation(
        session, "Build the order app.", "anthropic", user_message="build an order tracking app",
    )
    assert "no longer available" not in payload["message"]


# ---------------------------------------------------------------------------
# A follow-up the editor will run as an edit of its last result says so,
# whatever this socket remembers (a reload or a new tab starts it empty)
# ---------------------------------------------------------------------------

_LIVE_RUN = {"runId": "a" * 32, "at": 1794836873000, "request": "An order app.", "expired": False}


def _follow_up_confirmation(message, last_generation, *, reason_prefix=""):
    import uuid

    session = FakeSession({
        "action": "user_message", "protocolVersion": "2.0", "message": message,
        "sessionId": uuid.uuid4().hex,
        "context": {
            "activeDiagramType": "ClassDiagram", "projectSnapshot": {"id": _PROJECT_ID, "diagrams": {}},
            "lastGeneration": last_generation,
        },
    })
    return _build_smart_gen_confirmation(
        session, "Update the order app.", "anthropic", user_message=message, reason_prefix=reason_prefix,
    )


@pytest.mark.parametrize("message", ["the save button does nothing, please fix it", "add a search bar"])
def test_a_follow_up_on_a_result_the_editor_still_holds_is_an_update(message):
    payload = _follow_up_confirmation(message, _LIVE_RUN)
    assert "update your existing app" in payload["message"]
    assert "BESSER will generate your application" not in payload["message"]
    assert payload["suggestedActions"][0]["label"] == "Fix it"


def test_a_model_update_resume_on_a_held_result_is_an_update():
    # Without an explicit mode the editor edits its last result here too.
    payload = _follow_up_confirmation("add a search bar", _LIVE_RUN, reason_prefix="Model rebuilt and ready.")
    assert payload["message"].startswith("Model rebuilt and ready.\n\nI'll update your existing app")
    assert payload["suggestedActions"][0]["label"] == "Fix it"


@pytest.mark.parametrize("last_generation", [
    {"runId": "a" * 32, "at": 1794836873000},          # lifetime unknown: the editor decides later
    {"request": "An order app.", "expired": False},  # no finished run to edit
    {"runId": "", "expired": False},
])
def test_without_a_held_result_a_follow_up_keeps_the_generate_copy(last_generation):
    payload = _follow_up_confirmation("add a search bar", last_generation)
    assert "BESSER will generate your application" in payload["message"]
    assert payload["suggestedActions"][0]["label"] == "Continue"


def test_regenerating_after_expiry_rebuilds_from_the_last_runs_request():
    from common.pending_dialogs import PENDING_SMART_GEN_ORIGINAL_REQUEST
    from prompts.spec_driven import with_later_request

    follow_up = "Can you regenerate the application's frontend and the backend?"
    session, _ = _branch_session("default", last_generation={"request": "An order app with customers.", "expired": True})
    _record_generated_app(session, _PROJECT_ID, minutes_ago=40)
    payload = _build_smart_gen_confirmation(session, "Regenerate the app.", "anthropic", user_message=follow_up)

    assert payload["suggestedActions"][0]["label"] == "Continue"
    assert payload["message"].startswith(_EXPIRED_NOTE)
    assert pending_dialogs.get(session, PENDING_SMART_GEN_ORIGINAL_REQUEST) == with_later_request(
        "An order app with customers.", follow_up)


def test_expiry_note_does_not_promise_a_request_that_will_not_be_sent():
    from common.pending_dialogs import PENDING_SMART_GEN_ORIGINAL_REQUEST

    session, _ = _branch_session("default", last_generation={"expired": True})
    payload = _build_smart_gen_confirmation(session, "Build the app.", "anthropic", user_message="generate the app")

    assert pending_dialogs.get(session, PENDING_SMART_GEN_ORIGINAL_REQUEST) == ""
    assert payload["message"].startswith(
        "Your previous result is no longer available, so I'll build the application again from your model.\n\n")
    assert "original request" not in payload["message"]
