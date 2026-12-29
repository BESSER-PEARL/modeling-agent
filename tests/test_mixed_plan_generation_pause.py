"""Mixed "design X and generate Y" plans pause before generating — for EVERY
generator type, not just web_app.

Bug: "design a hospital system and generate the Pydantic models" injected
the model with a message asking "review or continue with generating?" and then
immediately ran the generation anyway, self-answering its own question.

The fix generalizes the web-app pause: execution/planning.py strips the
generation op from a mixed plan and stashes it in the existing pending-
generation state (PENDING_GENERATOR_TYPE / PENDING_GENERATOR_CONFIG) marked
with PLAN_GENERATION_CONFIRM_FLAG; handle_generation_request then fires it only
on an affirmative answer. Direct generation requests (no modeling step) keep
their current immediate-dispatch behavior — covered here and in
test_webapp_generation_gate.py.
"""

import types

import pytest
from unittest.mock import MagicMock, patch

import execution.planning as planning
from codegen.generation_handler import handle_generation_request
from protocol.types import AssistantRequest, WorkspaceContext
from common.session_keys import (
    UNIFIED_CLASSIFICATION,
    UNIFIED_CLASSIFICATION_EVENT_ID,
)
from common.pending_dialogs import (
    PENDING_GENERATOR_CONFIG,
    PENDING_GENERATOR_TYPE,
    PLAN_GENERATION_CONFIRM_FLAG,
)

from tests.conftest import FakeSession, MINIMAL_CLASS_MODEL, make_session
from common import pending_dialogs


_CLASS_MODEL = {
    "elements": {
        "class-1": {"type": "Class", "name": "Doctor"},
    },
    "relationships": {},
}


def _cache_verdict(
    session,
    intent,
    *,
    flow_action=None,
    flow_answer=None,
    generation_route=None,
    generator_type=None,
):
    """Populate the per-message unified-classification cache the way the
    state_bodies priority-0 hook does in production (verdict + event id, so
    ``get_or_classify`` treats it as this message's classification)."""
    session.set(UNIFIED_CLASSIFICATION, types.SimpleNamespace(
        intent=intent,
        generation_route=generation_route,
        generator_type=generator_type,
        refined_instructions=None,
        provider="anthropic",
        reason="cached",
        domain_mismatch=False,
        suggested_new_domain=None,
        pending_flow_action=flow_action,
        pending_flow_answer=flow_answer,
    ))
    from routing.unified_classifier import _current_event_id
    event_id = _current_event_id(session)
    if event_id is not None:
        session.set(UNIFIED_CLASSIFICATION_EVENT_ID, event_id)


def _make_request(message: str) -> AssistantRequest:
    return AssistantRequest(
        action="user_message",
        message=message,
        context=WorkspaceContext(
            active_diagram_type="ClassDiagram",
            active_model=_CLASS_MODEL,
            project_snapshot={
                "name": "Hospital",
                "diagrams": {"ClassDiagram": [{"model": _CLASS_MODEL}]},
            },
        ),
    )


def _arm_paused_generation(session, generator_type="pydantic", config=None):
    """Stash a plan-paused generation exactly as execution/planning.py does."""
    pending_dialogs.put(session, PENDING_GENERATOR_TYPE, generator_type)
    pending_dialogs.put(session,
        PENDING_GENERATOR_CONFIG, {**(config or {}), PLAN_GENERATION_CONFIRM_FLAG: True},
    )


# ---------------------------------------------------------------------------
# Planning side: the mixed plan strips + stashes; failures disarm the stash
# ---------------------------------------------------------------------------

def _run_plan(plan, model_op_result="ClassDiagram", model_op_raises=False):
    prompt = MagicMock()
    session = FakeSession()
    if model_op_raises:
        model_op = MagicMock(side_effect=RuntimeError("boom"))
    else:
        model_op = MagicMock(return_value=model_op_result)
    with patch.object(planning, "plan_assistant_operations", return_value=plan), \
         patch.object(planning, "execute_model_operation", model_op), \
         patch.object(planning, "reply_payload"), \
         patch.object(planning, "reply_message"), \
         patch.object(planning, "emit_webapp_generate_prompt", prompt), \
         patch.object(planning, "_report_progress"), \
         patch.object(planning, "build_request_for_target", side_effect=lambda r, t: r):
        planning.execute_planned_operations(
            session, _empty_project_request(), "complete_system",
        )
    return prompt, session


class TestMixedPlanPause:
    def test_mixed_plan_pauses_pydantic_generation(self):
        """The repro shape: model step + pydantic generation step."""
        plan = [
            {"type": "model", "diagramType": "ClassDiagram",
             "mode": "complete_system", "request": "design a hospital system"},
            {"type": "generation", "generatorType": "pydantic", "config": {}},
        ]
        prompt, session = _run_plan(plan)
        assert not prompt.called
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == "pydantic"
        stash = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
        assert stash.get(PLAN_GENERATION_CONFIRM_FLAG) is True
        # Only this plan's modeling reply may ask to continue with generation (#747).
        assert plan[0].get(pending_dialogs.PLAN_PAUSED_GENERATION_OP_KEY) is True

    def test_paused_stash_preserves_planned_config(self):
        plan = [
            {"type": "model", "diagramType": "ClassDiagram",
             "mode": "complete_system", "request": "design a store"},
            {"type": "generation", "generatorType": "sql",
             "config": {"dialect": "postgresql"}},
        ]
        _prompt, session = _run_plan(plan)
        stash = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
        assert stash.get("dialect") == "postgresql"
        assert stash.get(PLAN_GENERATION_CONFIRM_FLAG) is True

    def test_screens_plus_django_pauses_django_not_a_web_app(self):
        """'A library app with a books page ... and generate a Django backend'
        was answered with the web-app prompt; the Django request was dropped."""
        plan = [
            {"type": "model", "diagramType": "ClassDiagram",
             "mode": "complete_system", "request": "design a library"},
            {"type": "model", "diagramType": "GUINoCodeDiagram",
             "mode": "complete_system", "request": "books and members pages"},
            {"type": "generation", "generatorType": "django", "config": {}},
        ]
        prompt, session = _run_plan(plan)
        assert not prompt.called, "no web-app prompt for a Django request"
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == "django"
        assert pending_dialogs.get(session, pending_dialogs.PENDING_WEBAPP_GENERATE) is None

    def test_model_op_failure_clears_paused_generation(self):
        """A broken build must never leave a generator armed to fire later."""
        plan = [
            {"type": "model", "diagramType": "ClassDiagram",
             "mode": "complete_system", "request": "design a hospital system"},
            {"type": "generation", "generatorType": "pydantic", "config": {}},
        ]
        _prompt, session = _run_plan(plan, model_op_raises=True)
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None
        assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) is None


_LLM_FAILURE = {"action": "assistant_message", "errorCode": "llm_failure",
                "message": "I couldn't build it, please rephrase."}


def _install_handlers(results, monkeypatch):
    """Handlers whose reply per diagram type is *results*' (default: a built
    diagram); returns the list of types whose handler was called."""
    from conversation import agent_context as ctx

    called = []

    class _Handler:
        def __init__(self, dtype):
            self.dtype = dtype

        def generate_complete_system(self, prompt, **kw):
            called.append(self.dtype)
            return dict(results.get(self.dtype) or {
                "action": "inject_complete_system", "message": f"Built {self.dtype}.",
                "systemSpec": {"classes": [{"className": "Book"}]}})

    class _Factory:
        def get_handler(self, dtype):
            return _Handler(dtype)

    monkeypatch.setattr(ctx, "diagram_factory", _Factory())
    return called


def _empty_project_request():
    return AssistantRequest(message="design a library", context=WorkspaceContext(
        project_snapshot={"id": "p1", "diagrams": {}}))


def _run_real_plan(plan, results, monkeypatch):
    """The plan through the real model-operation code."""
    called = _install_handlers(results, monkeypatch)
    session = FakeSession()
    request = _empty_project_request()
    with patch.object(planning, "plan_assistant_operations", return_value=plan):
        planning.execute_planned_operations(
            session, request, "complete_system",
        )
    return session, called


class TestSettingsOfThePlanMessage:
    """'design a shop and generate postgres sql', then 'generate', asked for the
    SQL dialect; 'generate django without docker' ran with Docker files."""

    def _pause(self, monkeypatch, message, generator):
        """The message through the real planner, up to the pause."""
        from routing.unified_classifier import UnifiedClassification

        _install_handlers({}, monkeypatch)
        session = FakeSession()
        session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
            intent="create_complete_system_intent", target_diagram_type="ClassDiagram",
            then_generate=generator, reason="test"))
        request = _empty_project_request()
        request.message = message
        planning.execute_planned_operations(session, request, "complete_system")
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == generator
        return session

    @pytest.mark.parametrize("message, generator, setting", [
        ("design a shop and generate postgres sql", "sql", {"dialect": "postgresql"}),
        # Asked for the dialect again.
        ("Design a shop and generate PostgreSQL", "sql", {"dialect": "postgresql"}),
        ("Design a shop and generate a PostgreSQL database", "sql", {"dialect": "postgresql"}),
        ("Design a shop, then generate the postgres schema for it.", "sql", {"dialect": "postgresql"}),
        ("design an inventory of our mysql servers and generate PostgreSQL", "sql", {"dialect": "postgresql"}),
        ("Design a shop\ngenerate PostgreSQL", "sql", {"dialect": "postgresql"}),
        ("Design a shop. Then generate a new Oracle database, please.", "sql", {"dialect": "oracle"}),
        ("Design a hospital management system for our clinic and generate MySQL", "sqlalchemy", {"dbms": "mysql"}),
        ("design a shop and generate sqlalchemy for mysql", "sqlalchemy", {"dbms": "mysql"}),
        # Ran with mysql, the database the app is about.
        ("design an inventory of our mysql servers and generate postgres sql", "sql", {"dialect": "postgresql"}),
        ("design a shop and generate json schema in smart mode", "jsonschema", {"mode": "smart_data"}),
        ("design a shop and generate django without docker", "django", {"containerization": False}),
        ("design a shop and generate django, project_name=corner", "django", {"project_name": "corner"}),
    ])
    def test_a_stated_setting_reaches_the_generator(self, monkeypatch, message, generator, setting):
        session = self._pause(monkeypatch, message, generator)
        _cache_verdict(session, "generation_intent", flow_action="answer", flow_answer="confirm")

        result = handle_generation_request(session, _make_request("generate"))

        assert result["action"] == "trigger_generator"
        assert setting.items() <= result["config"].items()
        assert PLAN_GENERATION_CONFIRM_FLAG not in result["config"]

    @pytest.mark.parametrize("message, generator", [
        ("design a smart city and generate json schema", "jsonschema"),
        ("design a smart data platform and generate json schema", "jsonschema"),
        ("design a thermostat with a smart mode and generate json schema", "jsonschema"),
        ("design an app for Maria's bakery and generate sql", "sql"),
        ("design an app that imports orders from our oracle database and generate sql", "sql"),
        ("design an inventory of our mysql servers and generate sqlalchemy", "sqlalchemy"),
        ("design an inventory of our PostgreSQL servers and generate sql", "sql"),
        ("design an app where teams generate a PostgreSQL database, and generate sql", "sql"),
        ("design a tool to plan and generate PostgreSQL backups, and generate sql", "sql"),
        ("design a tool: users sign in and generate a PostgreSQL database, then generate sql", "sql"),
        ("design a shop and generate PostgreSQL and MySQL", "sql"),
        ("design a shop and generate PostgreSQL or a MySQL database", "sql"),
        # The users of the app generate it, and the order itself names no database.
        *[(sentence.format(database), generator)
          for database in ("PostgreSQL", "MySQL", "Oracle")
          for sentence, generator in [
              ("Design an app where users sketch tables and generate a {} schema, and give me the SQL", "sql"),
              ("Design a tool where admins sign in and generate a {} database. Then create the SQL", "sql"),
              ("Design a tool where admins sign in and generate a {} database, then export as SQL", "sql"),
              ("Design an app where users sketch tables and generate a {} schema. Write the SQLAlchemy models",
               "sqlalchemy"),
          ]],
        ("Design a tool where admins sign in and generate a PostgreSQL database", "sql"),
        ("Design a tool to plan and generate PostgreSQL", "sql"),
        ("Design an app that lets teams draw and generate PostgreSQL", "sql"),
        ("Design a tool that can print and generate PostgreSQL", "sql"),
        ("Design an app letting users sketch tables and generate a PostgreSQL schema", "sql"),
        ("Design an app admins sign in and generate a PostgreSQL database", "sql"),
        ("Design an app, users sketch tables and generate a MySQL schema", "sql"),
        ("Design a tool. Users sign in and generate a PostgreSQL database", "sql"),
        ("Design a wizard.\nSketch the tables.\nGenerate PostgreSQL", "sql"),
        ("Design a tool with these functions:\ngenerate PostgreSQL", "sql"),
        ("Design a menu with sign in and generate PostgreSQL", "sql"),
        ("design a port app: no container leaves without a ship, and generate django", "django"),
        ("design this project: hotels and rooms, and generate django", "django"),
    ])
    def test_words_that_describe_the_app_set_nothing(self, monkeypatch, message, generator):
        session = self._pause(monkeypatch, message, generator)
        assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) == {PLAN_GENERATION_CONFIRM_FLAG: True}

    @pytest.mark.parametrize("reply", ["yes, but with docker", "yes, but use docker"])
    def test_a_setting_stated_at_the_pause_wins(self, monkeypatch, reply):
        session = self._pause(monkeypatch, "design a shop and generate django without docker", "django")
        _cache_verdict(session, "generation_intent", flow_action="answer", flow_answer="confirm")
        result = handle_generation_request(session, _make_request(reply))
        assert result["config"]["containerization"] is True

    @pytest.mark.parametrize("reply", [
        "yes generate it, docker is not needed", "yes, call the project docker-shop", "yes, but don't use docker",
    ])
    def test_a_mention_of_docker_at_the_pause_does_not_reverse_the_setting(self, monkeypatch, reply):
        """'without docker', then 'yes generate it, docker is not needed', ran with Docker."""
        session = self._pause(monkeypatch, "design a shop and generate django without docker", "django")
        _cache_verdict(session, "generation_intent", flow_action="answer", flow_answer="confirm")
        result = handle_generation_request(session, _make_request(reply))
        assert result["config"]["containerization"] is False


def _model_op(dtype):
    return {"type": "model", "diagramType": dtype, "mode": "complete_system",
            "request": f"a {dtype}"}


class TestFailedModelStep:
    def test_a_failed_build_disarms_the_paused_generator(self, monkeypatch):
        """'design a library system and generate django': the class diagram
        failed with 'please rephrase', yet Django stayed armed for the next 'ok'."""
        session, _ = _run_real_plan(
            [_model_op("ClassDiagram"),
             {"type": "generation", "generatorType": "django", "config": {}}],
            {"ClassDiagram": _LLM_FAILURE}, monkeypatch,
        )
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None
        assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) is None
        assert pending_dialogs.current(session) is None

    def test_a_failed_class_step_ends_a_web_app_plan(self, monkeypatch):
        """The class step of a web app failed and the 'generate the web app?'
        flag stayed set; no screens are designed on a model that failed."""
        session, called = _run_real_plan(
            [_model_op("ClassDiagram"), _model_op("GUINoCodeDiagram"),
             {"type": "generation", "generatorType": "web_app", "config": {}}],
            {"ClassDiagram": _LLM_FAILURE}, monkeypatch,
        )
        assert pending_dialogs.get(session, pending_dialogs.PENDING_WEBAPP_GENERATE) is None
        assert called == ["ClassDiagram"]

    def test_a_failed_step_does_not_drop_the_steps_after_it(self, monkeypatch):
        """'classes, sample objects and a loan state machine': the object step
        failed and the state machine was silently never built."""
        _, called = _run_real_plan(
            [_model_op("ClassDiagram"), _model_op("ObjectDiagram"),
             _model_op("StateMachineDiagram")],
            {"ObjectDiagram": _LLM_FAILURE}, monkeypatch,
        )
        assert "StateMachineDiagram" in called

    def test_a_failed_resumed_step_does_not_drop_the_steps_after_it(self, monkeypatch):
        """After a replace/keep answer, a failing queued step ended the queue as
        if it had asked a question: the steps behind it were never built."""
        from app import confirmation

        called = _install_handlers({"StateMachineDiagram": _LLM_FAILURE}, monkeypatch)
        session = FakeSession()
        pending_dialogs.put(session, pending_dialogs.PENDING_WEBAPP_GENERATE, True)
        prompt = MagicMock()
        with patch.object(confirmation, "emit_webapp_generate_prompt", prompt):
            confirmation._resume_remaining_ops(
                session, [_model_op("StateMachineDiagram"), _model_op("AgentDiagram")],
                _empty_project_request(), "ClassDiagram", "complete_system", "design a library", {},
            )
        assert called == ["StateMachineDiagram", "AgentDiagram"]
        assert not prompt.called, "a plan with a failed step is not announced as built"

    def test_a_failed_resumed_step_disarms_the_paused_generator(self, monkeypatch):
        """'design X with screens and generate a web app', answered 'replace':
        the queued screens failed, yet the web app stayed armed for the next 'ok'."""
        from app import confirmation

        _install_handlers({"GUINoCodeDiagram": _LLM_FAILURE}, monkeypatch)
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "web_app")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {PLAN_GENERATION_CONFIRM_FLAG: True})
        confirmation._resume_remaining_ops(
            session, [_model_op("GUINoCodeDiagram")],
            _empty_project_request(), "ClassDiagram", "complete_system", "design a library", {},
        )
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None
        assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG) is None

    def test_a_failed_resumed_step_the_generator_does_not_need_keeps_it_armed(self, monkeypatch):
        from app import confirmation

        _install_handlers({"StateMachineDiagram": _LLM_FAILURE}, monkeypatch)
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {PLAN_GENERATION_CONFIRM_FLAG: True})
        confirmation._resume_remaining_ops(
            session, [_model_op("StateMachineDiagram")],
            _empty_project_request(), "ClassDiagram", "complete_system", "design a library", {},
        )
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == "django"

    def test_a_failed_step_the_generator_does_not_need_keeps_it_armed(self, monkeypatch):
        """'an order system with its lifecycle state machine and a Django backend':
        the class reply asked 'continue with generating your Django app?', the state
        machine failed, and the answer 'ok' then found no open question."""
        session, _ = _run_real_plan(
            [_model_op("ClassDiagram"), _model_op("StateMachineDiagram"),
             {"type": "generation", "generatorType": "django", "config": {"dialect": "sqlite"}}],
            {"StateMachineDiagram": _LLM_FAILURE}, monkeypatch,
        )
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == "django"
        assert pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)["dialect"] == "sqlite"

    @pytest.mark.parametrize("answer", ["replace", "keep", "new_tab"])
    def test_a_failed_build_after_replace_or_keep_skips_its_dependents(self, monkeypatch, answer):
        """'design a library with screens and generate django', answered 'replace':
        the class rebuild failed, yet the screens were designed on it and Django
        stayed armed for the next 'ok'."""
        from app import confirmation
        from routing.unified_classifier import UnifiedClassification

        called = _install_handlers({"ClassDiagram": _LLM_FAILURE}, monkeypatch)
        session = FakeSession({"action": "user_message", "protocolVersion": "2.0", "message": answer,
                               "context": {"activeDiagramType": "ClassDiagram",
                                           "projectSnapshot": {"id": "p1", "diagrams": {}}}})
        session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
            intent="create_complete_system_intent", pending_flow_action="answer",
            pending_flow_answer=answer, reason="test"))
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {PLAN_GENERATION_CONFIRM_FLAG: True})
        pending_dialogs.put(session, pending_dialogs.PENDING_COMPLETE_SYSTEM, {
            "message": "design a library", "diagram_type": "ClassDiagram",
            "operation": _model_op("ClassDiagram"), "default_mode": "complete_system",
            "can_add_tab": True,
            "remaining_operations": [_model_op("GUINoCodeDiagram"), _model_op("StateMachineDiagram")],
        })

        assert confirmation.handle_pending_system_confirmation(session) is True

        assert called == ["ClassDiagram", "StateMachineDiagram"]
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None
        assert pending_dialogs.get(session, pending_dialogs.PENDING_COMPLETE_SYSTEM) is None


# ---------------------------------------------------------------------------
# Consumption side: only an affirmative fires the stashed generator
# ---------------------------------------------------------------------------

class TestPausedGenerationConfirmation:
    def _cache_intent(self, session, intent, flow_action=None, flow_answer=None):
        _cache_verdict(session, intent,
                       flow_action=flow_action, flow_answer=flow_answer)

    def test_yes_fires_the_paused_generator(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        result = handle_generation_request(session, _make_request("yes"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"
        # The internal marker must never leak into the trigger config.
        assert PLAN_GENERATION_CONFIRM_FLAG not in result.get("config", {})
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_ok_fires_the_paused_generator(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        result = handle_generation_request(session, _make_request("ok"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"

    def test_bare_generate_fires_the_paused_generator(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        result = handle_generation_request(session, _make_request("generate"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"

    def test_classifier_confirm_verdict_fires_the_paused_generator(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        self._cache_intent(session, "generation_intent",
                           flow_action="answer", flow_answer="confirm")
        result = handle_generation_request(
            session, _make_request("please go ahead with it"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"

    def test_no_cancels_the_paused_generator(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        result = handle_generation_request(session, _make_request("no"))
        assert result["action"] == "assistant_message"
        assert "won't run code generation" in result["message"]
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_decline_verdict_cancels_the_paused_generator(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        self._cache_intent(session, "decline_intent")
        result = handle_generation_request(
            session, _make_request("rather not, thanks"))
        assert result["action"] == "assistant_message"
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_unrelated_message_abandons_the_pause(self, monkeypatch):
        """A non-answer clears the stash and is routed on its own merits —
        it must NOT fire the paused generator."""
        import codegen.generation_handler as gen_mod
        from routing.unified_classifier import UnifiedClassification

        class _Provider:
            model_name = "test-model"

            def parse(self, **_kwargs):
                return UnifiedClassification(
                    intent="out_of_scope_intent",
                    reason="not generation",
                )

        monkeypatch.setattr(
            gen_mod, "_get_llm_provider", lambda: _Provider(), raising=False)
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        self._cache_intent(session, "modeling_help_intent", flow_action="answer")
        result = handle_generation_request(
            session, _make_request("what is an association class?"))
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None
        assert result is None or result.get("action") != "trigger_generator"

    def test_confirm_with_missing_required_config_prompts_for_it(self):
        """Confirming a generator that still needs config drops into the
        normal config-collection flow (marker stripped, no auto-dispatch)."""
        session = FakeSession()
        _arm_paused_generation(session, "sql")  # sql requires a dialect
        result = handle_generation_request(session, _make_request("yes"))
        assert result["action"] == "assistant_message"
        assert "dialect" in result["message"].lower()
        # Pending state persists for the config answer — without the marker.
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == "sql"
        stored = pending_dialogs.get(session, PENDING_GENERATOR_CONFIG)
        assert PLAN_GENERATION_CONFIRM_FLAG not in (stored or {})


# ---------------------------------------------------------------------------
# Classifier-misread regression: the unified classifier stamps short answers as decline_intent — a literal "ok" at the
# pause was labelled a decline, and the mid-config opt-out check downstream
# of the gate re-consulted that verdict and CANCELLED a deterministically
# confirmed run. Precedence contract: exact affirmative phrases confirm
# FIRST, exact declines cancel, the classifier only judges novel phrasings —
# and a resolved answer is never re-litigated by later checks.
# ---------------------------------------------------------------------------

class TestClassifierMisreadPrecedence:
    def test_ok_fires_even_when_classifier_says_decline(self):
        """The defect, exactly: literal "ok" stamped decline_intent."""
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        _cache_verdict(session, "decline_intent", flow_action="answer")
        result = handle_generation_request(session, _make_request("ok"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_yes_fires_even_when_classifier_says_flow_cancel(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        _cache_verdict(session, "decline_intent",
                       flow_action="answer", flow_answer="cancel")
        result = handle_generation_request(session, _make_request("yes"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"

    def test_generate_fires_even_when_classifier_says_decline(self):
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        _cache_verdict(session, "decline_intent")
        result = handle_generation_request(session, _make_request("generate"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"

    def test_ok_ignores_spurious_generator_guess(self):
        """An exact affirmative means the STASHED generator — a generator the
        classifier hallucinated for the bare "ok" must not trigger a pivot."""
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        _cache_verdict(session, "generation_intent",
                       generation_route="deterministic", generator_type="sql")
        result = handle_generation_request(session, _make_request("ok"))
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "pydantic"

    def test_exact_no_cancels_even_when_classifier_says_confirm(self):
        """Symmetric precedence: an exact decline beats a confirm verdict."""
        session = FakeSession()
        _arm_paused_generation(session, "pydantic")
        _cache_verdict(session, "generation_intent",
                       flow_action="answer", flow_answer="confirm")
        result = handle_generation_request(session, _make_request("no"))
        assert result["action"] == "assistant_message"
        assert "won't run code generation" in result["message"]
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None


# ---------------------------------------------------------------------------
# Real routing funnel: genuine wire payload → parse_assistant_request →
# _common_preamble intercept → generation handler. The "ok" reached
# decline_state (decline_intent verdict); the preamble intercept must resolve
# the exact answer from ANY state body, mirroring the smart-gen intercept.
# ---------------------------------------------------------------------------

class TestRealRoutingFunnel:
    def _funnel_session(self, message):
        session = make_session(
            message,
            active_model=MINIMAL_CLASS_MODEL,
            project_snapshot={
                "name": "Hospital",
                "diagrams": {"ClassDiagram": [{"model": MINIMAL_CLASS_MODEL}]},
            },
        )
        _arm_paused_generation(session, "pydantic")
        return session

    def test_ok_through_decline_state_fires_generation(self):
        """The exact route: "ok" stamped decline_intent as a new
        request lands in decline_state — the stashed generator must fire."""
        from app import state_bodies
        session = self._funnel_session("ok")
        _cache_verdict(session, "decline_intent", flow_action="new_request")
        state_bodies.decline_body(session)
        reply = session.last_reply_json()
        assert reply is not None
        assert reply["action"] == "trigger_generator"
        assert reply["generatorType"] == "pydantic"
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_ok_through_generation_state_fires_generation(self):
        """The suppressed-intent route: an "answer" verdict keeps the message
        in the flow and route_to_generation delivers it to generation_body."""
        from app import state_bodies
        session = self._funnel_session("ok")
        _cache_verdict(session, "decline_intent", flow_action="answer")
        state_bodies.generation_body(session)
        reply = session.last_reply_json()
        assert reply is not None
        assert reply["action"] == "trigger_generator"
        assert reply["generatorType"] == "pydantic"

    def test_no_through_decline_state_cancels(self):
        from app import state_bodies
        session = self._funnel_session("no")
        _cache_verdict(session, "decline_intent", flow_action="new_request")
        state_bodies.decline_body(session)
        reply = session.last_reply_json()
        assert reply is not None
        assert reply["action"] == "assistant_message"
        assert "won't run code generation" in reply["message"]
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_novel_phrasing_still_routes_normally(self):
        """A non-exact message is NOT consumed by the preamble intercept —
        decline_body's own pending-generator reroute then lets the in-handler
        gate judge it with the classifier verdict (decline → cancel)."""
        from app import state_bodies
        session = self._funnel_session("nah, I'd rather not")
        _cache_verdict(session, "decline_intent", flow_action="answer",
                       flow_answer="cancel")
        state_bodies.decline_body(session)
        reply = session.last_reply_json()
        assert reply is not None
        assert reply["action"] == "assistant_message"
        assert "won't run code generation" in reply["message"]
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    def test_a_new_request_elsewhere_abandons_the_pause(self):
        """After 'design X and generate pydantic', the user edited the model
        (routed to modify) and a later bare 'ok' downloaded the generated code."""
        from app import state_bodies
        from app.confirmation import resume_pending
        from tests.conftest import _FakeEvent, make_v2_payload

        session = self._funnel_session("add a Review class with a rating")
        _cache_verdict(session, "modify_model_intent", flow_action="new_request")
        assert resume_pending(session) is False
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

        session.event = _FakeEvent(make_v2_payload("ok"))
        _cache_verdict(session, "decline_intent", flow_action="answer")
        state_bodies.decline_body(session)
        assert all('"trigger_generator"' not in reply for reply in session.replies)


@pytest.mark.parametrize("answer", ["replace", "new_tab"])
def test_a_crash_while_applying_the_answer_keeps_the_question_open(monkeypatch, answer):
    """The new-tab answer said 'please try again' but closed the question, so
    typing 'new tab' again was taken as a new request."""
    from app import confirmation
    from routing.unified_classifier import UnifiedClassification

    def boom(**kwargs):
        raise RuntimeError("editor state")

    monkeypatch.setattr(confirmation, "execute_model_operation", boom)
    session = FakeSession({"action": "user_message", "protocolVersion": "2.0", "message": answer,
                           "context": {"activeDiagramType": "ClassDiagram"}})
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="create_complete_system_intent", pending_flow_action="answer",
        pending_flow_answer=answer, reason="test"))
    pending = {"message": "design a library", "diagram_type": "ClassDiagram",
               "operation": _model_op("ClassDiagram"), "default_mode": "complete_system", "can_add_tab": True}
    pending_dialogs.put(session, pending_dialogs.PENDING_COMPLETE_SYSTEM, pending)

    assert confirmation.handle_pending_system_confirmation(session) is True

    assert pending_dialogs.get(session, pending_dialogs.PENDING_COMPLETE_SYSTEM) == pending
    assert "**new tab**" in session.replies[-1]


# ---------------------------------------------------------------------------
# A plan the user cancels leaves no generator armed
# ---------------------------------------------------------------------------

def _answer_plan_question(message, *, intent="create_complete_system_intent", flow_action="answer",
                          flow_answer="cancel", **pending):
    """Answer the open question of a 'design X and generate django' plan."""
    from app import confirmation

    session = FakeSession({"action": "user_message", "protocolVersion": "2.0", "message": message,
                           "context": {"activeDiagramType": "ClassDiagram"}})
    _cache_verdict(session, intent, flow_action=flow_action, flow_answer=flow_answer)
    _arm_paused_generation(session, "django")
    pending_dialogs.put(session, pending_dialogs.PENDING_COMPLETE_SYSTEM, {
        "message": "design a shop", "operation": _model_op("ClassDiagram"), **pending})
    confirmation.handle_pending_system_confirmation(session)
    assert not pending_dialogs.is_open(session, pending_dialogs.SYSTEM_CONFIRMATION)
    return session


class TestCancelledPlan:
    def test_cancelling_the_replace_question_disarms_the_generator(self):
        """'design a shop and generate django', then 'cancel': Django stayed armed
        and the next 'ok' generated it from the model the user had kept."""
        session = _answer_plan_question("cancel", diagram_type="ClassDiagram")
        assert not pending_dialogs.is_open(session, pending_dialogs.GENERATOR)

    def test_cancelling_a_destructive_edit_disarms_the_generator(self):
        """The same with 'delete everything except Book and generate django'."""
        session = _answer_plan_question(
            "cancel", intent="modify_model_intent", diagram_type="ClassDiagram",
            destructive_modify=True, precomputed_payload={"action": "modify_model"})
        assert not pending_dialogs.is_open(session, pending_dialogs.GENERATOR)

    def test_an_edit_typed_at_the_replace_question_disarms_the_generator(self):
        """The edit abandons the planned build, so its generator goes with it."""
        session = _answer_plan_question(
            "add a Member class", intent="modify_model_intent", flow_answer="keep", diagram_type="ClassDiagram")
        assert not pending_dialogs.is_open(session, pending_dialogs.GENERATOR)

    @pytest.mark.parametrize("intent, armed", [("out_of_scope_intent", False), ("generation_intent", True)])
    def test_another_request_at_the_replace_question(self, intent, armed):
        """Only a generation request may still want the paused generator."""
        session = _answer_plan_question("x", intent=intent, flow_action="new_request", diagram_type="ClassDiagram")
        assert pending_dialogs.is_open(session, pending_dialogs.GENERATOR) is armed

    def test_cancelling_a_question_drops_the_steps_queued_behind_it(self):
        """The class step waited behind the state machine's question: Django has
        no model from this plan either."""
        session = _answer_plan_question(
            "cancel", diagram_type="StateMachineDiagram", remaining_operations=[_model_op("ClassDiagram")])
        assert not pending_dialogs.is_open(session, pending_dialogs.GENERATOR)

    def test_cancelling_a_later_step_keeps_the_generator_of_the_built_model(self):
        """The class diagram was built and its reply asked to continue with Django."""
        session = _answer_plan_question("cancel", diagram_type="StateMachineDiagram")
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) == "django"
