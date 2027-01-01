"""Tests for the generation handler (codegen/generation_handler.py)."""

import types

import pytest
from codegen.generation_handler import (
    parse_inline_generator_config,
    _required_missing,
    _normalize_defaults,
    handle_generation_request,
    should_route_to_generation,
)
from codegen.smart_generation_handler import GenerationClassification
from protocol.types import AssistantRequest, WorkspaceContext

from tests.conftest import FakeSession
from common import pending_dialogs
from common.pending_dialogs import PENDING_GENERATOR_CONFIG, PENDING_GENERATOR_TYPE


_CLASS_MODEL = {
    "elements": {
        "class-1": {"type": "Class", "name": "Book"},
    },
    "relationships": {},
}


def _make_request(message: str, action: str = "user_message") -> AssistantRequest:
    return AssistantRequest(
        action=action,
        message=message,
        context=WorkspaceContext(
            active_diagram_type="ClassDiagram",
            active_model=_CLASS_MODEL,
            project_snapshot={
                "name": "TestProject",
                "diagrams": {
                    "ClassDiagram": [{"model": _CLASS_MODEL}],
                },
            },
        ),
    )


def _to_unified(decision: GenerationClassification):
    """Adapt a legacy-shaped stub into the unified classifier's output —
    what a real ``provider.parse`` returns on the retired-legacy path."""
    from routing.unified_classifier import UnifiedClassification
    return UnifiedClassification(
        intent="generation_intent",
        generation_route=decision.route,
        generator_type=decision.generator_type,
        refined_instructions=decision.refined_instructions,
        provider=decision.provider,
        reason=decision.reason,
    )


class _FakeLLMProvider:
    """Minimal provider stub that returns a fixed unified classification."""

    def __init__(self, decision: GenerationClassification):
        self.decision = _to_unified(decision)

    def parse(self, *, messages, schema, temperature, max_tokens):
        return self.decision


def _patch_classifier(monkeypatch, decision: GenerationClassification):
    """Make ``_get_llm_provider()`` return a stub that yields ``decision``."""
    import codegen.generation_handler as gen_mod
    monkeypatch.setattr(
        gen_mod, "_get_llm_provider",
        lambda: _FakeLLMProvider(decision),
        raising=False,
    )


# ---------------------------------------------------------------------------
# parse_inline_generator_config
# ---------------------------------------------------------------------------

class TestParseInlineConfig:
    def test_django_project_name(self):
        request = _make_request("generate django project_name=hotel_app")
        config = parse_inline_generator_config("django", request.message, request)
        assert config["project_name"] == "hotel_app"

    @pytest.mark.parametrize("message, expected", [
        ("generate django without docker", False),
        ("generate django, no docker", False),
        ("generate django containerization=false", False),
        ("generate django containerization: no", False),
        ("generate django with docker", True),
        ("generate django containerization=true", True),
    ])
    def test_django_containerization(self, message, expected):
        """'generate django without docker' (or the key=value form) gave a
        project with Docker files: the positive substring test won."""
        request = _make_request(message)
        config = parse_inline_generator_config("django", request.message, request)
        assert config["containerization"] is expected

    def test_sql_dialect(self):
        request = _make_request("generate sql with postgresql")
        config = parse_inline_generator_config("sql", request.message, request)
        assert config["dialect"] == "postgresql"

    def test_sqlalchemy_dbms(self):
        request = _make_request("generate sqlalchemy with mysql")
        config = parse_inline_generator_config("sqlalchemy", request.message, request)
        assert config["dbms"] == "mysql"

    @pytest.mark.parametrize("message, dialect", [
        ("generate postgres sql for our mysql servers", "postgresql"),
        ("we run oracle today, generate sql for a sql server database", "mssql"),
        ("generate sql for our mysql servers", "mysql"),
        ("generate sql, we moved from mysql to postgres", None),
    ])
    def test_the_dialect_asked_for_wins_over_another_database_named(self, message, dialect):
        """'generate postgres sql for our mysql servers' generated MySQL: the exact
        names were tried before the aliases, wherever they stood."""
        config = parse_inline_generator_config("sql", message, _make_request(message))
        assert config.get("dialect") == dialect

    def test_jsonschema_mode(self):
        request = _make_request("generate json schema smart")
        config = parse_inline_generator_config("jsonschema", request.message, request)
        assert config["mode"] == "smart_data"

    @pytest.mark.parametrize("message, mode", [
        ("generate a JSON schema for my smart home", None),
        ("generate a json schema for smartphones", None),
        ("json schema for regular customers and smart lockers", None),
        ("generate the json schema smart home needs", None),
        ("generate a smart data JSON schema", "smart_data"),
        ("generate jsonschema mode=smart_data", "smart_data"),
        ("generate jsonschema in smart mode", "smart_data"),
        ("generate jsonschema, mode: regular", "regular"),
        ("generate a regular JSON schema", "regular"),
    ])
    def test_jsonschema_mode_is_not_a_word_of_the_domain(self, message, mode):
        """'generate a JSON schema for my smart home' ran in smart_data mode
        without asking: the code looked for the letters "smart"."""
        config = parse_inline_generator_config("jsonschema", message, _make_request(message))
        assert config.get("mode") == mode

    @pytest.mark.parametrize("message, mode", [
        ("generate json schema: regular", "regular"),
        ("json schema, regular please", "regular"),
        ("generate json schema regular please", "regular"),
        ("mode is smart", "smart_data"),
        ("generate json schema (smart)", "smart_data"),
        ("generate json schema - smart", "smart_data"),
        ("generate json schema: smart home devices", None),
        ("generate json schema - regular customers", None),
    ])
    def test_a_mode_stated_after_the_generator_is_read(self, message, mode):
        """'generate json schema: regular' was asked which mode to use."""
        config = parse_inline_generator_config("jsonschema", message, _make_request(message))
        assert config.get("mode") == mode

    @pytest.mark.parametrize("message, mode", [
        ("smart", "smart_data"), ("the smart one please", "smart_data"),
        ("smart_data", "smart_data"), ("regular", "regular"),
    ])
    def test_a_bare_word_answers_the_open_mode_question(self, message, mode):
        config = parse_inline_generator_config("jsonschema", message, _make_request(message), answering=True)
        assert config["mode"] == mode

    @pytest.mark.parametrize("generator, message, expected", [
        ("sql", "generate sql for Maria's bakery", {}),
        ("sql", "generate sql for maria db", {"dialect": "mariadb"}),
        ("django", "generate django for my container shipping system", {}),
        ("backend", "generate the backend for my flasks and vials shop", {}),
        ("smartdata", "generate smart data for my jsonnet files", {}),
    ])
    def test_settings_match_whole_words(self, generator, message, expected):
        assert parse_inline_generator_config(generator, message, _make_request(message)) == expected

    def test_qiskit_backend_and_shots(self):
        request = _make_request("generate qiskit backend=aer_simulator shots=2048")
        config = parse_inline_generator_config("qiskit", request.message, request)
        assert config["backend"] == "aer_simulator"
        assert config["shots"] == 2048

    def test_backend_framework(self):
        request = _make_request("generate backend with fastapi")
        config = parse_inline_generator_config("backend", request.message, request)
        assert config["framework"] == "fastapi"

    def test_smartdata_format(self):
        request = _make_request("generate smart data in rdf")
        config = parse_inline_generator_config("smartdata", request.message, request)
        assert config["output_format"] == "rdf"


# ---------------------------------------------------------------------------
# _required_missing
# ---------------------------------------------------------------------------

class TestRequiredMissing:
    def test_all_present(self):
        assert _required_missing("django", {
            "project_name": "p", "app_name": "a", "containerization": False
        }) == []

    def test_some_missing(self):
        # Django asks for NOTHING since the default-params decision — every
        # field is defaulted, so a partial config is never "missing".
        assert _required_missing("django", {"project_name": "p"}) == []

    def test_no_required_fields(self):
        assert _required_missing("python", {}) == []

    def test_backend_no_required_fields(self):
        assert _required_missing("backend", {}) == []

    def test_smartdata_no_required_fields(self):
        assert _required_missing("smartdata", {}) == []


# ---------------------------------------------------------------------------
# _normalize_defaults
# ---------------------------------------------------------------------------

class TestNormalizeDefaults:
    def test_django_defaults(self):
        request = _make_request("")
        config = _normalize_defaults("django", request, {})
        assert config["project_name"] == "testproject"  # sanitized from TestProject
        assert "app_name" in config
        # Containerization defaults ON since the default-params decision.
        assert config["containerization"] is True

    def test_sql_defaults(self):
        request = _make_request("")
        config = _normalize_defaults("sql", request, {})
        assert config["dialect"] == "sqlite"

    def test_sqlalchemy_defaults(self):
        request = _make_request("")
        config = _normalize_defaults("sqlalchemy", request, {})
        assert config["dbms"] == "sqlite"

    def test_qiskit_defaults(self):
        request = _make_request("")
        config = _normalize_defaults("qiskit", request, {})
        assert config["backend"] == "aer_simulator"
        assert config["shots"] == 1024

    @pytest.mark.parametrize("generator", ["backend", "smartdata"])
    def test_a_generator_that_needs_nothing_gets_nothing(self, generator):
        """The editor adds what the project keeps for the generator only to an empty config: a "framework"
        nobody named replaced the sign-in chosen in the Generate dialog."""
        assert _normalize_defaults(generator, _make_request(""), {}) == {}

    @pytest.mark.parametrize("generator, message, kept, expected", [
        ("backend", "generate the backend", {"accounts": True}, {}),  # the editor adds what is kept
        ("backend", "generate the fastapi backend", {"accounts": True}, {"accounts": True, "framework": "fastapi"}),
        ("django", "generate django", {"containerization": False},
         {"project_name": "testproject", "app_name": "core_app", "containerization": False}),
        ("django", "generate django", {"project_name": "corner"}, {"project_name": "corner", "app_name": "core_app"}),
        ("django", "generate django with docker", {"app_name": "store", "containerization": False},
         {"project_name": "testproject", "app_name": "store", "containerization": True}),
        # The two names must differ.
        ("django", "generate django, project_name=store", {"app_name": "store"},
         {"project_name": "store", "app_name": "store_app"}),
    ])
    def test_the_choices_of_the_generate_dialog_are_kept(self, generator, message, kept, expected):
        request = _make_request(message)
        request.context.project_snapshot["settings"] = {"generatorOptions": {generator: kept}}
        stated = parse_inline_generator_config(generator, message, request)
        assert _normalize_defaults(generator, request, stated) == expected
        assert request.context.project_snapshot["settings"]["generatorOptions"] == {generator: kept}

    @pytest.mark.parametrize("settings", [None, [], {"generatorOptions": None}, {"generatorOptions": {"django": []}}])
    def test_a_project_that_keeps_nothing_gets_the_defaults(self, settings):
        request = _make_request("")
        request.context.project_snapshot["settings"] = settings
        assert _normalize_defaults("django", request, {}) == {
            "project_name": "testproject", "app_name": "core_app", "containerization": True}


# ---------------------------------------------------------------------------
# should_route_to_generation
# ---------------------------------------------------------------------------

class TestShouldRouteToGeneration:
    def test_frontend_event(self):
        request = _make_request("", action="frontend_event")
        session = FakeSession()
        assert should_route_to_generation(session, request) is True

    def test_pending_generator(self):
        request = _make_request("sqlite")
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "sql")
        assert should_route_to_generation(session, request) is True

    def test_generator_keyword_no_longer_routes_here(self):
        """The gatekeeper no longer runs text heuristics. BAF's intent
        classifier handles routing to ``generation_state`` for
        conversational messages — this gatekeeper only fires for
        frontend_event callbacks and mid-flow pending-generator state.
        """
        request = _make_request("generate django code")
        session = FakeSession()
        assert should_route_to_generation(session, request) is False

    def test_no_generation(self):
        request = _make_request("create a User class")
        session = FakeSession()
        assert should_route_to_generation(session, request) is False


# ---------------------------------------------------------------------------
# handle_generation_request (integration)
# ---------------------------------------------------------------------------

class TestHandleGenerationRequest:
    def test_trigger_with_defaults(self, monkeypatch):
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="python",
            reason="user said python classes",
        ))
        request = _make_request("generate python classes")
        session = FakeSession()
        result = handle_generation_request(session, request)
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "python"

    def test_asks_for_missing_fields(self):
        request = _make_request("generate qiskit code")
        request.context.project_snapshot = None
        session = FakeSession()
        result = handle_generation_request(session, request)
        # Without a project snapshot the handler returns an assistant message
        # prompting the user (no model to generate from).
        assert result["action"] == "assistant_message"

    def test_the_mode_is_asked_then_read_from_the_answer(self):
        """The request repeated at the open question is still no answer to it."""
        from common.session_keys import UNIFIED_CLASSIFICATION
        from routing.unified_classifier import UnifiedClassification

        session = FakeSession()

        def turn(message, flow_action):
            session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
                intent="generation_intent", generation_route="deterministic", generator_type="jsonschema",
                pending_flow_action=flow_action, reason="test"))
            return handle_generation_request(session, _make_request(message))

        for flow_action in (None, "new_request"):
            asked = turn("generate a JSON schema for my smart home", flow_action)
            assert "JSON Schema mode" in asked["message"]
        result = turn("the smart one", "answer")
        assert result["action"] == "trigger_generator"
        assert result["config"] == {"mode": "smart_data"}

    def test_unknown_generator(self):
        request = _make_request("do something")
        session = FakeSession()
        result = handle_generation_request(session, request)
        assert result["action"] == "assistant_message"
        msg = result["message"].lower()
        assert "available" in msg or "options" in msg or "supported" in msg or "tell me" in msg

    @pytest.mark.parametrize("message", [
        "generate the application following our style guide",
        "generate the code for my frontend",
        "generate the application using the BPMN naming conventions",
    ])
    def test_no_generator_in_the_verdict_shows_the_menu(self, monkeypatch, message):
        """A code request with no generator named was told 'you want to create
        a diagram' because its wording held 'gui' (in 'guide'), 'frontend' or 'bpmn'."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type=None, reason="no generator named",
        ))
        result = handle_generation_request(FakeSession(), _make_request(message))
        assert result["action"] == "assistant_message"
        assert result["message"].startswith("What would you like me to generate?")

    def test_frontend_event_result(self):
        """A successful generator_result yields a clean 'generated and ready'
        confirmation — the frontend's raw message is not echoed (the download
        card already shows the details)."""
        request = _make_request("", action="frontend_event")
        request.raw_payload = {
            "eventType": "generator_result",
            "ok": True,
            "message": "Done!",
        }
        session = FakeSession()
        result = handle_generation_request(session, request)
        assert result["action"] == "assistant_message"
        assert "generated and ready to download" in result["message"].lower()

    def test_backend_generator_trigger(self, monkeypatch):
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="backend",
            reason="user said backend",
        ))
        request = _make_request("generate a full backend")
        session = FakeSession()
        result = handle_generation_request(session, request)
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "backend"
        assert result["config"] == {}

    def test_smartdata_generator_trigger(self, monkeypatch):
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="smartdata",
            reason="user said smart data",
        ))
        request = _make_request("generate smart data output")
        session = FakeSession()
        result = handle_generation_request(session, request)
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "smartdata"
        assert result["config"] == {}

    @staticmethod
    def _cache_classification(session, *, route="deterministic",
                             generator_type=None, refined_instructions=None,
                             provider="anthropic"):
        """Populate the per-message unified-classification cache the way the
        state_bodies priority-0 hook does in production (the pivot check reads
        it directly — no LLM call)."""
        from common.session_keys import UNIFIED_CLASSIFICATION
        session.set(UNIFIED_CLASSIFICATION, types.SimpleNamespace(
            intent="generation_intent",
            generation_route=route,
            generator_type=generator_type,
            refined_instructions=refined_instructions,
            provider=provider,
            reason="cached",
            domain_mismatch=False,
            suggested_new_domain=None,
        ))

    def test_pivot_from_pending_django_config_to_sql(self, monkeypatch):
        """Reported bug: while mid-Django-config (we asked for the project
        name), 'generate the database' must switch to the SQL generator, not
        keep re-prompting for Django project info."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="sql",
            reason="user wants a database",
        ))
        request = _make_request("generate a sqlite database")
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {})
        self._cache_classification(session, generator_type="sql")
        result = handle_generation_request(session, request)
        # Pivoted to SQL (dialect parsed from the message) — NOT a Django prompt.
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == "sql"
        assert "django" not in str(result).lower()

    def test_pivot_from_pending_django_config_to_smart(self, monkeypatch):
        """Escalating to the Spec-Driven Agent mid-Django-config must abandon the
        pending flow (surface confirmation), not re-prompt for Django."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="smart",
            refined_instructions="build a full app with authentication",
            provider="anthropic", reason="user wants a full app",
        ))
        request = _make_request("actually build me a full app with auth")
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {})
        self._cache_classification(
            session, route="smart",
            refined_instructions="build a full app with authentication",
            provider="anthropic")
        result = handle_generation_request(session, request)
        # Not the Django config prompt; the smart flow took over.
        assert not (
            result["action"] == "assistant_message"
            and "project name" in result.get("message", "").lower()
        )

    def test_pending_django_config_answer_does_not_pivot(self, monkeypatch):
        """Guard against over-switching: when the fresh classification still
        reads as the SAME generator (e.g. a config answer / 'use defaults'),
        the Django flow must continue, not be abandoned."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="django",
            reason="continuing django",
        ))
        request = _make_request("use defaults")
        session = FakeSession()
        pending_dialogs.put(session, PENDING_GENERATOR_TYPE, "django")
        pending_dialogs.put(session, PENDING_GENERATOR_CONFIG, {})
        self._cache_classification(session, generator_type="django")
        result = handle_generation_request(session, request)
        # Stayed in the Django flow — never pivoted to another generator.
        if result["action"] == "trigger_generator":
            assert result["generatorType"] == "django"
        else:
            assert result["action"] == "assistant_message"

    @pytest.mark.parametrize("generator_type", ["rest_api", "rdf"])
    def test_rest_and_rdf_generators_trigger_deterministically(
        self, monkeypatch, generator_type,
    ):
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic",
            generator_type=generator_type,
            reason="named built-in generator",
        ))
        result = handle_generation_request(
            FakeSession(), _make_request(f"generate {generator_type}"),
        )
        assert result["action"] == "trigger_generator"
        assert result["generatorType"] == generator_type

    def test_unrelated_model_does_not_satisfy_python_prerequisite(self, monkeypatch):
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="python", reason="python",
        ))
        request = _make_request("generate python")
        state_model = {
            "elements": {"state-1": {"type": "State", "name": "Ready"}},
            "relationships": {},
        }
        request.context = WorkspaceContext(
            active_diagram_type="StateMachineDiagram",
            active_model=state_model,
            project_snapshot={
                "diagrams": {
                    "StateMachineDiagram": [{"model": state_model}],
                }
            },
        )

        result = handle_generation_request(FakeSession(), request)

        assert result["action"] == "assistant_message"
        assert "Class Diagram" in result["message"]

    @pytest.mark.parametrize("generator_type, missing_label, example", [
        ("qiskit", "Quantum Circuit Diagram", "quantum circuit"),
        ("web_app", "GUI Diagram", "screens"),
        ("agent", "Agent Diagram", "agent"),
    ])
    def test_missing_prerequisite_is_reported_before_settings_with_a_matching_example(
        self, monkeypatch, generator_type, missing_label, example,
    ):
        """With only a class diagram, 'generate qiskit' first asked for backend and
        shots, then told the user to 'create a library management system', which
        builds another class diagram and never satisfies the prerequisite."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type=generator_type, reason="named",
        ))
        session = FakeSession()
        result = handle_generation_request(
            session, _make_request(f"generate {generator_type}"),
        )

        assert result["action"] == "assistant_message"
        assert missing_label in result["message"]
        assert example in result["message"]
        assert "library management" not in result["message"]
        assert pending_dialogs.get(session, PENDING_GENERATOR_TYPE) is None

    @pytest.mark.parametrize("open_type, open_tab, says_it_can, starts", [
        ("ClassDiagram", 0, False, False),
        ("AgentDiagram", 1, False, False),  # an empty agent tab beside the one with content
        ("AgentDiagram", 0, False, True),
        ("ClassDiagram", 0, True, True),
    ])
    def test_the_agent_is_generated_only_when_the_editor_would_send_it(
        self, monkeypatch, open_type, open_tab, says_it_can, starts,
    ):
        """The editor sent the open class diagram as the agent: an empty agent was reported as ready."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="deterministic", generator_type="agent", reason="named",
        ))
        models = {
            "ClassDiagram": [{"elements": {"c": {"type": "Class", "name": "Book"}}, "relationships": {}}],
            "AgentDiagram": [{"elements": {"s": {"type": "AgentState", "name": "welcome"}}, "relationships": {}},
                             {"elements": {}, "relationships": {}}],
        }
        request = _make_request("generate the agent")
        request.context = WorkspaceContext(
            active_diagram_type=open_type, active_model=models[open_type][open_tab],
            project_snapshot={"diagrams": {name: [{"model": m} for m in tabs] for name, tabs in models.items()}},
            current_diagram_indices={open_type: open_tab}, generates_stored_agent=says_it_can,
        )

        result = handle_generation_request(FakeSession(), request)

        if starts:
            assert (result["action"], result["generatorType"]) == ("trigger_generator", "agent")
        else:
            assert result["action"] == "assistant_message"
            assert "Open your **Agent Diagram**" in result["message"]
            assert result["suggestedActions"][0]["prompt"] == "generate the agent"


# ---------------------------------------------------------------------------
# should_route_to_generation — diagram creation guard
# ---------------------------------------------------------------------------

class TestShouldRouteToGenerationDiagramGuard:
    def test_generate_class_diagram_not_routed(self):
        """'generate a class diagram' must NOT route to generation."""
        request = _make_request("generate a class diagram")
        session = FakeSession()
        assert should_route_to_generation(session, request) is False

    def test_generate_state_machine_not_routed(self):
        request = _make_request("generate a state machine for orders")
        session = FakeSession()
        assert should_route_to_generation(session, request) is False


# ---------------------------------------------------------------------------
# handle_generation_request — safety net for misrouted modeling requests
# ---------------------------------------------------------------------------

class TestHandleGenerationRequestSafetyNet:
    def test_modeling_request_builds_the_model(self, monkeypatch):
        """If BAF misclassifies 'create a web app for hotel booking' as
        generation, the LLM classifier returns ``route='modeling'`` — the
        handler now BUILDS the model inline (instead of bouncing the user
        with a 'rephrase' message) and returns None (reply already sent)."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="modeling",
            reason="user wants a new diagram, not code",
        ))
        import execution
        called = {}
        monkeypatch.setattr(
            execution, "execute_planned_operations",
            lambda **kw: called.update(kw) or None,
            raising=False,
        )
        request = _make_request("create a web app for hotel booking")
        session = FakeSession()
        result = handle_generation_request(session, request)
        # No rephrase message — the model is built inline and None returned.
        assert result is None
        assert called.get("default_mode") == "complete_system"

    def test_diagram_creation_builds_the_model(self, monkeypatch):
        """'generate a class diagram' landing here via ``route='modeling'``
        must build the model inline, not ask the user to rephrase."""
        _patch_classifier(monkeypatch, GenerationClassification(
            route="modeling",
            reason="user wants a class diagram",
        ))
        import execution
        built = {"n": 0}
        monkeypatch.setattr(
            execution, "execute_planned_operations",
            lambda **kw: built.update(n=built["n"] + 1) or None,
            raising=False,
        )
        request = _make_request("generate a class diagram for a library")
        session = FakeSession()
        result = handle_generation_request(session, request)
        assert result is None
        assert built["n"] == 1


# ---------------------------------------------------------------------------
# Domain-mismatch "Update model + generate" → smart-gen resume chain
# ---------------------------------------------------------------------------

class TestMismatchRegenChain:
    """The mismatch quick action "Update model + generate" sends a plain
    'create a class diagram for X'. Because a stashed smart-gen keeps that
    message pinned in generation_state, it reaches handle_generation_request,
    which normally clears the stash as an 'abandoned confirmation'. The
    MISMATCH_REGEN_PENDING flag must exempt this chain so the stash survives
    the rebuild for execute_model_operation to resume."""

    def _arm(self, session):
        import time as _t
        from common.pending_dialogs import (
            PENDING_SMART_GEN_INSTRUCTIONS,
            PENDING_SMART_GEN_PROVIDER,
            PENDING_SMART_GEN_TIMESTAMP,
        )
        pending_dialogs.put(session, PENDING_SMART_GEN_INSTRUCTIONS, "build a hotel booking app")
        pending_dialogs.put(session, PENDING_SMART_GEN_PROVIDER, "anthropic")
        pending_dialogs.put(session, PENDING_SMART_GEN_TIMESTAMP, _t.time())

    _REBUILD_PROMPT = "create a class diagram for a hotel booking system"

    def test_mismatch_confirmation_arms_the_flag(self):
        from codegen.generation_handler import _build_mismatch_confirmation
        from common.pending_dialogs import (
            MISMATCH_REGEN_PENDING,
            PENDING_SMART_GEN_INSTRUCTIONS,
        )
        session = FakeSession()
        classification = types.SimpleNamespace(
            refined_instructions="build a hotel booking app", provider="anthropic",
        )
        payload = _build_mismatch_confirmation(session, classification, "a hotel booking system")
        # Flag stores the EXACT rebuild prompt, matching the action's prompt.
        assert pending_dialogs.get(session, MISMATCH_REGEN_PENDING) == self._REBUILD_PROMPT
        assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) == "build a hotel booking app"
        upd = next(a for a in payload["suggestedActions"] if a["label"] == "Update model + generate")
        assert upd["prompt"] == self._REBUILD_PROMPT

    def test_rebuild_preserves_stash_on_matching_prompt(self, monkeypatch):
        """The stashed rebuild prompt survives when THIS message equals it."""
        from common.pending_dialogs import (
            MISMATCH_REGEN_PENDING,
            PENDING_SMART_GEN_INSTRUCTIONS,
        )
        _patch_classifier(monkeypatch, GenerationClassification(
            route="modeling", reason="rebuild the model for a hotel",
        ))
        import execution
        monkeypatch.setattr(
            execution, "execute_planned_operations",
            lambda **kw: None, raising=False,
        )
        session = FakeSession()
        self._arm(session)
        pending_dialogs.put(session, MISMATCH_REGEN_PENDING, self._REBUILD_PROMPT)
        handle_generation_request(session, _make_request(self._REBUILD_PROMPT))
        # Guard held: stash + flag survive into the build for the resume hook.
        assert pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS) == "build a hotel booking app"
        assert pending_dialogs.get(session, MISMATCH_REGEN_PENDING) == self._REBUILD_PROMPT

    def test_different_create_after_mismatch_abandons_stash(self, monkeypatch):
        """A DIFFERENT create typed after a mismatch (not the button prompt)
        must abandon the stash — no spurious resume of the old domain."""
        from common.pending_dialogs import (
            MISMATCH_REGEN_PENDING,
            PENDING_SMART_GEN_INSTRUCTIONS,
        )
        _patch_classifier(monkeypatch, GenerationClassification(
            route="modeling", reason="a different modeling request",
        ))
        import execution
        monkeypatch.setattr(
            execution, "execute_planned_operations",
            lambda **kw: None, raising=False,
        )
        session = FakeSession()
        self._arm(session)
        pending_dialogs.put(session, MISMATCH_REGEN_PENDING, self._REBUILD_PROMPT)  # armed for "hotel"
        # …but the user creates a ZOO instead of clicking the button.
        handle_generation_request(session, _make_request("create a class diagram for a zoo with animals and keepers"))
        assert not pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)
        assert not pending_dialogs.get(session, MISMATCH_REGEN_PENDING)

    def test_rebuild_clears_stash_without_flag(self, monkeypatch):
        """Without the flag, an unrelated request still abandons the stash
        (the pre-existing safety behavior is unchanged)."""
        from common.pending_dialogs import PENDING_SMART_GEN_INSTRUCTIONS
        _patch_classifier(monkeypatch, GenerationClassification(
            route="modeling", reason="a different modeling request",
        ))
        import execution
        monkeypatch.setattr(
            execution, "execute_planned_operations",
            lambda **kw: None, raising=False,
        )
        session = FakeSession()
        self._arm(session)  # no MISMATCH_REGEN_PENDING
        handle_generation_request(session, _make_request(self._REBUILD_PROMPT))
        assert not pending_dialogs.get(session, PENDING_SMART_GEN_INSTRUCTIONS)




# ----------------------------------------------------------------------
# A question about the last run (the verdict's about_last_run) is answered
# from the stashed outcome and never re-arms a new generation confirmation.
# ----------------------------------------------------------------------


def _fresh_run_session(about_last_run=True, route="smart"):
    import time as _time
    from common.session_keys import (
        LAST_SMART_GEN_AT,
        LAST_SMART_GEN_SUMMARY,
        UNIFIED_CLASSIFICATION,
    )
    from routing.unified_classifier import UnifiedClassification
    session = FakeSession()
    session.set(LAST_SMART_GEN_AT, _time.time())
    session.set(LAST_SMART_GEN_SUMMARY, "Smart generation finished successfully.")
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="generation_intent", generation_route=route, about_last_run=about_last_run,
        refined_instructions="the change", reason="r",
    ))
    return session


@pytest.mark.parametrize("message", [
    "What we generated",
    "what did we generate?",
    "qu'est-ce que tu as généré ?",
    "was hast du generiert?",
])
def test_a_question_about_the_last_run_is_answered_not_rearmed(message):
    """A French or German "what did you generate?" after a run was dispatched as
    a new generation request: the English-only wording check missed it."""
    session = _fresh_run_session()
    result = handle_generation_request(session, _make_request(message))
    assert result["action"] == "assistant_message"
    assert "finished successfully" in result["message"]
    assert "Do you want to continue" not in result["message"]


def test_a_question_about_the_last_run_without_fresh_run_falls_through():
    """No stashed run -> normal routing (whatever it is, not the stash reply)."""
    from common.session_keys import LAST_SMART_GEN_SUMMARY
    session = _fresh_run_session()
    session.set(LAST_SMART_GEN_SUMMARY, None)
    result = handle_generation_request(session, _make_request("What we generated"))
    assert "finished successfully" not in (result.get("message") or "")


@pytest.mark.parametrize("message", [
    "list the classes that generate invoices",
    "what should we generate next?",
    "generate rust classes",
])
def test_a_request_not_about_the_last_run_is_not_answered_with_its_outcome(message):
    """"list the classes that generate invoices" got the last run's summary:
    its wording matched the question-about-the-run pattern."""
    session = _fresh_run_session(about_last_run=False)
    result = handle_generation_request(session, _make_request(message))
    assert "finished successfully" not in (result.get("message") or "")
