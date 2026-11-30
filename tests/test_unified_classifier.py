"""Tests for the unified message classifier."""

import json
from types import SimpleNamespace

import pytest

from protocol.types import AssistantRequest, WorkspaceContext
from common.agent_config import TRACE_DIGEST_MAX_COUNT
from common.session_keys import (
    UNIFIED_CLASSIFICATION,
    UNIFIED_CLASSIFICATION_EVENT_ID,
)
from prompts.classifier import SYSTEM_PROMPT
from routing.unified_classifier import (
    UnifiedClassification,
    classify_message,
    get_or_classify,
)
from conversation.session_helpers import json_intent_matches, json_no_intent_matched
from utilities.json_repair import validate_llm_json

from tests.conftest import FakeSession


def _make_request(message: str) -> AssistantRequest:
    return AssistantRequest(
        message=message,
        context=WorkspaceContext(
            active_diagram_type="ClassDiagram",
            project_snapshot={"name": "LibraryProject", "diagrams": {}},
            diagram_summaries=[
                {"type": "ClassDiagram", "title": "Library", "elementCount": 4},
            ],
        ),
    )


class _FakeProvider:
    def __init__(self, decision, raise_on_parse=False):
        self.decision = decision
        self.raise_on_parse = raise_on_parse
        self.calls = 0

    def parse(self, *, messages, schema, temperature, max_tokens):
        self.calls += 1
        if self.raise_on_parse:
            raise RuntimeError("simulated failure")
        return self.decision


class _FakeEvent:
    def __init__(self, event_id=None):
        if event_id is not None:
            self.id = event_id


class _CacheableSession(FakeSession):
    """Extends FakeSession with an ``event`` attribute so
    ``get_or_classify`` can use a stable event id as cache key."""

    def __init__(self, event_id="evt-1"):
        super().__init__()
        self.event = _FakeEvent(event_id)


class TestClassifyMessage:
    def test_returns_fallback_when_provider_none(self):
        result = classify_message(_make_request("generate django"), llm_provider=None)
        assert isinstance(result, UnifiedClassification)
        assert result.intent == "fallback_intent"

    def test_returns_fallback_on_empty_message(self):
        result = classify_message(_make_request(""), llm_provider=_FakeProvider(None))
        assert result.intent == "fallback_intent"

    def test_returns_fallback_on_llm_exception(self):
        provider = _FakeProvider(None, raise_on_parse=True)
        result = classify_message(
            _make_request("build me a rails api"), llm_provider=provider,
        )
        assert result.intent == "fallback_intent"

    def test_returns_llm_verdict_verbatim_for_generation(self):
        expected = UnifiedClassification(
            intent="generation_intent",
            generation_route="smart",
            refined_instructions="Build a Rails 7 app.",
            provider="anthropic",
            reason="user named rails",
        )
        provider = _FakeProvider(expected)
        result = classify_message(
            _make_request("build me a rails api"), llm_provider=provider,
        )
        assert result.intent == "generation_intent"
        assert result.generation_route == "smart"
        assert result.refined_instructions.startswith("Build a Rails 7")

    def test_smart_without_instructions_uses_raw_message(self):
        bad = UnifiedClassification(
            intent="generation_intent",
            generation_route="smart",
            refined_instructions="",
            reason="bug",
        )
        result = classify_message(
            _make_request("do something"), llm_provider=_FakeProvider(bad),
        )
        assert result.intent == "generation_intent"
        assert result.generation_route == "smart"
        assert result.refined_instructions == "do something"

    @pytest.mark.parametrize("fields, route", [
        ({"generator_type": "django"}, "deterministic"),
        ({"refined_instructions": "Build a Rails 7 app."}, "smart"),
        ({}, "deterministic"),
    ])
    def test_a_missing_route_follows_from_the_filled_fields(self, fields, route):
        """A generation verdict without generation_route is completed from the
        fields the model did fill, never demoted to fallback."""
        verdict = UnifiedClassification(intent="generation_intent", reason="no route", **fields)
        result = classify_message(_make_request("do something"), llm_provider=_FakeProvider(verdict))
        assert (result.intent, result.generation_route) == ("generation_intent", route)
        assert result.generator_type == fields.get("generator_type")

    @pytest.mark.parametrize("message, fields", [
        # Each message tripped a deleted text guard that rerouted the verdict.
        ("how do I try the membership app?",
         {"intent": "modeling_help_intent"}),
        ("generate a rest api for Express Couriers",
         {"intent": "generation_intent", "generation_route": "deterministic", "generator_type": "rest_api"}),
        ("generate c++ classes from my specs",
         {"intent": "generation_intent", "generation_route": "deterministic", "generator_type": "python"}),
        ("create a smart data platform for my sensors",
         {"intent": "generation_intent", "generation_route": "smart", "refined_instructions": "A sensor platform."}),
        ("deploy this model",
         {"intent": "generation_intent", "generation_route": "deterministic", "generator_type": "export"}),
        ("save it to github",
         {"intent": "generation_intent", "generation_route": "deterministic", "generator_type": "deploy"}),
        ("create a class diagram like github.com/x/y and continue",
         {"intent": "create_complete_system_intent", "target_diagram_type": "ClassDiagram"}),
        ("continue from github.com/x/y",
         {"intent": "fallback_intent"}),
        ("I want a todo app",
         {"intent": "create_complete_system_intent", "target_diagram_type": "GUINoCodeDiagram",
          "model_disposition": "new_from_scratch"}),
        ("generate the gui",
         {"intent": "generation_intent", "generation_route": "deterministic", "generator_type": "web_app"}),
        ("add a reports page",
         {"intent": "generation_intent", "generation_route": "smart", "refined_instructions": "Add a reports page."}),
        ("no, a native android app instead",
         {"intent": "decline_intent", "target_kind": "other", "target_description": "native Android app"}),
    ])
    def test_the_verdict_is_final_whatever_the_message_says(self, message, fields):
        """_post_validate never re-reads the user's words: every routing field
        comes back exactly as the classifier set it."""
        verdict = UnifiedClassification(reason="classifier verdict", **fields)
        before = verdict.model_dump()
        result = classify_message(_make_request(message), llm_provider=_FakeProvider(verdict))
        after = result.model_dump()
        for key in ("intent", "generation_route", "generator_type", "target_diagram_type",
                    "model_disposition", "pending_flow_action", "target_kind", "refined_instructions"):
            assert after[key] == before[key], key

    def test_every_intent_name_accepted_by_schema(self):
        intents = [
            "hello_intent", "create_complete_system_intent",
            "modify_model_intent", "modeling_help_intent",
            "describe_model_intent", "uml_spec_intent",
            "generation_intent", "decline_intent", "out_of_scope_intent",
            "meta_question_intent", "traceability_question_intent",
            "fallback_intent",
        ]
        for name in intents:
            cls = UnifiedClassification(
                intent=name,
                generation_route="smart" if name == "generation_intent" else None,
                refined_instructions="x" if name == "generation_intent" else None,
                reason="test",
            )
            assert cls.intent == name


class TestGetOrClassifyCache:
    def test_caches_result_by_event_id(self):
        session = _CacheableSession(event_id="evt-42")
        request = _make_request("build me a rails api")
        provider = _FakeProvider(UnifiedClassification(
            intent="generation_intent",
            generation_route="smart",
            refined_instructions="Build Rails.",
            reason="rails",
        ))

        first = get_or_classify(session, request, provider)
        second = get_or_classify(session, request, provider)

        assert provider.calls == 1
        assert first is second
        assert session.get(UNIFIED_CLASSIFICATION) is first
        assert session.get(UNIFIED_CLASSIFICATION_EVENT_ID) == "evt-42"

    def test_different_event_id_triggers_new_classification(self):
        session = _CacheableSession(event_id="evt-1")
        request = _make_request("build me a rails api")
        provider = _FakeProvider(UnifiedClassification(
            intent="generation_intent",
            generation_route="smart",
            refined_instructions="Build Rails.",
            reason="rails",
        ))

        get_or_classify(session, request, provider)
        session.event = _FakeEvent("evt-2")
        get_or_classify(session, request, provider)

        assert provider.calls == 2

    def test_an_answer_verdict_replaces_the_classifier_call(self):
        session = _CacheableSession(event_id="evt-7")
        provider = _FakeProvider(UnifiedClassification(intent="hello_intent", reason="r"))
        answer = {"intent": "generation_intent", "pending_flow_action": "answer",
                  "pending_flow_answer": "confirm", "reason": "dialog"}

        result = get_or_classify(session, _make_request("continue with the generation"), provider, answer)

        assert provider.calls == 0
        assert (result.pending_flow_action, result.pending_flow_answer) == ("answer", "confirm")
        assert session.get(UNIFIED_CLASSIFICATION) is result

    def test_no_event_id_safe(self):
        class _NoEventSession(FakeSession):
            event = None

        session = _NoEventSession()
        provider = _FakeProvider(UnifiedClassification(
            intent="hello_intent", reason="greeting",
        ))
        result = get_or_classify(session, _make_request("hello"), provider)
        assert result.intent == "hello_intent"

    def test_cached_unified_fallback_defers_to_baf_intent(self):
        session = _CacheableSession(event_id="evt-fallback")
        session.event.predicted_intent = SimpleNamespace(
            intent=SimpleNamespace(name="generation_intent")
        )
        session.set(
            UNIFIED_CLASSIFICATION,
            UnifiedClassification(intent="fallback_intent", reason="provider down"),
        )

        assert json_intent_matches(
            session, {"intent_name": "generation_intent"},
        ) is True
        assert json_no_intent_matched(session) is False


class TestSchemaContracts:
    """Pin the exact literal values so TypeScript frontend and backend stay in sync."""

    def test_generation_route_values(self):
        for v in ("smart", "deterministic", "modeling", "other"):
            cls = UnifiedClassification(
                intent="generation_intent",
                generation_route=v,
                refined_instructions="x" if v == "smart" else None,
                reason="test",
            )
            assert cls.generation_route == v

    def test_deterministic_generator_types(self):
        for v in (
            "django", "backend", "web_app", "sql", "sqlalchemy",
            "python", "java", "pydantic", "jsonschema", "smartdata",
            "agent", "qiskit", "rest_api", "rdf", "export", "deploy", "github",
        ):
            cls = UnifiedClassification(
                intent="generation_intent",
                generation_route="deterministic",
                generator_type=v,
                reason="test",
            )
            assert cls.generator_type == v

    def test_target_diagram_types(self):
        for v in (
            "ClassDiagram", "ObjectDiagram", "StateMachineDiagram",
            "AgentDiagram", "GUINoCodeDiagram", "QuantumCircuitDiagram",
            "BPMN",
        ):
            cls = UnifiedClassification(
                intent="create_complete_system_intent",
                target_diagram_type=v,
                reason="test",
            )
            assert cls.target_diagram_type == v

    def test_trace_view_values(self):
        for v in ("lineage", "coverage", "timeline", None):
            cls = UnifiedClassification(intent="traceability_question_intent", trace_view=v, reason="test")
            assert cls.trace_view == v
        # An unknown view is read as no view; the verdict survives.
        assert UnifiedClassification(
            intent="traceability_question_intent", trace_view="graph", reason="test").trace_view is None

    @pytest.mark.parametrize(
        "field", ["start_over", "states_requirements", "needs_clarification", "provider", "about_last_run"])
    def test_a_null_flag_keeps_the_verdict(self, field):
        # Review of 2026-11-23: a JSON-mode answer with "start_over": null failed
        # validation, so the verdict became fallback_intent and the request was lost.
        class _JsonModeProvider:
            def parse(self, *, messages, schema, temperature, max_tokens):
                return validate_llm_json(schema, json.dumps({
                    "intent": "generation_intent", "generation_route": "smart",
                    "refined_instructions": "Build a library app.", field: None, "reason": "r",
                }))

        result = classify_message(_make_request("build a library app"), llm_provider=_JsonModeProvider())
        assert (result.intent, result.generation_route) == ("generation_intent", "smart")
        assert getattr(result, field) == UnifiedClassification.model_fields[field].default


    def test_null_also_diagram_types_reads_as_empty(self):
        """A JSON-mode answer with "also_diagram_types": null keeps its verdict
        and reads as no further diagrams, so callers can iterate it."""
        class _JsonModeProvider:
            def parse(self, *, messages, schema, temperature, max_tokens):
                return validate_llm_json(schema, json.dumps({
                    "intent": "create_complete_system_intent", "target_diagram_type": "ClassDiagram",
                    "also_diagram_types": None, "then_generate": None, "reason": "r",
                }))

        result = classify_message(_make_request("model a library"), llm_provider=_JsonModeProvider())
        assert (result.intent, result.target_diagram_type) == ("create_complete_system_intent", "ClassDiagram")
        assert result.also_diagram_types == []
        assert result.then_generate is None

    def test_an_invented_value_in_an_optional_field_keeps_the_verdict(self):
        """Scoreboard run, 2026-11-30 (Claude Haiku, JSON mode): 'keep what i
        have and add the new stuff' at the replace question came back with
        model_disposition='keep_existing', and a smart request with
        generator_type='spec_driven'. Each lost its whole verdict to a
        validation error, so the answer to the open question was dropped."""
        class _JsonModeProvider:
            def parse(self, *, messages, schema, temperature, max_tokens):
                return validate_llm_json(schema, json.dumps({
                    "intent": "generation_intent", "generation_route": "smart",
                    "generator_type": "spec_driven", "model_disposition": "keep_existing",
                    "pending_flow_action": "answer", "pending_flow_answer": "keep", "reason": "r",
                }))

        result = classify_message(_make_request("keep what i have"), llm_provider=_JsonModeProvider())
        assert (result.intent, result.generation_route) == ("generation_intent", "smart")
        assert (result.generator_type, result.model_disposition) == (None, None)
        assert (result.pending_flow_action, result.pending_flow_answer) == ("answer", "keep")

    def test_an_unknown_intent_is_still_an_error(self):
        """The intent decides the state: a verdict without a valid one is no verdict."""
        with pytest.raises(ValueError):
            UnifiedClassification.model_validate({"intent": "invented_intent", "reason": "r"})

    def test_a_multi_diagram_verdict_with_a_follow_up_generator(self):
        verdict = UnifiedClassification(
            intent="create_complete_system_intent", target_diagram_type="ClassDiagram",
            also_diagram_types=["StateMachineDiagram", "GUINoCodeDiagram"], then_generate="django",
            reason="model, then generate",
        )
        assert verdict.also_diagram_types == ["StateMachineDiagram", "GUINoCodeDiagram"]
        assert verdict.then_generate == "django"
        # Unknown values never reach the planner: a list keeps its known items.
        loose = UnifiedClassification(
            intent="create_complete_system_intent", also_diagram_types=["Sketch", "BPMN"],
            then_generate="rails", reason="r")
        assert (loose.also_diagram_types, loose.then_generate) == (["BPMN"], None)


class _RecordingProvider:
    """Fake provider that records the messages it was handed and returns a
    canned decision — lets us assert on the prompt / user block the
    classifier actually builds without a real LLM call."""

    def __init__(self, decision):
        self.decision = decision
        self.messages = None

    def parse(self, *, messages, schema, temperature, max_tokens):
        self.messages = messages
        return self.decision


def test_bpmn_workspace_context_reaches_classifier():
    request = AssistantRequest(
        message="add a review task after approval",
        context=WorkspaceContext(
            active_diagram_type="BPMN",
            active_model={
                "elements": {
                    "task-1": {"type": "BPMNTask", "name": "Approve Request"},
                }
            },
            project_snapshot={
                "diagrams": {
                    "BPMN": [{
                        "model": {
                            "elements": {
                                "task-1": {
                                    "type": "BPMNTask",
                                    "name": "Approve Request",
                                }
                            }
                        }
                    }]
                }
            },
        ),
    )
    provider = _RecordingProvider(UnifiedClassification(
        intent="modify_model_intent",
        target_diagram_type="BPMN",
        reason="active BPMN process",
    ))

    result = classify_message(request, provider)

    assert result.target_diagram_type == "BPMN"
    assert "BPMN: 1 process element(s)" in provider.messages[1]["content"]
    assert "Approve Request" in provider.messages[1]["content"]



def _gui_page(name, components):
    return {"name": name, "frames": [{"component": {"components": components}}]}


def test_gui_pages_reach_the_classifier_and_an_empty_default_page_does_not():
    """The GUI model holds pages, not elements: the workspace summary counts
    the pages that have components, so the classifier can tell screens exist."""
    request = _make_request("add a statistics page")
    request.context.project_snapshot = {"diagrams": {"GUINoCodeDiagram": [{"model": {"pages": [
        _gui_page("Home", [{"type": "text"}]),
        _gui_page("Members", [{"type": "table"}]),
        _gui_page("Page 1", []),
    ]}}]}}
    provider = _RecordingProvider(UnifiedClassification(intent="modify_model_intent", reason="r"))

    classify_message(request, provider)

    lines = provider.messages[1]["content"].splitlines()
    assert "- GUINoCodeDiagram: 2 GUI page(s) (Home, Members)" in lines


def test_a_gui_model_with_only_the_default_page_is_not_present():
    request = _make_request("design the screens")
    request.context.project_snapshot = {"diagrams": {"GUINoCodeDiagram": [{"model": {"pages": [
        _gui_page("Page 1", []),
    ]}}]}}
    provider = _RecordingProvider(UnifiedClassification(intent="create_complete_system_intent", reason="r"))

    classify_message(request, provider)

    assert "- GUINoCodeDiagram: not present" in provider.messages[1]["content"].splitlines()

TRACE_INTENT = "traceability_question_intent"


class TestTraceabilityQuestionVerdicts:
    @pytest.mark.parametrize("message,view", [
        ("which code was generated from class Book?", "lineage"),
        ("which requirements does the model not cover?", "coverage"),
        ("who renamed Member, and when?", "timeline"),
        ("what does the trace record say about this project?", None),
    ])
    def test_verdict_keeps_its_trace_view(self, message, view):
        verdict = UnifiedClassification(intent=TRACE_INTENT, trace_view=view, reason="test")
        result = classify_message(_make_request(message), llm_provider=_FakeProvider(verdict))
        assert result.intent == TRACE_INTENT
        assert result.trace_view == view

    @pytest.mark.parametrize("trace_view", ["graph", "LINEAGE", "", " lineage"])
    def test_an_off_schema_trace_view_never_reaches_the_reply(self, trace_view):
        # The provider validates the model's JSON into the schema (as
        # LLMProvider.parse does in JSON mode); an unknown view is read as no
        # view, and the question is still answered from the trace.
        class _JsonModeProvider:
            def parse(self, *, messages, schema, temperature, max_tokens):
                return validate_llm_json(schema, json.dumps(
                    {"intent": TRACE_INTENT, "trace_view": trace_view, "reason": "r"}))

        result = classify_message(
            _make_request("which code came from Book?"), llm_provider=_JsonModeProvider(),
        )
        assert result.intent == TRACE_INTENT
        assert result.trace_view is None

    @pytest.mark.parametrize("trace_digest,line", [
        ({"counts": {"artifacts": 42, "outOfDateLinks": 2}},
         "- traceability record: sent (42 artifacts, 2 out-of-date links)"),
        ({"schemaVersion": 1, "recording": True},
         "- traceability record: sent (? artifacts, ? out-of-date links)"),
        ({"counts": {"artifacts": True, "outOfDateLinks": -1}},
         "- traceability record: sent (? artifacts, ? out-of-date links)"),
        ({"counts": {"artifacts": TRACE_DIGEST_MAX_COUNT + 1, "outOfDateLinks": "3"}},
         "- traceability record: sent (? artifacts, ? out-of-date links)"),
        ({"counts": "many"},
         "- traceability record: sent (? artifacts, ? out-of-date links)"),
        (None, None),
    ])
    def test_the_user_block_says_whether_the_record_was_sent(self, trace_digest, line):
        request = _make_request("who added the isbn attribute?")
        request.context.trace_digest = trace_digest
        provider = _RecordingProvider(
            UnifiedClassification(intent=TRACE_INTENT, trace_view="timeline", reason="test"))

        classify_message(request, provider)

        user_block = provider.messages[1]["content"]
        if line is None:
            assert "traceability record" not in user_block
        else:
            assert line in user_block.splitlines()


class TestSmartGenFollowUpRouting:
    """After a smart (Spec-Driven) run, the classifier sees the run's outcome
    in history, and a smart follow-up verdict passes through unchanged."""

    def test_recent_smart_gen_history_reaches_classifier(self):
        history = [
            {"role": "user", "content": "build me a webapp from my model"},
            {"role": "assistant",
             "content": "[smart-generation outcome] Smart generation "
                        "finished successfully."},
        ]
        decision = UnifiedClassification(
            intent="generation_intent",
            generation_route="smart",
            model_disposition="reuse_for_generation",
            refined_instructions="Add user authentication to the app.",
            reason="feature follow-up after smart gen",
        )
        provider = _RecordingProvider(decision)
        classify_message(
            _make_request("add a authentification system to it"),
            llm_provider=provider,
            history=history,
        )
        # System prompt is our authoritative rule set.
        assert provider.messages[0]["content"] == SYSTEM_PROMPT
        user_block = provider.messages[1]["content"]
        # The smart-gen outcome + follow-up message are both visible to the
        # classifier so it can apply the SMART-GEN FOLLOW-UP rule.
        assert "Smart generation finished successfully" in user_block
        assert "add a authentification system to it" in user_block

    def test_smart_gen_followup_classification_passes_through(self):
        # A well-formed smart follow-up classification must survive
        # _post_validate verbatim (smart route + instructions present).
        decision = UnifiedClassification(
            intent="generation_intent",
            generation_route="smart",
            model_disposition="reuse_for_generation",
            refined_instructions="Add user authentication: login/signup.",
            reason="add auth to generated app",
        )
        result = classify_message(
            _make_request("add authentication to it"),
            llm_provider=_RecordingProvider(decision),
        )
        assert result.intent == "generation_intent"
        assert result.generation_route == "smart"
        assert result.model_disposition == "reuse_for_generation"
        assert result.refined_instructions.startswith("Add user authentication")


def test_then_generate_is_a_generator_and_one_diagram_as_a_string_is_kept():
    """Review of 2026-11-30: then_generate accepted export / deploy / github,
    which the planner then dropped without a word; and a JSON-mode answer with
    "also_diagram_types": "GUINoCodeDiagram" lost the screens step."""
    verdict = UnifiedClassification.model_validate({
        "intent": "create_complete_system_intent", "target_diagram_type": "ClassDiagram",
        "also_diagram_types": "GUINoCodeDiagram", "then_generate": "deploy", "reason": "r",
    })
    assert verdict.also_diagram_types == ["GUINoCodeDiagram"]
    assert verdict.then_generate is None
