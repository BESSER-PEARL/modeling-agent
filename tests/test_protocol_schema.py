"""The wire contract in protocol/wire.py: the committed JSON Schema is up to
date, the adapters read only declared fields, and every reply the handlers
build validates against it."""

import json
import re
from pathlib import Path

import pytest

from unittest.mock import patch

from tests.conftest import FakeSession, make_v2_payload
from conversation import session_helpers
from protocol import PROTOCOL_VERSION, wire
from protocol.actions import Action
from protocol.adapters import parse_v2_payload

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _export_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_protocol_schema", ROOT / "scripts" / "export_protocol_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_schema_is_up_to_date():
    module = _export_module()
    committed = module.SCHEMA_PATH.read_text(encoding="utf-8")
    assert committed == module.render(), (
        "schemas/agent-protocol.schema.json is stale: run python scripts/export_protocol_schema.py "
        "(and bump PROTOCOL_VERSION in src/protocol/wire.py if the editor sees the change)"
    )


def test_schema_names_its_version():
    schema = json.loads((ROOT / "schemas" / "agent-protocol.schema.json").read_text(encoding="utf-8"))
    assert schema["protocolVersion"] == PROTOCOL_VERSION
    assert re.fullmatch(r"2\.\d+", PROTOCOL_VERSION)


def test_every_outbound_action_has_a_model():
    schema = wire.json_schema()
    mapping = schema["$defs"]["OutboundMessage"]["discriminator"]["mapping"]
    outbound = {
        a.value for a in Action
        if a not in (Action.USER_MESSAGE, Action.USER_VOICE, Action.USER_SET_VARIABLE,
                     Action.FRONTEND_EVENT, Action.REPLAY_LAST_RESPONSE, Action.AGENT_REPLY_STR)
    }
    assert set(mapping) == outbound


def test_the_test_payload_matches_the_contract():
    envelope = make_v2_payload("create a User class")
    wire.InboundEnvelope.model_validate(envelope)
    wire.UserMessagePayload.model_validate_json(envelope["message"])


def _context_keys_read_by_adapters():
    source = (ROOT / "src" / "protocol" / "adapters.py").read_text(encoding="utf-8")
    return set(re.findall(r'context_payload\.get\("(\w+)"\)', source))


def test_adapters_read_only_declared_context_fields():
    declared = {f.alias or name for name, f in wire.WorkspaceContext.model_fields.items()}
    read = _context_keys_read_by_adapters()
    assert read, "the pattern no longer finds the adapters' context reads"
    assert read <= declared, f"declare these in protocol/wire.py: {sorted(read - declared)}"


def test_adapters_read_only_declared_payload_fields():
    source = (ROOT / "src" / "protocol" / "adapters.py").read_text(encoding="utf-8")
    read = set(re.findall(r'raw_payload\.get\("(\w+)"\)', source))
    declared = {f.alias or name for name, f in wire.UserMessagePayload.model_fields.items()}
    # diagramType: a legacy top-level fallback for context.activeDiagramType.
    assert read - {"diagramType"} <= declared, f"declare these in protocol/wire.py: {sorted(read - declared)}"


@pytest.mark.parametrize("case", sorted(json.loads((FIXTURES / "handler_envelopes.json").read_text(encoding="utf-8"))))
def test_handler_envelopes_validate(case):
    envelopes = json.loads((FIXTURES / "handler_envelopes.json").read_text(encoding="utf-8"))
    wire.OUTBOUND_ADAPTER.validate_json(envelopes[case])


@pytest.fixture
def _quiet_replies():
    with patch.object(session_helpers, "_record_assistant_response"), \
            patch.object(session_helpers, "_emit_prompt_telemetry"):
        yield
    session_helpers._turn_replies.clear()


def _turn(turn_id):
    payload = {
        "action": "user_message", "protocolVersion": "2.0", "clientMode": "widget",
        "sessionId": "sess-version", "message": "hello", "context": {"activeDiagramType": "ClassDiagram"},
    }
    if turn_id is not None:
        payload["turnId"] = turn_id
    return FakeSession(payload)


def _sent(session):
    return [json.loads(raw) for raw in session.replies]


def test_first_frame_of_a_turn_announces_the_protocol_version(_quiet_replies):
    session = _turn("turn-version-1")
    session_helpers.reply_progress(session, "Working")
    session_helpers.reply_message(session, "Done")
    first, second = _sent(session)
    assert first["replySeq"] == 1 and first["protocolVersion"] == PROTOCOL_VERSION
    assert second["replySeq"] == 2 and "protocolVersion" not in second
    for frame in (first, second):
        wire.OUTBOUND_ADAPTER.validate_python(frame)


def test_a_request_without_turn_id_gets_unstamped_frames(_quiet_replies):
    session = _turn(None)
    session_helpers.reply_message(session, "Done")
    assert "protocolVersion" not in _sent(session)[-1]


def test_a_newer_2x_payload_is_still_unwrapped():
    envelope = make_v2_payload("create a User class")
    inner = json.loads(envelope["message"])
    inner["protocolVersion"] = "2.7"
    del inner["context"]
    envelope["message"] = json.dumps(inner)
    assert parse_v2_payload(envelope).message == "create a User class"


def test_editor_extras_are_declared_and_ignored():
    """The editor sends projectName / projectMetadata / activeModel: the schema
    declares them (so its generated types carry them) and the agent's parsed
    request is the same with or without them."""
    schema = wire.json_schema()
    context_props = schema["$defs"]["WorkspaceContext"]["properties"]
    assert {"projectName", "projectMetadata", "activeModel"} <= set(context_props)
    extras = {"projectName": "Shop", "projectMetadata": {"totalDiagrams": 2, "diagramTypes": ["ClassDiagram"]},
              "activeModel": {"nodes": [], "edges": []}}
    plain = json.loads(make_v2_payload("add a class Order")["message"])
    with_extras = json.loads(json.dumps(plain))
    with_extras["context"].update(extras)
    wire.INBOUND_PAYLOAD_ADAPTER.validate_python(with_extras)
    a = parse_v2_payload({"action": "user_message", "message": json.dumps(plain)})
    b = parse_v2_payload({"action": "user_message", "message": json.dumps(with_extras)})
    assert a.message == b.message
    assert a.context.active_diagram_type == b.context.active_diagram_type
    assert a.context.project_snapshot == b.context.project_snapshot


def test_switch_diagram_is_not_part_of_the_contract():
    assert "switch_diagram" not in {a.value for a in Action}
    assert "switch_diagram" not in json.dumps(wire.json_schema())


# --- 2.3: what develop's 8.2.0 features put on the wire ----------------------


def _validates(payload):
    return wire.OUTBOUND_ADAPTER.validate_python(json.loads(json.dumps(payload)))


def test_show_trace_validates():
    from protocol.actions import show_trace

    frame = _validates(show_trace("lineage", "Open the lineage of Book", "a-book"))
    assert frame.view == "lineage" and frame.artifact_id == "a-book"
    _validates(show_trace("coverage", "Open coverage"))
    with pytest.raises(Exception):
        _validates({"action": "show_trace", "view": "graph", "message": "x"})


def test_trigger_github_save_validates():
    _validates({"action": Action.TRIGGER_GITHUB_SAVE, "message": "Opening **Save to GitHub**"})


def test_remember_newest_is_snake_case_on_the_wire():
    frame = _validates(
        {"action": "trigger_smart_generator", "instructions": "x", "provider": "openai", "remember_newest": False}
    )
    assert frame.remember_newest is False
    props = wire.json_schema()["$defs"]["TriggerSmartGenerator"]["properties"]
    assert "remember_newest" in props and "rememberNewest" not in props


def test_llm_usage_on_terminal_replies_validates():
    usage = {"model": "m", "provider": "codex", "inputTokens": 10, "outputTokens": 2}
    assert _validates({"action": "assistant_message", "message": "hi", "llmUsage": usage}).llm_usage.input_tokens == 10
    assert _validates({"action": "stream_done", "streamId": "s", "llmUsage": usage}).llm_usage.provider == "codex"


def test_requirements_on_a_class_system_validate():
    frame = _validates(
        {
            "action": "inject_complete_system",
            "diagramType": "ClassDiagram",
            "systemSpec": {"classes": []},
            "message": "done",
            "requirements": [{"id": "R1", "text": "A room has a number", "quote": "rooms have a number",
                              "kind": "data"}],
            "realizations": [{"requirement": "R1",
                              "elements": [{"type": "Property", "name": "number", "owner": "Room"}]}],
            "requirementsModel": {"name": "small", "provider": "openai"},
        }
    )
    assert frame.requirements[0].kind == "data"


def test_trace_digest_context_validates():
    payload = json.loads(make_v2_payload("which code came from Book?")["message"])
    payload["context"]["traceabilityEnabled"] = True
    payload["context"]["traceDigest"] = {
        "schemaVersion": 1,
        "recording": True,
        "counts": {"artifacts": 4, "operations": {"CodeGeneration": 1}},
        "recentOperations": [{"type": "CodeGeneration", "summary": "Generated SQLAlchemy", "by": ["Person:Ana"]}],
        "requirements": [{"id": "R1", "text": "A book has an ISBN", "covered": True}],
        "outOfDate": [{"source": "Book", "target": "a.py", "reasons": ["SOURCE_CHANGED"]}],
        "generations": [{"generator": "sqlalchemy", "files": 3}],
        "focus": [{"artifactId": "a-book", "name": "Book", "history": [{"kind": "CREATED"}],
                   "derivedFrom": [{"type": "Requirement", "name": "R1"}],
                   "derived": [{"path": "a.py", "outOfDate": ["SOURCE_CHANGED"]}]}],
    }
    parsed = wire.INBOUND_PAYLOAD_ADAPTER.validate_python(payload)
    assert parsed.context.trace_digest.focus[0].artifact_id == "a-book"
    assert parsed.context.traceability_enabled is True


# --- 2.5: what the React Flow release (9.0.0) put on the wire -----------------


def test_change_target_context_validates():
    payload = json.loads(make_v2_payload("make it nicer")["message"])
    payload["context"]["changeTarget"] = "app"
    assert wire.INBOUND_PAYLOAD_ADAPTER.validate_python(payload).context.change_target == "app"
    payload["context"]["changeTarget"] = "code"
    with pytest.raises(Exception):
        wire.INBOUND_PAYLOAD_ADAPTER.validate_python(payload)


# --- 2.6: the desktop app's local engine for generation ------------------------


def test_generation_key_local_tier_validates():
    payload = json.loads(make_v2_payload("generate the app")["message"])
    payload["context"]["generationKey"] = {"tier": "local", "provider": "claude-code", "label": "Claude Code"}
    key = wire.INBOUND_PAYLOAD_ADAPTER.validate_python(payload).context.generation_key
    assert (key.tier, key.provider, key.label) == ("local", "claude-code", "Claude Code")


def test_protocol_version_is_2_7():
    assert wire.PROTOCOL_VERSION == "2.7"


# --- 2.7: the run plan and the chat caps ---------------------------------------


def test_trigger_smart_generator_run_plan_validates():
    from codegen.smart_generation_handler import GenerationClassification, build_trigger_smart_generator_payload

    payload = build_trigger_smart_generator_payload(
        GenerationClassification(route="smart", refined_instructions="Build the shop.", reason="test"),
        primary_kind="class",
        target_generator="generate_web_app",
    )
    frame = _validates(payload)
    assert (frame.primary_kind_override, frame.target_generator_override) == ("class", "generate_web_app")
    schema = json.dumps(wire.json_schema())
    assert "primaryKindOverride" in schema and "targetGeneratorOverride" in schema


def test_usage_cap_refusal_validates():
    frame = _validates(
        {"action": "agent_error", "message": "capped", "errorCode": "usage_cap", "retryable": True,
         "retryAfterSeconds": 120}
    )
    assert frame.error_code == "usage_cap" and frame.retry_after_seconds == 120
