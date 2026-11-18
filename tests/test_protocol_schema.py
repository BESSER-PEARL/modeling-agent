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
