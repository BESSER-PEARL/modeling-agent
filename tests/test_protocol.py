"""Tests for the v2 assistant protocol adapter (protocol/adapters.py)."""

import json
import pytest
from protocol.types import AssistantRequest, WorkspaceContext, SUPPORTED_DIAGRAM_TYPES
from protocol.adapters import (
    safe_json_loads,
    normalize_diagram_type,
    parse_v2_payload,
    _unwrap_v2_envelope,
    _derive_diagram_summaries_from_snapshot,
)

from tests.conftest import make_v2_payload

_MISSING = object()


# ---------------------------------------------------------------------------
# safe_json_loads
# ---------------------------------------------------------------------------

class TestSafeJsonLoads:
    def test_valid_json(self):
        assert safe_json_loads('{"a": 1}') == {"a": 1}

    def test_returns_none_for_non_string(self):
        assert safe_json_loads(123) is None
        assert safe_json_loads(None) is None

    def test_returns_none_for_non_object(self):
        assert safe_json_loads("[1, 2]") is None

    def test_returns_none_for_invalid_json(self):
        assert safe_json_loads("{invalid}") is None

    def test_returns_none_for_empty_string(self):
        assert safe_json_loads("") is None
        assert safe_json_loads("  ") is None


# ---------------------------------------------------------------------------
# normalize_diagram_type
# ---------------------------------------------------------------------------

class TestNormalizeDiagramType:
    @pytest.mark.parametrize("dt", sorted(SUPPORTED_DIAGRAM_TYPES))
    def test_valid_types(self, dt):
        assert normalize_diagram_type(dt) == dt

    def test_invalid_type_returns_default(self):
        assert normalize_diagram_type("Bogus") == "ClassDiagram"

    def test_custom_default(self):
        assert normalize_diagram_type("Bogus", default="StateMachineDiagram") == "StateMachineDiagram"

    def test_non_string_returns_default(self):
        assert normalize_diagram_type(42) == "ClassDiagram"
        assert normalize_diagram_type(None) == "ClassDiagram"


# ---------------------------------------------------------------------------
# _unwrap_v2_envelope
# ---------------------------------------------------------------------------

class TestUnwrapV2Envelope:
    def test_unwraps_nested_v2_payload(self):
        inner = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "message": "hello",
            "context": {"activeDiagramType": "ClassDiagram"},
        }
        raw = {"action": "user_message", "message": json.dumps(inner)}
        result = _unwrap_v2_envelope(raw)
        assert result["protocolVersion"] == "2.0"
        assert result["message"] == "hello"

    def test_passes_through_non_v2(self):
        raw = {"action": "user_message", "message": "plain text"}
        result = _unwrap_v2_envelope(raw)
        assert result["message"] == "plain text"

    def test_handles_non_dict(self):
        assert _unwrap_v2_envelope("not a dict") == {}  # type: ignore[arg-type]

    @pytest.mark.parametrize("version", ["2.0", "2.1", "2.7"])
    @pytest.mark.parametrize("message", [_MISSING, None, 3, ["x"], True])
    def test_frontend_event_without_string_message_is_unwrapped(self, version, message):
        # Older editors sent a successful generator_result with no message
        # (JSON drops undefined): it must still be a frontend_event, never chat.
        inner = {"action": "frontend_event", "protocolVersion": version, "eventType": "generator_result",
                 "ok": True, "metadata": {"generator": "django"}}
        if message is not _MISSING:
            inner["message"] = message
        outer_message = json.dumps(inner)
        result = _unwrap_v2_envelope({"action": "user_message", "message": outer_message})
        assert result["action"] == "frontend_event"
        assert result["eventType"] == "generator_result"
        assert result["message"] == ""

    def test_frontend_event_without_message_parses_as_an_event(self):
        inner = {"action": "frontend_event", "protocolVersion": "2.0", "eventType": "generator_result",
                 "ok": True}
        request = parse_v2_payload({"action": "user_message", "message": json.dumps(inner)})
        assert request.action == "frontend_event"
        assert request.message == ""

    def test_replay_without_message_is_unwrapped(self):
        inner = {"action": "replay_last_response", "protocolVersion": "2.0", "turnId": "t1"}
        result = _unwrap_v2_envelope({"action": "user_message", "message": json.dumps(inner)})
        assert result["action"] == "replay_last_response"
        assert result["message"] == ""

    def test_v1_shaped_json_text_is_not_unwrapped(self):
        # No protocolVersion and no context: a plain message that happens to be JSON.
        raw = {"action": "user_message", "message": json.dumps({"action": "x", "message": "hi"})}
        assert _unwrap_v2_envelope(raw) == raw

    def test_pasted_json_in_an_unwrapped_payload_stays_the_message(self):
        """BAF hands over the inner v2 dict; a pasted JSON spec with a ``context``
        key was unwrapped again and replaced the workspace, sessionId and action."""
        pasted = json.dumps({
            "context": {"domain": "library"},
            "classes": ["Book"],
            "sessionId": "other-conv",
            "action": "replay_last_response",
        })
        snapshot = {"diagrams": {"StateMachineDiagram": [{"id": "sm-1", "title": "Flow"}]}}
        inner = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "clientMode": "workspace",
            "sessionId": "tab-1",
            "message": pasted,
            "context": {"activeDiagramType": "StateMachineDiagram", "projectSnapshot": snapshot},
        }

        request = parse_v2_payload(inner)

        assert request.message == pasted
        assert request.session_id == "tab-1"
        assert request.action == "user_message"
        assert request.diagram_type == "StateMachineDiagram"
        assert request.context.project_snapshot == snapshot


# ---------------------------------------------------------------------------
# _derive_diagram_summaries_from_snapshot
# ---------------------------------------------------------------------------

class TestDeriveSummaries:
    def test_with_diagrams(self):
        snapshot = {
            "diagrams": {
                "ClassDiagram": {"id": "cd-1", "title": "My Classes"},
                "ObjectDiagram": {"id": "od-1"},
            }
        }
        summaries = _derive_diagram_summaries_from_snapshot(snapshot)
        assert len(summaries) == 2
        assert summaries[0]["diagramType"] == "ClassDiagram"
        assert summaries[0]["title"] == "My Classes"

    def test_no_diagrams(self):
        assert _derive_diagram_summaries_from_snapshot({}) == []

    def test_non_dict(self):
        assert _derive_diagram_summaries_from_snapshot(None) == []


# ---------------------------------------------------------------------------
# parse_v2_payload (integration)
# ---------------------------------------------------------------------------

class TestParseV2Payload:
    def test_basic_message(self):
        raw = make_v2_payload("Create a User class", "ClassDiagram")
        request = parse_v2_payload(raw)
        assert request.message == "Create a User class"
        assert request.diagram_type == "ClassDiagram"

    def test_message_is_trimmed(self):
        request = parse_v2_payload(make_v2_payload("  Create a User class\n", "ClassDiagram"))
        assert request.message == "Create a User class"

    def test_frontend_event_action(self):
        raw = make_v2_payload("", action="frontend_event")
        request = parse_v2_payload(raw)
        assert request.action == "frontend_event"

    # Older editors: one diagram per type, or several tabs with the open one in
    # currentDiagramIndices. The active model comes from the snapshot either way.
    _OLD = {"type": "ClassDiagram", "elements": {"c1": {"name": "Old"}}, "relationships": {}}
    _NEW = {"type": "ClassDiagram", "elements": {"c2": {"name": "New"}}, "relationships": {}}

    def _parse(self, diagrams, indices=None):
        raw = make_v2_payload("add a class", project_snapshot={"diagrams": diagrams})
        if indices is not None:
            inner = json.loads(raw["message"])
            inner["context"]["currentDiagramIndices"] = indices
            raw["message"] = json.dumps(inner)
        return parse_v2_payload(raw)

    def test_a_single_diagram_per_type_snapshot_gives_the_active_model(self):
        request = self._parse({"ClassDiagram": {"id": "d1", "model": self._OLD}})
        assert request.current_model == self._OLD
        assert request.context.active_model == self._OLD

    def test_the_open_tab_is_picked_by_current_diagram_indices(self):
        tabs = [{"id": "d1", "model": self._OLD}, {"id": "d2", "model": self._NEW}]
        request = self._parse({"ClassDiagram": tabs}, {"ClassDiagram": 1})
        assert request.current_model == self._NEW
        assert request.context.current_diagram_indices == {"ClassDiagram": 1}

    def test_an_index_past_the_tabs_falls_back_to_the_first_model(self):
        tabs = [{"id": "d1", "model": None}, {"id": "d2", "model": self._OLD}]
        assert self._parse({"ClassDiagram": tabs}, {"ClassDiagram": 5}).current_model == self._OLD
        assert self._parse({"ClassDiagram": tabs}).current_model == self._OLD

    def test_unknown_diagram_falls_back(self):
        inner = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "message": "hello",
            "context": {"activeDiagramType": "FooDiagram"},
        }
        raw = {"action": "user_message", "message": json.dumps(inner)}
        request = parse_v2_payload(raw)
        assert request.diagram_type == "ClassDiagram"


def _with_context(**extra):
    inner = {
        "action": "user_message", "protocolVersion": "2.0", "message": "hello",
        "context": {"activeDiagramType": "ClassDiagram", **extra},
    }
    return parse_v2_payload({"action": "user_message", "message": json.dumps(inner)})


class TestGenerationKey:
    def test_own_key_is_read_without_anything_else(self):
        request = _with_context(generationKey={
            "tier": "own", "provider": "OpenAI", "model": " gpt-6-luna ", "apiKey": "sk-never-read",
        })
        assert request.context.generation_key == {"tier": "own", "provider": "openai", "model": "gpt-6-luna"}

    def test_free_and_none_tiers_need_no_provider(self):
        assert _with_context(generationKey={"tier": "free"}).context.generation_key == {
            "tier": "free", "provider": None, "model": None}
        assert _with_context(generationKey={"tier": "none", "model": None}).context.generation_key == {
            "tier": "none", "provider": None, "model": None}

    def test_local_tier_carries_the_engine_and_its_label(self):
        key = _with_context(generationKey={
            "tier": "local", "provider": "claude-code", "label": " Claude Code (your installed CLI) ",
        }).context.generation_key
        assert key == {
            "tier": "local", "provider": "claude-code", "model": None, "label": "Claude Code (your installed CLI)",
        }

    def test_local_tier_label_is_optional_and_capped(self):
        assert _with_context(generationKey={"tier": "local", "label": 7}).context.generation_key["label"] is None
        assert len(_with_context(generationKey={"tier": "local", "label": "x" * 500}).context.generation_key[
            "label"]) == 100

    @pytest.mark.parametrize("value", [
        None, "own", ["own"], {}, {"tier": "paid"}, {"tier": 1}, {"provider": "openai"},
    ])
    def test_absent_or_malformed_is_none(self, value):
        extra = {} if value is None else {"generationKey": value}
        assert _with_context(**extra).context.generation_key is None

    def test_malformed_provider_and_model_are_dropped(self):
        key = _with_context(generationKey={"tier": "own", "provider": 7, "model": {"id": "x"}}).context.generation_key
        assert key == {"tier": "own", "provider": None, "model": None}


class TestLastGeneration:
    def test_request_is_read_and_capped(self):
        last = _with_context(lastGeneration={
            "runId": "ab12", "at": 1794836873000, "request": "  " + "x" * 5000,
        }).context.last_generation
        assert last == {"request": "x" * 4000, "expired": False, "editable": False}

    @pytest.mark.parametrize("value, editable", [
        ({"runId": "ab12", "expired": False}, True),
        ({"runId": "ab12", "expired": True}, False),
        ({"runId": "ab12"}, False),
        ({"runId": "  ", "expired": False}, False),
        ({"runId": 7, "expired": False}, False),
        ({"expired": False}, False),
    ])
    def test_editable_needs_a_run_the_editor_still_holds(self, value, editable):
        assert _with_context(lastGeneration=value).context.last_generation["editable"] is editable

    @pytest.mark.parametrize("expired, read", [(True, True), (False, False), ("true", False), (1, False)])
    def test_only_a_true_expired_counts(self, expired, read):
        last = _with_context(lastGeneration={"expired": expired}).context.last_generation
        assert last == {"request": None, "expired": read, "editable": False}

    @pytest.mark.parametrize("value", [None, "x", [], {"request": 3}, {"request": "   "}])
    def test_absent_or_malformed_request_is_none(self, value):
        extra = {} if value is None else {"lastGeneration": value}
        last = _with_context(**extra).context.last_generation
        assert last is None or last["request"] is None


def test_full_spec_limit_is_preserved_or_explicitly_rejected_for_both_transports(monkeypatch):
    from types import SimpleNamespace
    from common.agent_config import MAX_USER_MESSAGE_CHARS
    from protocol.adapters import parse_assistant_request
    from protocol.message_limits import UserMessageTooLong
    from tests.conftest import FakeSession
    from app import state_bodies

    spec = "x" * (MAX_USER_MESSAGE_CHARS - 17) + "FINAL REQUIREMENT"
    assert len(spec) == 64_000
    monkeypatch.setattr(state_bodies, "get_or_classify", lambda *args: pytest.fail("Rejected input reached an LLM"))
    monkeypatch.setattr(state_bodies, "_get_llm_provider", lambda: pytest.fail("Rejected input requested a provider"))
    for legacy in (False, True):
        session = FakeSession(make_v2_payload(spec))
        if legacy:
            session.event = SimpleNamespace(message=spec)
        assert parse_assistant_request(session).message == spec
        oversized = "x" * (MAX_USER_MESSAGE_CHARS + 1)
        session = FakeSession(make_v2_payload(oversized))
        if legacy:
            session.event = SimpleNamespace(message=oversized)
        with pytest.raises(UserMessageTooLong, match="64,000"):
            parse_assistant_request(session)
        assert state_bodies._ensure_unified_classification(session) is True
        assert state_bodies._common_preamble(session) is None
        assert "Nothing was truncated or generated" in session.last_reply_json()["message"]
