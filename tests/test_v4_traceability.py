"""Traceability when the React Flow editor sends v4 (``{nodes, edges}``) models.

The trace record (``context.traceDigest``) and ``traceabilityEnabled`` are
editor-built and format independent; the model they are read against is v4 and
is converted to v3 at the protocol boundary. These tests drive the develop
traceability paths (trace questions, the ``show_trace`` button, requirement
extraction, OCL constraint removal) with a v4 payload end to end.
"""
import copy
import json
import uuid
from unittest.mock import MagicMock

import pytest

import execution.model_operations as mo
from app import state_bodies
from common.session_keys import UNIFIED_CLASSIFICATION
from conversation.reply_copy import TRACE_NOTHING_RECORDED
from conversation.session_helpers import StreamedReply
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from protocol.adapters import parse_assistant_request
from routing.unified_classifier import UnifiedClassification
from tests.conftest import FakeSession
from tests.test_trace_digest import DIGEST
from tests.test_v4_to_v3 import V4_CLASS
from utilities.model_context import detailed_model_summary, ocl_constraint_blocks

# The editor's focus entry for a v4 node: its artifact id is the node's id.
V4_DIGEST = {
    **DIGEST,
    "focus": [{
        "artifactId": "customer", "name": "Customer", "elementType": "Class",
        "history": [{"kind": "CREATED", "at": "2026-11-20T09:00:00Z", "by": "Person:Ana", "via": "Editor"},
                    {"kind": "UPDATED", "feature": "name", "old": "Client", "new": "Customer",
                     "at": "2026-11-21T09:00:00Z", "by": "Agent:BESSER assistant"}],
        "derived": [{"path": "sql_alchemy.py", "lines": "10-40", "outOfDate": ["SOURCE_CHANGED"]}],
    }],
}


def _v4_session(message, *, digest=V4_DIGEST, recording=True, model=V4_CLASS) -> FakeSession:
    context = {
        "activeDiagramType": "ClassDiagram",
        "currentDiagramIndices": {"ClassDiagram": 0},
        "projectSnapshot": {"id": "p-shop", "name": "Shop", "diagrams": {
            "ClassDiagram": [{"id": "class-tab-1", "title": "Shop", "model": copy.deepcopy(model)}],
        }},
        "traceabilityEnabled": recording,
    }
    if digest is not None:
        context["traceDigest"] = digest
    return FakeSession({"action": "user_message", "protocolVersion": "2.0", "message": message,
                        "context": context, "sessionId": uuid.uuid4().hex})


@pytest.fixture
def streamed(monkeypatch):
    calls = []

    def stream(session, llm, prompt, system_prompt="", model=None):
        calls.append(prompt)
        return StreamedReply("Ana created **Customer**; the assistant renamed it from Client.", True)

    monkeypatch.setattr(state_bodies, "_common_preamble", lambda s: parse_assistant_request(s))
    monkeypatch.setattr(state_bodies, "stream_llm_reply", stream)
    return calls


def test_a_v4_request_keeps_the_trace_fields_and_reads_a_v3_model():
    request = parse_assistant_request(_v4_session("who created Customer?"))
    assert request.context.traceability_enabled is True
    assert request.context.trace_digest["focus"][0]["artifactId"] == "customer"
    model = request.current_model
    assert "nodes" not in model and model["elements"]["customer"]["name"] == "Customer"


def test_a_trace_question_on_a_v4_project_quotes_the_record_and_the_model(streamed):
    session = _v4_session("who created Customer, and when?")
    session.set(UNIFIED_CLASSIFICATION, UnifiedClassification(
        intent="traceability_question_intent", trace_view="lineage", reason="t"))
    state_bodies.trace_question_body(session)

    prompt = streamed[0]
    record = prompt.split("<trace_record>")[1].split("</trace_record>")[0]
    # Who and when come from the record's history of the focus element.
    assert 'Class "Customer" (artifact id customer)' in record
    assert "CREATED at 2026-11-20T09:00:00Z by Person:Ana via Editor" in record
    assert 'UPDATED name: "Client" -> "Customer"' in record
    # The current model, converted from v4, is the coverage reference.
    summary = prompt.split("CURRENT PROJECT SUMMARY")[1]
    for name in ("Customer", "Order", "Person", "Enumerations (1): Status", "positiveTotal"):
        assert name in summary, name
    # The button opens the digest's own artifact: the v4 node id.
    assert [json.loads(r) for r in session.replies] == [{
        "action": "show_trace", "view": "lineage", "artifactId": "customer",
        "message": "Open the lineage of Customer",
    }]


def test_a_v4_project_recording_without_a_record_gets_the_fixed_reply(streamed, monkeypatch):
    replies = []
    monkeypatch.setattr(state_bodies, "reply_message", lambda s, text, **k: replies.append(text))
    state_bodies.trace_question_body(_v4_session("what changed?", digest=None))
    assert streamed == [] and replies == [TRACE_NOTHING_RECORDED]


@pytest.mark.parametrize("recording", [True, False])
def test_requirements_are_extracted_for_a_v4_project_only_while_it_records(monkeypatch, recording):
    request = parse_assistant_request(_v4_session("Create a library with books", recording=recording))
    handler = MagicMock()
    handler.generate_complete_system.return_value = {
        "action": "inject_complete_system", "message": "Built.", "systemSpec": {"classes": []},
    }
    factory = MagicMock()
    factory.get_handler.return_value = handler
    monkeypatch.setattr(mo.ctx, "diagram_factory", factory)
    for name in ("reply_progress", "reply_message", "reply_payload"):
        monkeypatch.setattr(mo, name, lambda *a, **k: None)
    monkeypatch.setattr(mo, "build_workspace_context_block", lambda *a, **k: "")
    mo.execute_model_operation(
        FakeSession(), request,
        {"diagramType": "ClassDiagram", "mode": "complete_system", "request": request.message},
        "complete_system", _skip_existing_check=True, _replace_existing=True,
    )
    assert handler.generate_complete_system.call_args.kwargs["record_requirements"] is recording


def test_an_ocl_constraint_of_a_v4_model_is_named_and_removable_by_its_label():
    model = parse_assistant_request(_v4_session("remove positiveTotal")).current_model
    assert [(b["label"], b["context"]) for b in ocl_constraint_blocks(model)] == [("positiveTotal", "Order")]
    assert "  - positiveTotal: context Order inv positiveTotal: self.total > 0" in detailed_model_summary(
        model, "ClassDiagram")
    spec = {"action": "modify_model", "modification": {
        "action": "remove_element", "target": {"className": "Order", "constraintName": "positiveTotal"}}}
    assert ClassDiagramHandler(None)._drop_phantom_target_ops(spec, model) == []


def test_workspace_content_checks_read_a_v4_snapshot():
    """develop's content checks (which diagrams exist, which agent diagrams a
    BPMN lane may link, whether a user diagram holds a profile) on v4 tabs."""
    from orchestrator.request_planner import workspace_diagram_types
    from tests.conftest import make_v2_payload
    from protocol.adapters import parse_v2_payload
    from utilities.model_context import is_diagram_nontrivial
    from utilities.model_resolution import resolve_agent_diagram_refs

    def empty(diagram_type):
        return {"version": "4.0.0", "type": diagram_type, "nodes": [], "edges": []}

    user = {"version": "4.0.0", "type": "UserDiagram", "nodes": [
        {"id": "u", "type": "UserModelName", "position": {"x": 0, "y": 0},
         "data": {"name": "adult", "className": "User", "attributes": []}}], "edges": []}
    agent = {"version": "4.0.0", "type": "AgentDiagram", "nodes": [
        {"id": "s", "type": "AgentState", "position": {"x": 0, "y": 0},
         "data": {"name": "greeting", "bodies": [], "fallbackBodies": []}}], "edges": []}
    snapshot = {"id": "p", "diagrams": {
        "ClassDiagram": [{"id": "c1", "title": "Shop", "model": copy.deepcopy(V4_CLASS)}],
        "AgentDiagram": [{"id": "a-empty", "title": "Default", "model": empty("AgentDiagram")},
                         {"id": "a-bot", "title": "Bot", "model": agent}],
        "UserDiagram": [{"id": "u1", "title": "Users", "model": user}],
        "StateMachineDiagram": [{"id": "s1", "title": "SM", "model": empty("StateMachineDiagram")}],
    }}
    request = parse_v2_payload(make_v2_payload("hi", "ClassDiagram", project_snapshot=snapshot))

    assert workspace_diagram_types(request) == {"ClassDiagram", "AgentDiagram", "UserDiagram"}
    assert resolve_agent_diagram_refs(request) == {"a-empty": "Default", "a-bot": "Bot"}
    users = request.context.get_all_diagrams_of_type("UserDiagram")
    assert is_diagram_nontrivial(users[0]["model"], "UserDiagram")
    assert not is_diagram_nontrivial(
        parse_v2_payload(make_v2_payload("hi", "ClassDiagram", project_snapshot={"diagrams": {
            "UserDiagram": [{"id": "u0", "model": empty("UserDiagram")}]}})
        ).context.get_all_diagrams_of_type("UserDiagram")[0]["model"], "UserDiagram")
