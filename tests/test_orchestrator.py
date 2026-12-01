"""Tests for the workspace orchestrator (orchestrator/workspace_orchestrator.py)."""

import pytest
from orchestrator.workspace_orchestrator import (
    default_diagram_type,
    resolve_diagram_id,
)
from protocol.types import AssistantRequest, WorkspaceContext


def _make_request(
    message: str,
    active_diagram_type: str = "ClassDiagram",
    project_snapshot=None,
) -> AssistantRequest:
    return AssistantRequest(
        message=message,
        diagram_type=active_diagram_type,
        context=WorkspaceContext(
            active_diagram_type=active_diagram_type,
            project_snapshot=project_snapshot,
        ),
    )


def _without_active_tab(**context) -> AssistantRequest:
    """A request whose context names no usable open diagram."""
    return AssistantRequest(
        message="add a step",
        diagram_type=context.pop("diagram_type", "ClassDiagram"),
        context=WorkspaceContext(active_diagram_type=None, **context),
    )


# ---------------------------------------------------------------------------
# default_diagram_type: the fallback when the classifier named no diagram
# ---------------------------------------------------------------------------

class TestDefaultDiagramType:
    @pytest.mark.parametrize("active", ["GUINoCodeDiagram", "BPMN", "StateMachineDiagram"])
    def test_a_create_starts_with_the_class_diagram_whatever_tab_is_open(self, active):
        """A GUI tab left from an earlier web-app flow must not receive a new system."""
        request = _make_request("create a model about a library", active)
        assert default_diagram_type(request, "complete_system") == "ClassDiagram"

    @pytest.mark.parametrize("mode", ["modify_model", "single_element", None])
    @pytest.mark.parametrize("active", ["StateMachineDiagram", "GUINoCodeDiagram", "BPMN"])
    def test_anything_else_stays_on_the_open_tab(self, active, mode):
        request = _make_request("rename user to customer", active)
        assert default_diagram_type(request, mode) == active

    def test_an_unsupported_open_tab_falls_back_to_the_project(self):
        request = _without_active_tab(project_snapshot={"diagrams": {
            "BPMN": [{"id": "b1", "model": {"elements": {"t1": {"type": "BPMNTask"}}}}],
        }})
        request.context.active_diagram_type = "NotADiagram"
        assert default_diagram_type(request, "modify_model") == "BPMN"

    def test_the_project_fallback_follows_the_priority_order(self):
        request = _without_active_tab(project_snapshot={"diagrams": {
            "BPMN": [{"id": "b1", "model": {"elements": {"t1": {}}}}],
            "StateMachineDiagram": [{"id": "s1", "model": {"elements": {"s1": {}}}}],
        }})
        assert default_diagram_type(request, "modify_model") == "StateMachineDiagram"

    def test_a_tab_list_without_a_model_is_skipped(self):
        request = _without_active_tab(project_snapshot={"diagrams": {
            "ClassDiagram": [{"id": "c1", "model": {}}],
            "AgentDiagram": [{"id": "a1", "model": {"elements": {"a": {}}}}],
        }})
        assert default_diagram_type(request, "modify_model") == "AgentDiagram"

    def test_without_a_project_the_request_type_is_used(self):
        request = _without_active_tab(diagram_type="UserDiagram")
        assert default_diagram_type(request, "modify_model") == "UserDiagram"

    def test_then_the_first_diagram_summary(self):
        request = _without_active_tab(
            diagram_type="NotADiagram",
            diagram_summaries=[{"diagramType": "Bogus"}, {"diagramType": "ObjectDiagram"}],
        )
        assert default_diagram_type(request, "modify_model") == "ObjectDiagram"

    def test_with_nothing_to_go_on_it_is_the_class_diagram(self):
        request = _without_active_tab(diagram_type="NotADiagram")
        assert default_diagram_type(request, "modify_model") == "ClassDiagram"

    def test_the_message_is_not_read(self):
        """Diagram names in the wording are the classifier's job, not this fallback's."""
        request = _make_request("create a BPMN process and a state machine", "ObjectDiagram")
        assert default_diagram_type(request, "modify_model") == "ObjectDiagram"
        assert default_diagram_type(request, "complete_system") == "ClassDiagram"


# ---------------------------------------------------------------------------
# resolve_diagram_id
# ---------------------------------------------------------------------------

class TestResolveDiagramId:
    def test_active_diagram_id(self):
        request = AssistantRequest(
            context=WorkspaceContext(
                active_diagram_type="ClassDiagram",
                active_diagram_id="diag-123",
            ),
        )
        assert resolve_diagram_id(request, "ClassDiagram") == "diag-123"

    def test_from_snapshot(self):
        request = _make_request(
            "",
            project_snapshot={
                "diagrams": {
                    "ObjectDiagram": {"id": "od-456", "title": "Objects"},
                }
            },
        )
        assert resolve_diagram_id(request, "ObjectDiagram") == "od-456"

    def test_multi_tab_uses_the_active_index(self):
        request = _make_request("", project_snapshot={"diagrams": {
            "BPMN": [{"id": "b0"}, {"id": "b1"}],
        }})
        request.context.current_diagram_indices = {"BPMN": 1}
        assert resolve_diagram_id(request, "BPMN") == "b1"

    def test_multi_tab_with_an_out_of_range_index_uses_the_first_tab(self):
        request = _make_request("", project_snapshot={"diagrams": {
            "BPMN": [{"id": "b0"}, {"id": "b1"}],
        }})
        request.context.current_diagram_indices = {"BPMN": 5}
        assert resolve_diagram_id(request, "BPMN") == "b0"

    def test_missing(self):
        request = _make_request("")
        assert resolve_diagram_id(request, "ObjectDiagram") is None
