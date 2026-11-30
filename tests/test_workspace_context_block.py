"""The workspace block every modeling prompt carries."""

from protocol.types import AssistantRequest, WorkspaceContext
from utilities.workspace_context import build_workspace_context_block


def _elements(kind, count):
    return {f"{kind}-{i}": {"id": f"{kind}-{i}", "type": kind, "name": f"{kind}{i}"} for i in range(count)}


def _request(diagrams):
    return AssistantRequest(
        context=WorkspaceContext(
            active_diagram_type="ClassDiagram",
            project_snapshot={"diagrams": {dt: [{"id": dt, "model": m}] for dt, m in diagrams.items()}},
        ),
    )


def _other_diagrams(block):
    return block.split("Other diagrams in project:", 1)[1] if "Other diagrams in project:" in block else ""


def test_diagrams_with_ten_or_twenty_elements_are_listed():
    """An agent diagram of 10 states and a BPMN process of 20 tasks were left out as
    empty, because '10 element(s)' contains '0 element'."""
    block = build_workspace_context_block(_request({
        "AgentDiagram": {"elements": _elements("AgentState", 10), "relationships": {}},
        "BPMN": {"elements": _elements("BPMNTask", 20), "relationships": {}},
    }), "ClassDiagram")

    listed = _other_diagrams(block)
    assert "AgentDiagram: 10 element(s)" in listed
    assert "BPMN: 20 element(s)" in listed


def test_empty_diagrams_are_not_listed():
    """An empty GUI ('0 page(s)') was listed as if it held screens."""
    block = build_workspace_context_block(_request({
        "GUINoCodeDiagram": {"pages": []},
        "BPMN": {"elements": {}, "relationships": {}},
        "ClassDiagram": {"elements": {}, "relationships": {}},
    }), "ClassDiagram")

    assert _other_diagrams(block) == ""
