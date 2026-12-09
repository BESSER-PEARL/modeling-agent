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


def _class_tab_request(class_count):
    model = {
        "elements": {
            f"c{i}": {"id": f"c{i}", "type": "Class", "name": f"Class{i}", "attributes": [], "methods": []}
            for i in range(class_count)
        },
        "relationships": {},
    }
    request = AssistantRequest(
        diagram_type="ClassDiagram",
        current_model=model,
        context=WorkspaceContext(
            active_diagram_type="ClassDiagram",
            active_model=model,
            project_snapshot={"diagrams": {"ClassDiagram": [{"id": "cd-1", "model": model}]}},
        ),
    )
    return request, model


def test_a_modify_prompt_carries_the_model_summary_once():
    """Every edit sent the class diagram summary twice: once in the workspace block
    and again from the handler, which summarises the model it modifies."""
    from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler

    request, model = _class_tab_request(15)
    block = build_workspace_context_block(request, "ClassDiagram", True)
    _, _, user_prompt = ClassDiagramHandler(None)._prepare_modification(f"add an Invoice class\n\n{block}", model)

    assert user_prompt.count("Current class diagram:") == 1


def test_a_create_prompt_still_shows_the_open_model():
    request, _ = _class_tab_request(3)

    assert "Current class diagram:" in build_workspace_context_block(request, "ClassDiagram")


def test_the_reference_class_diagram_is_not_repeated_when_it_is_the_open_one():
    """From the class tab, a GUI, state machine or object request printed the same
    class diagram twice: as the open model and as the reference."""
    request, _ = _class_tab_request(3)

    block = build_workspace_context_block(request, "GUINoCodeDiagram")

    assert block.count("Current class diagram:") == 1
    assert "Use the class diagram above as reference" in block


def test_a_listed_diagram_names_its_type_once():
    block = build_workspace_context_block(_request({
        "StateMachineDiagram": {"elements": _elements("State", 3), "relationships": {}},
    }), "ClassDiagram")

    listed = _other_diagrams(block)
    assert "- StateMachineDiagram: " in listed
    assert "StateMachineDiagram: StateMachineDiagram:" not in listed


def test_without_model_summaries_the_block_keeps_only_the_target_and_the_diagram_list():
    """For the GUI reasoning pass, which reads the class model from its own section."""
    request, _ = _class_tab_request(3)

    block = build_workspace_context_block(request, "GUINoCodeDiagram", include_model_summaries=False)

    assert "Target diagram type: GUINoCodeDiagram" in block
    assert "Current class diagram:" not in block and "Reference ClassDiagram" not in block
    assert "Other diagrams in project:" in block
