"""The design-reasoning pass must plan against the real class diagram.

It was told to "identify the 2-4 core entities" and invent their fields even
when a class diagram existed, so the plan drifted from the classes the
widgets bind to and never mentioned the class methods.
"""

from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler
from schemas import AuthoredSystemGUISpec

TASK_METADATA = [{
    "id": "cls-task",
    "name": "Task",
    "attributes": [{"id": "a-hours", "name": "estimate_hours", "type": "float",
                    "isNumeric": True, "isString": False}],
    "methods": [{"id": "m-complete", "name": "complete", "isInstanceMethod": True, "params": []}],
}]


def _reasoning_prompt(class_metadata):
    captured = {}
    handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)

    def _stub(**kw):
        captured.update(kw)
        return AuthoredSystemGUISpec(pages=[{"name": "Home", "sections": [
            {"html": "<section class='s'><h2>H</h2></section>"}]}])

    handler.predict_two_pass_structured = _stub
    handler.generate_complete_system("team task tracker", class_metadata=class_metadata)
    return captured["reasoning_prompt"]


def test_reasoning_pass_sees_the_class_diagram():
    prompt = _reasoning_prompt(TASK_METADATA)
    assert "Task" in prompt and "complete" in prompt and "estimate_hours" in prompt
    assert "Identify the 2-4 core entities" not in prompt


def test_reasoning_pass_without_class_diagram_still_plans_entities():
    assert "Identify the 2-4 core entities" in _reasoning_prompt(None)


FULL_REQUEST = ("team task tracker\n\nWorkspace context:\nTarget diagram type: GUINoCodeDiagram\n"
                "Current class diagram:\n- Classes (1): Task | attributes: estimate_hours: float")
SLIM_REQUEST = "team task tracker\n\nWorkspace context:\nTarget diagram type: GUINoCodeDiagram"


def _passes(class_metadata, **kwargs):
    captured = {}
    handler = GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)

    def _stub(**kw):
        captured.update(kw)
        return AuthoredSystemGUISpec(pages=[{"name": "Home", "sections": [
            {"html": "<section class='s'><h2>H</h2></section>"}]}])

    handler.predict_two_pass_structured = _stub
    handler.generate_complete_system(FULL_REQUEST, class_metadata=class_metadata, **kwargs)
    return captured["reasoning_prompt"], captured["user_request"]


def test_reasoning_pass_reads_the_class_model_once():
    """The class model is in the reasoning prompt's data-model step: the workspace summary would repeat it."""
    reasoning, structured = _passes(TASK_METADATA, reasoning_request=SLIM_REQUEST)
    assert "Current class diagram:" not in reasoning
    assert "estimate_hours" in reasoning and "team task tracker" in reasoning
    assert structured == FULL_REQUEST  # the structured pass still gets the whole workspace context


def test_without_class_metadata_the_reasoning_pass_keeps_the_workspace_summary():
    reasoning, _ = _passes(None, reasoning_request=SLIM_REQUEST)
    assert "Current class diagram:" in reasoning
