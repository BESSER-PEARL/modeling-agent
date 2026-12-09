"""A class edit sees every class and every member of the model it edits.

The edit call's model summary stopped at 20 classes and 10 attributes (and 10
methods) per class: class 21 and up showed only as "(+N more)" and attribute 11
and up not at all, so the model could not edit, or avoid duplicating, what it
could not see. The edit path now lists them all; the other summaries (describe,
the workspace block, cross-diagram references) keep their caps.
"""

from common.errors import LLMPredictionError
from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
from utilities.model_context import detailed_model_summary


def large_class_model(classes: int = 25, attrs: int = 12, methods: int = 12) -> dict:
    elements = {}
    for c in range(1, classes + 1):
        cid = f"c{c}"
        elements[cid] = {"id": cid, "type": "Class", "name": f"Entity{c}"}
        for a in range(1, attrs + 1):
            aid = f"{cid}a{a}"
            elements[aid] = {"id": aid, "type": "ClassAttribute", "owner": cid,
                             "name": f"field{a}", "attributeType": "str"}
        for m in range(1, methods + 1):
            mid = f"{cid}m{m}"
            elements[mid] = {"id": mid, "type": "ClassMethod", "owner": cid, "name": f"op{m}()"}
    return {"type": "ClassDiagram", "elements": elements, "relationships": {}}


def _edit_prompt(monkeypatch, model) -> str:
    handler = ClassDiagramHandler(None)
    captured = {}

    def structured(prompt, *args, **kwargs):
        captured["prompt"] = prompt
        raise LLMPredictionError("stop here: the test reads the prompt")

    monkeypatch.setattr(handler, "predict_structured", structured)
    handler.generate_modification("rename field12 of Entity25 to code", model)
    return captured["prompt"]


def test_the_edit_prompt_lists_class_25_with_its_twelfth_attribute_and_method(monkeypatch):
    prompt = _edit_prompt(monkeypatch, large_class_model())

    assert "- Entity25 | attributes: " in prompt
    entity25 = next(line for line in prompt.splitlines() if line.lstrip("- ").startswith("Entity25 |"))
    assert "field12: str" in entity25
    assert "op12" in entity25
    assert "more)" not in prompt


def test_other_summaries_keep_their_caps():
    summary = detailed_model_summary(large_class_model(), "ClassDiagram")

    assert "(+5 more)" in summary
    assert "Entity25 |" not in summary
