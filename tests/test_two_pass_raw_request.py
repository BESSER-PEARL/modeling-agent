"""GUI and BPMN judge the two-pass fast path on the user's own words.

The length check reads ``raw_request or user_request``. The GUI and BPMN
handlers passed no ``raw_request``, so it read the enriched request (history +
workspace block, almost always 250+ characters): every GUI and BPMN create
paid the reasoning pass (prod, Nov 2026: 4 of 4 GUI creates, 14.5 to 49.9 s
each). BPMN also built its reasoning prompt from the enriched request, so the
context went to both passes.
"""

import pytest

from common.errors import LLMPredictionError
from diagram_handlers.types.bpmn_diagram_handler import BPMNDiagramHandler
from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler

PNG = "data:image/png;base64,iVBORw0KGgo="
CONTEXT_MARKER = "Workspace context:"
ENRICHED_PADDING = (
    "\n\nConversation so far:\n" + "user: earlier message about the project\n" * 12
    + f"\n{CONTEXT_MARKER}\nTarget diagram type: X\nOther diagrams in project:\n- ClassDiagram: 6 classes"
)
SHORT = "a todo list app"
LONG = "An order process: " + "the clerk checks the order, then the warehouse packs it and ships it. " * 5


def _record_calls(monkeypatch, handler):
    calls = {"reasoning": [], "structured": 0}

    def reasoning(prompt, *args, **kwargs):
        calls["reasoning"].append(prompt)
        return "analysis"

    def structured(*args, **kwargs):
        calls["structured"] += 1
        raise LLMPredictionError("stop here: the test only counts the calls")

    monkeypatch.setattr(handler, "predict_with_retry", reasoning)
    monkeypatch.setattr(handler, "predict_structured", structured)
    return calls


@pytest.mark.parametrize("handler_cls", [GUINoCodeDiagramHandler, BPMNDiagramHandler])
def test_a_short_request_skips_the_reasoning_pass(monkeypatch, handler_cls):
    handler = handler_cls(None)
    calls = _record_calls(monkeypatch, handler)

    handler.generate_complete_system(SHORT + ENRICHED_PADDING, raw_request=SHORT)

    assert calls["reasoning"] == []
    assert calls["structured"] == 1


@pytest.mark.parametrize("handler_cls", [GUINoCodeDiagramHandler, BPMNDiagramHandler])
def test_a_long_request_keeps_the_reasoning_pass(monkeypatch, handler_cls):
    handler = handler_cls(None)
    calls = _record_calls(monkeypatch, handler)

    handler.generate_complete_system(LONG + ENRICHED_PADDING, raw_request=LONG)

    assert len(calls["reasoning"]) == 1
    assert calls["structured"] == 1


def test_bpmn_reasoning_pass_reads_the_users_words_not_the_context(monkeypatch):
    handler = BPMNDiagramHandler(None)
    calls = _record_calls(monkeypatch, handler)

    handler.generate_complete_system(LONG + ENRICHED_PADDING, raw_request=LONG)

    assert "the warehouse packs it" in calls["reasoning"][0]
    assert CONTEXT_MARKER not in calls["reasoning"][0]


def test_a_short_gui_request_with_a_mockup_keeps_the_reasoning_pass(monkeypatch):
    # The mockup's reasoning addendum is how the screens get read: keep it.
    handler = GUINoCodeDiagramHandler(None)
    calls = _record_calls(monkeypatch, handler)

    handler.generate_complete_system("Build this page" + ENRICHED_PADDING, raw_request="Build this page", images=[PNG])

    assert len(calls["reasoning"]) == 1
    assert "mockups of the screens to build" in calls["reasoning"][0]
