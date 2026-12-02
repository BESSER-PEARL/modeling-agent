"""A modification that crashes after the LLM call must leave the diagram alone."""

import pytest

from diagram_handlers.types.object_diagram_handler import ObjectDiagramHandler
from diagram_handlers.types.state_machine_handler import StateMachineHandler
from diagram_handlers.types.user_profile_handler import UserProfileDiagramHandler
from protocol.actions import Action


def _invalid_batch(*args, **kwargs):
    raise ValueError("All 0 modification entries were invalid")


@pytest.mark.parametrize("handler_cls", [StateMachineHandler, ObjectDiagramHandler, UserProfileDiagramHandler])
def test_crashed_modification_sends_no_edit(handler_cls, monkeypatch):
    """A batch that failed validation sent a modify_model renaming an element
    called 'Unknown' (a real 'Unknown' state got renamed) while the chat said
    nothing was applied, and editor auto-fix counted it as a fix."""
    monkeypatch.setattr(handler_cls, "predict_structured", _invalid_batch)

    reply = handler_cls(None).generate_modification("rename the error state", current_model=None)

    assert reply["action"] == Action.ASSISTANT_MESSAGE
    assert "modification" not in reply
    assert reply["errorCode"] == "generation_error"
