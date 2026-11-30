"""The chips offered after a planned generation."""
from unittest.mock import MagicMock, patch

import pytest

import execution.planning as planning
from conversation.suggestions import get_suggested_actions
from protocol.actions import Action

from tests.conftest import FakeSession


@pytest.mark.parametrize("generator,label,prompt", [
    ("qiskit", "Add more gates", "add more quantum gates"),
    ("agent", "Add more intents", "add a new intent"),
])
def test_a_chip_that_edits_the_model_is_not_labelled_as_a_generation(generator, label, prompt):
    """After a Qiskit export, 'Generate another format' added quantum gates to
    the circuit instead of generating anything."""
    actions = get_suggested_actions("", "generation", generator_type=generator)
    assert actions[0] == {"label": label, "prompt": prompt}


def _planned_generation_reply(generation_payload):
    plan = [{"type": "generation", "generatorType": "sql", "config": {}}]
    sent = MagicMock()
    with patch.object(planning, "plan_assistant_operations", return_value=plan), \
         patch.object(planning, "reply_payload", sent), \
         patch.object(planning, "reply_message"), \
         patch.object(planning, "handle_generation_request", MagicMock(return_value=generation_payload)), \
         patch.object(planning, "_report_progress"):
        planning.execute_planned_operations(
            FakeSession(), MagicMock(), "complete_system", "create_complete_system_intent",
        )
    [(_session, payload), _kwargs] = sent.call_args
    return payload


@pytest.mark.parametrize("payload", [
    {"action": Action.ASSISTANT_MESSAGE, "message": "Which SQL dialect should I use?"},
    {"action": Action.ASSISTANT_MESSAGE, "message": "Generation failed.", "error": True},
    {"action": Action.AGENT_ERROR, "code": "generation_handler_error", "message": "Failed."},
])
def test_a_question_or_an_error_gets_no_post_generation_chips(payload):
    """When 'design X and generate sql' stopped to ask for the dialect, or the
    generation failed, the reply still offered 'Generate another format'."""
    assert "suggestedActions" not in _planned_generation_reply(dict(payload))


@pytest.mark.parametrize("action", [Action.TRIGGER_GENERATOR, Action.TRIGGER_SMART_GENERATOR])
def test_a_generation_gets_the_post_generation_chips(action):
    reply = _planned_generation_reply({"action": action, "generatorType": "sql"})
    assert reply["suggestedActions"] == get_suggested_actions("", "generation", generator_type="sql")
