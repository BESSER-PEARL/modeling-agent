"""State machine post-generation repair."""

from diagram_handlers.types.state_machine_handler import StateMachineHandler
from schemas import SystemStateMachineSpec


def _spec():
    return {
        "systemName": "Player",
        "states": [
            {"stateName": "Initial", "stateType": "initial"},
            {"stateName": "Idle", "stateType": "regular"},
            {"stateName": "Running", "stateType": "regular"},
            {"stateName": "Paused", "stateType": "regular"},
            {"stateName": "Final", "stateType": "final"},
        ],
        "transitions": [
            {"source": "Initial", "target": "Idle", "trigger": "start"},
            {"source": "Idle", "target": "Running", "trigger": "play"},
            {"source": "Running", "target": "Final", "trigger": "stop"},
        ],
    }


def test_orphan_state_does_not_get_a_second_initial_transition(monkeypatch):
    """An orphaned 'Paused' state was wired as Initial -> Paused with no trigger,
    next to Initial -> Idle, so the machine started in two states at once."""
    parsed = SystemStateMachineSpec.model_validate(_spec())
    monkeypatch.setattr(StateMachineHandler, "predict_two_pass_structured", lambda self, **k: parsed)

    reply = StateMachineHandler(None).generate_complete_system("a media player")

    transitions = reply["systemSpec"]["transitions"]
    assert [t["target"] for t in transitions if t["source"] == "Initial"] == ["Idle"]
    assert not [t for t in transitions if "Paused" in (t["source"], t["target"])]
    assert "**Paused**" in reply["message"] and "isn't connected" in reply["message"]
