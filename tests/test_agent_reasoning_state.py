"""Reasoning states in an AgentDiagram from the v4 editor.

The editor folded the v3 ``AgentReasoningState`` element into an ``AgentState``
node with ``data.stateType == "reasoning"``. The agent reads the v3 shape, so
``protocol/v4_to_v3.py`` maps the node back to ``AgentReasoningState``.
``fixtures/editor_v4/agent_reasoning.v4.json`` is what the editor's own
``migrateAgentDiagramV3ToV4`` writes for a regular state and a reasoning one.
"""

import copy
import json
from pathlib import Path

from diagram_handlers.types.agent_diagram_handler import AgentDiagramHandler
from protocol.v4_to_v3 import convert_v4_model_to_v3
from utilities.model_context import (
    compact_model_summary,
    detailed_model_summary,
    is_diagram_nontrivial,
)

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "editor_v4" / "agent_reasoning.v4.json"


def _v4():
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def _v3():
    return convert_v4_model_to_v3(_v4(), "AgentDiagram")


def test_a_reasoning_node_becomes_the_v3_reasoning_state_with_its_fields():
    els = _v3()["elements"]
    think = els["think"]
    assert think["type"] == "AgentReasoningState"
    assert think["name"] == "Investigate"
    assert think["llm_name"] == "gpt-main"
    assert think["max_steps"] == 5
    assert think["enable_task_planning"] is False
    assert think["stream_steps"] is True
    assert think["system_prompt"] == "Be careful."
    assert think["fallback_message"] == "Sorry, try later."
    assert think["bodies"] == [] and think["fallbackBodies"] == []


def test_a_regular_state_stays_an_agent_state_with_its_reply():
    els = _v3()["elements"]
    assert els["greet"]["type"] == "AgentState"
    assert els["g1"]["type"] == "AgentStateBody" and els["g1"]["owner"] == "greet"


def test_the_editor_defaults_fill_the_fields_a_saved_node_leaves_out():
    model = _v4()
    model["nodes"][2]["data"] = {"name": "Investigate", "stateType": "reasoning"}
    think = convert_v4_model_to_v3(model, "AgentDiagram")["elements"]["think"]
    assert (think["llm_name"], think["max_steps"]) == ("", 8)
    assert think["enable_task_planning"] is True and think["stream_steps"] is True
    assert think["system_prompt"] == "" and think["fallback_message"] == ""


def test_a_reasoning_state_keeps_the_hidden_rows_out_of_the_agents_view():
    model = _v4()
    model["nodes"][2]["data"]["bodies"] = [{"id": "stale", "name": "kept by the editor"}]
    v3 = convert_v4_model_to_v3(model, "AgentDiagram")
    assert "stale" not in v3["elements"]
    assert v3["elements"]["think"]["bodies"] == []


def test_the_summary_lists_the_reasoning_state_and_its_settings():
    summary = detailed_model_summary(_v3(), "AgentDiagram")
    assert "States (2): Greeting, Investigate" in summary
    assert "Greeting | replies: Hello there" in summary
    line = next(ln for ln in summary.splitlines() if "Investigate |" in ln)
    for part in ("reasoning state", "llm: gpt-main", "max steps: 5", "task planning: off",
                 "streams steps: on", "system prompt: Be careful.", "fallback message: Sorry, try later."):
        assert part in line
    assert "Greeting -> Investigate (auto)" in summary


def test_a_diagram_of_only_a_reasoning_state_is_not_empty():
    model = _v4()
    model["nodes"] = [model["nodes"][2]]
    model["edges"] = []
    v3 = convert_v4_model_to_v3(model, "AgentDiagram")
    assert is_diagram_nontrivial(v3, "AgentDiagram")
    assert "1" in compact_model_summary(v3, "AgentDiagram")


def _validate(mods):
    return AgentDiagramHandler(None)._validate_modifications(copy.deepcopy(mods), _v3())


def test_renaming_removing_and_wiring_a_reasoning_state_pass_validation():
    mods = [
        {"action": "modify_state", "target": {"stateName": "Investigate"}, "changes": {"name": "Research"}},
        {"action": "add_transition",
         "target": {"sourceStateName": "Investigate", "targetStateName": "Greeting"},
         "changes": {"predefined": {"predefinedType": "auto"}}},
        {"action": "remove_element", "target": {"stateName": "Investigate"}, "changes": {}},
    ]
    result = _validate(mods)
    assert sorted(m["action"] for m in result["kept"]) == sorted(m["action"] for m in mods)
    assert result["skipped"] == []


def test_a_reply_for_a_reasoning_state_is_refused_not_saved_where_it_is_never_shown():
    mods = [{"action": "add_state_body", "target": {"stateName": "Investigate"}, "changes": {"text": "Hi"}}]
    result = _validate(mods)
    assert result["kept"] == []
    assert [s["reason"] for s in result["skipped"]] == ["reasoning_state"]
    assert "reasoning state" in AgentDiagramHandler(None)._build_clarification_message(result["skipped"])


def test_a_reply_for_a_regular_state_still_passes():
    mods = [{"action": "add_state_body", "target": {"stateName": "Greeting"}, "changes": {"text": "Hi"}}]
    assert _validate(mods)["kept"] == mods
