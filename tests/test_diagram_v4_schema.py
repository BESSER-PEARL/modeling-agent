"""The agent's v4 (React Flow) diagram models against BESSER's diagram schema.

``schemas/diagram-v4.schema.json`` is vendored from BESSER (see
``schemas/diagram-v4.schema.SOURCE.txt``). The agent never emits v4 models:
its replies carry per-type specs that the editor turns into nodes and edges.
It reads them: ``protocol/v4_to_v3.py`` converts every v4 model of the
editor's ``projectSnapshot``. So the contract here is that the v4 models the
agent's tests feed that converter are valid v4, and that the converter's type
tables only name node and edge types the schema defines.
"""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from protocol import v4_to_v3
from tests import test_v4_to_v3

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "schemas" / "diagram-v4.schema.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)

# v4 type names the converter still accepts that the schema does not define:
# older editor builds wrote class / object members as child nodes and the OCL
# node in lower case, and the flowchart edge belongs to a diagram type the agent
# does not handle. Accepting more than the schema is fine; naming a type the
# schema spells differently is not.
LEGACY_NODE_TYPES = {"classAttribute", "classMethod", "objectAttribute", "objectMethod", "classoclconstraint"}
LEGACY_EDGE_TYPES = {"FlowChartFlowline"}


def _v4_models(value, label):
    if isinstance(value, dict):
        if "nodes" in value and "edges" in value and str(value.get("version", "")).startswith("4"):
            yield label, value
        for key, item in value.items():
            yield from _v4_models(item, f"{label}/{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _v4_models(item, f"{label}[{index}]")


def _all_models():
    models = []
    for name in sorted(vars(test_v4_to_v3)):
        value = getattr(test_v4_to_v3, name)
        if isinstance(value, dict | list):
            models += _v4_models(value, f"test_v4_to_v3.{name}")
    for path in sorted((ROOT / "tests" / "fixtures").rglob("*.json")):
        models += _v4_models(json.loads(path.read_text(encoding="utf-8")), str(path.relative_to(ROOT)))
    return models


MODELS = _all_models()


def _types(kind):
    """Every ``type`` constant of a node (or edge) definition in the schema."""
    found = set()
    for diagram in SCHEMA["oneOf"]:
        definition = SCHEMA["$defs"][diagram["$ref"].rsplit("/", 1)[1]]
        items = definition["properties"][kind]["items"]
        for ref in items.get("oneOf", [items]):
            member = SCHEMA["$defs"][ref["$ref"].rsplit("/", 1)[1]]
            spec = member["properties"]["type"]
            found |= {spec["const"]} if "const" in spec else set(spec.get("enum", ()))
    return found


def test_schema_is_the_vendored_one():
    assert SCHEMA["diagramSchemaVersion"] == "1.4.0"
    assert SCHEMA["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    assert "3d9eb4f5" in (ROOT / "schemas" / "diagram-v4.schema.SOURCE.txt").read_text(encoding="utf-8")


def test_the_fixtures_cover_the_agents_v4_diagram_types():
    covered = {model["type"] for _, model in MODELS}
    assert {"ClassDiagram", "AgentDiagram", "BPMNDiagram", "ComponentDiagram", "DeploymentDiagram"} <= covered


@pytest.mark.parametrize("label, model", MODELS, ids=[label for label, _ in MODELS])
def test_v4_fixture_matches_the_schema(label, model):
    errors = sorted(VALIDATOR.iter_errors(model), key=lambda e: list(e.absolute_path))
    assert not errors, "\n".join(
        f"{list(e.absolute_path)}: {jsonschema.exceptions.best_match([e]).message}" for e in errors[:5]
    )


def test_the_schema_rejects_a_broken_model():
    """A control: the schema is strict enough to catch a malformed model."""
    good = copy.deepcopy(test_v4_to_v3.V4_CLASS)
    assert VALIDATOR.is_valid(good)
    for mutate in (
        lambda m: m.pop("nodes"),
        lambda m: m.update(version="3.0.0"),
        lambda m: m["nodes"][0].update(type="notANodeType"),
        lambda m: m["nodes"][0].pop("position"),
    ):
        broken = copy.deepcopy(good)
        mutate(broken)
        assert not VALIDATOR.is_valid(broken)


def test_converter_node_types_are_schema_types():
    unknown = set(v4_to_v3._NODE_TYPE_V4_TO_V3) - _types("nodes") - LEGACY_NODE_TYPES
    assert not unknown, f"v4_to_v3 maps node types the v4 schema does not define: {sorted(unknown)}"


def test_converter_edge_types_are_schema_types():
    mapped = set(v4_to_v3._EDGE_TYPE_V4_TO_V3) | set(v4_to_v3._BPMN_EDGE_FLOW_TYPES)
    unknown = mapped - _types("edges") - LEGACY_EDGE_TYPES
    assert not unknown, f"v4_to_v3 maps edge types the v4 schema does not define: {sorted(unknown)}"


def test_every_schema_bpmn_edge_is_a_flow_the_converter_knows():
    bpmn = {t for t in _types("edges") if t.startswith("BPMN")}
    assert bpmn == set(v4_to_v3._BPMN_EDGE_FLOW_TYPES)


def test_an_options_reply_label_is_a_schema_field():
    """1.2.0: an agent state's ws_options row may carry ws_options_label (develop 8.2.0 sends it in specs)."""
    model = copy.deepcopy(test_v4_to_v3.TestAgentDiagram.MODEL)
    row = {"id": "r9", "name": "", "replyType": "ws_options", "ws_options": "Yes\nNo", "ws_options_label": "Pick one"}
    model["nodes"][0]["data"]["bodies"].append(row)
    errors = sorted(VALIDATOR.iter_errors(model), key=lambda e: list(e.absolute_path))
    assert not errors, errors[0].message
    row["ws_options_label"] = 3
    assert not VALIDATOR.is_valid(model)


def test_a_collaboration_direction_is_a_schema_field():
    """1.3.0: a ComponentDependency carries collaborationDirection (develop's component profile writes it);
    the v4 team model test_v4_develop_refresh converts validates, and null is refused."""
    from tests import test_v4_develop_refresh

    model = test_v4_develop_refresh._team_v4()
    errors = sorted(VALIDATOR.iter_errors(model), key=lambda e: list(e.absolute_path))
    assert not errors, errors[0].message
    model["edges"][0]["data"]["collaborationDirection"] = None
    assert not VALIDATOR.is_valid(model)


def test_locked_is_a_schema_field_the_converter_ignores():
    """1.4.0: the editor's ``locked`` on the model, a node and an edge (editor state)."""
    model = copy.deepcopy(test_v4_to_v3.TestAgentDiagram.MODEL)
    plain = v4_to_v3.convert_v4_model_to_v3(copy.deepcopy(model))
    model["locked"] = True
    model["nodes"][0]["locked"] = True
    if model.get("edges"):
        model["edges"][0]["locked"] = False
    errors = sorted(VALIDATOR.iter_errors(model), key=lambda e: list(e.absolute_path))
    assert not errors, errors[0].message
    converted = v4_to_v3.convert_v4_model_to_v3(copy.deepcopy(model))
    # The envelope's extra keys are carried over as they are; elements and relationships are unchanged.
    assert converted.pop("locked") is True
    assert converted == plain
    model["nodes"][0]["locked"] = "yes"
    assert not VALIDATOR.is_valid(model)


def test_a_reasoning_state_fixture_is_typed_by_the_schema():
    """The editor's reasoning state (an AgentState with ``stateType: "reasoning"``) and its settings are
    typed fields of the schema, not extras: a wrong type is refused."""
    model = json.loads((ROOT / "tests" / "fixtures" / "editor_v4" / "agent_reasoning.v4.json").read_text(encoding="utf-8"))
    node = next(n for n in model["nodes"] if (n.get("data") or {}).get("stateType") == "reasoning")
    assert VALIDATOR.is_valid(model)
    node["data"]["max_steps"] = "many"
    assert not VALIDATOR.is_valid(model)
