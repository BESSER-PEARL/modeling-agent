"""Shared contract between the agent's structured output and the editor.

``tests/fixtures/contract/editor_tokens.json`` is a copy of the editor-side
vocabulary (the BPMN agentic types, ``agenticTokens.ts``, the governance
policies) and of the field names the assistant converters read.
``tests/editor_tokens_sync.py`` regenerates it, and the first test below checks
it against the editor in ``EDITOR_CHECKOUT``. The spec / modification fixtures are
payloads the editor accepts; the agent's schemas must accept them and must
offer exactly the editor's literals — no more, no fewer.
"""

import copy
import json
import os
from pathlib import Path

import pytest

from diagram_handlers.types.bpmn_diagram_handler import BPMNDiagramHandler
from diagram_handlers.types.component_diagram_handler import _fit_dependencies
from schemas import (
    BPMNModificationResponse,
    ComponentModificationResponse,
    DeploymentModificationResponse,
    SystemBPMNSpec,
    SystemComponentSpec,
    SystemDeploymentSpec,
)

_CONTRACT = Path(__file__).resolve().parent / "fixtures" / "contract"


def _load(name):
    return json.loads((_CONTRACT / f"{name}.json").read_text(encoding="utf-8"))


TOKENS = _load("editor_tokens")


def test_the_token_fixture_is_what_the_editor_says():
    root = os.environ.get("EDITOR_CHECKOUT")
    if not root or not (Path(root) / "packages").is_dir():
        pytest.skip("no editor checkout (set EDITOR_CHECKOUT)")
    from tests.editor_tokens_sync import extract

    fresh = extract(root)
    fresh.pop("_source")
    assert fresh == {k: v for k, v in TOKENS.items() if k != "_source"}, \
        "editor_tokens.json drifted from the editor: run python tests/editor_tokens_sync.py <editor checkout>"


def test_the_sentence_for_files_alone_is_known_in_every_language():
    """A sentence missing here would be read as the user's own words."""
    root = Path(os.environ.get("EDITOR_CHECKOUT") or "")
    files = sorted((root / "packages" / "i18n").glob("*/webapp.json")) if os.environ.get("EDITOR_CHECKOUT") else []
    if not files:
        pytest.skip("no editor checkout (set EDITOR_CHECKOUT)")
    from protocol.adapters import _FILES_ONLY_SENTENCES

    sentences = {json.loads(f.read_text(encoding="utf-8"))["assistant"]["convertFileToDiagram"] for f in files}
    assert {s.casefold() for s in sentences} == _FILES_ONLY_SENTENCES


def _defs(model):
    schema = model.model_json_schema()
    return schema, schema.get("$defs", {})


def _props(schema_or_def):
    return schema_or_def["properties"]


def _enum(prop):
    """All literal values a (possibly Optional) property allows."""
    if "enum" in prop:
        return list(prop["enum"])
    if "const" in prop:
        return [prop["const"]]
    values = []
    for option in prop.get("anyOf", []):
        values.extend(_enum(option))
    return values


# ---------------------------------------------------------------------------
# Fixtures validate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("fixture", "model"), [
    ("agentic_bpmn_spec", SystemBPMNSpec),
    ("component_spec", SystemComponentSpec),
    ("deployment_spec", SystemDeploymentSpec),
    ("bpmn_modifications", BPMNModificationResponse),
    ("component_modifications", ComponentModificationResponse),
    ("deployment_modifications", DeploymentModificationResponse),
])
def test_contract_fixture_validates(fixture, model):
    payload = _load(fixture)
    parsed = model.model_validate(payload).model_dump()
    # Nothing the editor relies on is silently dropped or coerced.
    for key, value in payload.items():
        if isinstance(value, list):
            assert len(parsed[key]) == len(value), key


def test_agentic_bpmn_fixture_survives_the_handler_repair_pass():
    spec = SystemBPMNSpec.model_validate(_load("agentic_bpmn_spec")).model_dump()
    handler = BPMNDiagramHandler(None)
    refined = handler._validate_and_refine(copy.deepcopy(spec))
    handler._sanitize_agentic_refs(refined, {})
    lanes = refined["pools"][0]["lanes"]
    assert [(lane["role"], lane["multiplicity"]) for lane in lanes] == [
        ("solution", 1), ("solution", 3), ("supervision", 1),
    ]
    nodes = {node["id"]: node for node in refined["nodes"]}
    assert nodes["draft"]["reflectionReviewerLaneId"] == "supervisor"
    assert nodes["merge"]["governancePolicy"] == "MajorityPolicy"
    # The production (v3) editor reads only governanceDsl: the generated document.
    assert nodes["merge"]["governanceDsl"].splitlines()[2] == "Scopes:"
    assert "MajorityPolicy MergeDecision_mergePolicy {" in nodes["merge"]["governanceDsl"]
    assert not nodes["fan_out"].get("governanceDsl")
    assert nodes["review"]["owner"] == "reviewers"


def test_component_fixture_survives_the_handler_profile_check():
    spec = SystemComponentSpec.model_validate(_load("component_spec")).model_dump()
    before = copy.deepcopy(spec)
    assert _fit_dependencies(spec) == []
    assert spec == before


# ---------------------------------------------------------------------------
# Literals and field names match the editor
# ---------------------------------------------------------------------------

class TestBPMNContract:
    bpmn = TOKENS["bpmn"]

    def test_lane_vocabulary(self):
        _schema, defs = _defs(SystemBPMNSpec)
        lane = _props(defs["BPMNLaneSpec"])
        assert set(lane) == set(self.bpmn["laneFields"])
        assert _enum(lane["role"]) == self.bpmn["BPMNAgentProfile"]
        assert {"type": "integer", "minimum": 1} in lane["multiplicity"]["anyOf"]

    def test_node_vocabulary(self):
        _schema, defs = _defs(SystemBPMNSpec)
        node = _props(defs["BPMNNodeSpec"])
        assert set(self.bpmn["taskFields"]) | set(self.bpmn["gatewayFields"]) <= set(node)
        assert _enum(node["reflectionMode"]) == self.bpmn["BPMNReflectionMode"]
        assert _enum(node["gatewayRole"]) == self.bpmn["BPMNGatewayRole"]
        assert _enum(node["taskType"]) == self.bpmn["BPMNTaskType"]
        assert set(_enum(node["gatewayType"])) == set(self.bpmn["BPMNGatewayType"])
        # The agent names a policy; the editor writes the Governance DSL from it.
        assert _enum(node["governancePolicy"]) == self.bpmn["GovPolicyType"]
        assert "governanceDsl" not in node

    def test_pool_and_flow_fields(self):
        _schema, defs = _defs(SystemBPMNSpec)
        assert set(_props(defs["BPMNPoolSpec"])) == set(self.bpmn["poolFields"])
        assert set(_props(defs["BPMNFlowSpec"])) == set(self.bpmn["flowFields"])

    def test_data_object_fields(self):
        _schema, defs = _defs(SystemBPMNSpec)
        assert set(_props(defs["BPMNDataObjectSpec"])) == set(self.bpmn["dataObjectFields"])
        association = _props(defs["BPMNDataAssociationSpec"])
        assert set(association) == set(self.bpmn["dataAssociationFields"])
        assert _enum(association["direction"]) == self.bpmn["dataAssociationDirections"]

    def test_modification_vocabulary(self):
        _schema, defs = _defs(BPMNModificationResponse)
        changes = _props(defs["BPMNModificationChanges"])
        assert _enum(changes["role"]) == self.bpmn["BPMNAgentProfile"]
        assert _enum(changes["reflectionMode"]) == self.bpmn["BPMNReflectionMode"]
        assert _enum(changes["gatewayRole"]) == self.bpmn["BPMNGatewayRole"]
        assert set(self.bpmn["taskFields"]) | set(self.bpmn["gatewayFields"]) <= set(changes)
        assert _enum(changes["governancePolicy"]) == self.bpmn["GovPolicyType"]
        assert "governanceDsl" not in changes


class TestComponentContract:
    component = TOKENS["component"]

    def test_spec_shape(self):
        schema, defs = _defs(SystemComponentSpec)
        assert set(_props(schema)) == set(self.component["specKeys"])
        assert set(_props(defs["ComponentSpec"])) == set(self.component["componentFields"])
        assert set(_props(defs["ComponentDependencySpec"])) == set(self.component["dependencyFields"])

    def test_stereotypes_are_the_agentic_tokens(self):
        _schema, defs = _defs(SystemComponentSpec)
        expected = self.component["AGENT_CATEGORY_TOKENS"] + self.component["CAPABILITY_TOKENS"]
        assert set(_enum(_props(defs["ComponentSpec"])["stereotype"])) == set(expected)
        dependency = _props(defs["ComponentDependencySpec"])
        assert _enum(dependency["stereotype"]) == self.component["AGENTIC_EDGE_KIND_TOKENS"]
        assert _enum(dependency["collaborationDirection"]) == self.component["CollaborationDirection"]

    def test_modification_literals(self):
        _schema, defs = _defs(ComponentModificationResponse)
        changes = _props(defs["ComponentModificationChanges"])
        expected = self.component["AGENT_CATEGORY_TOKENS"] + self.component["CAPABILITY_TOKENS"] + ["subsystem"]
        assert set(_enum(changes["stereotype"])) == set(expected)
        assert _enum(changes["dependencyStereotype"]) == self.component["AGENTIC_EDGE_KIND_TOKENS"]
        assert _enum(changes["collaborationDirection"]) == self.component["CollaborationDirection"]


class TestDeploymentContract:
    deployment = TOKENS["deployment"]

    def test_spec_shape(self):
        schema, defs = _defs(SystemDeploymentSpec)
        assert set(_props(schema)) == set(self.deployment["specKeys"])
        assert set(_props(defs["DeploymentNodeSpec"])) == set(self.deployment["nodeFields"])
        assert set(_props(defs["DeploymentArtifactSpec"])) == set(self.deployment["artifactFields"])
        assert set(_props(defs["DeploymentComponentSpec"])) == set(self.deployment["componentFields"])
        assert set(_props(defs["DeploymentDependencySpec"])) == set(self.deployment["dependencyFields"])

    def test_component_stereotypes_reuse_the_component_presets(self):
        # The editor's DeploymentComponent shares the UML component popup,
        # whose presets are the agentic component tokens.
        _schema, defs = _defs(SystemDeploymentSpec)
        expected = TOKENS["component"]["AGENT_CATEGORY_TOKENS"] + TOKENS["component"]["CAPABILITY_TOKENS"]
        assert set(_enum(_props(defs["DeploymentComponentSpec"])["stereotype"])) == set(expected)
