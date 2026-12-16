"""Refresh ``fixtures/contract/editor_tokens.json`` from the editor's source.

    python tests/editor_tokens_sync.py /path/to/besser-web-modeling-editor

rewrites the fixture; ``test_editor_contract.py`` runs ``extract`` against
``EDITOR_CHECKOUT`` and fails when the fixture has drifted from the editor.

The literal unions (profiles, reflection modes, task and gateway types, policies,
agentic tokens, collaboration directions) are read from the editor's TypeScript.
The field lists are the names the agent's specs carry; ``extract`` checks that
the editor's converters and types still mention every one of them.
"""
import json
from pathlib import Path
import re
import subprocess
import sys

_LIB = "packages/library/lib"
_SERVICES = "packages/webapp/src/main/features/assistant/services"

_FILES = {
    "bpmnAgentic": f"{_LIB}/types/bpmnAgentic.ts",
    "nodeProps": f"{_LIB}/types/nodes/NodeProps.ts",
    "govPolicies": f"{_LIB}/services/bpmnCollaborationBlocks.ts",
    "agenticTokens": f"{_LIB}/utils/agenticTokens.ts",
    "bpmnConverter": f"{_SERVICES}/converters/BPMNDiagramConverter.ts",
    "componentConverter": f"{_SERVICES}/converters/ComponentDiagramConverter.ts",
    "deploymentConverter": f"{_SERVICES}/converters/DeploymentDiagramConverter.ts",
    "builders": f"{_SERVICES}/shared/v4Builders.ts",
}

# The fields the agent's specs carry, and where the editor reads them.
_FIELDS = {
    "bpmn": {
        "laneFields": (["id", "name", "isAgentic", "role", "trustScore", "multiplicity", "agentDiagramRef"],
                       ["bpmnConverter", "builders"]),
        "taskFields": (["isAgentic", "reflectionMode", "trustScore", "agentDiagramRef", "reflectionReviewerLaneId"],
                       ["bpmnConverter", "builders"]),
        "gatewayFields": (["isAgentic", "gatewayRole", "trustScore", "governancePolicy"],
                          ["bpmnConverter", "builders"]),
        "poolFields": (["id", "name", "lanes"], ["bpmnConverter"]),
        "flowFields": (["source", "target", "name"], ["bpmnConverter"]),
        "dataObjectFields": (["id", "name"], ["bpmnConverter"]),
        "dataAssociationFields": (["dataObject", "node", "direction"], ["bpmnConverter"]),
    },
    "component": {
        "specKeys": (["systemName", "subsystems", "components", "dependencies"], ["componentConverter"]),
        "componentFields": (["id", "name", "owner", "stereotype"], ["componentConverter"]),
        "dependencyFields": (["source", "target", "stereotype", "collaborationDirection"], ["componentConverter"]),
    },
    "deployment": {
        "specKeys": (["systemName", "nodes", "artifacts", "deployComponents", "dependencies"],
                     ["deploymentConverter"]),
        "nodeFields": (["id", "name", "stereotype"], ["deploymentConverter"]),
        "artifactFields": (["id", "name", "owner"], ["deploymentConverter"]),
        "componentFields": (["id", "name", "stereotype", "manifestedBy"], ["deploymentConverter"]),
        "dependencyFields": (["source", "target", "name"], ["deploymentConverter"]),
    },
}


def _strings(text):
    return re.findall(r"""["']([^"']+)["']""", text)


def _union(source, name):
    """Literals of ``type <name> = "a" | "b" ...`` (the union ends at the first blank line or ``export``)."""
    match = re.search(rf"export type {name}\s*=((?:\s*\|?\s*[\"'][^\"']+[\"'])+)", source)
    if not match:
        raise LookupError(f"type {name} not found")
    return _strings(match.group(1))


def _array(source, name):
    match = re.search(rf"export const {name}\s*=\s*\[([^\]]*)\]\s*as const", source)
    if not match:
        raise LookupError(f"const {name} not found")
    return _strings(match.group(1))


def _read(root, key):
    return (root / _FILES[key]).read_text(encoding="utf-8")


def extract(root):
    """The fixture's content for the editor checked out at *root*."""
    root = Path(root)
    src = {key: _read(root, key) for key in _FILES}
    direction = re.search(r"direction\?: string;\s*//\s*((?:'[a-z]+'\s*\|?\s*)+)", src["bpmnConverter"])
    tokens = {
        "bpmn": {
            "BPMNAgentProfile": _union(src["bpmnAgentic"], "BPMNAgentProfile"),
            "BPMNReflectionMode": _union(src["bpmnAgentic"], "BPMNReflectionMode"),
            "BPMNGatewayRole": _union(src["bpmnAgentic"], "BPMNGatewayRole"),
            "BPMNTaskType": _union(src["nodeProps"], "BPMNTaskType"),
            "BPMNGatewayType": _union(src["nodeProps"], "BPMNGatewayType"),
            "GovPolicyType": _union(src["govPolicies"], "GovPolicyType"),
            "dataAssociationDirections": _strings(direction.group(1)) if direction else [],
        },
        "component": {
            "AGENT_CATEGORY_TOKENS": _array(src["agenticTokens"], "AGENT_CATEGORY_TOKENS"),
            "CAPABILITY_TOKENS": _array(src["agenticTokens"], "CAPABILITY_TOKENS"),
            "AGENTIC_EDGE_KIND_TOKENS": _array(src["agenticTokens"], "AGENTIC_EDGE_KIND_TOKENS"),
            "CollaborationDirection": _union(src["agenticTokens"], "CollaborationDirection"),
        },
        "deployment": {},
    }
    for group, fields in _FIELDS.items():
        for name, (names, files) in fields.items():
            missing = [f for f in names if not any(re.search(rf"\b{re.escape(f)}\b", src[k]) for k in files)]
            if missing:
                raise LookupError(f"{group}.{name}: the editor no longer reads {missing}")
            tokens[group][name] = names
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=8", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    remote = subprocess.run(["git", "-C", str(root), "remote", "get-url", "origin"],
                            capture_output=True, text=True).stdout.strip()
    repo = re.sub(r"^.*github\.com[/:]|\.git$", "", remote) or "BESSER-PEARL/besser-web-modeling-editor"
    return {
        "_source": {
            "repository": repo,
            "commit": commit,
            "files": sorted(_FILES.values()),
            "note": "Copy of the editor-side vocabulary the modeling agent must emit. Regenerate it with "
                    "`python tests/editor_tokens_sync.py <editor checkout>`; test_editor_contract.py "
                    "compares it with the editor in CI.",
        },
        **tokens,
    }


def main(root):
    out = Path(__file__).resolve().parent / "fixtures" / "contract" / "editor_tokens.json"
    out.write_text(json.dumps(extract(root), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
