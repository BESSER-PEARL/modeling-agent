"""
Deployment Diagram Handler
Handles generation and modification of UML Deployment Diagrams.

Elements: DeploymentNode (execution environment), DeploymentArtifact (physical artifact),
DeploymentComponent (logical component).
Relationships: DeploymentDependency.
Positions are NOT generated here — the WME converter places the elements.
"""

import logging
from typing import Any, Dict, Optional

from ..core.architecture_handler import ArchitectureDiagramHandler
from ..core.existing_links import ExistingLinks, element_ids, links_between
from prompts import deployment_diagram as deployment_prompts
from schemas import DeploymentModificationResponse, SystemDeploymentSpec

logger = logging.getLogger(__name__)


class DeploymentDiagramHandler(ArchitectureDiagramHandler):
    """Handler for UML Deployment Diagram generation and modification."""

    _LABEL = "deployment diagram"
    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that deployment diagram. Please try again or rephrase your request."
    _SYSTEM_SCHEMA = SystemDeploymentSpec
    _MODIFICATION_SCHEMA = DeploymentModificationResponse
    _MODIFY_SYSTEM_PROMPT = deployment_prompts.MODIFY_SYSTEM_PROMPT_DEPLOYMENT
    _MODIFY_EXAMPLES = "*'add a Docker Host node'* or *'rename Production Server to AWS EC2'*"
    _REF_ADD_ACTIONS = {
        "add_node": "DeploymentNode",
        "add_artifact": "DeploymentArtifact",
        "add_component": "DeploymentComponent",
    }
    _REF_NAMED_TYPES = frozenset({"DeploymentNode", "DeploymentArtifact", "DeploymentComponent"})

    _LINK_ID_KEY = "relationshipId"

    def _existing_links(self, mod: Dict[str, Any], model: Dict[str, Any]) -> Optional[ExistingLinks]:
        if mod.get("action") != "remove_dependency":
            return None
        elements, changes = model.get("elements") or {}, mod.get("changes") or {}
        source, target = (element_ids(elements, changes.get(end)) for end in ("source", "target"))
        links = links_between(model, source, target)
        # The user knows an element by its name; the LLM may give its id.
        shown = [(elements[ids[0]].get("name") if ids else None) or "?" for ids in (source, target)]
        return ExistingLinks(
            "dependency", f"from **{shown[0]}** to **{shown[1]}**",
            {rid: [rel.get("name") or "no label", f"[{rel.get('name')}]"] for rid, rel in links.items()},
            wanted=changes.get("label"), ends=(changes.get("source"), changes.get("target")),
            unnamed=[rid for rid, rel in links.items() if not rel.get("name")],
        )

    def get_diagram_type(self) -> str:
        return "DeploymentDiagram"

    def get_system_prompt(self) -> str:
        return deployment_prompts.SYSTEM_PROMPT

    def _reasoning_prompt(self, request: str) -> str:
        return deployment_prompts.reasoning_prompt(request)

    def _build_system_message(self, spec: Dict[str, Any]) -> str:
        name = spec.get("systemName") or "deployment"
        nodes = spec.get("nodes", [])
        artifacts = spec.get("artifacts", [])
        node_names = [n.get("name", "?") for n in nodes][:4]
        msg = f"Built the **{name}** deployment diagram with {len(nodes)} node(s) and {len(artifacts)} artifact(s)"
        if node_names:
            msg += f": {', '.join(f'**{n}**' for n in node_names)}"
        msg += ". Ask me to add nodes, artifacts, or communication paths!"
        return msg
