"""Planning for Component / Deployment diagrams.

Regression for the PR #21 review: generic architecture vocabulary
("system architecture", "software architecture", "subsystem", "service
architecture") used to route class-diagram requests to ComponentDiagram, or
append a ComponentDiagram as a second target next to the class diagram. The
classifier now names the diagrams; the planner adds none from the wording.
"""

import pytest

from orchestrator.request_planner import plan_assistant_operations
from protocol.types import AssistantRequest, WorkspaceContext


def _request(message: str, active: str = "ClassDiagram") -> AssistantRequest:
    return AssistantRequest(
        message=message, diagram_type=active, context=WorkspaceContext(active_diagram_type=active),
    )


def _planned(message: str, targets) -> list:
    ops = plan_assistant_operations(_request(message), "complete_system", targets=targets)
    return [(op["type"], op.get("diagramType")) for op in ops]


GENERIC_ARCHITECTURE_MESSAGES = [
    "Model the system architecture of a library with classes Book and Author",
    "Create a class diagram for the system architecture of a hotel",
    "Design the software architecture of an online shop with Customer and Order classes",
    "Create a class diagram where Billing is a subsystem of the hospital",
    "Model the service architecture of a ride sharing app with Driver and Trip entities",
]


@pytest.mark.parametrize("message", GENERIC_ARCHITECTURE_MESSAGES)
@pytest.mark.parametrize("targets", [["ClassDiagram"], None])
def test_architecture_words_add_no_component_diagram(message, targets):
    assert _planned(message, targets) == [("model", "ClassDiagram")]


@pytest.mark.parametrize("target", ["ComponentDiagram", "DeploymentDiagram"])
def test_a_component_or_deployment_verdict_plans_that_diagram(target):
    assert _planned("lay out the subsystems of the agent platform", [target]) == [("model", target)]


def test_a_named_second_diagram_is_kept():
    message = "create a class diagram and a component diagram for a library"
    assert _planned(message, ["ClassDiagram", "ComponentDiagram"]) == [
        ("model", "ClassDiagram"), ("model", "ComponentDiagram"),
    ]
    assert _planned(message, ["ComponentDiagram", "DeploymentDiagram"]) == [
        ("model", "ComponentDiagram"), ("model", "DeploymentDiagram"),
    ]


# ---------------------------------------------------------------------------
# Example / suggestion wording must not look like a code-generation request
# ---------------------------------------------------------------------------

def test_deploy_wording_would_trigger_the_deploy_generator():
    """Why the wording below matters: the deploy fuzzy pattern fires on this."""
    from routing.generation_signals import detect_generator_type

    assert detect_generator_type("deploy a component to a cloud node") == "deploy"


@pytest.mark.parametrize("diagram_type", ["ComponentDiagram", "DeploymentDiagram"])
def test_suggestion_chips_are_not_generator_requests(diagram_type):
    from routing.generation_signals import detect_generator_type
    from conversation.suggestions import get_suggested_actions

    for action in get_suggested_actions(diagram_type, "complete_system", []):
        assert detect_generator_type(action["prompt"]) is None, action


def test_classifier_prompt_does_not_map_architecture_words_to_component_diagram():
    """The classifier, which now names the diagrams, carries the same rule."""
    from prompts.classifier import SYSTEM_PROMPT

    assert ("ComponentDiagram, DeploymentDiagram: only when the user names that diagram or edits one. "
            '"System architecture" alone is a ClassDiagram request.') in SYSTEM_PROMPT
