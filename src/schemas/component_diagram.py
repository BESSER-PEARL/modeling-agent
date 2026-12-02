"""Pydantic schemas for ComponentDiagram structured outputs.

Elements: Subsystem (container), Component.
Relationships: ComponentDependency.
Layout is handled on the WME side; the agent emits no positions.

The stereotype vocabularies mirror the editor's
``packages/editor/src/main/packages/common/agentic/agentic-tokens.ts``
(``AGENT_CATEGORY_TOKENS``, ``CAPABILITY_TOKENS``) and
``uml-component-diagram/component-tokens.ts`` (``AGENTIC_EDGE_KIND_TOKENS``),
which in turn mirror the BESSER ``uml_component/agentic.py`` enums. Keep them
in sync.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, WithJsonSchema

# AgentCategory — a component that IS an agent.
AGENT_CATEGORY_TOKENS = ("solution", "supervision")
# Capabilities an agent has or uses — NOT agents themselves.
CAPABILITY_TOKENS = ("skill", "tool", "llm", "db", "rag")
COMPONENT_STEREOTYPE_TOKENS = AGENT_CATEGORY_TOKENS + CAPABILITY_TOKENS
# AgenticEdgeKind — agent→capability (knows, uses) and agent→agent.
AGENTIC_EDGE_KIND_TOKENS = ("knows", "uses", "supervises", "submits", "collaborates")
# Retired by BESSER #850. Still parsed, so the handler can map a JSON-mode
# model's stale answer instead of failing the reply; never offered.
RETIRED_EDGE_KIND_TOKENS = ("has", "delegates", "revises", "granted", "implements")

_COMPONENT_STEREOTYPE = Literal["solution", "supervision", "skill", "tool", "llm", "db", "rag"]
_DEPENDENCY_STEREOTYPE = Annotated[
    Literal[
        "knows",
        "uses",
        "supervises",
        "submits",
        "collaborates",
        "has",
        "delegates",
        "revises",
        "granted",
        "implements",
    ],
    WithJsonSchema({"type": "string", "enum": list(AGENTIC_EDGE_KIND_TOKENS)}),
]
_COLLABORATION_DIRECTION = Literal["directed", "reciprocal"]
_MODIFICATION_STEREOTYPE = Literal[
    "solution",
    "supervision",
    "skill",
    "tool",
    "llm",
    "db",
    "rag",
    "subsystem",
]

COMPONENT_STEREOTYPE_DESCRIPTION = (
    "Agents: 'solution' (an agent that does the work) or 'supervision' (an agent "
    "that oversees other agents). Capabilities (not agents): 'llm' (language "
    "model), 'db' (database/storage), 'rag' (retrieval-augmented knowledge "
    "source), 'tool' (callable utility), 'skill' (reusable capability)."
)
DEPENDENCY_STEREOTYPE_DESCRIPTION = (
    "A typed dependency always starts at an agent. 'knows': agent → a skill it has. 'uses': agent → "
    "an llm, db, rag or tool it calls. 'supervises': supervision agent → a solution "
    "agent it oversees. 'submits': solution agent → the supervision agent it hands its "
    "work to. 'collaborates': two different agents with the SAME role working as peers; "
    "one dependency per pair, never one in each direction. Null for any other dependency "
    "(e.g. between two capabilities, or to a subsystem)."
)
COLLABORATION_DIRECTION_DESCRIPTION = (
    "Only on 'collaborates', else null: 'reciprocal' (both peers hand work to each "
    "other; the default) or 'directed' (work flows from source to target only)."
)


# -- Generation schemas --


class ComponentSubsystemSpec(BaseModel):
    id: str = Field(
        min_length=1, max_length=40, description="Short unique slug (e.g. 'backend'). Lowercase, no spaces."
    )
    name: str = Field(max_length=60, description="Human-readable name (e.g. 'Backend').")
    owner: str | None = Field(default=None, description="Id of a parent subsystem if nested, or null for top-level.")
    stereotype: Literal["subsystem"] = Field(default="subsystem", description="Always 'subsystem'.")


class ComponentSpec(BaseModel):
    id: str = Field(min_length=1, max_length=40, description="Short unique slug (e.g. 'user_service').")
    name: str = Field(max_length=60, description="Human-readable component name (e.g. 'UserService').")
    owner: str | None = Field(default=None, description="Id of the subsystem that contains this component, or null.")
    stereotype: _COMPONENT_STEREOTYPE = Field(default="solution", description=COMPONENT_STEREOTYPE_DESCRIPTION)


class ComponentDependencySpec(BaseModel):
    source: str = Field(description="Source component/subsystem id.")
    target: str = Field(description="Target component/subsystem id.")
    stereotype: _DEPENDENCY_STEREOTYPE | None = Field(default=None, description=DEPENDENCY_STEREOTYPE_DESCRIPTION)
    collaborationDirection: _COLLABORATION_DIRECTION | None = Field(
        default=None,
        description=COLLABORATION_DIRECTION_DESCRIPTION,
    )


class SystemComponentSpec(BaseModel):
    """Schema for a complete ComponentDiagram."""

    systemName: str = Field(default="", description="Descriptive name (e.g. 'Order System Architecture').")
    subsystems: list[ComponentSubsystemSpec] = Field(
        default_factory=list, description="Subsystem containers grouping related components."
    )
    components: list[ComponentSpec] = Field(
        min_length=1, description="Components: agents, services, models, and their capabilities."
    )
    dependencies: list[ComponentDependencySpec] = Field(
        default_factory=list, description="Dependencies connecting components/subsystems."
    )


# -- Modification schemas --


class ComponentModificationTarget(BaseModel):
    elementId: str | None = Field(
        default=None, description="Apollon element id (exact [id] from the context). Use for unnamed elements."
    )
    elementName: str | None = Field(
        default=None, description="Existing element display name (case-insensitive), or the name of the element to add."
    )


class ComponentModificationChanges(BaseModel):
    name: str | None = Field(
        default=None,
        max_length=60,
        description="New name for modify_element, or the name for add_component/add_subsystem.",
    )
    stereotype: _MODIFICATION_STEREOTYPE | None = Field(
        default=None,
        description="add_component / modify_element: a component stereotype ("
        + COMPONENT_STEREOTYPE_DESCRIPTION
        + ") — or 'subsystem' for add_subsystem.",
    )
    owner: str | None = Field(
        default=None, description="Parent subsystem name/id for add_component/add_subsystem (null for top-level)."
    )
    source: str | None = Field(default=None, description="Source element name/id for add_dependency/remove_dependency.")
    target: str | None = Field(default=None, description="Target element name/id for add_dependency/remove_dependency.")
    dependencyStereotype: _DEPENDENCY_STEREOTYPE | None = Field(
        default=None,
        description="add_dependency: " + DEPENDENCY_STEREOTYPE_DESCRIPTION,
    )
    collaborationDirection: _COLLABORATION_DIRECTION | None = Field(
        default=None,
        description="add_dependency: " + COLLABORATION_DIRECTION_DESCRIPTION,
    )


class ComponentModification(BaseModel):
    action: Literal[
        "add_component",
        "add_subsystem",
        "add_dependency",
        "modify_element",
        "remove_element",
        "remove_dependency",
    ] = Field(description="Action to perform.")
    target: ComponentModificationTarget = Field(description="Identifies the element to act on.")
    changes: ComponentModificationChanges | None = Field(default=None, description="Changes to apply.")


class ComponentModificationResponse(BaseModel):
    modifications: list[ComponentModification] = Field(
        default_factory=list, description="List of modifications. Empty when elementFound is false."
    )
    message: str = Field(description="Human-readable summary. When elementFound is false, explain what was not found.")
    elementFound: bool = Field(default=True, description="False when the referenced element cannot be found.")
