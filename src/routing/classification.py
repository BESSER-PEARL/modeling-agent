"""The unified classifier's verdict: UnifiedClassification (the structured output of the one routing call) and its vocabularies."""

from __future__ import annotations

import logging
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("routing.unified_classifier")

# Top-level intent; ``register_all`` in ``app/state_bodies.py`` maps each one
# to its state. A new intent goes in both.
_INTENT_NAMES = Literal[
    "hello_intent",
    "create_complete_system_intent",
    "modify_model_intent",
    "modeling_help_intent",
    "describe_model_intent",
    "uml_spec_intent",
    "generation_intent",
    # User declines / opts out ("nothing", "no thanks", "never mind",
    # "I'm good") — acknowledge, do NOT build or modify anything.
    "decline_intent",
    # User asks for a non-software artifact (an actual image/picture, a poem,
    # a joke, general chit-chat) — redirect, do NOT model a diagram of it.
    "out_of_scope_intent",
    # User asks about the ASSISTANT itself — capabilities ("do you generate
    # websites?", "what can you do") or value ("why use you instead of
    # Claude/GPT?") — answer the pitch, do NOT build anything.
    "meta_question_intent",
    # User asks about the project's HISTORY / PROVENANCE (who created or
    # changed what and when, which code came from which element, which
    # requirement an element realizes, what is out of date, requirement
    # coverage) — answered from the editor's trace record, never builds.
    "traceability_question_intent",
    # Catch-all — BAF's own fallback state body runs when nothing
    # matches. Routed to whatever state fallback the current state
    # has (typically modeling_help_state).
    "fallback_intent",
]


# Deterministic generators BESSER has built-in. Must stay in sync with the
# TypeScript frontend.
_DETERMINISTIC_GENERATOR_TYPES = Literal[
    "django",
    "backend",
    "web_app",
    "sql",
    "sqlalchemy",
    "python",
    "java",
    "pydantic",
    "jsonschema",
    "smartdata",
    "agent",
    "qiskit",
    "rest_api",
    "rdf",
    "export",
    "deploy",
    "github",
]


# The generators that can run as a step once a model is built. Export, deploy
# and the GitHub save are actions of their own.
_PLAN_GENERATOR_TYPES = Literal[
    "django",
    "backend",
    "web_app",
    "sql",
    "sqlalchemy",
    "python",
    "java",
    "pydantic",
    "jsonschema",
    "smartdata",
    "agent",
    "qiskit",
    "rest_api",
    "rdf",
]


# Which diagram the user is talking about, for create_complete_system /
# modify_model / describe_model routes.
_TARGET_DIAGRAM_TYPES = Literal[
    "ClassDiagram",
    "ObjectDiagram",
    "StateMachineDiagram",
    "AgentDiagram",
    "GUINoCodeDiagram",
    "QuantumCircuitDiagram",
    "BPMN",
    "UserDiagram",
    "ComponentDiagram",
    "DeploymentDiagram",
]


class UnifiedClassification(BaseModel):
    """Everything the state machine needs to route a message, in one shot.

    The rules are in ``prompts.classifier.SYSTEM_PROMPT``; a field description
    only says what the field holds.
    """

    intent: _INTENT_NAMES = Field(..., description="What the user wants (section 1).")

    # --- Generation (intent == 'generation_intent') ---
    generation_route: Literal["smart", "deterministic", "modeling", "other"] | None = Field(
        default=None,
        description="generation_intent only (section 2): 'deterministic' or 'smart'.",
    )
    generator_type: _DETERMINISTIC_GENERATOR_TYPES | None = Field(
        default=None,
        description="The built-in generator or action of a deterministic route; null when none is named.",
    )
    refined_instructions: str | None = Field(
        default=None,
        description="smart route only: the brief for the code generator (section 2).",
    )
    provider: Literal["anthropic", "openai"] = Field(
        default="anthropic",
        description="Leave at the default.",
    )
    domain_mismatch: bool | None = Field(
        default=None,
        description="smart route with classes in the workspace only (section 2).",
    )
    suggested_new_domain: str | None = Field(
        default=None,
        description="When domain_mismatch is true: the domain the user wants, as a short noun phrase.",
    )
    start_over: bool = Field(
        default=False,
        description="True only for an explicit rebuild of the generated app from zero.",
    )
    states_requirements: bool = Field(
        default=True,
        description="False only when the message asks to continue, retry or finish and states no requirement.",
    )
    about_last_run: bool = Field(
        default=False,
        description="True only when the message asks what the last generation run produced.",
    )

    # --- Trace questions (intent == 'traceability_question_intent') ---
    trace_view: Literal["lineage", "coverage", "timeline"] | None = Field(
        default=None,
        description="traceability_question_intent only: the view the question is about.",
    )

    # --- Diagrams (create / modify / describe / help; section 3) ---
    target_diagram_type: _TARGET_DIAGRAM_TYPES | None = Field(
        default=None,
        description="The diagram the message is about. Always set for create_complete_system_intent.",
    )
    also_diagram_types: list[_TARGET_DIAGRAM_TYPES] = Field(
        default_factory=list,
        description="Further diagrams the same message asks to build or edit, in order.",
    )
    then_generate: _PLAN_GENERATOR_TYPES | None = Field(
        default=None,
        description="create / modify only: the built-in generator the same message asks to run afterwards.",
    )
    model_disposition: (
        Literal["extend_existing", "replace_existing", "new_tab", "reuse_for_generation", "new_from_scratch"] | None
    ) = Field(
        default=None,
        description="How the request relates to the model in the workspace (section 3).",
    )

    # --- What kind of software (any intent; section 4) ---
    target_kind: Literal["web_app", "backend", "other"] | None = Field(
        default=None,
        description="The platform the message names; null when it names none.",
    )
    target_description: str | None = Field(
        default=None,
        description="When target_kind is set: the platform as a short English noun phrase.",
    )
    architecture: str | None = Field(
        default=None,
        description="An architecture or pattern the message explicitly asks for.",
    )

    # --- Pending question (section 5) ---
    pending_flow_action: Literal["answer", "new_request"] | None = Field(
        default=None,
        description="Set when the input has a PENDING QUESTION; null otherwise.",
    )
    pending_flow_answer: (
        Literal["replace", "keep", "new_tab", "auto", "llm", "confirm", "cancel", "other_answer"] | None
    ) = Field(
        default=None,
        description="When pending_flow_action is 'answer': the VALID ANSWER it maps to.",
    )

    # --- Small fields (section 6) ---
    needs_clarification: bool = Field(
        default=False,
        description="True only when acting would be a guess.",
    )
    clarifying_question: str | None = Field(
        default=None,
        description="When needs_clarification is true: one short question, max 200 characters.",
    )
    reply_language: str | None = Field(
        default=None,
        description="ISO 639-1 code of the language the USER MESSAGE is written in.",
    )
    screens_listed: bool | None = Field(
        default=None,
        description="True when the message names or counts the screens to build.",
    )
    reason: str = Field(..., description="One short sentence explaining the verdict, max 160 characters.")

    @field_validator(
        "generation_route",
        "generator_type",
        "trace_view",
        "target_diagram_type",
        "then_generate",
        "model_disposition",
        "target_kind",
        "pending_flow_action",
        "pending_flow_answer",
        "also_diagram_types",
        mode="wrap",
    )
    @classmethod
    def _unknown_value_is_unset(cls, value: Any, handler: Any, info: ValidationInfo) -> Any:
        """A JSON-mode answer may invent a value for an optional field
        (``model_disposition='keep_existing'``): read that field as unset
        instead of losing the whole verdict. A list keeps its known items."""
        try:
            return handler(value)
        except ValidationError:
            logger.warning("Classifier sent %s=%r, not one of its values: reading it as unset", info.field_name, value)
            if info.field_name == "also_diagram_types":
                known = get_args(_TARGET_DIAGRAM_TYPES)
                items = value if isinstance(value, list) else [value]
                return [item for item in items if isinstance(item, str) and item in known]
            return None

    @field_validator(
        "start_over",
        "states_requirements",
        "needs_clarification",
        "provider",
        "also_diagram_types",
        "about_last_run",
        mode="before",
    )
    @classmethod
    def _null_is_default(cls, value: Any, info: ValidationInfo) -> Any:
        """A JSON-mode answer may send null for a field it leaves unset: read it as the default."""
        if value is None:
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return value


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------
