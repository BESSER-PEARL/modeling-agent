"""The wire contract between the agent and the editor, as Pydantic models.

These models are the single source of truth for the JSON the editor sends and
receives (``docs/source/websocket_protocol.rst``). They describe the wire, in
the editor's camelCase; the agent parses inbound payloads with
``protocol.adapters`` into the ``protocol.types`` dataclasses and builds
outbound envelopes with ``protocol.actions``. ``scripts/export_protocol_schema.py``
writes them to ``schemas/agent-protocol.schema.json``, from which the editor
generates its TypeScript types; ``tests/test_protocol_schema.py`` fails when
the committed schema is stale or when the adapters read a field declared
nowhere here.

Bump ``PROTOCOL_VERSION`` (the minor for an additive change, the major for a
breaking one) whenever a change here changes the exported schema.

Outbound models allow extra keys: a reply may carry fields a model does not
declare yet, and the editor ignores what it does not know. Diagram content
(``element``, ``systemSpec``, ``modification``, ``model``) is per diagram type
(``src/schemas/``) and stays an open object here.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic.alias_generators import to_camel

from common.errors import ErrorCode

from .actions import Action

# The version of this contract. The agent announces it on the first frame of
# every turn (``protocolVersion``; see ``conversation.session_helpers``). Major
# 2 is the double-encoded v2 envelope: inbound payloads still say "2.0", and
# the agent accepts any 2.x.
PROTOCOL_VERSION = "2.7"

DiagramType = Literal[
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

JsonObject = dict[str, Any]


class _WireModel(BaseModel):
    """camelCase on the wire, snake_case in Python."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class _OutboundModel(_WireModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="allow")


# ---------------------------------------------------------------------------
# Inbound (editor -> agent)
# ---------------------------------------------------------------------------


class GitHubRepo(_WireModel):
    """The GitHub repo the project is linked to."""

    full_name: str = Field(description="owner/repo, validated against GitHub's name rules.")
    has_code: bool = Field(False, description="The repo holds an app a run continues from.")
    recap: str = Field("", description="Where that app stands, in chat markdown (read up to 4,000 characters).")


class GenerationKey(_WireModel):
    """What the next Spec-Driven run would use; never the key itself."""

    tier: Literal["own", "free", "none", "local"] = Field(
        description="own: the user's key; free: the keyless tier; none: no key and no free tier; "
        "local: an engine on the user's computer (the desktop app's installed CLI, 2.6)."
    )
    provider: str | None = None
    model: str | None = None
    label: str | None = Field(None, description="The local engine's name, as the server labels it (tier local).")


class LastGeneration(_WireModel):
    """The editor's last Spec-Driven run of this project."""

    run_id: str | None = None
    at: str | None = None
    expired: bool = False
    request: str | None = Field(None, description="The text the run was started with (read up to 4,000 characters).")


class DiagramSummary(_WireModel):
    diagram_type: str | None = None
    diagram_id: str | None = None
    title: str | None = None


class ProjectMetadata(_WireModel):
    """Counts the editor derives from the project; the agent ignores them."""

    total_diagrams: int | None = None
    diagram_types: list[str] | None = None


# ``context.traceDigest``: the editor's summary of the project trace. The agent
# validates and caps it in ``adapters._parse_trace_digest`` (an invalid item or
# field is dropped, never an error); every string in it is user data.
TraceOutOfDateReason = Literal["SOURCE_CHANGED", "TARGET_CHANGED", "UPSTREAM_CHANGED"]


class TraceOperationCounts(_WireModel):
    modeling_session: int | None = Field(None, alias="ModelingSession")
    code_generation: int | None = Field(None, alias="CodeGeneration")
    requirement_extraction: int | None = Field(None, alias="RequirementExtraction")
    conversation: int | None = Field(None, alias="Conversation")


class TraceCounts(_WireModel):
    artifacts: int | None = None
    links: int | None = None
    out_of_date_links: int | None = None
    requirements: int | None = Field(
        None,
        description="The project's current requirement rows; more than the requirements sent means the rest "
        "were cut (counted as not shown).",
    )
    operations: TraceOperationCounts | None = None


class TraceOperation(_WireModel):
    id: str | None = None
    type: Literal["ModelingSession", "CodeGeneration", "RequirementExtraction", "Conversation"] | None = None
    status: str | None = None
    started_at: str | None = None
    by: list[str] | None = None
    tools: list[str] | None = None
    summary: str | None = None


class TraceRequirement(_WireModel):
    id: str | None = None
    kind: str | None = None
    text: str | None = None
    quote: str | None = None
    realized_by: list[str] | None = None
    covered: bool | None = None


class TraceOutOfDate(_WireModel):
    source: str | None = None
    target: str | None = None
    reasons: list[TraceOutOfDateReason] | None = None
    generation: str | None = None


class TraceGeneration(_WireModel):
    generator: str | None = None
    at: str | None = None
    files: int | None = None
    out_of_date_files: int | None = None


class TraceChange(_WireModel):
    kind: Literal["CREATED", "UPDATED", "DELETED"]
    feature: str | None = None
    old: str | None = None
    new: str | None = None
    at: str | None = None
    by: str | None = None
    via: str | None = None


class TraceSource(_WireModel):
    type: str | None = None
    name: str | None = None
    evidence: str | None = None


class TraceDerived(_WireModel):
    path: str | None = None
    lines: str | None = None
    out_of_date: list[TraceOutOfDateReason] | None = None


class TraceFocus(_WireModel):
    artifact_id: str = Field(description="The only id a show_trace reply may name.")
    name: str
    element_type: str | None = None
    history: list[TraceChange] | None = None
    derived_from: list[TraceSource] | None = None
    derived: list[TraceDerived] | None = None


class TraceDigest(_WireModel):
    """Sent only while trace recording is on and a trace exists (caps: ``agent_config.TRACE_DIGEST_*``)."""

    schema_version: int = Field(1, ge=1)
    recording: bool = True
    counts: TraceCounts | None = None
    recent_operations: list[TraceOperation] | None = None
    requirements: list[TraceRequirement] | None = None
    out_of_date: list[TraceOutOfDate] | None = None
    generations: list[TraceGeneration] | None = None
    focus: list[TraceFocus] | None = None


class WorkspaceContext(_WireModel):
    """``context`` of a ``user_message``: the editor's workspace."""

    active_diagram_type: str | None = Field(
        None,
        description="Active tab's diagram type; one outside DiagramType is read as ClassDiagram.",
    )
    active_diagram_id: str | None = None
    active_model: Any | None = Field(
        None,
        description="Deprecated and ignored; the model is read from projectSnapshot. Editors should stop "
        "sending it (it repeats the active model).",
    )
    project_snapshot: JsonObject | None = Field(
        None,
        description="Full project: diagrams maps each diagram type to an array of tabs {id, title, model}; "
        "a model may be v3 {elements, relationships} or v4 {nodes, edges}.",
    )
    diagram_summaries: list[DiagramSummary] | None = None
    # Editor extras: accepted and ignored (the agent derives both from
    # projectSnapshot). Declared so the generated editor types include them.
    project_name: str | None = Field(None, description="Ignored; the agent reads projectSnapshot.name.")
    project_metadata: ProjectMetadata | None = Field(None, description="Ignored; derived from projectSnapshot.")
    current_diagram_indices: dict[str, int] | None = None
    session_id: str | None = Field(None, description="Legacy place of the payload's sessionId.")
    pilot_participant: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,16}$")
    github_repo: GitHubRepo | None = None
    generation_key: GenerationKey | None = None
    last_generation: LastGeneration | None = None
    trace_digest: TraceDigest | None = None
    traceability_enabled: bool | None = Field(
        None, description="The project records traces (opt-in); anything but true reads as off."
    )
    change_target: Literal["app", "model"] | None = Field(
        None,
        description="Where the user's next change goes, from the editor's \"Changes go to\" indicator, sent only "
        "while the project has a generated app (2.5). Any other value is ignored.",
    )


class FileAttachmentPayload(_WireModel):
    filename: str = "unknown"
    content: str = Field(description="Base64 file content.")
    mime_type: str = ""


class HistoryTurn(_WireModel):
    role: Literal["user", "assistant"]
    content: str


class UserMessagePayload(_WireModel):
    """The v2 payload, JSON-stringified into a ``user_message`` envelope's ``message``."""

    action: Literal[Action.USER_MESSAGE, Action.FRONTEND_EVENT, Action.REPLAY_LAST_RESPONSE] = Action.USER_MESSAGE
    protocol_version: str = Field("2.0", description="The envelope generation the client speaks; any 2.x.")
    client_mode: Literal["widget", "workspace"] = "workspace"
    session_id: str | None = None
    message: str = Field("", description="The user's message (at most 12,000 characters).")
    turn_id: str | None = Field(None, min_length=1, max_length=128)
    context: WorkspaceContext | None = None
    attachments: list[FileAttachmentPayload] | None = None
    recent_history: list[HistoryTurn] | None = Field(
        None,
        description="Sent on the first message after a (re)connect; at most 20 turns of 4,000 characters.",
    )
    # frontend_event
    event_type: str | None = Field(None, description="frontend_event: e.g. generator_result.")
    ok: bool | None = Field(None, description="frontend_event: the action succeeded.")
    metadata: JsonObject | None = Field(None, description="frontend_event: the action's result details.")
    # replay_last_response
    applied_seqs: list[int] | None = Field(
        None,
        description="replay_last_response: the replySeq values of turnId the client already applied.",
    )


class InboundEnvelope(_WireModel):
    """BAF's frame around every inbound message."""

    action: Literal[Action.USER_MESSAGE, Action.USER_VOICE, Action.USER_SET_VARIABLE]
    message: str | JsonObject = Field(
        description="user_message: the JSON string of a UserMessagePayload. user_voice: base64 audio. "
        "user_set_variable: an object of session variables ({__heartbeat}, _voice_context, BYOK keys).",
    )
    history: bool | None = None


# ---------------------------------------------------------------------------
# Outbound (agent -> editor)
# ---------------------------------------------------------------------------


class SuggestedAction(_WireModel):
    """A quick-reply chip: clicking it sends ``prompt`` as the next message."""

    label: str
    prompt: str


class _Frame(_OutboundModel):
    turn_id: str | None = Field(None, description="Echo of the request's turnId.")
    reply_seq: int | None = Field(None, description="Per-turn frame counter, from 1.")
    protocol_version: str | None = Field(
        None,
        description="The agent's PROTOCOL_VERSION, on the first frame (replySeq 1) of a turn.",
    )


class LlmModelUsage(_WireModel):
    """One model's LLM totals in a turn."""

    model: str
    provider: str = Field(
        description="openai (the server), the user's own key's provider, or the assistant engine (claude-code, codex)."
    )
    input_tokens: int
    output_tokens: int
    cached_tokens: int | None = Field(None, description="The part of inputTokens read from a prompt cache (2.4).")
    cost_usd: float | None = Field(
        None,
        description="Estimated cost in USD at the agent's rates (2.4). Absent when a call had no price, and on "
        "turns the assistant engine ran (the engine's own plan pays).",
    )


class LlmUsage(LlmModelUsage):
    """The turn's LLM totals so far, on its terminal replies once it made a call."""

    model: str = Field(description="The model that used the most tokens this turn.")
    models: list[LlmModelUsage] | None = Field(
        None, description="Each model's own totals, when more than one model served the turn (2.4)."
    )


class _Reply(_Frame):
    message: str = ""
    suggested_actions: list[SuggestedAction] | None = None
    llm_usage: LlmUsage | None = None


class AssistantMessage(_Reply):
    """A text reply; with ``error`` set, a structured error."""

    action: Literal[Action.ASSISTANT_MESSAGE]
    diagram_type: str | None = None
    error: bool | None = None
    error_code: ErrorCode | None = None
    suggested_recovery: str | None = None
    retryable: bool | None = None


EngineStatus = Literal["not-installed", "needs-sign-in", "rate-limited"]
EngineName = Literal["claude-code", "codex"]


class AgentError(_Reply):
    action: Literal[Action.AGENT_ERROR]
    error_code: ErrorCode | None = None
    suggested_recovery: str | None = None
    retryable: bool | None = None
    engine_status: EngineStatus | None = Field(
        None,
        description="Set when the assistant engine (the user's installed AI CLI) needs the user: show the "
        'engine\'s own action (install it, sign it in, wait for its limit), not "Add your API key". '
        "errorCode stays auth_error / rate_limit for older editors.",
    )
    engine: EngineName | None = Field(None, description="The engine engineStatus is about.")
    retry_after_seconds: int | None = Field(
        None, description="usage_cap only: seconds until the sender is under the chat caps again (2.7)."
    )


class InjectElement(_Reply):
    """No longer sent since 2.4 (the single-element path is gone: every add is a
    ``modify_model`` or a complete system); kept so an editor still reads an older agent."""

    action: Literal[Action.INJECT_ELEMENT]
    diagram_type: DiagramType
    diagram_id: str | None = None
    element: JsonObject | None = None
    model: JsonObject | None = Field(None, description="Quantum Circuit / GUI: the editor model itself.")


class ExtractedRequirement(_WireModel):
    id: str = Field(description="R1, R2, ... in order.")
    text: str
    quote: str = Field(description="The words of the user's message that state it.")
    kind: Literal[
        "data",
        "uniqueness",
        "validation",
        "rule",
        "computed",
        "transition",
        "action",
        "ui",
        "integration",
        "quality",
        "technical",
    ]


class RealizingElement(_WireModel):
    type: Literal["Class", "Enumeration", "Property", "EnumerationLiteral", "Method", "BinaryAssociation", "Constraint"]
    name: str
    owner: str | None = None


class Realization(_WireModel):
    requirement: str
    elements: list[RealizingElement]


class RequirementsModel(_WireModel):
    name: str
    provider: str


class InjectCompleteSystem(_Reply):
    action: Literal[Action.INJECT_COMPLETE_SYSTEM]
    diagram_type: DiagramType
    diagram_id: str | None = None
    system_spec: JsonObject | None = Field(None, description="The handler's simple format, per diagram type.")
    model: JsonObject | None = Field(None, description="Quantum Circuit / GUI: the editor model itself.")
    replace_existing: bool | None = None
    create_new_tab: bool | None = None
    requirements: list[ExtractedRequirement] | None = Field(
        None, description="Class diagram only: the requirements the request states, recorded in the project trace."
    )
    realizations: list[Realization] | None = Field(None, description="Sent with requirements.")
    requirements_model: RequirementsModel | None = Field(
        None, description="Sent with requirements: the LLM that extracted them."
    )


class ModifyModel(_Reply):
    action: Literal[Action.MODIFY_MODEL]
    diagram_type: DiagramType
    diagram_id: str | None = None
    modification: JsonObject | None = None
    modifications: list[JsonObject] | None = None
    model: JsonObject | None = Field(None, description="Quantum Circuit / GUI: the editor model itself.")


class CreateDiagramTab(_Reply):
    action: Literal[Action.CREATE_DIAGRAM_TAB]
    diagram_type: DiagramType


class TriggerGenerator(_Reply):
    action: Literal[Action.TRIGGER_GENERATOR]
    generator_type: str
    config: JsonObject | None = None


class TriggerSmartGenerator(_Reply):
    action: Literal[Action.TRIGGER_SMART_GENERATOR]
    instructions: str = Field(description="Required non-empty: the editor aborts on an empty value.")
    provider: str | None = None
    mode: Literal["generate"] | None = None
    remember_newest: Literal[False] | None = Field(
        None,
        alias="remember_newest",
        description="Sent only as false: the last later-request section states nothing new; do not keep it.",
    )
    primary_kind_override: Literal["class"] | None = Field(
        None, description="The run is driven by the class diagram; sent to BESSER as primary_kind_override (2.7)."
    )
    target_generator_override: Literal["generate_web_app"] | None = Field(
        None,
        description="BESSER's generator for the run, skipping its own choice; sent as target_generator_override (2.7).",
    )


class TriggerGithubImport(_Reply):
    action: Literal[Action.TRIGGER_GITHUB_IMPORT]
    owner: str
    repo: str
    branch: str | None = None


class TriggerExport(_Reply):
    action: Literal[Action.TRIGGER_EXPORT]
    format: str | None = None


class TriggerDeploy(_Reply):
    action: Literal[Action.TRIGGER_DEPLOY]
    platform: str | None = None
    config: JsonObject | None = None


class TriggerGithubSave(_Reply):
    """Open the editor's Save to GitHub (the last generated app, else the model)."""

    action: Literal[Action.TRIGGER_GITHUB_SAVE]


class ShowTrace(_Reply):
    """After a streamed answer to a trace question: open the Traceability page."""

    action: Literal[Action.SHOW_TRACE]
    view: Literal["lineage", "coverage", "timeline"]
    artifact_id: str | None = Field(None, description="Only ever a context.traceDigest.focus artifactId.")


class AutoGenerateGui(_Reply):
    action: Literal[Action.AUTO_GENERATE_GUI]
    diagram_type: DiagramType | None = None


class Progress(_Frame):
    action: Literal[Action.PROGRESS]
    message: str = ""
    step: int = 0
    total: int = 0


class StreamStart(_Frame):
    action: Literal[Action.STREAM_START]
    stream_id: str


class StreamChunk(_Frame):
    action: Literal[Action.STREAM_CHUNK]
    stream_id: str
    chunk: str
    done: bool = False


class StreamDone(_Frame):
    action: Literal[Action.STREAM_DONE]
    stream_id: str
    full_text: str = ""
    done: bool = True
    llm_usage: LlmUsage | None = None


class OutboundEnvelope(_WireModel):
    """BAF's frame around every outbound reply."""

    action: Literal[Action.AGENT_REPLY_STR]
    message: str = Field(description="The JSON string of an OutboundMessage.")
    history: bool | None = None


OutboundMessage = Annotated[
    AssistantMessage
    | AgentError
    | InjectElement
    | InjectCompleteSystem
    | ModifyModel
    | CreateDiagramTab
    | TriggerGenerator
    | TriggerSmartGenerator
    | TriggerGithubImport
    | TriggerExport
    | TriggerDeploy
    | TriggerGithubSave
    | ShowTrace
    | AutoGenerateGui
    | Progress
    | StreamStart
    | StreamChunk
    | StreamDone,
    Field(discriminator="action"),
]

OUTBOUND_ADAPTER: TypeAdapter[Any] = TypeAdapter(OutboundMessage)
INBOUND_PAYLOAD_ADAPTER: TypeAdapter[UserMessagePayload] = TypeAdapter(UserMessagePayload)


def json_schema() -> dict[str, Any]:
    """The whole contract as one JSON Schema (draft 2020-12): the root accepts
    any inbound or outbound message; every model is under ``$defs``."""

    class AgentProtocol(BaseModel):
        inbound_envelope: InboundEnvelope
        inbound_payload: UserMessagePayload
        outbound_envelope: OutboundEnvelope
        outbound_message: OutboundMessage

    schema = AgentProtocol.model_json_schema(by_alias=True)
    defs = schema.pop("$defs")
    outbound = schema["properties"]["outbound_message"]
    defs["OutboundMessage"] = {
        "description": "A reply frame, after unwrapping its OutboundEnvelope.",
        **outbound,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://github.com/BESSER-PEARL/modeling-agent/schemas/agent-protocol.schema.json",
        "title": "AgentProtocol",
        "description": "The WebSocket contract between the BESSER modeling agent and the Web Modeling Editor. "
        "Generated from src/protocol/wire.py by scripts/export_protocol_schema.py; do not edit.",
        "protocolVersion": PROTOCOL_VERSION,
        "anyOf": [
            {"$ref": "#/$defs/InboundEnvelope"},
            {"$ref": "#/$defs/UserMessagePayload"},
            {"$ref": "#/$defs/OutboundEnvelope"},
            {"$ref": "#/$defs/OutboundMessage"},
        ],
        "$defs": defs,
    }
