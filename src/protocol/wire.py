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

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic.alias_generators import to_camel

from common.errors import ErrorCode

from .actions import Action

# The version of this contract. The agent announces it on the first frame of
# every turn (``protocolVersion``; see ``conversation.session_helpers``). Major
# 2 is the double-encoded v2 envelope: inbound payloads still say "2.0", and
# the agent accepts any 2.x.
PROTOCOL_VERSION = "2.1"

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

JsonObject = Dict[str, Any]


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

    tier: Literal["own", "free", "none"]
    provider: Optional[str] = None
    model: Optional[str] = None


class LastGeneration(_WireModel):
    """The editor's last Spec-Driven run of this project."""

    run_id: Optional[str] = None
    at: Optional[str] = None
    expired: bool = False
    request: Optional[str] = Field(None, description="The text the run was started with (read up to 4,000 characters).")


class DiagramSummary(_WireModel):
    diagram_type: Optional[str] = None
    diagram_id: Optional[str] = None
    title: Optional[str] = None


class WorkspaceContext(_WireModel):
    """``context`` of a ``user_message``: the editor's workspace."""

    active_diagram_type: Optional[str] = Field(
        None, description="Active tab's diagram type; one outside DiagramType is read as ClassDiagram.",
    )
    active_diagram_id: Optional[str] = None
    active_model: Optional[Any] = Field(None, description="Deprecated and ignored; the model is read from projectSnapshot.")
    project_snapshot: Optional[JsonObject] = Field(
        None,
        description="Full project: diagrams maps each diagram type to an array of tabs {id, title, model}; "
        "a model may be v3 {elements, relationships} or v4 {nodes, edges}.",
    )
    diagram_summaries: Optional[List[DiagramSummary]] = None
    current_diagram_indices: Optional[Dict[str, int]] = None
    session_id: Optional[str] = Field(None, description="Legacy place of the payload's sessionId.")
    pilot_participant: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9_-]{1,16}$")
    github_repo: Optional[GitHubRepo] = None
    generation_key: Optional[GenerationKey] = None
    last_generation: Optional[LastGeneration] = None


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
    session_id: Optional[str] = None
    message: str = Field("", description="The user's message (at most 12,000 characters).")
    turn_id: Optional[str] = Field(None, min_length=1, max_length=128)
    context: Optional[WorkspaceContext] = None
    attachments: Optional[List[FileAttachmentPayload]] = None
    recent_history: Optional[List[HistoryTurn]] = Field(
        None, description="Sent on the first message after a (re)connect; at most 20 turns of 4,000 characters.",
    )
    # frontend_event
    event_type: Optional[str] = Field(None, description="frontend_event: e.g. generator_result.")
    ok: Optional[bool] = Field(None, description="frontend_event: the action succeeded.")
    metadata: Optional[JsonObject] = Field(None, description="frontend_event: the action's result details.")
    # replay_last_response
    applied_seqs: Optional[List[int]] = Field(
        None, description="replay_last_response: the replySeq values of turnId the client already applied.",
    )


class InboundEnvelope(_WireModel):
    """BAF's frame around every inbound message."""

    action: Literal[Action.USER_MESSAGE, Action.USER_VOICE, Action.USER_SET_VARIABLE]
    message: Union[str, JsonObject] = Field(
        description="user_message: the JSON string of a UserMessagePayload. user_voice: base64 audio. "
        "user_set_variable: an object of session variables ({__heartbeat}, _voice_context, BYOK keys).",
    )
    history: Optional[bool] = None


# ---------------------------------------------------------------------------
# Outbound (agent -> editor)
# ---------------------------------------------------------------------------


class SuggestedAction(_WireModel):
    """A quick-reply chip: clicking it sends ``prompt`` as the next message."""

    label: str
    prompt: str


class _Frame(_OutboundModel):
    turn_id: Optional[str] = Field(None, description="Echo of the request's turnId.")
    reply_seq: Optional[int] = Field(None, description="Per-turn frame counter, from 1.")
    protocol_version: Optional[str] = Field(
        None, description="The agent's PROTOCOL_VERSION, on the first frame (replySeq 1) of a turn.",
    )


class _Reply(_Frame):
    message: str = ""
    suggested_actions: Optional[List[SuggestedAction]] = None


class AssistantMessage(_Reply):
    """A text reply; with ``error`` set, a structured error."""

    action: Literal[Action.ASSISTANT_MESSAGE]
    diagram_type: Optional[str] = None
    error: Optional[bool] = None
    error_code: Optional[ErrorCode] = None
    suggested_recovery: Optional[str] = None
    retryable: Optional[bool] = None


class AgentError(_Reply):
    action: Literal[Action.AGENT_ERROR]
    error_code: Optional[ErrorCode] = None
    suggested_recovery: Optional[str] = None
    retryable: Optional[bool] = None


class InjectElement(_Reply):
    action: Literal[Action.INJECT_ELEMENT]
    diagram_type: DiagramType
    diagram_id: Optional[str] = None
    element: Optional[JsonObject] = None
    model: Optional[JsonObject] = Field(None, description="Quantum Circuit / GUI: the editor model itself.")


class InjectCompleteSystem(_Reply):
    action: Literal[Action.INJECT_COMPLETE_SYSTEM]
    diagram_type: DiagramType
    diagram_id: Optional[str] = None
    system_spec: Optional[JsonObject] = Field(None, description="The handler's simple format, per diagram type.")
    model: Optional[JsonObject] = Field(None, description="Quantum Circuit / GUI: the editor model itself.")
    replace_existing: Optional[bool] = None
    create_new_tab: Optional[bool] = None


class ModifyModel(_Reply):
    action: Literal[Action.MODIFY_MODEL]
    diagram_type: DiagramType
    diagram_id: Optional[str] = None
    modification: Optional[JsonObject] = None
    modifications: Optional[List[JsonObject]] = None
    model: Optional[JsonObject] = Field(None, description="Quantum Circuit / GUI: the editor model itself.")


class CreateDiagramTab(_Reply):
    action: Literal[Action.CREATE_DIAGRAM_TAB]
    diagram_type: DiagramType


class TriggerGenerator(_Reply):
    action: Literal[Action.TRIGGER_GENERATOR]
    generator_type: str
    config: Optional[JsonObject] = None


class TriggerSmartGenerator(_Reply):
    action: Literal[Action.TRIGGER_SMART_GENERATOR]
    instructions: str = Field(description="Required non-empty: the editor aborts on an empty value.")
    provider: Optional[str] = None
    mode: Optional[Literal["generate"]] = None


class TriggerGithubImport(_Reply):
    action: Literal[Action.TRIGGER_GITHUB_IMPORT]
    owner: str
    repo: str
    branch: Optional[str] = None


class TriggerExport(_Reply):
    action: Literal[Action.TRIGGER_EXPORT]
    format: Optional[str] = None


class TriggerDeploy(_Reply):
    action: Literal[Action.TRIGGER_DEPLOY]
    platform: Optional[str] = None
    config: Optional[JsonObject] = None


class AutoGenerateGui(_Reply):
    action: Literal[Action.AUTO_GENERATE_GUI]
    diagram_type: Optional[DiagramType] = None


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


class OutboundEnvelope(_WireModel):
    """BAF's frame around every outbound reply."""

    action: Literal[Action.AGENT_REPLY_STR]
    message: str = Field(description="The JSON string of an OutboundMessage.")
    history: Optional[bool] = None


OutboundMessage = Annotated[
    Union[
        AssistantMessage,
        AgentError,
        InjectElement,
        InjectCompleteSystem,
        ModifyModel,
        CreateDiagramTab,
        TriggerGenerator,
        TriggerSmartGenerator,
        TriggerGithubImport,
        TriggerExport,
        TriggerDeploy,
        AutoGenerateGui,
        Progress,
        StreamStart,
        StreamChunk,
        StreamDone,
    ],
    Field(discriminator="action"),
]

OUTBOUND_ADAPTER: TypeAdapter[Any] = TypeAdapter(OutboundMessage)
INBOUND_PAYLOAD_ADAPTER: TypeAdapter[UserMessagePayload] = TypeAdapter(UserMessagePayload)


def json_schema() -> Dict[str, Any]:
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
