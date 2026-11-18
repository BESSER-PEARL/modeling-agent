import logging
import re

from protocol.types import SUPPORTED_DIAGRAM_TYPES, AssistantRequest

logger = logging.getLogger(__name__)

KEYWORD_TARGETS = [
    # Class / Structural
    ("class diagram", "ClassDiagram"),
    ("class model", "ClassDiagram"),
    ("structural model", "ClassDiagram"),
    ("structural diagram", "ClassDiagram"),
    ("the structural", "ClassDiagram"),
    ("domain model", "ClassDiagram"),
    # Object
    ("object diagram", "ObjectDiagram"),
    ("object model", "ObjectDiagram"),
    # State Machine
    ("state machine", "StateMachineDiagram"),
    ("statemachine", "StateMachineDiagram"),
    ("state diagram", "StateMachineDiagram"),
    # BPMN
    ("bpmn", "BPMN"),
    ("business process", "BPMN"),
    ("process diagram", "BPMN"),
    ("process model", "BPMN"),
    ("workflow diagram", "BPMN"),
    # User Profile
    ("user profile", "UserDiagram"),
    ("user model", "UserDiagram"),
    ("user diagram", "UserDiagram"),
    ("target user", "UserDiagram"),
    ("user persona", "UserDiagram"),
    ("persona", "UserDiagram"),
    ("personal_information", "UserDiagram"),  # a class of the user-profile metamodel
    # Component / Deployment: only tokens that NAME the diagram. Generic
    # architecture vocabulary ("system architecture", "subsystem",
    # "service architecture") is everyday class-diagram phrasing and must
    # not pull a request onto these diagrams.
    ("component diagram", "ComponentDiagram"),
    ("component model", "ComponentDiagram"),
    ("uml component", "ComponentDiagram"),
    ("deployment diagram", "DeploymentDiagram"),
    ("deployment model", "DeploymentDiagram"),
    # Agent
    ("agent diagram", "AgentDiagram"),
    ("agent model", "AgentDiagram"),
    ("agent that", "AgentDiagram"),
    ("an agent", "AgentDiagram"),
    ("chatbot", "AgentDiagram"),
    # GUI
    ("gui diagram", "GUINoCodeDiagram"),
    ("graphical ui", "GUINoCodeDiagram"),
    ("web ui", "GUINoCodeDiagram"),
    ("the gui", "GUINoCodeDiagram"),
    ("a gui", "GUINoCodeDiagram"),
    ("gui generated", "GUINoCodeDiagram"),
    # Quantum
    ("quantum circuit", "QuantumCircuitDiagram"),
    ("quantum diagram", "QuantumCircuitDiagram"),
    ("quantum", "QuantumCircuitDiagram"),
    ("qiskit", "QuantumCircuitDiagram"),
    ("grover", "QuantumCircuitDiagram"),
    ("shor's", "QuantumCircuitDiagram"),
    ("shor algorithm", "QuantumCircuitDiagram"),
    ("bell state", "QuantumCircuitDiagram"),
    ("hadamard", "QuantumCircuitDiagram"),
    ("cnot", "QuantumCircuitDiagram"),
    ("qubit", "QuantumCircuitDiagram"),
    ("qft", "QuantumCircuitDiagram"),
    ("entangle", "QuantumCircuitDiagram"),
    ("entangled", "QuantumCircuitDiagram"),
    ("entanglement", "QuantumCircuitDiagram"),
    ("superposition", "QuantumCircuitDiagram"),
    ("quantum gate", "QuantumCircuitDiagram"),
    ("bernstein-vazirani", "QuantumCircuitDiagram"),
    ("deutsch-jozsa", "QuantumCircuitDiagram"),
    ("teleportation circuit", "QuantumCircuitDiagram"),
]

# A keyword counts only as whole words ("persona" is not in "personal"); its
# last word may be plural, a gerund or numbered ("personas", "process
# modelling", "bpmn2"), and "diagram" may be spelled "diagramm".
_KEYWORD_TARGET_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(rf"\b{re.escape(token)}{'m?' if token.endswith('diagram') else ''}(?:s|es|l?ing|\d+)?\b"),
        diagram_type,
    )
    for token, diagram_type in KEYWORD_TARGETS
]


def keyword_target_hits(text_lower: str) -> list[tuple[int, str]]:
    """``(position, diagram type)`` of each keyword found in *text_lower*, in
    ``KEYWORD_TARGETS`` order."""
    hits: list[tuple[int, str]] = []
    for pattern, diagram_type in _KEYWORD_TARGET_PATTERNS:
        match = pattern.search(text_lower)
        if match:
            hits.append((match.start(), diagram_type))
    return hits


# ---------------------------------------------------------------------------
# Discriminating pattern rules for implicit diagram-target detection.
#
# Each rule is a (diagram_type, compiled_regex) pair.  Patterns use
# AND-based logic: they require at least one *strong, discriminating*
# signal that unambiguously points to a diagram type.  Generic words
# like "system", "model", "application" are intentionally excluded —
# if none of the patterns match, we fall through to the context fallback
# (active diagram) rather than guessing wrong.
#
# Rules are checked in order; the FIRST match wins (most specific first).
# ---------------------------------------------------------------------------

_IMPLICIT_PATTERNS: list[tuple[str, re.Pattern]] = [
    # ── Quantum (very specific vocabulary — match first) ──
    # Any single quantum-specific term is sufficient.
    (
        "QuantumCircuitDiagram",
        re.compile(
            r"\b(?:quantum|qubits?|qiskit|grover|shor|hadamard|cnot|superposition"
            r"|entangl\w*|qft|teleportation|bell\s*state"
            r"|bernstein|deutsch|gates?)\b",
            re.I,
        ),
    ),
    # ── Object Diagram ──
    ("ObjectDiagram", re.compile(r"\b(?:object\s*instances?|instances?\s+of|runtime\s+objects?|instances)\b", re.I)),
    # ── BPMN (business-process vocabulary — check before State Machine since
    #    "process" appears in both) ──
    (
        "BPMN",
        re.compile(
            r"\b(?:bpmn|business\s+process(?:es)?|process\s+(?:diagram|model|flow)"
            r"|(?:gateway|sequence\s+flow|swimlane|pool)s?"
            r"|(?:create|model|design|draw)\b.{0,30}\bprocess\b.{0,30}\b(?:for|to|that|of)\b)\b",
            re.I,
        ),
    ),
    # ── State Machine (requires state-specific vocabulary) ──
    # Either a strong standalone signal (lifecycle, workflow state, transition)
    # or "state(s)" co-occurring with transition/flow/event/process.
    (
        "StateMachineDiagram",
        re.compile(
            r"\b(?:lifecycle|workflow\s*states?"
            r"|transitions?\b.{0,40}\b(?:states?|status)"
            r"|(?:states?|status)\b.{0,40}\b(?:transitions?|flows?|events?|process))\b",
            re.I,
        ),
    ),
    # ── User Profile (persona / target-user vocabulary) ──
    (
        "UserDiagram",
        re.compile(
            r"\b(?:user\s+profile|user\s+persona|target\s+user|user\s+model"
            r"|personas?\b|audience\s+profile)\b",
            re.I,
        ),
    ),
    # ── Agent Diagram ──
    (
        "AgentDiagram",
        re.compile(
            r"\b(?:multi[- ]?agents?|conversational\s+agents?|chatbots?"
            r"|agents?\b.{0,30}\b(?:intents?|training|reply|response)"
            r"|(?:intents?|training\s+phrases?)\b.{0,30}\b(?:agents?))\b",
            re.I,
        ),
    ),
    # ── GUI / Frontend (must have explicit GUI vocabulary) ──
    (
        "GUINoCodeDiagram",
        re.compile(
            r"\b(?:gui|user\s*interface|wireframes?|no[- ]?code|grapesjs"
            r"|(?:frontend|screens?|pages?|layouts?|dashboards?)\b.{0,30}\b(?:design|create|build|diagram)"
            r"|(?:create|build|design)\b.{0,30}\b(?:frontend|screens?|pages?|layouts?))\b",
            re.I,
        ),
    ),
    # ── Component / Deployment Diagram (diagram-naming phrases only, see
    #    KEYWORD_TARGETS; these add the plural / "uml" spellings) ──
    ("ComponentDiagram", re.compile(r"\b(?:uml\s+)?components?\s+(?:diagram|model)s?\b", re.I)),
    ("DeploymentDiagram", re.compile(r"\b(?:uml\s+)?deployments?\s+(?:diagram|model)s?\b", re.I)),
    # ── Class Diagram (structural vocabulary — checked last among specifics) ──
    # Either a strong standalone signal (structural, domain model) or
    # class/entity co-occurring with attribute/method/relationship.
    (
        "ClassDiagram",
        re.compile(
            r"\b(?:structural|domain\s+model|business\s+model|system\s+model"
            r"|(?:class(?:es)?|entit(?:y|ies))\b.{0,40}\b(?:attributes?|methods?|relationships?|associations?|inheritance)"
            r"|(?:attributes?|methods?|relationships?|associations?|inheritance)\b.{0,40}\b(?:class(?:es)?|entit(?:y|ies)))\b",
            re.I,
        ),
    ),
]


FALLBACK_PRIORITY: tuple[str, ...] = (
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
)


def _collect_explicit_targets(message_lower: str) -> list[str]:
    explicit: list[tuple[int, str]] = []
    seen: set[str] = set()
    for index, diagram_type in keyword_target_hits(message_lower):
        if diagram_type not in seen:
            explicit.append((index, diagram_type))
            seen.add(diagram_type)
    explicit.sort(key=lambda item: item[0])
    return [diagram_type for _, diagram_type in explicit]


def _rank_implicit_targets(message_lower: str) -> list[str]:
    """Match the message against discriminating patterns.

    Unlike the old additive-weight system, each pattern uses AND-based
    logic — it requires a *strong, unambiguous* signal (e.g. "lifecycle"
    alone, or "state" + "transition" together).  Generic words like
    "system" or "model" alone will NOT produce a match; the caller will
    fall through to the context-based fallback instead of guessing.

    Returns matched diagram types in pattern-priority order (most specific
    first).  Typically returns 0 or 1 results; multiple results are
    possible when the message mentions vocabulary from several diagram types.
    """
    matched: list[str] = []
    seen: set[str] = set()
    for diagram_type, pattern in _IMPLICIT_PATTERNS:
        if diagram_type in seen:
            continue
        if pattern.search(message_lower):
            matched.append(diagram_type)
            seen.add(diagram_type)
    return matched


def _normalize_context_type(diagram_type: str | None) -> str | None:
    if isinstance(diagram_type, str) and diagram_type in SUPPORTED_DIAGRAM_TYPES:
        return diagram_type
    return None


def _fallback_diagram_from_context(request: AssistantRequest, last_intent: str | None) -> str:
    # For modify requests, staying on active diagram is generally the safest fallback.
    if last_intent == "modify_model_intent":
        active_type = _normalize_context_type(request.context.active_diagram_type)
        if active_type:
            return active_type

    # For a fresh *creation* with no diagram-type signal at all (no explicit
    # keyword matched, no discriminating pattern matched), default to the
    # structural ClassDiagram rather than inheriting whatever tab happens to be
    # active. "create a model about a library" is a structural request; if the
    # user were sitting on the GUINoCodeDiagram tab left over from an earlier
    # web-app flow, inheriting it would silently route the request into GUI
    # generation and reuse the *old* class diagram instead of building the new
    # model. Genuine GUI / BPMN / state-machine / … creations carry their own
    # vocabulary and are resolved by
    # the keyword/pattern layer *before* ever reaching this fallback, and each
    # operation in a multi-diagram web-app plan carries its own explicit
    # ``diagramType`` — so this only affects the otherwise-ambiguous generic
    # "create a <model/system/app>" case, where the class diagram is the correct
    # backbone to build first.
    if last_intent == "create_complete_system_intent":
        return "ClassDiagram"

    active_type = _normalize_context_type(request.context.active_diagram_type)
    if active_type:
        return active_type

    snapshot = request.context.project_snapshot
    if isinstance(snapshot, dict):
        diagrams = snapshot.get("diagrams")
        if isinstance(diagrams, dict):
            for preferred in FALLBACK_PRIORITY:
                payload = diagrams.get(preferred)
                if payload is None:
                    continue
                if isinstance(payload, list):
                    # Multi-tab: only count as present when at least one tab has content
                    if any(isinstance(d, dict) and isinstance(d.get("model"), dict) and d["model"] for d in payload):
                        return preferred
                elif isinstance(payload, dict):
                    return preferred

    request_type = _normalize_context_type(request.diagram_type)
    if request_type:
        return request_type

    summaries = request.context.diagram_summaries or []
    for item in summaries:
        if not isinstance(item, dict):
            continue
        summary_type = _normalize_context_type(item.get("diagramType"))
        if summary_type:
            return summary_type

    # Last-resort fallback if client context is empty.
    return "ClassDiagram"


def determine_target_diagram_types(
    request: AssistantRequest,
    last_intent: str | None = None,
    max_targets: int = 3,
    llm_target_type: str | None = None,
) -> list[str]:
    """
    Resolve one or more diagram targets for a user message.

    Priority:
    0. The unified classifier's ``target_diagram_type`` (it read the full
       message + the workspace) — the PRIMARY signal when present and valid.
    1. Explicit diagram references in the prompt (ordered by first appearance)
    2. Implicit semantic hints (scored keyword rules)
    3. Active diagram fallback

    The keyword pipeline (1–3) is the fallback for when the LLM left
    ``target_diagram_type`` null. Consuming the classifier verdict fixes
    wrong-diagram routing for natural phrasing (e.g. "add a virtual assistant" → AgentDiagram, "I need
    screens" → GUINoCodeDiagram) that the keyword lists miss.
    """
    message_lower = (request.message or "").lower()
    explicit_targets = _collect_explicit_targets(message_lower)
    implicit_targets = _rank_implicit_targets(message_lower)

    if llm_target_type and llm_target_type in SUPPORTED_DIAGRAM_TYPES:
        # Shadow-log a disagreement so the LLM-vs-keyword verdict is observable.
        keyword_primary = (explicit_targets or implicit_targets or [None])[0]
        if keyword_primary and keyword_primary != llm_target_type:
            logger.info(
                "[diagram-target] LLM=%s keyword=%s -> using LLM",
                llm_target_type,
                keyword_primary,
            )
        # Only diagrams the message explicitly NAMES contribute ADDITIONAL
        # targets ("a class diagram and a state machine"); the LLM verdict
        # leads. Implicit pattern hits are weak vocabulary signals that the
        # classifier already weighed — letting them append a second diagram
        # turned "a class diagram for the system architecture of a hotel"
        # into a class diagram PLUS a component diagram.
        extras = [t for t in explicit_targets if t != llm_target_type]
        return ([llm_target_type] + extras)[:max_targets]

    if explicit_targets:
        return explicit_targets[:max_targets]
    if implicit_targets:
        return implicit_targets[:max_targets]
    fallback = _fallback_diagram_from_context(request, last_intent=last_intent)
    return [fallback]


def determine_target_diagram_type(
    request: AssistantRequest,
    last_intent: str | None = None,
    llm_target_type: str | None = None,
) -> str:
    """
    Resolve a single primary diagram target for the current user message.
    """
    targets = determine_target_diagram_types(
        request, last_intent=last_intent, max_targets=1, llm_target_type=llm_target_type
    )
    return targets[0] if targets else _fallback_diagram_from_context(request, last_intent=last_intent)


def resolve_diagram_id(request: AssistantRequest, target_diagram_type: str) -> str | None:
    if target_diagram_type == request.context.active_diagram_type and request.context.active_diagram_id:
        return request.context.active_diagram_id

    snapshot = request.context.project_snapshot
    if not isinstance(snapshot, dict):
        return None

    diagrams = snapshot.get("diagrams")
    if not isinstance(diagrams, dict):
        return None

    target_diagram = diagrams.get(target_diagram_type)
    if isinstance(target_diagram, list):
        # Multi-tab: use the active index for this type, fall back to first entry.
        idx = (
            request.context.get_active_index(target_diagram_type) if hasattr(request.context, "get_active_index") else 0
        )
        # Try the active index first.
        if 0 <= idx < len(target_diagram) and isinstance(target_diagram[idx], dict):
            diagram_id = target_diagram[idx].get("id")
            if isinstance(diagram_id, str):
                return diagram_id
        # Fallback: return the id of the first dict entry found.
        for d in target_diagram:
            if isinstance(d, dict):
                diagram_id = d.get("id")
                if isinstance(diagram_id, str):
                    return diagram_id
    elif isinstance(target_diagram, dict):
        diagram_id = target_diagram.get("id")
        if isinstance(diagram_id, str):
            return diagram_id
    return None
