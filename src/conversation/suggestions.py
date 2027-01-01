"""Contextual suggestion engine for the modeling assistant.

Generates relevant next-step actions based on what the user just did,
what diagrams exist, and what's available.
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Per-diagram-type suggestion pools
# ------------------------------------------------------------------

# Each entry: (label, prompt)
# Pools are ordered by relevance; the engine picks from these based on
# context and available diagrams.

# Modeling follow-ups (BESSER-PEARL/BESSER#747): after it builds or edits a
# diagram, the next steps the small widget offers are about the model (refine,
# review, explain, extend), never a "Generate ..." button; generation stays one
# sentence away and the editor's own Generate menu is right there. The agentic
# interface (the drawer) adds "Generate the code" first after a complete class
# diagram (get_suggested_actions).
#
# - "Review the model" sends the ``wme:review-spec`` sentinel, which the
#   frontend intercepts to CLOSE the assistant drawer so the user sees the
#   diagram on the canvas — it is never relayed to the agent.
# - "Explain the specs" is relayed like any chip; its wording routes to
#   describe_model, which streams a plain-language overview of the model.
_REVIEW_MODEL = ("Review the model", "wme:review-spec")
# The agentic interface (the assistant drawer, clientMode "workspace") offers
# generation first after a complete class diagram; #747 asked for the small
# widget only, which keeps the modeling follow-ups above.
_GENERATE_CODE = ("Generate the code", "generate the application")
_AGENTIC_CLIENT_MODE = "workspace"
# After a class diagram the classifier left without screens (an unclear "is this
# a web app?" request, modeling-agent#129), the screens are one click away
# instead of being built on a guess. The prompt is the classifier's own example
# of a GUI-diagram request.
_CREATE_SCREENS = ("Create the screens", "create the screens for my model")
_EXPLAIN_SPECS = (
    "Explain the specs",
    "Give me a plain-language overview of my current model — the "
    "main entities and how they relate, in plain words (no "
    "multiplicity jargon).",
)

_CLASS_DIAGRAM_COMPLETE = [
    _EXPLAIN_SPECS,
    _REVIEW_MODEL,
]

_CLASS_DIAGRAM_MODIFY = [
    ("Describe my diagram", "describe my diagram"),
    _REVIEW_MODEL,
]

_STATE_MACHINE_SUGGESTIONS = [
    ("Add more states", "add a new state"),
    ("Add a transition", "add a transition between states"),
    ("Describe my state machine", "describe my state machine"),
]

# The editor opens the GUI tab on ``action: "open-gui"``, whatever the label is
# translated to; the empty prompt is never sent.
_SEE_GUI = ("See GUI", "", "open-gui")

_GUI_SUGGESTIONS_WITH_CLASS = [
    ("Describe my GUI", "describe my gui"),
    _SEE_GUI,
]

_GUI_SUGGESTIONS_WITHOUT_CLASS = [
    ("Create the backend model", "create a class diagram for this GUI"),
    _SEE_GUI,
]

_AGENT_SUGGESTIONS = [
    ("Add more intents", "add a new intent"),
    ("Describe my agent", "describe my agent"),
]

_OBJECT_DIAGRAM_SUGGESTIONS = [
    ("Describe my object diagram", "describe my object diagram"),
]

_QUANTUM_SUGGESTIONS = [
    ("Add more gates", "add more quantum gates"),
    ("Describe my circuit", "describe my quantum circuit"),
]

_BPMN_SUGGESTIONS = [
    ("Add a step", "add a task to the process"),
    ("Add a decision", "add an exclusive gateway"),
    ("Describe my process", "describe my bpmn process"),
    ("Regenerate with more detail", "Regenerate the current BPMN process with more detail and intermediate steps."),
]

_USER_PROFILE_SUGGESTIONS = [
    ("Add a competence", "add a Language box for French at C1"),
    ("Refine a criterion", "set the age criterion to >= 21"),
    ("Add accessibility needs", "add an Accessibility box"),
    ("Describe my user profile", "describe my user profile"),
]

_COMPONENT_SUGGESTIONS = [
    ("Add an agent component", "add an agent component"),
    ("Connect components", "add a dependency between components"),
    ("Describe the architecture", "describe my component diagram"),
]

_DEPLOYMENT_SUGGESTIONS = [
    ("Add a deployment node", "add a cloud deployment node"),
    ("Place an artifact", "place a new artifact on a cloud node"),
    ("Describe the topology", "describe my deployment diagram"),
]

# Maps generator keys to friendly artifact display names (used in post-spec messages
# and button labels).
GENERATOR_ARTIFACT_LABELS: Dict[str, str] = {
    "sql": "database",
    "sqlalchemy": "database",
    "web_app": "web app",
    "django": "Django app",
    "backend": "backend",
    "rest_api": "REST API",
    "python": "Python classes",
    "java": "Java classes",
    "pydantic": "Pydantic models",
    "jsonschema": "JSON Schema",
    "smartdata": "Smart Data model",
    "rdf": "RDF vocabulary",
    "agent": "BESSER agent",
    "qiskit": "Qiskit circuit",
}

# Maps generator keys to the prompt that reliably routes back into that generator.
_GENERATOR_PROMPTS: Dict[str, str] = {
    "sql": "generate sql",
    "sqlalchemy": "generate sqlalchemy",
    "web_app": "generate web app",
    "django": "generate django",
    "backend": "generate backend",
    "rest_api": "generate rest api",
    "python": "generate python",
    "java": "generate java",
    "pydantic": "generate pydantic",
    "jsonschema": "generate json schema",
    "smartdata": "generate smartdata",
    "rdf": "generate rdf",
    "agent": "generate agent",
    "qiskit": "generate qiskit",
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _has_diagram(available_diagrams: Optional[List[str]], diagram_type: str) -> bool:
    """Check whether a specific diagram type exists in the workspace."""
    if not available_diagrams:
        return False
    return diagram_type in available_diagrams


def _build_actions(candidates: List[tuple], limit: int = 4) -> List[Dict[str, str]]:
    """Convert (label, prompt[, action]) tuples into action dicts, capped at *limit*."""
    actions: List[Dict[str, str]] = []
    for label, prompt, *action in candidates[:limit]:
        actions.append({"label": label, "prompt": prompt, **({"action": action[0]} if action else {})})
    return actions


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def get_change_suggestions(
    result: Dict[str, Any], available_diagrams: Optional[List[str]] = None, limit: int = 2,
) -> List[Dict[str, str]]:
    """Next steps that follow from the edits of a class diagram that were just sent.

    Read from the edits themselves (``result`` is the ``modify_model`` reply),
    never from the wording of the request: a new class nothing links yet, an
    enumeration no attribute uses yet, and, in a project with screens, what the
    screens do not show yet.
    """
    mods = result.get("modifications")
    mods = mods if isinstance(mods, list) else [result.get("modification")]
    mods = [m for m in mods if isinstance(m, dict) and isinstance(m.get("changes"), dict)]
    if not mods:
        return []

    def text(value: Any) -> str:
        return value.strip() if isinstance(value, str) else ""

    def target(mod: Dict[str, Any]) -> Dict[str, Any]:
        return mod["target"] if isinstance(mod.get("target"), dict) else {}

    added = [m["changes"] for m in mods if m.get("action") == "add_class" and text(m["changes"].get("className"))]
    classes = [text(c["className"]) for c in added if not c.get("isEnumeration")]
    enumerations = [text(c["className"]) for c in added if c.get("isEnumeration")]
    linked = {
        text(target(m).get(key)).lower()
        for m in mods if m.get("action") == "add_relationship" for key in ("sourceClass", "targetClass")
    }
    used_types = {
        text(a.get("type")).lower()
        for m in mods
        for a in ([m["changes"]] if m.get("action") in ("add_attribute", "modify_attribute") else m["changes"].get("attributes") or [])
        if isinstance(a, dict)
    }
    has_screens = _has_diagram(available_diagrams, "GUINoCodeDiagram")

    candidates: List[tuple] = []
    for name in classes:
        if name.lower() not in linked:
            candidates.append((f"Connect {name}", f"connect {name} to the classes it relates to"))
    for name in enumerations:
        if name.lower() not in used_types:
            candidates.append((f"Use {name}", f"add an attribute of type {name} to the class it describes"))
    if has_screens:
        for name in classes:
            candidates.append((f"Add a page for {name}", f"add a page to the screens that lists and edits {name}"))
        for mod in mods:
            owner, member = text(target(mod).get("className")), text(mod["changes"].get("name"))
            if mod.get("action") == "add_attribute" and owner and member and mod["changes"].get("type"):
                candidates.append((f"Show {member} on the screens", f"show {member} of {owner} on the screens of {owner}"))
    return _build_actions(candidates, limit=limit)


def get_artifact_label(detected_generator: Optional[str]) -> str:
    """Return the friendly artifact label for a generator type (e.g. 'sql' → 'database')."""
    return GENERATOR_ARTIFACT_LABELS.get(detected_generator, "application") if detected_generator else "application"


def get_post_spec_suggestions(
    detected_generator: Optional[str], label: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Artifact-aware buttons for a generation the USER asked for.

    Only for a request that itself asked to generate (a paused "design X and
    generate Y" plan, a web-app build): a plain modeling reply never offers
    generation (BESSER-PEARL/BESSER#747) and uses :func:`get_suggested_actions`.

    The primary button names the generator's artifact (sql → 'database'), or
    'application' without a generator. ``label`` names a non-web target instead
    ("native mobile app"); the prompt stays the generic one.
    """
    label = label or get_artifact_label(detected_generator)
    prompt = _GENERATOR_PROMPTS.get(detected_generator, "generate the application") if detected_generator else "generate the application"
    return [
        {"label": f"Generate {label}", "prompt": prompt},
        {"label": _EXPLAIN_SPECS[0], "prompt": _EXPLAIN_SPECS[1]},
        {"label": _REVIEW_MODEL[0], "prompt": _REVIEW_MODEL[1]},
    ]


def get_suggested_actions(
    diagram_type: str,
    operation_mode: str,
    available_diagrams: Optional[List[str]] = None,
    model_summary: Optional[Dict[str, Any]] = None,
    generator_type: Optional[str] = None,
    client_mode: Optional[str] = None,
    non_web_target: bool = False,
    screens_planned: bool = False,
) -> List[Dict[str, str]]:
    """Return a list of suggested next actions.

    Each action is a dict with:
      - ``label``: Human-readable display text
      - ``prompt``: Message the chip sends (empty only with ``action``)
      - ``action`` (optional): what the editor does instead of sending, e.g. ``"open-gui"``

    Returns up to 4 of the most relevant suggestions based on the diagram
    type, what operation just completed, and which diagrams already
    exist in the project.

    Context-aware: when ``model_summary`` includes element names, suggestions
    reference actual classes/states by name for a more personalized UX.

    Args:
        diagram_type: The diagram type that was just operated on.
        operation_mode: The mode of the operation that just completed.
        available_diagrams: List of diagram type strings in the project.
        model_summary: Optional dict with model metadata for context-aware suggestions.
        generator_type: If the last action was code generation, the generator used.
        client_mode: The surface that sent the request: ``"workspace"`` (the drawer,
            the agentic interface) puts "Generate the code" first after a complete
            class diagram; ``"widget"`` or unknown keeps modeling follow-ups only.
        non_web_target: The project's target (stated or remembered) is an API or a
            non-web platform; the GUI editor designs web pages, so no screens are offered.
        screens_planned: This request's plan already builds the GUI diagram.

    After a complete class diagram, "Create the screens" is offered (after the
    explain and review chips) when the project has no GUI diagram, none is
    planned and the target is neither an API nor a non-web platform.
    """
    actions = _modeling_suggestions(diagram_type, operation_mode, available_diagrams, model_summary, generator_type)
    if diagram_type != "ClassDiagram" or operation_mode != "complete_system":
        return actions
    candidates = [(a["label"], a["prompt"], *([a["action"]] if "action" in a else [])) for a in actions]
    if not (generator_type or non_web_target or screens_planned
            or _has_diagram(available_diagrams, "GUINoCodeDiagram")):
        candidates.insert(min(2, len(candidates)), _CREATE_SCREENS)
    if client_mode == _AGENTIC_CLIENT_MODE:
        candidates.insert(0, _GENERATE_CODE)
    return _build_actions(candidates)


def _modeling_suggestions(
    diagram_type: str,
    operation_mode: str,
    available_diagrams: Optional[List[str]],
    model_summary: Optional[Dict[str, Any]],
    generator_type: Optional[str],
) -> List[Dict[str, str]]:
    """The follow-ups every surface offers: see :func:`get_suggested_actions`."""
    if not diagram_type and not generator_type:
        return []

    # --- Post-generation suggestions ---
    if operation_mode == "generation" or generator_type:
        return _suggestions_after_generation(generator_type)

    # --- Context-aware suggestions using model content ---
    if model_summary:
        context_suggestions = _context_aware_suggestions(
            diagram_type, operation_mode, model_summary, available_diagrams,
        )
        if context_suggestions:
            return context_suggestions

    # --- Diagram-specific suggestions ---
    handler = _DIAGRAM_SUGGESTION_HANDLERS.get(diagram_type)
    if handler is not None:
        return handler(operation_mode, available_diagrams)

    # Fallback: generic next-step suggestions
    return _build_actions([
        ("Describe my diagram", "describe my diagram"),
    ])


# ------------------------------------------------------------------
# Diagram-specific suggestion builders
# ------------------------------------------------------------------

def _suggestions_for_class_diagram(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    if operation_mode == "modify_model":
        return _build_actions(_CLASS_DIAGRAM_MODIFY)
    # complete_system or other
    return _build_actions(_CLASS_DIAGRAM_COMPLETE)


def _suggestions_for_state_machine(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_STATE_MACHINE_SUGGESTIONS)


def _suggestions_for_gui(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    if _has_diagram(available_diagrams, "ClassDiagram"):
        return _build_actions(_GUI_SUGGESTIONS_WITH_CLASS)
    return _build_actions(_GUI_SUGGESTIONS_WITHOUT_CLASS)


def _suggestions_for_agent(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_AGENT_SUGGESTIONS)


def _suggestions_for_object_diagram(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_OBJECT_DIAGRAM_SUGGESTIONS)


def _suggestions_for_quantum(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_QUANTUM_SUGGESTIONS)


def _suggestions_for_bpmn(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_BPMN_SUGGESTIONS)

def _suggestions_for_component(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_COMPONENT_SUGGESTIONS)


def _suggestions_for_deployment(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_DEPLOYMENT_SUGGESTIONS)


def _suggestions_for_user_profile(
    operation_mode: str,
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    return _build_actions(_USER_PROFILE_SUGGESTIONS)


_DIAGRAM_SUGGESTION_HANDLERS = {
    "ClassDiagram": _suggestions_for_class_diagram,
    "StateMachineDiagram": _suggestions_for_state_machine,
    "GUINoCodeDiagram": _suggestions_for_gui,
    "AgentDiagram": _suggestions_for_agent,
    "ObjectDiagram": _suggestions_for_object_diagram,
    "QuantumCircuitDiagram": _suggestions_for_quantum,
    "BPMN": _suggestions_for_bpmn,
    "UserDiagram": _suggestions_for_user_profile,
    "ComponentDiagram": _suggestions_for_component,
    "DeploymentDiagram": _suggestions_for_deployment,
}


# ------------------------------------------------------------------
# Post-generation suggestions
# ------------------------------------------------------------------

def _suggestions_after_generation(generator_type: Optional[str]) -> List[Dict[str, str]]:
    """Suggestions shown after a code-generation step."""
    candidates: List[tuple] = []

    # Suggest a different generator than the one just used
    alt_generators = {
        "python": ("Generate SQL", "generate sql"),
        "django": ("Generate SQLAlchemy", "generate sqlalchemy"),
        "sql": ("Generate Python code", "generate python"),
        "sqlalchemy": ("Generate Django", "generate django"),
        "qiskit": ("Add more gates", "add more quantum gates"),
        "agent": ("Add more intents", "add a new intent"),
    }
    gen_key = (generator_type or "").lower()
    alt = alt_generators.get(gen_key)
    if alt:
        candidates.append(alt)
    else:
        candidates.append(("Generate another format", "generate sql"))

    candidates.append(("Describe my diagram", "describe my diagram"))

    return _build_actions(candidates)


# ------------------------------------------------------------------
# Formatting helper for text messages
# ------------------------------------------------------------------

def _context_aware_suggestions(
    diagram_type: str,
    operation_mode: str,
    model_summary: Dict[str, Any],
    available_diagrams: Optional[List[str]],
) -> List[Dict[str, str]]:
    """Generate context-aware suggestions using actual model content.

    When element names are available from the model summary, suggestions
    reference them by name for a personalized experience.
    """
    element_names = model_summary.get("element_names", [])
    element_count = model_summary.get("element_count", 0)
    relationship_count = model_summary.get("relationship_count", 0)

    if not element_names:
        return []  # Fall through to static suggestions

    candidates: List[tuple] = []

    if diagram_type == "ClassDiagram":
        # Modeling next steps only (#747): explain or review the model, then
        # a context-aware tweak that references the user's own classes.
        candidates.append(_EXPLAIN_SPECS)
        candidates.append(_REVIEW_MODEL)
        if relationship_count == 0 and element_count > 1:
            candidates.append(
                ("Add relationships", "add relationships between my classes")
            )
        elif element_names and operation_mode == "complete_system":
            first_class = element_names[0]
            candidates.append(
                (f"Add attributes to {first_class}", f"add more attributes to {first_class}")
            )

    elif diagram_type == "StateMachineDiagram":
        if element_names:
            first_state = element_names[0]
            candidates.append(
                (f"Add transitions from {first_state}", f"add a transition from {first_state}")
            )
        candidates.append(("Describe my state machine", "describe my state machine"))

    if not candidates:
        return []

    return _build_actions(candidates, limit=4)
