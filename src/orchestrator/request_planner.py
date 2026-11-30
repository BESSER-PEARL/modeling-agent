"""Turns the classifier's verdict into an ordered list of operations.

The classifier names the diagrams a request is about and the generator it asks
to run afterwards. This module adds only what follows from facts: build order,
prerequisite diagrams the workspace lacks, and the web-app route. It never
reads the user's wording.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Set, get_args

from protocol.types import AssistantRequest, SUPPORTED_DIAGRAM_TYPES
from routing.generation_signals import GENERATOR_PREREQUISITES
from routing.unified_classifier import _PLAN_GENERATOR_TYPES

from .workspace_orchestrator import default_diagram_type

logger = logging.getLogger(__name__)

# Generators that run on diagrams: a plan step. Export, deploy and the GitHub
# save are actions of their own, never a step after a build.
ALLOWED_GENERATORS: Set[str] = set(get_args(_PLAN_GENERATOR_TYPES))

# Diagrams the from-scratch web-app route builds.
_WEB_APP_ROUTE_DIAGRAMS = {"ClassDiagram", "GUINoCodeDiagram"}

_DIAGRAM_LABELS = {
    "ClassDiagram": "class diagram",
    "ObjectDiagram": "object diagram",
    "StateMachineDiagram": "state machine",
    "AgentDiagram": "agent",
    "GUINoCodeDiagram": "GUI",
    "QuantumCircuitDiagram": "quantum circuit",
    "BPMN": "BPMN process",
    "UserDiagram": "user profile",
    "ComponentDiagram": "component diagram",
    "DeploymentDiagram": "deployment diagram",
}


def _tab_has_content(tab: Any) -> bool:
    """True when a diagram tab holds something the user or the assistant made.

    A new editor project sends every tab with a model that is a non-empty dict
    without content, so a non-empty dict proves nothing. Any element counts:
    this is not ``is_diagram_nontrivial``, which skips small diagrams.
    """
    if not isinstance(tab, dict):
        return False
    # A legacy entry is the model itself; an entry with a "model" key is judged by it.
    model = tab["model"] if "model" in tab else tab
    if not isinstance(model, dict) or not model:
        return False
    if "pages" in model:
        # GUI: the editor's default tab is one page with no components, and
        # its screens are still to be built.
        return any(
            isinstance(frame, dict)
            and isinstance(frame.get("component"), dict)
            and bool(frame["component"].get("components"))
            for page in model.get("pages") or []
            if isinstance(page, dict)
            for frame in page.get("frames") or []
        )
    if "cols" in model:
        # Quantum circuit: any gate counts; 1 marks an empty cell.
        return any(
            not isinstance(column, list) or any(cell not in (1, None) for cell in column)
            for column in model.get("cols") or []
        )
    # UML-family models and the knowledge graph: any element counts.
    content = [model[key] for key in ("elements", "relationships", "nodes", "edges") if key in model]
    return any(content) if content else True


def _get_workspace_diagram_types(request: AssistantRequest) -> Set[str]:
    """Return the set of diagram types already present (with content) in the workspace.

    Judged from the project snapshot: a type is present when one of its tabs
    has content. Diagram summaries carry no content, so they stand in only
    when no snapshot was sent.
    """
    snapshot = request.context.project_snapshot
    diagrams = snapshot.get("diagrams") if isinstance(snapshot, dict) else None
    if isinstance(diagrams, dict):
        return {
            diagram_type
            for diagram_type, payload in diagrams.items()
            if any(
                _tab_has_content(tab)
                for tab in (payload if isinstance(payload, list) else [payload])
            )
        }
    existing: Set[str] = set()
    for summary in (request.context.diagram_summaries or []):
        if isinstance(summary, dict):
            dt = summary.get("diagramType")
            if isinstance(dt, str):
                existing.add(dt)
    return existing


def _with_prerequisites(
    operations: List[Dict[str, Any]],
    request: AssistantRequest,
) -> List[Dict[str, Any]]:
    """Add the diagrams a step needs and neither the workspace nor the plan has.

    A generator needs its diagrams (``GENERATOR_PREREQUISITES``). Screens bind
    to the class diagram: without one the GUI handler invents its own entities.
    The class diagram is built first, generation last.
    """
    available = _get_workspace_diagram_types(request) | {
        op["diagramType"] for op in operations if op["type"] == "model"
    }
    added: List[Dict[str, Any]] = []
    for op in operations:
        if op["type"] == "generation":
            needed = GENERATOR_PREREQUISITES.get(op["generatorType"], [])
        elif op["diagramType"] == "GUINoCodeDiagram" and op["mode"] == "complete_system":
            needed = ["ClassDiagram"]
        else:
            continue
        for diagram_type in needed:
            if diagram_type not in available:
                available.add(diagram_type)
                added.append({
                    "type": "model",
                    "diagramType": diagram_type,
                    "mode": "complete_system",
                    "request": f"create {diagram_type} for: {request.message.strip()}",
                })
    models = added + [op for op in operations if op["type"] == "model"]
    models.sort(key=lambda op: op["diagramType"] != "ClassDiagram")  # stable: class diagram first
    return models + [op for op in operations if op["type"] == "generation"]


def _step_request(message: str, diagram_type: str, targets: Sequence[str], web_app_route: bool) -> str:
    """What one model step is asked to build: the user's message, plus which
    part of it this step covers when the plan has several."""
    if len(targets) == 1:
        return message
    if web_app_route and diagram_type == "ClassDiagram":
        return (
            f"create a class diagram for: {message}\n"
            "Model the domain data only. The screens are built in the next "
            "step, so add no UI, screen or view classes."
        )
    if web_app_route:
        return f"create a GUI for: {message}"
    return (
        f"{message}\n\n"
        f"This step covers only the {_DIAGRAM_LABELS.get(diagram_type, diagram_type)}. "
        "The other diagrams this request names are handled in their own steps."
    )


def verdict_targets(verdict: Any, request: AssistantRequest, default_mode: str) -> List[str]:
    """The diagrams a verdict asks for, the main one first.

    A verdict may leave ``target_diagram_type`` unset (stay on the open
    diagram) and still name further ones: the default diagram then leads, so
    its part of the request is not dropped.
    """
    main = getattr(verdict, "target_diagram_type", None)
    further = list(getattr(verdict, "also_diagram_types", None) or [])
    if not main and further:
        main = default_diagram_type(request, default_mode)
    return [target for target in [main, *further] if target]


def plan_assistant_operations(
    request: AssistantRequest,
    default_mode: str,
    targets: Optional[Sequence[str]] = None,
    then_generate: Optional[str] = None,
    app_target_kind: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Build an ordered operation plan for a create or modify request.

    Returns operations shaped as:
    - {"type":"model","diagramType":"...","mode":"complete_system|modify_model","request":"..."}
    - {"type":"generation","generatorType":"...","config":{...}}

    ``targets`` are the diagrams the classifier named, the main one first
    (none: the modify default is the open diagram, the create default the
    class diagram). ``then_generate`` is the generator the same message asks
    to run once the model is built. ``app_target_kind`` is the classifier's
    target for this project (``web_app`` / ``backend`` / ``other``); ``other``
    never adds the web GUI on its own, but keeps it when it is the main target.
    """
    named = list(dict.fromkeys(t for t in (targets or []) if t in SUPPORTED_DIAGRAM_TYPES))
    main_target = named[0] if named else None
    if app_target_kind == "other":
        # The GUI editor designs web pages: a native, desktop or CLI app is
        # built from the class diagram by the smart generator instead. Screens
        # the user asked for by name (the main target) are still built.
        if default_mode == "complete_system" and main_target != "GUINoCodeDiagram":
            named = [t for t in named if t != "GUINoCodeDiagram"]
        then_generate = None if then_generate == "web_app" else then_generate
    if not named:
        named = [default_diagram_type(request, default_mode)]
    message = (request.message or "").strip()

    # A new app that asks for screens: data model, then screens, then the app.
    web_app_route = (
        default_mode == "complete_system"
        and app_target_kind != "other"
        and set(named) == _WEB_APP_ROUTE_DIAGRAMS
        and not _WEB_APP_ROUTE_DIAGRAMS & _get_workspace_diagram_types(request)
    )
    operations: List[Dict[str, Any]] = [
        {
            "type": "model",
            "diagramType": diagram_type,
            "mode": default_mode,
            "request": _step_request(message, diagram_type, named, web_app_route),
        }
        for diagram_type in named
    ]
    generator = "web_app" if web_app_route and not then_generate else then_generate
    if generator in ALLOWED_GENERATORS:
        operations.append({"type": "generation", "generatorType": generator, "config": {}})

    operations = _with_prerequisites(operations, request)
    logger.debug("Plan: %s", json.dumps(operations))
    return operations
