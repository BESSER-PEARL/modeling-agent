"""
Component Diagram Handler
Handles generation and modification of UML Component Diagrams.

Elements: Subsystem (container), Component.
Relationships: ComponentDependency.
Stereotypes follow the editor's agentic-tokens.ts vocabulary (see
``schemas.component_diagram``). Positions are NOT generated here — the WME
converter places the elements.

The editor's converter throws, and BESSER refuses to export, when a typed
dependency's endpoints break the Component profile, so the LLM's dependencies
are fitted to it after every call and each change is listed in the reply.
"""

import logging
import re
from typing import Any

from prompts import component_diagram as component_prompts
from protocol.actions import Action, assistant_message
from schemas import ComponentModificationResponse, SystemComponentSpec
from schemas.component_diagram import CAPABILITY_TOKENS, RETIRED_EDGE_KIND_TOKENS

from ..core.architecture_handler import ArchitectureDiagramHandler

logger = logging.getLogger(__name__)

# The agent roles BESSER reads (the editor offers the first two).
_AGENT_ROLES = ("solution", "supervision", "consensus", "collaboration", "none")
# A retired kind's successor, used only when the endpoints fit it as they are.
_RETIRED_SUCCESSORS = {"has": "knows", "revises": "submits", "delegates": "supervises"}
_DIRECTED_ROLES = {"supervises": ("supervision", "solution"), "submits": ("solution", "supervision")}
_KIND_RULES = {
    "knows": "goes from an agent to a skill",
    "uses": "goes from an agent to an llm, db, rag or tool",
    "supervises": "goes from a supervision agent to a solution agent",
    "submits": "goes from a solution agent to a supervision agent",
    "collaborates": "connects two agents with the same role",
}


def _tokens(stereotype: Any) -> list[str]:
    """A stereotype's tokens, split as the editor's ``stereotypeTokens`` splits them."""
    return [token.strip("«»\"'") for token in re.split(r"[,\s]+", str(stereotype or "").lower())]


def _profile_type(stereotype: Any) -> str | None:
    """The capability or agent role a stereotype names."""
    tokens = _tokens(stereotype)
    for vocabulary in (CAPABILITY_TOKENS, _AGENT_ROLES):
        found = next((token for token in vocabulary if token in tokens), None)
        if found:
            return found
    return None


def _fits(kind: str, source: str | None, target: str | None) -> bool:
    """BESSER's AgenticEdge endpoint and role rules; the caller checks that collaborators differ."""
    if source not in _AGENT_ROLES:
        return False
    if kind == "knows":
        return target == "skill"
    if kind == "uses":
        return target != "skill" and target not in _AGENT_ROLES
    if kind == "collaborates":
        return source == target
    return (source, target) == _DIRECTED_ROLES.get(kind)


def _fit_kind(kind: str | None, source: str | None, target: str | None) -> tuple[str | None, bool, str]:
    """(kind, reversed, why) for one dependency; kind None is a plain dependency, why '' means unchanged."""
    if kind is None or _fits(kind, source, target):
        return kind, False, ""
    if kind in RETIRED_EDGE_KIND_TOKENS:
        successor = _RETIRED_SUCCESSORS.get(kind)
        if successor and _fits(successor, source, target):
            return successor, False, f"«{kind}» is retired; it is now «{successor}»"
        return None, False, f"«{kind}» is retired; it is now a plain dependency"
    if kind in _DIRECTED_ROLES and _fits(kind, target, source):
        return kind, True, f"«{kind}» {_KIND_RULES[kind]}; I reversed it"
    other = {"knows": "uses", "uses": "knows"}.get(kind)
    if other and _fits(other, source, target):
        return other, False, f"«{kind}» {_KIND_RULES[kind]}; it is now «{other}»"
    return None, False, f"«{kind}» {_KIND_RULES[kind]}; it is now a plain dependency"


def _fit_dependencies(spec: dict[str, Any]) -> list[str]:
    """Fit a generated spec's dependencies to the Component profile in place; one note per change."""
    names: dict[str, str] = {}
    types: dict[str, str | None] = {}
    for sub in spec.get("subsystems") or []:
        names[sub["id"]], types[sub["id"]] = sub.get("name") or sub["id"], "subsystem"
    for comp in spec.get("components") or []:
        names[comp["id"]], types[comp["id"]] = comp.get("name") or comp["id"], _profile_type(comp.get("stereotype"))
    notes: list[str] = []
    kept: list[dict[str, Any]] = []
    collaborations: dict[frozenset, dict[str, Any]] = {}
    for dep in spec.get("dependencies") or []:
        source, target = dep.get("source"), dep.get("target")
        if source not in names or target not in names:
            kept.append(dep)  # the editor skips a dependency it cannot place
            continue
        if dep.get("stereotype") == "collaborates" and source == target:
            notes.append(f"{names[source]}: dropped a collaboration with itself.")
            continue
        kind, flip, why = _fit_kind(dep.get("stereotype"), types[source], types[target])
        if why:
            notes.append(f"{names[source]} → {names[target]}: {why}.")
        if flip:
            dep["source"], dep["target"] = target, source
        dep["stereotype"] = kind
        if kind != "collaborates":
            dep["collaborationDirection"] = None
        else:
            first = collaborations.get(frozenset((source, target)))
            if first is not None:
                if first["source"] != source or dep.get("collaborationDirection") == "reciprocal":
                    first["collaborationDirection"] = "reciprocal"
                notes.append(f"{names[source]} ↔ {names[target]}: merged a second collaboration into the first.")
                continue
            # The editor copies a null direction onto the edge, which the backend rejects.
            dep["collaborationDirection"] = dep.get("collaborationDirection") or "reciprocal"
            collaborations[frozenset((source, target))] = dep
        kept.append(dep)
    spec["dependencies"] = kept
    return notes


def _with_notes(message: str, notes: list[str]) -> str:
    if not notes:
        return message
    listed = "\n".join(f"- {note}" for note in notes)
    return f"{message}\n\nI adjusted these dependencies to fit the Component profile:\n{listed}"


class ComponentDiagramHandler(ArchitectureDiagramHandler):
    """Handler for UML Component Diagram generation and modification."""

    _LABEL = "component diagram"
    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that component diagram. Please try again or rephrase your request."
    _SYSTEM_SCHEMA = SystemComponentSpec
    _MODIFICATION_SCHEMA = ComponentModificationResponse
    _MODIFY_SYSTEM_PROMPT = component_prompts.MODIFY_SYSTEM_PROMPT_COMPONENT
    _MODIFY_EXAMPLES = "*'add a UserService component to the Backend subsystem'* or *'rename LLM to GPT-4o'*"
    _REF_ADD_ACTIONS = {"add_component": "Component", "add_subsystem": "Subsystem"}
    _REF_NAMED_TYPES = frozenset({"Component", "Subsystem"})

    def get_diagram_type(self) -> str:
        return "ComponentDiagram"

    def _build_system(self, *args, **kwargs) -> dict[str, Any]:
        result = super()._build_system(*args, **kwargs)
        notes = _fit_dependencies(result["systemSpec"])
        if notes:
            logger.warning(f"[ComponentDiagram] Fitted {len(notes)} generated dependencies to the profile")
        result["message"] = _with_notes(result["message"], notes)
        return result

    def _build_modification(
        self,
        user_request: str,
        current_model: dict[str, Any] | None = None,
        *,
        prepared=None,
        **kwargs,
    ) -> dict[str, Any]:
        elements, user_prompt = prepared
        notes: list[str] = []
        relationships = current_model.get("relationships") if isinstance(current_model, dict) else None
        fitted: list[list[dict[str, Any]]] = []

        def fit(mods: list[dict[str, Any]]) -> list[dict[str, Any]]:
            fitted.append(self._fit_added_dependencies(mods, elements, relationships, notes))
            return fitted[-1]

        try:
            result = self._execute_modification(
                user_prompt,
                self._MODIFY_SYSTEM_PROMPT,
                self._MODIFICATION_SCHEMA,
                elements=elements,
                post_processor=fit,
            )
        except ValueError:
            if fitted and not fitted[-1] and notes:  # every change was a dependency the profile does not allow
                return assistant_message(_with_notes("I left the diagram unchanged.", notes))
            raise
        if notes:
            logger.warning(f"[ComponentDiagram] Fitted {len(notes)} added dependencies to the profile")
        result = self._validate_mod_refs(result, elements)
        if result.get("action") == Action.MODIFY_MODEL:
            result["message"] = _with_notes(result.get("message") or "", notes)
        return result

    def _fit_added_dependencies(
        self,
        mods: list[dict[str, Any]],
        elements: dict[str, Any],
        relationships: Any,
        notes: list[str],
    ) -> list[dict[str, Any]]:
        """Fit each add_dependency to the profile, with the roles as the batch leaves them before it."""
        known: dict[str, list[Any]] = {}  # id or lowercased name -> [key, type, name]

        def register(entry: list[Any], *refs: str | None) -> None:
            for ref in refs:
                if ref:
                    known[ref] = known[ref.strip().lower()] = entry

        def lookup(ref: str | None) -> list[Any] | None:
            return (known.get(ref) or known.get(ref.strip().lower())) if ref else None

        for key, el in (elements or {}).items():
            if isinstance(el, dict) and el.get("type") in ("Component", "Subsystem"):
                kind = "subsystem" if el["type"] == "Subsystem" else _profile_type(el.get("stereotype"))
                register([key, kind, el.get("name") or key], key, el.get("name"))
        collaborations = {
            ((rel.get("source") or {}).get("element"), (rel.get("target") or {}).get("element"))
            for rel in (relationships.values() if isinstance(relationships, dict) else ())
            if isinstance(rel, dict)
            and rel.get("type") == "ComponentDependency"
            and "collaborates" in _tokens(rel.get("stereotype"))
        }

        kept = []
        for mod in mods:
            action, target, changes = mod.get("action"), mod.get("target") or {}, mod.get("changes") or {}
            if action in ("add_component", "add_subsystem"):
                name = target.get("elementName") or changes.get("name")
                if name:
                    # The editor's modifier gives a new component the solution role by default.
                    stereotype = "subsystem" if action == "add_subsystem" else changes.get("stereotype") or "solution"
                    register([name.strip().lower(), _profile_type(stereotype) or stereotype, name], name)
            elif action == "modify_element":
                entry = lookup(target.get("elementId") or target.get("elementName"))
                if entry is not None:
                    if changes.get("stereotype"):
                        entry[1] = _profile_type(changes["stereotype"])
                    if changes.get("name"):
                        entry[2] = changes["name"]
                        register(entry, changes["name"])
            elif action == "add_dependency" and not self._fit_added_dependency(changes, lookup, collaborations, notes):
                continue
            kept.append(mod)
        return kept

    @staticmethod
    def _fit_added_dependency(changes: dict[str, Any], lookup, collaborations: set, notes: list[str]) -> bool:
        """Fit one add_dependency's changes in place; False drops it."""
        source, target = lookup(changes.get("source")), lookup(changes.get("target"))
        if source is None or target is None:
            return True  # the reference guardrail answers for an unknown element
        if changes.get("dependencyStereotype") == "collaborates" and source[0] == target[0]:
            notes.append(f"{source[2]}: dropped a collaboration with itself.")
            return False
        kind, flip, why = _fit_kind(changes.get("dependencyStereotype"), source[1], target[1])
        if why:
            notes.append(f"{source[2]} → {target[2]}: {why}.")
        if flip:
            changes["source"], changes["target"] = changes["target"], changes["source"]
            source, target = target, source
        changes["dependencyStereotype"] = kind
        if kind != "collaborates":
            changes["collaborationDirection"] = None
            return True
        if (source[0], target[0]) in collaborations:
            notes.append(f"{source[2]} ↔ {target[2]}: they already collaborate; I left that dependency out.")
            return False
        # A reverse collaboration is kept: the editor merges it into the existing one as reciprocal.
        collaborations.add((source[0], target[0]))
        changes["collaborationDirection"] = changes.get("collaborationDirection") or "reciprocal"
        return True

    def get_system_prompt(self) -> str:
        return component_prompts.SYSTEM_PROMPT

    def _reasoning_prompt(self, request: str) -> str:
        return component_prompts.reasoning_prompt(request)

    def _build_system_message(self, spec: dict[str, Any]) -> str:
        name = spec.get("systemName") or "architecture"
        components = spec.get("components", [])
        subsystems = spec.get("subsystems", [])
        comp_names = [c.get("name", "?") for c in components][:5]
        msg = (
            f"Built the **{name}** component diagram with {len(subsystems)} subsystem(s) "
            f"and {len(components)} component(s)"
        )
        if comp_names:
            msg += f": {', '.join(f'**{c}**' for c in comp_names)}"
        msg += ". Ask me to add components, define subsystems, or adjust dependencies!"
        return msg
