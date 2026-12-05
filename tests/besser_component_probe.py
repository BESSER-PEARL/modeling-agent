"""Run a Component spec through BESSER's Component profile and report what it built.

Used by ``test_component_backend_contract.py``. Runs in its own interpreter so
the converter and metamodel come from the BESSER checkout named in ``argv[1]``
even when the test process has already bound ``besser`` to another install.

stdin:  ``{"spec": <systemSpec>}`` — the agent's ``inject_complete_system``
        payload. It is turned into editor JSON by the editor's own
        ``ComponentDiagramConverter.convertCompleteSystem`` (``editor_bridge``);
        a BESSER that still reads the v3 shape gets ``editor_json``, a shim of it
        (stereotype and collaborationDirection copied as they are, one
        collaboration per unordered pair, a role-breaking dependency refused).
stdout: ``{"skip": reason}`` when this BESSER cannot answer, ``{"error": ...}``
        when the editor or BESSER refuses the diagram, else ``{"edges":
        [[source, target, kind, direction], ...]}`` (kind null for a plain
        dependency) after the model passed the B-UML export and the JSON export.
"""
import importlib.util
import json
import re
import sys

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

import editor_bridge  # noqa: E402  (this folder is on the path as the script's own)

try:
    from besser.BUML.metamodel.uml_component.agentic import AgenticEdge, AgenticEdgeKind
    from besser.utilities.buml_code_builder.component_model_builder import component_model_to_code
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.component_diagram_converter import (  # noqa: E501
        component_object_to_json,
    )
    from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.component_diagram_processor import (  # noqa: E501
        process_component_diagram,
    )
except ImportError as exc:  # pragma: no cover - environment dependent
    print(json.dumps({"skip": f"BESSER is not importable: {exc}"}))
    sys.exit(0)

if not hasattr(AgenticEdgeKind, "KNOWS"):
    print(json.dumps({"skip": "this BESSER checkout predates the knows/submits Component profile"}))
    sys.exit(0)

_KINDS = ("knows", "uses", "supervises", "submits", "collaborates")
_ROLES = ("solution", "supervision", "consensus", "collaboration", "none")
_CAPABILITIES = ("skill", "tool", "llm", "db", "rag")
_DIRECTED = {"supervises": ("supervision", "solution"), "submits": ("solution", "supervision")}


def _tokens(stereotype):
    return [t.strip("«»\"'") for t in re.split(r"[,\s]+", str(stereotype or "").lower()) if t]


def _role(stereotype):
    tokens = _tokens(stereotype)
    if any(t in tokens for t in _CAPABILITIES):
        return None
    return next((r for r in _ROLES if r in tokens), None)


def _kind(stereotype):
    tokens = _tokens(stereotype)
    return next((k for k in _KINDS if k in tokens), None)


def _valid_roles(kind, source, target, distinct):
    if kind in _DIRECTED:
        return (source, target) == _DIRECTED[kind]
    if kind == "collaborates":
        return distinct and source is not None and source == target
    return True


def editor_json(spec):
    elements, relationships, ids = {}, {}, {}
    box = {"x": 0, "y": 0, "width": 160, "height": 80}
    for i, sub in enumerate(spec.get("subsystems") or []):
        ids[sub["id"]] = eid = f"sub-{i}"
        elements[eid] = {"id": eid, "name": sub["name"], "type": "Subsystem", "owner": None,
                         "bounds": box, "stereotype": "subsystem", "displayStereotype": True}
    for sub in spec.get("subsystems") or []:
        elements[ids[sub["id"]]]["owner"] = ids.get(sub.get("owner"))
    for i, comp in enumerate(spec["components"]):
        ids[comp["id"]] = eid = f"comp-{i}"
        elements[eid] = {"id": eid, "name": comp["name"], "type": "Component", "owner": ids.get(comp.get("owner")),
                         "bounds": box, "stereotype": comp.get("stereotype") or "solution",
                         "displayStereotype": True, "realizes": [], "processModelRefs": []}
    for i, dep in enumerate(spec.get("dependencies") or []):
        src, tgt = ids.get(dep["source"]), ids.get(dep["target"])
        if not src or not tgt:
            continue
        kind = _kind(dep.get("stereotype"))
        if not _valid_roles(kind, _role(elements[src]["stereotype"]), _role(elements[tgt]["stereotype"]), src != tgt):
            raise ValueError(f"editor: a {kind} dependency cannot connect "
                             f"'{elements[src]['name']}' and '{elements[tgt]['name']}'")
        if kind == "collaborates":
            existing = next((r for r in relationships.values() if _kind(r.get("stereotype")) == "collaborates"
                             and {r["source"]["element"], r["target"]["element"]} == {src, tgt}), None)
            if existing:
                if existing["source"]["element"] == tgt:
                    existing["collaborationDirection"] = "reciprocal"
                continue
        rid = f"dep-{i}"
        rel = {"id": rid, "type": "ComponentDependency", "name": "", "owner": None, "bounds": box,
               "path": [{"x": 0, "y": 0}, {"x": 100, "y": 0}],
               "source": {"element": src, "direction": "Right"}, "target": {"element": tgt, "direction": "Left"},
               "isManuallyLayouted": False}
        if dep.get("stereotype"):
            rel["stereotype"] = dep["stereotype"]
        if kind == "collaborates" and "collaborationDirection" in dep:
            rel["collaborationDirection"] = dep["collaborationDirection"]
        relationships[rid] = rel
    return {"title": spec.get("systemName") or "Components", "model": {
        "version": "3.0.0", "type": "ComponentDiagram", "size": {"width": 800, "height": 600},
        "interactive": {"elements": {}, "relationships": {}},
        "elements": elements, "relationships": relationships, "assessments": {},
    }}


def backend_reads_v4():
    """BESSER 9 reads only the editor's v4 shape (its legacy-format guard exists)."""
    return importlib.util.find_spec(
        "besser.utilities.web_modeling_editor.backend.services.validators.legacy_format") is not None


def diagram_for(spec):
    """The diagram the editor sends for *spec*: its own converter for v4, the shim for a v3 BESSER."""
    if not backend_reads_v4():
        return editor_json(spec)
    try:
        model = editor_bridge.convert("ComponentDiagramConverter", spec)
    except editor_bridge.EditorRefused as exc:
        raise ValueError(f"editor: {exc}") from exc
    if model is None:
        print(json.dumps({"skip": "the editor's converter needs Node and an editor checkout "
                                  "with installed esbuild (EDITOR_CHECKOUT)"}))
        sys.exit(0)
    return {"title": spec.get("systemName") or "Components", "model": model}


def main():
    spec = json.load(sys.stdin)["spec"]
    try:
        model = process_component_diagram(diagram_for(spec))
        component_model_to_code(model)
        component_object_to_json(model)
    except Exception as exc:  # noqa: BLE001 - the verdict is the report
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return
    edges = []
    for rel in model.relationships:
        if type(rel).__name__ not in ("AgenticEdge", "ComponentDependency"):
            continue
        typed = isinstance(rel, AgenticEdge)
        direction = rel.collaboration_direction if typed else None
        edges.append([rel.source.name, rel.target.name, rel.kind.value if typed else None,
                      direction.value if direction is not None else None])
    print(json.dumps({"edges": sorted(edges, key=lambda e: (e[0], e[1], e[2] or ""))}))


main()
