"""Model utility functions shared between execution and confirmation modules.

Extracted to break the circular import dependency between execution.py and confirmation.py.
"""

from typing import Any


def model_has_elements(model: dict[str, Any] | None) -> bool:
    """Return True when *model* contains at least one user-visible element."""
    if not isinstance(model, dict):
        return False
    elements = model.get("elements")
    return isinstance(elements, dict) and len(elements) > 0


def _model_has_content(model: Any) -> bool:
    """The editor's own test (``project.ts``): a GUI page with a component,
    a UML element or relationship, a circuit column, a graph node or edge.
    A model of any other shape counts as content."""
    if not isinstance(model, dict) or not model:
        return False
    if isinstance(model.get("pages"), list):
        return any(
            isinstance(frame, dict)
            and isinstance(frame.get("component"), dict)
            and bool(frame["component"].get("components"))
            for page in model["pages"]
            if isinstance(page, dict)
            for frame in page.get("frames") or []
        )
    if "elements" in model or "relationships" in model:
        return bool(model.get("elements")) or bool(model.get("relationships"))
    if "cols" in model:
        return bool(model.get("cols"))
    if "nodes" in model or "edges" in model:
        return bool(model.get("nodes")) or bool(model.get("edges"))
    return True


def project_is_empty(context: Any) -> bool:
    """True when the project holds nothing that could name a model element:
    every diagram in the snapshot is empty (the editor's seeds), no GitHub
    repo with code is linked and no app was generated. False when the
    snapshot is missing: nothing proves the project empty."""
    snapshot = getattr(context, "project_snapshot", None)
    diagrams = snapshot.get("diagrams") if isinstance(snapshot, dict) else None
    if not isinstance(diagrams, dict):
        return False
    repo = getattr(context, "github_repo", None)
    if (isinstance(repo, dict) and repo.get("has_code")) or getattr(context, "last_generation", None):
        return False
    for entries in diagrams.values():
        for entry in entries if isinstance(entries, list) else [entries]:
            if isinstance(entry, dict) and _model_has_content(entry.get("model")):
                return False
    return True
