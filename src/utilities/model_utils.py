"""Model utility functions shared between execution and confirmation modules.

Extracted to break the circular import dependency between execution.py and confirmation.py.
"""
from typing import Any, Dict, List, Optional


def model_has_elements(model: Optional[Dict[str, Any]]) -> bool:
    """Return True when *model* contains at least one user-visible element: a gate when it is a circuit, a page
    with something on it when it holds screens."""
    if not isinstance(model, dict):
        return False
    if isinstance(model.get('pages'), list):
        return _model_has_content(model)
    elements = model.get('elements')
    return (isinstance(elements, dict) and len(elements) > 0) or bool(_gate_columns(model))


def _gate_columns(model: Any) -> List[List[Any]]:
    """The columns of a quantum circuit up to its last gate, without the empty wires at the end of each."""
    cols = model.get('cols') if isinstance(model, dict) else None
    trimmed = []
    for col in cols if isinstance(cols, list) else []:
        col = list(col) if isinstance(col, list) else []
        while col and col[-1] in (1, None):
            col.pop()
        trimmed.append(col)
    while trimmed and not trimmed[-1]:
        trimmed.pop()
    return trimmed


def _keeps_gate_data(before: Any, after: Any) -> bool:
    """Whether the gates of *after* have what ``gateMetadata`` holds of the gates of *before*: the circuit
    inside a function gate, its color, the qubits a gate spans."""
    old, new = (m.get('gateMetadata') if isinstance(m, dict) else None for m in (before, after))
    new = new if isinstance(new, dict) else {}
    cols, new_cols = _gate_columns(before), _gate_columns(after)
    for at, col in enumerate(cols):
        for row, cell in enumerate(col):
            data = old.get(f"{at}_{row}") if isinstance(old, dict) else None
            if cell in (1, None) or not isinstance(data, dict):
                continue
            now = new.get(f"{at}_{row}")
            if cell == 'Swap' and now is None:
                # The assistant writes a swap as a cell on each of its two qubits.
                height = data.get('height')
                last = row + (height if isinstance(height, int) else 1) - 1
                if last < len(new_cols[at]) and new_cols[at][last] == 'Swap':
                    continue
            if not isinstance(now, dict) or any(now.get(key) != value for key, value in data.items()):
                return False
    return True


def keeps_circuit(before: Any, after: Any) -> bool:
    """Whether the circuit *after* still has every gate of *before* where it was, with all that belongs to it."""
    old, new = _gate_columns(before), _gate_columns(after)
    return len(new) >= len(old) and all(
        cell in (1, None) or (row < len(new[at]) and new[at][row] == cell)
        for at, col in enumerate(old) for row, cell in enumerate(col)
    ) and _keeps_gate_data(before, after)


def _model_has_content(model: Any) -> bool:
    """The editor's own test (``project.ts``): a GUI page with a component,
    a UML element or relationship, a circuit column, a graph node or edge.
    A model of any other shape counts as content."""
    if not isinstance(model, dict) or not model:
        return False
    if isinstance(model.get('pages'), list):
        return any(
            isinstance(frame, dict) and isinstance(frame.get('component'), dict)
            and bool(frame['component'].get('components'))
            for page in model['pages'] if isinstance(page, dict)
            for frame in page.get('frames') or []
        )
    if 'elements' in model or 'relationships' in model:
        return bool(model.get('elements')) or bool(model.get('relationships'))
    if 'cols' in model:
        return bool(model.get('cols'))
    if 'nodes' in model or 'edges' in model:
        return bool(model.get('nodes')) or bool(model.get('edges'))
    return True


def project_is_empty(context: Any) -> bool:
    """True when the project holds nothing that could name a model element:
    every diagram in the snapshot is empty (the editor's seeds), no GitHub
    repo with code is linked and no app was generated. False when the
    snapshot is missing: nothing proves the project empty."""
    snapshot = getattr(context, 'project_snapshot', None)
    diagrams = snapshot.get('diagrams') if isinstance(snapshot, dict) else None
    if not isinstance(diagrams, dict):
        return False
    repo = getattr(context, 'github_repo', None)
    if (isinstance(repo, dict) and repo.get('has_code')) or getattr(context, 'last_generation', None):
        return False
    for entries in diagrams.values():
        for entry in entries if isinstance(entries, list) else [entries]:
            if isinstance(entry, dict) and _model_has_content(entry.get('model')):
                return False
    return True
