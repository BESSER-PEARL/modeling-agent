"""Which tab a step works on, when a project has several of one diagram type."""

from typing import Any, Dict, List, Optional

from diagram_handlers.registry.metadata import get_diagram_type_info
from protocol.types import UNTITLED_TAB, AssistantRequest

#: Key of a planned operation that waits behind a question: the id of the tab it was planned for.
TAB_OP_KEY = "tabId"


def _shown(tab: Dict[str, Any]) -> str:
    return f"**{str(tab.get('title') or '').strip() or UNTITLED_TAB}**"


def tab_name(request: AssistantRequest, diagram_type: str) -> Optional[str]:
    """The title of the tab the request works on, or None when the type has a single tab."""
    tabs = request.tabs_of(diagram_type)
    tab = tabs.get(request.context.get_active_index(diagram_type))
    return _shown(tab) if tab is not None and len(tabs) > 1 else None


def aim(
    request: AssistantRequest, diagram_type: str, title: Optional[str] = None, tab_id: Optional[str] = None,
) -> Optional[str]:
    """Point *request* at the tab called *title*, or the one with *tab_id*.

    None when it now works on that tab. Otherwise the sentence for the user, and
    nothing may be changed: working on the open tab instead would edit a diagram
    the user did not name.
    """
    tabs = request.tabs_of(diagram_type)
    open_index = request.context.get_active_index(diagram_type)
    label = get_diagram_type_info(diagram_type).get("name", diagram_type)
    if tab_id is not None:
        found = [i for i, tab in tabs.items() if tab.get("id") == tab_id]
        if tabs and not found:
            return f"The {label} tab this change was for is no longer in the project, so I changed nothing."
    else:
        found = request.find_tabs(diagram_type, title or "") if len(tabs) > 1 else []
        if len(tabs) > 1 and not found:
            names = [_shown(tab) + (" (open)" if i == open_index else "") for i, tab in tabs.items()]
            return (f"I found no {label} tab called **{title}**, so I changed nothing. "
                    f"Which one do you mean: {', '.join(names)}?")
        if len(found) > 1:
            return (f"{len(found)} {label} tabs are called **{title}**, so I changed nothing. "
                    "Open the one you mean and ask again.")
    if not found:
        return None  # one tab, or a client that sends no project: the open diagram is the one meant
    if diagram_type == "GUINoCodeDiagram" and found[0] != open_index:
        # The editor merges an edit of the screens into those of the open tab.
        return (f"The screens in {_shown(tabs[found[0]])} are not open, and I can only change those of the open tab, "
                "so I changed nothing. Open that tab and ask again.")
    request.aim_at_tab(diagram_type, found[0])
    return None


def keep_tabs(request: AssistantRequest, operations: List[dict]) -> List[dict]:
    """*operations* that wait for an answer, each edit with the tab it is for: another may be open by then."""
    kept = []
    for op in operations:
        tabs = request.tabs_of(op.get("diagramType")) if op.get("mode") == "modify_model" else {}
        tab = tabs.get(request.context.get_active_index(op.get("diagramType")), {})
        known = TAB_OP_KEY in op or len(tabs) < 2 or not isinstance(tab.get("id"), str)
        kept.append(op if known else {**op, TAB_OP_KEY: tab["id"]})
    return kept
