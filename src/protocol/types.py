import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .actions import Action

#: What a tab without a title is called, to the classifier and to the user.
UNTITLED_TAB = "untitled"


SUPPORTED_DIAGRAM_TYPES = {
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
}


@dataclass
class WorkspaceContext:
    """Normalized workspace context used by the v2 assistant protocol."""

    active_diagram_type: str = "ClassDiagram"
    active_diagram_id: Optional[str] = None
    active_model: Optional[Dict[str, Any]] = None
    project_snapshot: Optional[Dict[str, Any]] = None
    diagram_summaries: List[Dict[str, Any]] = field(default_factory=list)
    current_diagram_indices: Optional[Dict[str, int]] = None
    # Opt-in study participant label. Present only when the frontend tags
    # the session; drives the telemetry "prompt" events. Never a name or email.
    pilot_participant: Optional[str] = None
    # The GitHub repo the project is linked to: ``full_name``, ``has_code``
    # (it holds an app a run continues from) and ``recap`` (where that app
    # stands, in chat markdown). None without a link.
    github_repo: Optional[Dict[str, Any]] = None
    # The editor's summary of the project trace (``context.traceDigest``),
    # validated and capped by ``adapters._parse_trace_digest`` (wire field
    # names kept). Sent only while trace recording is on and a trace exists;
    # None otherwise. Every string in it is user data, never instructions.
    trace_digest: Optional[Dict[str, Any]] = None
    # The project records traces (``context.traceabilityEnabled``). Recording is
    # opt-in; an editor that does not send the field records nothing.
    traceability_enabled: bool = False
    # What the editor's next Spec-Driven run would use: ``tier`` ("own" | "free"
    # | "none"), ``provider`` and ``model`` (None when not given). Never the key.
    # None when the editor does not say (older editors).
    generation_key: Optional[Dict[str, Any]] = None
    # The editor's last Spec-Driven run of this project: ``request`` (the text
    # it was started with, or None) and ``expired`` (its download lifetime has
    # passed). None when the editor does not say.
    last_generation: Optional[Dict[str, Any]] = None
    # Where the user's next change goes (``context.changeTarget``): "app" (the
    # generated code) or "model" (the diagrams). The editor sends it only while
    # the project has a generated app; None otherwise and from older editors.
    change_target: Optional[str] = None
    # Where the user is in the GUI editor (``context.guiFocus``): ``pageName``,
    # and ``path``, the place of the selected element in the component tree of
    # that page ([] without a selection). None when another editor is open.
    gui_focus: Optional[Dict[str, Any]] = None
    # The editor knows the ``undo_last_change`` action (``context.supportsUndo``).
    # Older editors do not send the field and would ignore the action.
    supports_undo: bool = False
    # The editor generates the agent from the project's agent diagram, whatever
    # is open (``context.generatesStoredAgent``). Older editors send the open one.
    generates_stored_agent: bool = False

    def get_active_index(self, diagram_type: str) -> int:
        """Return the active tab index for the given diagram type (default 0)."""
        if self.current_diagram_indices and diagram_type in self.current_diagram_indices:
            return self.current_diagram_indices[diagram_type]
        return 0

    def get_diagram_from_snapshot(self, diagram_type: str, index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Get a single diagram dict from the project snapshot arrays.

        If index is None, uses the active index for that type.
        """
        if not isinstance(self.project_snapshot, dict):
            return None
        diagrams = self.project_snapshot.get("diagrams")
        if not isinstance(diagrams, dict):
            return None
        target = diagrams.get(diagram_type)
        if isinstance(target, list):
            idx = index if index is not None else self.get_active_index(diagram_type)
            if 0 <= idx < len(target) and isinstance(target[idx], dict):
                return target[idx]
            # Fallback to first non-empty diagram
            for d in target:
                if isinstance(d, dict) and isinstance(d.get("model"), dict):
                    return d
            return target[0] if target and isinstance(target[0], dict) else None
        # Legacy: single dict (backwards compat)
        if isinstance(target, dict):
            return target
        return None

    def get_all_diagrams_of_type(self, diagram_type: str) -> List[Dict[str, Any]]:
        """Return all diagram dicts for a given type from the project snapshot."""
        if not isinstance(self.project_snapshot, dict):
            return []
        diagrams = self.project_snapshot.get("diagrams")
        if not isinstance(diagrams, dict):
            return []
        target = diagrams.get(diagram_type)
        if isinstance(target, list):
            return [d for d in target if isinstance(d, dict)]
        if isinstance(target, dict):
            return [target]
        return []


@dataclass
class FileAttachment:
    """A file uploaded alongside a user message."""

    filename: str = ""
    content_b64: str = ""
    mime_type: str = ""


def _plain_title(title: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(title or "")).split()).casefold() or UNTITLED_TAB


def tab_title(tab: Dict[str, Any]) -> str:
    """The title of a tab for comparing: composed letters, single blanks, no case."""
    return _plain_title(tab.get("title"))


@dataclass
class AssistantRequest:
    """Canonical request object consumed by assistant states."""

    action: str = Action.USER_MESSAGE
    client_mode: str = "widget"
    session_id: Optional[str] = None
    message: str = ""
    diagram_type: str = "ClassDiagram"
    diagram_id: Optional[str] = None
    current_model: Optional[Dict[str, Any]] = None
    context: WorkspaceContext = field(default_factory=WorkspaceContext)
    raw_payload: Dict[str, Any] = field(default_factory=dict)
    attachments: List[FileAttachment] = field(default_factory=list)
    # Study participant label — mirror of
    # ``context.pilot_participant`` for convenient access at the reply
    # choke point (see ``session_helpers._emit_prompt_telemetry``).
    pilot_participant: Optional[str] = None
    # Client-generated id of the user turn; echoed on every reply frame of the
    # turn and used to scope ``replay_last_response``. None for older clients.
    turn_id: Optional[str] = None
    # The client's copy of the latest turns (``recentHistory``), oldest first,
    # as ``{"role": "user" | "assistant", "content": str}``. Sent on the first
    # message after a (re)connect; seeds a conversation memory the server lost.
    recent_history: List[Dict[str, str]] = field(default_factory=list)

    # The user sent files and typed nothing: the message is the editor's own sentence.
    only_files: bool = False

    @property
    def typed_message(self) -> str:
        """What the user typed with the files, "" when that is nothing."""
        return "" if self.only_files else (self.message or "").strip()

    @property
    def has_attachments(self) -> bool:
        return len(self.attachments) > 0

    def tabs_of(self, diagram_type: str) -> Dict[int, Dict[str, Any]]:
        """The tabs of a diagram type in the project the client sent, by index."""
        snapshot = self.context.project_snapshot
        diagrams = snapshot.get("diagrams") if isinstance(snapshot, dict) else None
        tabs = diagrams.get(diagram_type) if isinstance(diagrams, dict) else None
        return {
            i: tab for i, tab in enumerate(tabs if isinstance(tabs, list) else [])
            if isinstance(tab, dict) and isinstance(tab.get("model"), dict)
        }

    def find_tabs(self, diagram_type: str, title: str) -> List[int]:
        """The indexes of the tabs called *title*: the open one when it is among them, else all of them."""
        found = [i for i, tab in self.tabs_of(diagram_type).items() if tab_title(tab) == _plain_title(title)]
        open_index = self.context.get_active_index(diagram_type)
        return [open_index] if open_index in found else found

    def aim_at_tab(self, diagram_type: str, index: int) -> None:
        """Work on the *diagram_type* tab at *index* as if it were the open one:
        the reply carries that tab's id, and the editor opens it."""
        ctx = self.context
        tabs = self.tabs_of(diagram_type)
        if index == ctx.get_active_index(diagram_type):
            return
        ctx.current_diagram_indices = {**(ctx.current_diagram_indices or {}), diagram_type: index}
        if diagram_type == ctx.active_diagram_type:
            tab = tabs[index]
            ctx.active_diagram_id = self.diagram_id = tab.get("id")
            ctx.active_model = self.current_model = tab["model"]
            ctx.gui_focus = None  # the page and selection of the tab that was open
