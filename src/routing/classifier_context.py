"""What the unified classifier is shown: recent history and the user block with the workspace summary."""

from __future__ import annotations

import logging
from typing import Any

from common.agent_config import TRACE_DIGEST_MAX_COUNT
from protocol.types import AssistantRequest

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("routing.unified_classifier")


# How many prior turns to feed the classifier, and how much of each.
_HISTORY_MAX_TURNS = 6
_HISTORY_MAX_CHARS = 240


def _recent_history(session: Any, request: AssistantRequest) -> list | None:
    """Best-effort: the last few conversation turns for referent resolution.

    Read at classification time — which is BEFORE ``_common_preamble``
    records the *current* user message — so this returns the PRIOR turns
    only, exactly the context needed to resolve referents in the current
    message ("the same", "continue", "do it for all", ...).

    Lazy import keeps ``unified_classifier`` importable without the memory
    stack and sidesteps any import cycle. Never raises.
    """
    try:
        from memory import get_memory, memory_session_key

        mem = get_memory(memory_session_key(session, request))
        return mem.get_last_n(_HISTORY_MAX_TURNS)
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("recent_history unavailable (best-effort): %s", exc)
        return None


def _history_lines(history: list | None) -> list:
    """Render prior turns as compact ``role: content`` lines (oldest first)."""
    if not history:
        return []
    out: list = []
    for turn in history[-_HISTORY_MAX_TURNS:]:
        if not isinstance(turn, dict):
            continue
        role = (turn.get("role") or "?").strip()
        content = (turn.get("content") or "").strip().replace("\n", " ")
        if not content:
            continue
        if len(content) > _HISTORY_MAX_CHARS:
            content = content[: _HISTORY_MAX_CHARS - 3].rstrip() + "..."
        out.append(f"{role}: {content}")
    return out


_CHANGE_TARGET_LINES = {
    "app": (
        "CHANGE TARGET: the app. This project has a generated app, and the editor's "
        "indicator says the user's next change goes to that app (its code)."
    ),
    "model": (
        "CHANGE TARGET: the model. This project has a generated app, and the editor's "
        "indicator says the user's next change goes to the model (the diagrams)."
    ),
}


def _build_user_block(
    request: AssistantRequest,
    history: list | None = None,
    recent_smart_gen: bool = False,
    pending_flow: dict | None = None,
    remembered_target: dict | None = None,
    conversation_language: str | None = None,
    built_from_request: str | None = None,
) -> str:
    """Compose the user message + recent conversation + workspace context."""
    lines = ["USER MESSAGE:", request.message or ""]

    if remembered_target:
        # See REMEMBERED TARGET in the system prompt.
        parts = []
        if remembered_target.get("kind"):
            parts.append(
                f"target_kind={remembered_target['kind']}, "
                f"target_description={remembered_target.get('description') or ''!r}"
            )
        if remembered_target.get("architecture"):
            parts.append(f"architecture={remembered_target['architecture']!r}")
        lines.append("")
        lines.append("REMEMBERED TARGET (stated earlier for this project): " + "; ".join(parts))
    if conversation_language:
        lines.append("")
        lines.append(f"CONVERSATION LANGUAGE: {conversation_language}")
    if built_from_request:
        # See MODEL BUILT FROM in the system prompt. A session record, so the
        # scope does not depend on how the history reads.
        lines.append("")
        lines.append(
            "MODEL BUILT FROM (the assistant built this project's model from this request of the user): "
            + built_from_request.strip().replace("\n", " ")[:300]
        )

    if pending_flow:
        # The assistant is awaiting a reply — see PENDING QUESTION HANDLING
        # in the system prompt.
        lines.append("")
        lines.append("PENDING QUESTION (the assistant just asked this and is awaiting a reply):")
        lines.append(f"\u00ab{pending_flow.get('question', '')}\u00bb")
        lines.append(
            "VALID ANSWERS: "
            + ", ".join(pending_flow.get("valid_answers", []))
            + "  (set pending_flow_action='new_request' if the message is "
            "not a reply to this)"
        )

    if recent_smart_gen:
        # Structured recency signal (set when a smart generation completes) —
        # the primary cue for the SMART-GEN FOLLOW-UP rule, robust against
        # reply-copy rewording in the history snippets below.
        lines.append("")
        lines.append(
            "RECENT SMART GENERATION: this project already has a generated app: a "
            "smart / Spec-Driven generation completed in this conversation within "
            "the last few minutes, or its linked GitHub repo holds the app."
        )

    # See CHANGE TARGET in the system prompt: the editor's indicator, a fact.
    change_target = getattr(getattr(request, "context", None), "change_target", None)
    if change_target in _CHANGE_TARGET_LINES:
        lines.append("")
        lines.append(_CHANGE_TARGET_LINES[change_target])

    # Recent conversation turns so the classifier can resolve referents
    # ("the same", "continue", "do that for all", "it", "that one")
    # against what was just asked/done — the difference between an agent
    # that remembers the session and one that treats every message cold.
    hist_lines = _history_lines(history)
    if hist_lines:
        lines.append("")
        lines.append(
            "RECENT CONVERSATION (oldest first; resolve referents such as "
            '"the same", "continue", "it", "do that for all" against it, '
            "but classify the USER MESSAGE above — not these prior turns):"
        )
        lines.extend(hist_lines)

    ctx = getattr(request, "context", None)
    if ctx is None:
        return "\n".join(lines)

    summary_lines = []
    active_type = getattr(ctx, "active_diagram_type", None)
    if active_type:
        summary_lines.append(f"- active diagram: {active_type}")
    # FULL editor content: every relevant diagram type with its element
    # count + a few element names, and an explicit "not present" line for
    # missing ones — so the classifier can reason about what already exists
    # and about prerequisites (e.g. a webapp request when no GUI exists).
    summary_lines.extend(_workspace_summary_lines(ctx))
    # Full class-name list (up to 30) for the domain_mismatch judgement.
    class_names = _extract_class_names(ctx)
    if class_names:
        summary_lines.append("- all class names: " + ", ".join(class_names[:30]))

    # Whether the editor sent its trace record (see traceability_question_intent).
    trace_digest = getattr(ctx, "trace_digest", None)
    if isinstance(trace_digest, dict):
        counts = trace_digest.get("counts")
        counts = counts if isinstance(counts, dict) else {}

        def _count(key: str):
            # The parser bounds counts; a hand-built context is bounded here too.
            value = counts.get(key)
            ok = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= TRACE_DIGEST_MAX_COUNT
            return value if ok else "?"

        summary_lines.append(
            "- traceability record: sent "
            f"({_count('artifacts')} artifacts, {_count('outOfDateLinks')} out-of-date links)"
        )

    if summary_lines:
        lines.append("")
        lines.append("WORKSPACE CONTEXT (what is currently in the editor):")
        lines.extend(summary_lines)
    return "\n".join(lines)


# Sub-element types whose names are member rows, not top-level diagram
# elements — excluded from the per-diagram name preview.
_NAME_SKIP_TYPES = {
    "ClassAttribute",
    "ClassMethod",
    "ClassOCLConstraint",
    "ObjectAttribute",
    "ObjectMethod",
}

# The diagram types worth surfacing to the classifier, with a human unit.
_RELEVANT_DIAGRAM_TYPES = [
    ("ClassDiagram", "class(es)"),
    ("ObjectDiagram", "object(s)"),
    ("StateMachineDiagram", "state(s)"),
    ("AgentDiagram", "agent element(s)"),
    ("GUINoCodeDiagram", "GUI page(s)"),
    ("QuantumCircuitDiagram", "quantum element(s)"),
    ("BPMN", "process element(s)"),
    ("UserDiagram", "user profile element(s)"),
    ("ComponentDiagram", "component element(s)"),
    ("DeploymentDiagram", "deployment element(s)"),
]


def _diagram_element_names(model: Any, limit: int = 8) -> tuple[int, list[str]]:
    """(top-level element count, up to ``limit`` element names) for a model.

    Skips member rows (attributes/methods) and child elements so the names
    are the meaningful top-level entities. Never raises.
    """
    if not isinstance(model, dict):
        return 0, []
    count = 0
    names: list[str] = []
    if isinstance(model.get("pages"), list):
        # A GUI model holds pages, not elements. The editor's empty default
        # page (no components) is not a screen yet.
        for page in model["pages"]:
            frames = page.get("frames") if isinstance(page, dict) else None
            if not any(
                isinstance(frame, dict) and (frame.get("component") or {}).get("components") for frame in frames or []
            ):
                continue
            count += 1
            name = page.get("name")
            if isinstance(name, str) and name.strip() and len(names) < limit:
                names.append(name.strip())
        return count, names
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return 0, []
    for elem in elements.values():
        if not isinstance(elem, dict):
            continue
        if elem.get("type") in _NAME_SKIP_TYPES:
            continue
        if elem.get("owner"):
            continue
        count += 1
        name = elem.get("name")
        if isinstance(name, str) and name.strip() and len(names) < limit:
            names.append(name.strip())
    return count, names


def _workspace_summary_lines(ctx: Any) -> list[str]:
    """Per-diagram-type summary of everything currently in the editor.

    One line per relevant diagram type: present types show their element
    count + a few names (across tabs); missing types show "not present".
    Never raises.
    """
    out: list[str] = []
    for dtype, unit in _RELEVANT_DIAGRAM_TYPES:
        try:
            diagrams = ctx.get_all_diagrams_of_type(dtype)
        except Exception:
            diagrams = []
        total = 0
        names: list[str] = []
        for d in diagrams:
            if not isinstance(d, dict):
                continue
            c, n = _diagram_element_names(d.get("model"))
            total += c
            for name in n:
                if name not in names and len(names) < 8:
                    names.append(name)
        if total > 0:
            tabs = f" across {len(diagrams)} tabs" if len(diagrams) > 1 else ""
            shown = ", ".join(names)
            more = f", +{total - len(names)} more" if names and total > len(names) else ""
            detail = f" ({shown}{more})" if shown else ""
            out.append(f"- {dtype}: {total} {unit}{tabs}{detail}")
        else:
            out.append(f"- {dtype}: not present")
    return out


def _extract_class_names(ctx: Any) -> list[str]:
    """Pull class names from the active ClassDiagram in the project snapshot.

    Returns an empty list when there is no ClassDiagram, the diagram is
    empty, or the snapshot shape is unexpected. Never raises.
    """
    try:
        diagram = ctx.get_diagram_from_snapshot("ClassDiagram")
    except Exception:
        return []
    if not isinstance(diagram, dict):
        return []
    model = diagram.get("model")
    if not isinstance(model, dict):
        return []
    elements = model.get("elements")
    if not isinstance(elements, dict):
        return []
    names: list[str] = []
    for elem in elements.values():
        if not isinstance(elem, dict):
            continue
        if elem.get("type") not in ("Class", "AbstractClass"):
            continue
        name = elem.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names
