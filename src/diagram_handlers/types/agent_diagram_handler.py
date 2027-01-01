"""
Agent Diagram Handler
Handles generation of UML Agent Diagrams (multi-agent conversational flows)
"""

from typing import Dict, Any, List, Optional, Tuple
import logging
import re

from ..core.existing_links import ExistingLinks, element_ids, links_between
from ..core.base_handler import SKIPPED_PARTS_NOTE, BaseDiagramHandler, ModelRefusal, record_rename
from llm.model_config import MODEL_GENERATION_LARGE
from schemas import SystemAgentSpec, AgentModificationResponse
from prompts import agent_diagram as agent_prompts
from utilities.model_context import agent_model_elements, agent_transition_trigger, detailed_model_summary
from protocol.actions import Action, inject_complete_system

# Get logger
logger = logging.getLogger(__name__)

# Matches a `def <name>(...)` anywhere in a code reply's text.  BESSER's
# agent_model_builder.py writes replyType="code" text verbatim into the
# generated file and extracts the callable name with this exact pattern
# (re.search(r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', ...)); if no match is
# found it falls back to a name that was never defined, producing a
# NameError in the generated agent. See modeling-agent#8.
_DEF_PATTERN = re.compile(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def _ensure_code_reply_is_function(text: str, name_hint: str) -> str:
    """Guarantee a replyType="code" body is a proper `def name(session):` block.

    If the LLM already emitted a function definition, return it unchanged.
    Otherwise wrap the (assumed) statement-level code it produced in a
    minimal function so the downstream code builder can extract and call it
    instead of writing bare statements into module scope.
    """
    if not isinstance(text, str) or _DEF_PATTERN.search(text):
        return text

    body = text.strip("\n")
    if not body:
        return text

    safe_name = re.sub(r"\W+", "_", name_hint.strip().lower()).strip("_") or "custom_action"
    if safe_name[0].isdigit():
        safe_name = f"fn_{safe_name}"
    indented = "\n".join(f"    {line}" if line.strip() else "" for line in body.splitlines())
    logger.info(f"[AgentDiagram] Wrapped a bare code reply ('{name_hint}') in def {safe_name}(session):")
    return f"def {safe_name}(session):\n{indented}"


class _EmptyModificationError(Exception):
    """Raised when no safe, applicable modification survives validation.

    Used internally to bail out of the modification path and return a
    non-mutating clarification instead of a (potentially destructive)
    ``modify_model`` payload. ``skipped`` carries the validator's skip
    records, which word that clarification.
    """

    def __init__(self, skipped: Optional[List[Dict[str, Any]]] = None):
        super().__init__()
        self.skipped = skipped or []


_UNUSABLE_KEY = "_unusable"  # internal marker on a transition whose trigger is chosen later


class AgentDiagramHandler(BaseDiagramHandler):
    """Handler for Agent Diagram generation"""

    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that agent system. Please try again or rephrase your request."

    _LINK_ID_KEY = "transitionId"
    _LINK_NAME_KEY = "transitionName"
    _LINK_END_KEYS = ("sourceStateName", "targetStateName")

    def get_diagram_type(self) -> str:
        return "AgentDiagram"

    def get_system_prompt(self) -> str:
        return agent_prompts.SYSTEM_PROMPT

    def _prepare_system(self, user_request: str, existing_model: Dict[str, Any] = None, **kwargs) -> Tuple[str, str]:
        return agent_prompts.COMPLETE_SYSTEM_PROMPT, f"{user_request}"

    def _build_system(
        self, user_request: str, existing_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        """Generate a complete agent conversation flow."""
        system_prompt, user_request_prompt = prepared

        # Complete-system generation → LARGE tier (see model_config).
        parsed = self.predict_structured(
            user_request_prompt, SystemAgentSpec, system_prompt=system_prompt,
            model=MODEL_GENERATION_LARGE,
        )
        system_spec = parsed.model_dump()

        left_out: List[Dict[str, Any]] = []
        normalized_system = self._normalize_system_spec(system_spec, left_out)

        # The editor arranges the diagram: drop positions the LLM made up.
        for s in normalized_system.get("states", []):
            s.pop("position", None)
        for i in normalized_system.get("intents", []):
            i.pop("position", None)
        for n in normalized_system.get("initialNodes", []):
            if isinstance(n, dict):
                n.pop("position", None)
        initial_node = normalized_system.get("initialNode")
        if isinstance(initial_node, dict):
            initial_node.pop("position", None)

        states = normalized_system.get('states', [])
        intents = normalized_system.get('intents', [])
        sys_name = normalized_system.get('systemName', 'AgentSystem')
        state_names = [s.get('stateName', '?') for s in states[:5]]
        intent_names = [i.get('intentName', '?') for i in intents[:5]]
        parts = [f"Built the **{sys_name}** agent system"]
        if state_names:
            parts.append(f" with states: {', '.join(f'**{n}**' for n in state_names)}")
        if intent_names:
            parts.append(f" and intents: {', '.join(f'**{n}**' for n in intent_names)}")
        component_counts = []
        for key, label in [("llms", "LLM"), ("ragElements", "RAG DB"), ("tools", "tool"),
                            ("skills", "skill"), ("workspaces", "workspace"), ("guis", "GUI")]:
            n = len(normalized_system.get(key, []))
            if n:
                component_counts.append(f"{n} {label}{'s' if n > 1 else ''}")
        if component_counts:
            parts.append(f", components: {', '.join(component_counts)}")
        parts.append(". Feel free to ask me to add more conversation flows or modify existing ones!")
        dropped = self._intents_without_phrases(system_spec)
        if dropped:
            parts.append(
                f"\n\nNote: I left out {', '.join(f'**{n}**' for n in dropped)}: "
                "an intent needs at least one training phrase."
            )
            waiting = sum(self._waits_for_intent(t, dropped) for t in system_spec.get("transitions", []))
            if waiting > len(left_out):
                parts.append(
                    " Transitions that waited for it now follow any message that matches no other intent."
                )
            for transition in left_out:
                parts.append(
                    f" I also left out the transition **{transition['source']}** to **{transition['target']}**: "
                    "that state already has one for messages that match no intent."
                )
        message = "".join(parts)

        return inject_complete_system(normalized_system, self.get_diagram_type(), message)

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    def _normalize_state_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a state specification"""
        state_name = spec.get("stateName") or spec.get("name") or "newstate"

        replies = self._normalize_reply_list(
            spec.get("replies") or spec.get("bodies") or spec.get("responses"),
            default_text=f"Response from {state_name} state",
            name_hint=f"{state_name}_reply",
        )
        fallback_bodies = self._normalize_reply_list(
            spec.get("fallbackBodies") or spec.get("fallbacks") or spec.get("fallbackReplies"),
            default_text="",
            name_hint=f"{state_name}_fallback",
        )

        normalized_state = {
            "type": "state",
            "stateName": state_name,
            "replies": replies,
            "fallbackBodies": fallback_bodies
        }
        position = self._normalize_position(spec)
        if position:
            normalized_state["position"] = position
        return normalized_state

    def _normalize_intent_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize an intent specification. Returns None if no usable phrases."""
        intent_name = spec.get("intentName") or spec.get("name") or "Intent"

        raw_phrases = spec.get("trainingPhrases") or spec.get("intentBodies") or spec.get("examples") or []
        phrases: List[str] = []
        for entry in raw_phrases:
            if isinstance(entry, str):
                phrase = entry.strip()
                if phrase:
                    phrases.append(phrase)
            elif isinstance(entry, dict):
                text = (entry.get("text") or entry.get("phrase") or "").strip()
                if text:
                    phrases.append(text)

        if not phrases:
            return None

        normalized_intent: Dict[str, Any] = {
            "type": "intent",
            "intentName": intent_name,
            "trainingPhrases": phrases
        }
        intent_desc = spec.get("intentDescription") or spec.get("description")
        if intent_desc:
            normalized_intent["intentDescription"] = intent_desc
        position = self._normalize_position(spec)
        if position:
            normalized_intent["position"] = position
        return normalized_intent

    def _intents_without_phrases(self, spec: Dict[str, Any]) -> List[str]:
        """Names of the intents of *spec* that are dropped because nothing can trigger them."""
        named = [i for i in spec.get("intents", []) if i.get("intentName")]
        kept = {i["intentName"].strip().lower() for i in named if self._normalize_intent_spec(i)}
        return list(dict.fromkeys(
            i["intentName"] for i in named if i["intentName"].strip().lower() not in kept
        ))

    @staticmethod
    def _waits_for_intent(transition: Dict[str, Any], intents: List[str]) -> bool:
        """Whether *transition* is triggered by one of *intents*."""
        return (
            transition.get("condition") == "when_intent_matched"
            and str(transition.get("conditionValue") or "").strip().lower()
            in {name.strip().lower() for name in intents}
        )

    def _normalize_reply_list(
        self, replies: Any, default_text: str, name_hint: str = "custom_action",
    ) -> List[Dict[str, Any]]:
        """Normalize reply/fallback entries into structured dictionaries, preserving all extra action fields."""
        normalized: List[Dict[str, Any]] = []
        if isinstance(replies, list):
            for index, entry in enumerate(replies):
                if isinstance(entry, str):
                    text = entry.strip()
                    if text:
                        normalized.append({"text": text, "replyType": "text"})
                elif isinstance(entry, dict):
                    text = (
                        entry.get("text")
                        or entry.get("message")
                        or entry.get("name")
                        # WebSocket replies may carry their content only in their own field
                        or entry.get("ws_message")
                        or entry.get("ws_options")
                        or ""
                    ).strip()
                    if not text:
                        continue
                    reply_type = entry.get("replyType") or entry.get("type") or "text"
                    if reply_type == "code":
                        text = _ensure_code_reply_is_function(text, f"{name_hint}_{index}")
                    # Start with all extra fields the LLM may have filled in, then
                    # overwrite the two canonical ones so they are always correct.
                    result: Dict[str, Any] = {
                        k: v for k, v in entry.items()
                        if k not in {"text", "replyType", "type", "message", "name"}
                        and v is not None
                    }
                    result["text"] = text
                    result["replyType"] = reply_type
                    normalized.append(result)

        if not normalized and default_text:
            normalized.append({"text": default_text, "replyType": "text"})

        return normalized

    def _normalize_system_spec(
        self, spec: Dict[str, Any], left_out: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Normalize a complete agent system specification.

        *left_out* receives the transitions that waited for an intent without phrases and
        could not become the fallback of their state, because it has one.
        """
        system_name = spec.get("systemName") or "AgentSystem"

        intents = [
            normalized
            for intent_spec in spec.get("intents", [])
            for normalized in [self._normalize_intent_spec(intent_spec)]
            if normalized
        ]

        states = [
            self._normalize_state_spec(state_spec)
            for state_spec in spec.get("states", [])
        ]

        dropped_intents = self._intents_without_phrases(spec)
        transitions: List[Dict[str, Any]] = []
        orphans: List[int] = []  # ids of the transitions whose intent was dropped
        for transition in spec.get("transitions", []):
            if not transition:
                continue
            orphan = self._waits_for_intent(transition, dropped_intents)
            if orphan:
                # Not ``auto``: the state must still wait for the user.
                transition = {**transition, "condition": "when_no_intent_matched", "conditionValue": ""}
            normalized = self._normalize_transition_spec(transition, states)
            if normalized:
                transitions.append(normalized)
                if orphan:
                    orphans.append(id(normalized))
        self._resolve_unusable_transitions(transitions)
        # BAF follows the first fallback of a state, so an orphan never becomes a second one.
        with_fallback = {t["source"] for t in transitions
                         if t["condition"] == "when_no_intent_matched" and id(t) not in orphans}
        left_out = [] if left_out is None else left_out
        for transition in [t for t in transitions if id(t) in orphans]:
            if transition["source"] in with_fallback:
                transitions = [t for t in transitions if t is not transition]
                left_out.append(transition)
            with_fallback.add(transition["source"])
        if left_out:
            logger.warning("[AgentDiagram] Left out %d transitions: their state already has a fallback", len(left_out))

        has_initial = bool(spec.get("hasInitialNode", True))
        if has_initial and states:
            has_initial_transition = any(t.get("source") == "initial" for t in transitions)
            if not has_initial_transition:
                transitions.insert(0, {
                    "source": "initial",
                    "target": states[0]["stateName"],
                    "condition": "auto",
                    "conditionValue": "",
                    "label": ""
                })

        # Agent components (no canvas bounds — go to the components section)
        rag_elements = [r for r in spec.get("ragElements", []) if isinstance(r, dict) and r.get("name")]
        llms = [llm for llm in spec.get("llms", []) if isinstance(llm, dict) and llm.get("name")]
        tools = [t for t in spec.get("tools", []) if isinstance(t, dict) and t.get("name")]
        skills = [s for s in spec.get("skills", []) if isinstance(s, dict) and s.get("name")]
        workspaces = [w for w in spec.get("workspaces", []) if isinstance(w, dict) and w.get("name")]
        guis = [g for g in spec.get("guis", []) if isinstance(g, dict) and g.get("gui_id")]

        normalized_system = {
            "systemName": system_name,
            "hasInitialNode": has_initial,
            "intents": intents,
            "states": states,
            "transitions": transitions,
            "ragElements": rag_elements,
            "llms": llms,
            "tools": tools,
            "skills": skills,
            "workspaces": workspaces,
            "guis": guis,
        }
        initial_position = self._normalize_position(spec.get("initialNode"))
        if not initial_position:
            initial_position = self._normalize_position({"position": spec.get("initialPosition")})
        if initial_position:
            normalized_system["initialNode"] = {"position": initial_position}
        return normalized_system

    def _normalize_position(self, spec: Any) -> Optional[Dict[str, int]]:
        """Normalize any x/y position payload into integer coordinates."""
        if not isinstance(spec, dict):
            return None

        position = spec.get("position")
        if isinstance(position, dict):
            x = position.get("x")
            y = position.get("y")
        else:
            x = spec.get("x")
            y = spec.get("y")

        try:
            if x is None or y is None:
                return None
            x_value = int(float(x))
            y_value = int(float(y))
            return {"x": x_value, "y": y_value}
        except (TypeError, ValueError):
            return None

    def _normalize_transition_spec(self, transition: Dict[str, Any], states: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Normalize transition specification"""
        if not states:
            return None

        state_names = {state["stateName"] for state in states}
        # Deterministic fallback target: the FIRST state in order, not an
        # arbitrary element of a set (which made unresolved transitions point
        # to a nondeterministic state run-to-run).
        primary_state = states[0].get("stateName")

        source = transition.get("source") or transition.get("from") or "initial"
        target = transition.get("target") or transition.get("to")
        if not target:
            target = primary_state or "initial"

        if source not in state_names and source != "initial":
            source = primary_state or "initial"

        if target not in state_names and target != "initial":
            target = primary_state

        if target is None or (target not in state_names and target != "initial"):
            return None

        condition = transition.get("condition") or transition.get("trigger") or "auto"
        condition_value = (
            transition.get("conditionValue")
            or transition.get("intent")
            or transition.get("triggerValue")
            or ""
        )
        label = transition.get("label") or transition.get("name") or ""

        # An intent-matched transition that names no intent cannot trigger on
        # anything. What was meant depends on its siblings, so mark it here and let
        # ``_resolve_unusable_transitions`` choose (see there).
        unusable = condition == "when_intent_matched" and not str(condition_value).strip()
        if unusable:
            condition = "auto"

        normalized = {
            "source": source,
            "target": target,
            "condition": condition,
            "conditionValue": condition_value,
            "label": label
        }

        if transition.get("sourceDirection"):
            normalized["sourceDirection"] = transition["sourceDirection"]
        if transition.get("targetDirection"):
            normalized["targetDirection"] = transition["targetDirection"]
        if normalized["condition"] == "custom_condition":
            code = str(transition.get("conditionCode") or "").strip()
            if code:
                normalized["conditionCode"] = code
            else:
                # a custom condition without code cannot be evaluated
                normalized["condition"] = "auto"
                unusable = True
        if unusable:
            normalized[_UNUSABLE_KEY] = True

        return normalized

    @staticmethod
    def _resolve_unusable_transitions(transitions: List[Dict[str, Any]]) -> None:
        """Pick the condition of the transitions that named no usable trigger.

        BAF does not allow an ``auto`` transition next to any other transition on a
        state (``ConflictingAutoTransitionError``): it fires at once, so the others
        could never run. A state with no other transition continues unconditionally
        (``auto``); a state that has others (e.g. a quiz question with one transition
        per answer) means "anything else", i.e. ``when_no_intent_matched``.
        """
        for transition in transitions:
            if not transition.pop(_UNUSABLE_KEY, False):
                continue
            has_siblings = any(
                other is not transition and other.get("source") == transition.get("source")
                for other in transitions
            )
            transition["condition"] = "when_no_intent_matched" if has_siblings else "auto"
            transition["conditionValue"] = ""
            transition.pop("conditionCode", None)

    # ------------------------------------------------------------------
    # Modification Support (NEW)
    # ------------------------------------------------------------------

    # Modification actions that require their *target* element to already
    # exist in the model.  Applying these to a non-existent element is either
    # a no-op (which then surfaces a hallucinated "Removed X" message) or, in
    # the multi-step case, can cascade into wiping the diagram. We refuse to
    # emit them when the target is absent.
    _MODS_REQUIRING_EXISTING_TARGET = {
        "modify_state",
        "modify_intent",
        "add_state_body",
        "add_intent_training_phrase",
        "remove_element",
        "remove_transition",
        "add_transition",
    }

    # Actions that create brand-new elements.
    _MODS_THAT_ADD = {
        "add_state", "add_intent", "add_rag_element",
        "add_llm", "add_tool", "add_skill", "add_workspace", "add_gui",
    }

    # Component add action -> element type it creates (duplicate check by name).
    _COMPONENT_ADD_TYPES = {
        "add_rag_element": "AgentRagElement",
        "add_llm": "AgentLLM",
        "add_tool": "AgentTool",
        "add_skill": "AgentSkill",
        "add_workspace": "AgentWorkspace",
        "add_gui": "AgentGUI",
    }

    @staticmethod
    def _index_existing_agent_model(current_model: Dict[str, Any]) -> Dict[str, set]:
        """Extract the names of existing states / intents / components.

        Reads every storage format (``elements``, ``agentComponents`` and the
        editor's new ``components`` section). Returns lowercase name sets so target matching is case-insensitive
        (mirrors the frontend modifier's ``findElementByName`` behaviour).
        Missing / malformed models yield empty sets — the validator then
        treats every target as absent, which is the safe (non-destructive)
        default.
        """
        states: set = set()
        reasoning: set = set()
        intents: set = set()
        components: Dict[str, set] = {}  # element type -> names
        if isinstance(current_model, dict):
            for el in agent_model_elements(current_model).values():
                if not isinstance(el, dict):
                    continue
                el_type = el.get("type")
                # AgentGUI components are referenced by gui_id.
                name = (el.get("gui_id") if el_type == "AgentGUI" else None) or el.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                key = name.strip().lower()
                if el_type in ("AgentState", "AgentReasoningState"):
                    states.add(key)
                    if el_type == "AgentReasoningState":
                        reasoning.add(key)
                elif el_type == "AgentIntent":
                    intents.add(key)
                elif isinstance(el_type, str):
                    components.setdefault(el_type, set()).add(key)
        rag = components.get("AgentRagElement", set())
        return {"states": states, "reasoning": reasoning, "intents": intents, "rag": rag,
                "components": components}

    @staticmethod
    def _mod_target_names(mod: Dict[str, Any]) -> Dict[str, Optional[str]]:
        """Pull the (lowercased) state / intent names a modification refers to."""
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}

        def _norm(value: Any) -> Optional[str]:
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
            return None

        return {
            "stateName": _norm(target.get("stateName")),
            "intentName": _norm(target.get("intentName")),
            "sourceStateName": _norm(target.get("sourceStateName")),
            "targetStateName": _norm(target.get("targetStateName")),
            "name": _norm(changes.get("name")),
        }

    def _validate_modifications(
        self, mod_list: List[Dict[str, Any]], current_model: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Drop modifications that can't be safely applied to *current_model*.

        Guards against two failure classes:

        * Hallucinated removals / edits of elements that don't
          exist. We verify the target exists before keeping a destructive or
          editing modification, so the agent never claims to have removed
          something that was never there.
        * Re-adding an element that already exists. We drop duplicate
          ``add_*`` operations and report that it already exists.

        The operations are checked in the order the editor applies them, so one
        may use a state or intent an earlier one adds or renames. A name means the
        element that has it at that moment; a name no element has any more is
        replaced by the new one of the element it was taken from.

        Returns ``{"kept": [...], "skipped": [{reason, mod}, ...]}``. The
        caller is responsible for turning an empty ``kept`` list into a
        non-mutating clarification instead of a destructive payload.
        """
        index = self._index_existing_agent_model(current_model)
        states, intents = index["states"], index["intents"]
        components = index.get("components", {})

        freed = self._freed_names(mod_list, states, intents)

        # Adds first and transitions last, otherwise in the given order: the editor
        # applies the list in order and finds each element by its name at that moment.
        # An add that reuses a name of the model waits until that name is free.
        def _rank(entry: Tuple[int, Any]) -> Tuple[int, ...]:
            position, mod = entry
            act = mod.get("action") if isinstance(mod, dict) else None
            if act in ("add_state", "add_intent"):
                freed_at = freed.get(self._added_element(mod))
                return (0,) if freed_at is None else (1, max(position, freed_at), 1)
            if act in ("add_transition", "remove_transition"):
                return (2,)
            return (1, position, 0)

        state_renames: Dict[str, str] = {}  # lowercased old name -> new name
        intent_renames: Dict[str, str] = {}
        removed: set = set()  # states removed in this batch; the editor checks their transitions
        counts = self._existing_transition_counts(current_model)

        kept: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        for _, mod in sorted(enumerate(mod_list), key=_rank):
            if not isinstance(mod, dict):
                skipped.append({"reason": "malformed", "mod": mod})
                continue
            action = mod.get("action")
            if action not in self._MODS_THAT_ADD:
                self._rewrite_renamed_refs(mod, state_renames, intent_renames)
            names = self._mod_target_names(mod)

            # --- Adds: refuse to duplicate an element that already exists ---
            if action in self._MODS_THAT_ADD:
                kind, added = self._added_element(mod)
                if added and added in (states if kind == "state" else intents):
                    # A name freed in this batch was meant for a new element, not a repeated one.
                    skipped.append({"reason": "exists", "mod": mod, "reused_name": (kind, added) in freed})
                    continue
                if action in self._COMPONENT_ADD_TYPES:
                    # Components are named by target.name (a GUI by its gui_id).
                    existing = components.get(self._COMPONENT_ADD_TYPES[action], set())
                    raw_names = [(mod.get("target") or {}).get("name")]
                    if action == "add_gui":
                        raw_names.append((mod.get("changes") or {}).get("gui_id"))
                    if any(isinstance(n, str) and n.strip().lower() in existing for n in raw_names):
                        skipped.append({"reason": "exists", "mod": mod})
                        continue
                # Adds with a usable name are always safe (additive).
                if kind and not added:
                    skipped.append({"reason": "no_target", "mod": mod})
                    continue
                kept.append(mod)
                if kind and not isinstance(mod.get("changes"), dict):
                    mod["changes"] = {}  # the editor reads its fields without a check
                if kind == "state":
                    states.add(added)
                    state_renames.pop(added, None)
                elif kind == "intent":
                    intents.add(added)
                    intent_renames.pop(added, None)
                continue

            # --- Target-requiring actions: the element MUST already exist ---
            if action in self._MODS_REQUIRING_EXISTING_TARGET:
                state_target = names["stateName"]
                intent_target = names["intentName"]

                if action in ("remove_element", "modify_state", "add_state_body"):
                    if action == "add_state_body" and state_target in index["reasoning"]:
                        # The editor draws a reasoning state without reply rows; a row added
                        # to it would be saved and never shown or sent.
                        skipped.append({"reason": "reasoning_state", "mod": mod})
                    elif state_target and state_target in states:
                        kept.append(mod)
                        if action == "modify_state" and names["name"]:
                            record_rename(state_renames, state_target, mod["changes"]["name"].strip())
                            for known_names in (states, index["reasoning"]):
                                if state_target in known_names:
                                    known_names.remove(state_target)
                                    known_names.add(names["name"])
                            counts[names["name"]] = counts.pop(state_target, 0) + counts.get(names["name"], 0)
                        elif action == "remove_element":
                            removed.add(state_target)
                            states.discard(state_target)
                            index["reasoning"].discard(state_target)
                            counts.pop(state_target, None)
                    elif intent_target and intent_target in intents and action == "remove_element":
                        kept.append(mod)
                        intents.discard(intent_target)
                    else:
                        skipped.append({"reason": "missing_target", "mod": mod})
                    continue

                if action in ("modify_intent", "add_intent_training_phrase"):
                    if intent_target and intent_target in intents:
                        kept.append(mod)
                        if action == "modify_intent" and names["name"]:
                            record_rename(intent_renames, intent_target, mod["changes"]["name"].strip())
                            intents.discard(intent_target)
                            intents.add(names["name"])
                    else:
                        skipped.append({"reason": "missing_target", "mod": mod})
                    continue

                if action in ("add_transition", "remove_transition"):
                    # Source may be a state, an intent, or the initial node.
                    src = names["sourceStateName"] or state_target or intent_target
                    tgt = names["targetStateName"]
                    known = states | intents | removed | {"initial"}
                    # The source must resolve to a known element; the target,
                    # when specified, must also be known. An add_transition that
                    # references an element that doesn't exist fails loudly
                    # and is a deletion risk in batches.
                    if src and src in known and (tgt is None or tgt in known):
                        kept.append(mod)
                    else:
                        skipped.append({"reason": "missing_target", "mod": mod})
                    continue

            # Unknown / unclassified action → keep (frontend will validate),
            # but only if it carries some target. Bare actions are dropped.
            if any(names.values()):
                kept.append(mod)
            else:
                skipped.append({"reason": "no_target", "mod": mod})

        self._repair_added_transitions(kept, counts)

        return {"kept": kept, "skipped": skipped}

    def _added_element(self, mod: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """``(kind, lowercased name)`` of the state or intent *mod* adds, ``(None, None)`` for a component."""
        kind = {"add_state": "state", "add_intent": "intent"}.get(mod.get("action"))
        if not kind:
            return None, None
        names = self._mod_target_names(mod)
        return kind, names[f"{kind}Name"] or names["name"]

    def _freed_names(self, mod_list: List[Any], states: set, intents: set) -> Dict[Tuple[str, str], int]:
        """``(kind, name)`` of each state / intent of the model that *mod_list* renames or removes,
        with the position of the first operation that does."""
        freed: Dict[Tuple[str, str], int] = {}
        for position, mod in enumerate(mod_list):
            if not isinstance(mod, dict) or mod.get("action") not in ("modify_state", "modify_intent", "remove_element"):
                continue
            names = self._mod_target_names(mod)
            if mod["action"] != "remove_element" and not names["name"]:
                continue
            for kind, known in (("state", states), ("intent", intents)):
                name = names[f"{kind}Name"]
                if name in known and name != names["name"]:
                    freed.setdefault((kind, name), position)
                    break
        return freed

    @staticmethod
    def _rewrite_renamed_refs(
        mod: Dict[str, Any], state_renames: Dict[str, str], intent_renames: Dict[str, str],
    ) -> None:
        """Point *mod* at the new names of the states and intents renamed before it (mutates *mod*)."""
        for part, key, renames in (
            ("target", "stateName", state_renames),
            ("target", "sourceStateName", state_renames),
            ("target", "targetStateName", state_renames),
            ("target", "intentName", intent_renames),
            ("changes", "intentName", intent_renames),
        ):
            fields = mod.get(part)
            value = fields.get(key) if isinstance(fields, dict) else None
            if isinstance(value, str) and value.strip().lower() in renames:
                fields[key] = renames[value.strip().lower()]

    @staticmethod
    def _existing_transition_counts(current_model: Dict[str, Any]) -> Dict[str, int]:
        """Number of transitions leaving each state of *current_model* (lowercased state name)."""
        counts: Dict[str, int] = {}
        if not isinstance(current_model, dict):
            return counts
        elements = agent_model_elements(current_model)
        relationships = current_model.get("relationships")
        if not isinstance(relationships, dict):
            return counts
        for rel in relationships.values():
            if not isinstance(rel, dict) or rel.get("type") != "AgentStateTransition":
                continue
            source = rel.get("source")
            source_id = source.get("element") if isinstance(source, dict) else source
            name = (elements.get(source_id) or {}).get("name") if isinstance(source_id, str) else None
            if isinstance(name, str) and name.strip():
                key = name.strip().lower()
                counts[key] = counts.get(key, 0) + 1
        return counts

    def _repair_added_transitions(
        self, kept: List[Dict[str, Any]], counts: Dict[str, int],
    ) -> None:
        """Give an ``add_transition`` that names no usable trigger the one it must have.

        Same rule as ``_resolve_unusable_transitions`` for a whole system: alone on its source
        state it continues (``auto``); next to other transitions (already in the model or added
        in this batch) it means "anything else" (``when_no_intent_matched``), because BAF does
        not allow ``auto`` next to another transition. Covers no condition at all, an
        intent-matched one that names no intent, and a custom condition without code.
        *counts* is the number of transitions that already leave each state.
        """
        added = [m for m in kept if m.get("action") == "add_transition"]

        def _source(mod: Dict[str, Any]) -> Optional[str]:
            names = self._mod_target_names(mod)
            return names["sourceStateName"] or names["stateName"] or names["intentName"]

        batch_counts: Dict[str, int] = {}
        for mod in added:
            src = _source(mod)
            if src:
                batch_counts[src] = batch_counts.get(src, 0) + 1

        for mod in added:
            src = _source(mod)
            if not src or src == "initial":
                continue
            target = mod.get("target") or {}
            changes = mod.get("changes")
            if not isinstance(changes, dict):
                changes = {}
                mod["changes"] = changes
            condition = (changes.get("condition") or "").strip()
            intent = changes.get("intentName") or target.get("intentName") or changes.get("name")
            unusable = (
                not condition
                or (condition == "when_intent_matched" and not str(intent or "").strip())
                or (condition == "custom_condition" and not str(changes.get("conditionCode") or "").strip())
            )
            if not unusable:
                continue
            has_siblings = counts.get(src, 0) + batch_counts.get(src, 0) > 1
            changes["condition"] = "when_no_intent_matched" if has_siblings else "auto"
            changes.pop("conditionCode", None)
            changes.pop("intentName", None)

    @staticmethod
    def _added_state_display_name(mod: Dict[str, Any]) -> Optional[str]:
        """Raw (non-normalized) display name of an ``add_state`` op.

        Used for user-facing notes, so it keeps the original casing rather than
        the lowercased form ``_mod_target_names`` returns.
        """
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}
        name = target.get("stateName") or changes.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return None

    def _find_orphan_added_states(self, kept: List[Dict[str, Any]]) -> List[str]:
        """Names of kept ``add_state`` ops that no kept transition references.

        A newly added state with no ``add_transition``/``remove_transition``
        naming it (as source or target) is left disconnected from the rest of
        the agent. We surface these honestly rather than fabricating an edge.
        """
        connected: set = set()
        for mod in kept:
            if not isinstance(mod, dict):
                continue
            if mod.get("action") in ("add_transition", "remove_transition"):
                names = self._mod_target_names(mod)
                for key in ("sourceStateName", "targetStateName", "stateName", "intentName"):
                    if names.get(key):
                        connected.add(names[key])
        orphans: List[str] = []
        for mod in kept:
            if not isinstance(mod, dict) or mod.get("action") != "add_state":
                continue
            display = self._added_state_display_name(mod)
            if display and display.lower() not in connected:
                orphans.append(display)
        return orphans

    @staticmethod
    def _orphan_states_note(orphans: List[str]) -> str:
        """Plain-language note appended when new states are left unconnected."""
        if not orphans:
            return ""
        if len(orphans) == 1:
            return (
                f"\n\nNote: I added **{orphans[0]}** but it isn't connected to the "
                f"rest of the agent yet — tell me which state should lead into it "
                f"(or out of it) and I'll wire it up."
            )
        joined = ", ".join(f"**{n}**" for n in orphans)
        return (
            f"\n\nNote: I added {joined} but they aren't connected to the rest of "
            f"the agent yet — tell me which states should lead into them (or out "
            f"of them) and I'll wire them up."
        )

    def _skipped_changes_note(self, skipped: List[Dict[str, Any]]) -> str:
        """What the reply says about the operations left out of an applied batch.

        A repeated element is mentioned only when it came with content (replies,
        phrases, settings) or was meant to be a new one under a freed name;
        otherwise nothing the user asked for is missing.
        """
        def _named(reason: str) -> str:
            return ", ".join(
                f"**{self._sanitize_target_name(self._build_mod_target_name(m.get('action', ''), m.get('target') or {}, m))}**"
                for m in (s["mod"] for s in skipped if s["reason"] == reason)
            )

        skipped = [
            s for s in skipped
            if s["reason"] != "exists" or s.get("reused_name")
            or any(v for k, v in (s["mod"].get("changes") or {}).items() if k != "name")
        ]
        reasons = [s["reason"] for s in skipped]
        note = ""
        if "missing_target" in reasons:
            note += (
                f"{SKIPPED_PARTS_NOTE} {reasons.count('missing_target')} change(s) to elements "
                f"I couldn't find: {_named('missing_target')}."
            )
        if "reasoning_state" in reasons:
            count = reasons.count("reasoning_state")
            note += (
                f"{SKIPPED_PARTS_NOTE} {count} {'reply' if count == 1 else 'replies'} for a reasoning "
                f"state, which has no reply rows: {_named('reasoning_state')}."
            )
        if "exists" in reasons:
            note += f"{SKIPPED_PARTS_NOTE} {reasons.count('exists')} addition(s) that already exist: {_named('exists')}."
        unclear = reasons.count("no_target") + reasons.count("malformed")
        if unclear:
            note += f"{SKIPPED_PARTS_NOTE} {unclear} change(s) that didn't say which element to change."
        return note

    def _clarify_response(self, message: str) -> Dict[str, Any]:
        """Return a non-mutating clarification message.

        Crucially this carries ``action == 'assistant_message'`` (not
        ``modify_model``) so the executor replies with text and the existing
        diagram is left completely untouched (data-loss guard).
        """
        return {
            "action": Action.ASSISTANT_MESSAGE,
            "diagramType": self.get_diagram_type(),
            "message": message,
        }

    def _prepare_modification(self, user_request: str, current_model: Dict[str, Any] = None, **kwargs) -> Any:
        """Generate modifications for existing agent diagram elements.

        Safety contract (never violate): a modify request must NEVER delete or
        empty an existing agent diagram. If the requested change can't be
        parsed or safely applied, we return a clarifying ``assistant_message``
        and leave the diagram unchanged.
        """
        system_prompt = agent_prompts.MODIFY_SYSTEM_PROMPT_AGENT

        # Build context from current model using centralized summariser
        context_block = ''
        if current_model and isinstance(current_model, dict):
            summary = detailed_model_summary(current_model, 'AgentDiagram')
            if summary and 'no model data' not in summary and 'no structured model' not in summary:
                context_block = '\n\n' + summary

        return system_prompt, f"Modify the agent diagram: {user_request}{context_block}"

    def _build_modification(
        self, user_request: str, current_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        system_prompt, user_prompt = prepared
        # Per-request results of the post-processor, kept local: handlers
        # are singletons shared by every session.
        orphans: List[str] = []
        skipped: List[Dict[str, Any]] = []

        # Validate every LLM-proposed modification against the *real* model
        # before it is wrapped into the outgoing payload. This is what turns a
        # hallucinated / destructive batch into a safe, no-op clarification.
        def _post_processor(mod_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            result = self._validate_modifications(mod_list, current_model or {})
            kept = result["kept"]
            if not kept:
                # Nothing safe to apply. Abort here so the executor never sends
                # an empty / destructive modify_model payload — the diagram is
                # left exactly as-is. The skip records word an honest reply
                # ("X already exists", "couldn't find Y", …).
                raise _EmptyModificationError(result["skipped"])
            skipped.extend(result["skipped"])
            # Backstop: flag any just-added state that no kept transition wires
            # into the flow, because the LLM emitted none or it was left out. We don't
            # invent an edge — we tell the user honestly (message appended below).
            orphans.extend(self._find_orphan_added_states(kept))
            # Guarantee every replyType="code" reply is a proper function block
            # before it is applied.
            return self._fix_code_replies_in_modifications(kept)

        spec = self._execute_modification(
            user_prompt, system_prompt, AgentModificationResponse,
            post_processor=_post_processor, links=kwargs.get("links"),
        )
        # Say what was left out and which new states nothing leads to, so the
        # reply never reads as if everything had been applied.
        notes = self._skipped_changes_note(skipped) + self._orphan_states_note(orphans)
        if notes and isinstance(spec, dict) and spec.get("action") == Action.MODIFY_MODEL:
            spec["message"] = ((spec.get("message") or "") + notes).strip()
        return spec

    def _existing_links(self, mod: Dict[str, Any], model: Dict[str, Any]) -> Optional[ExistingLinks]:
        if mod.get("action") != "remove_transition":
            return None
        target = mod.get("target") or {}
        source, dest = target.get("sourceStateName"), target.get("targetStateName")
        states = {i: e for i, e in agent_model_elements(model).items()
                  if isinstance(e, dict) and e.get("type") in ("AgentState", "AgentReasoningState")}
        links = links_between(model, element_ids(states, source), element_ids(states, dest))

        def names(rel: Dict[str, Any]) -> List[str]:
            trigger = agent_transition_trigger(rel) or "no trigger"
            # "when_no_intent_matched" reads "no intent matched" in the reply.
            shown = trigger[5:].replace("_", " ") if trigger.startswith("when_") else trigger
            return [shown, trigger, f"on intent: {trigger}", (rel.get("predefined") or {}).get("predefinedType") or trigger]

        return ExistingLinks(
            "transition", f"from **{source}** to **{dest}**",
            {rid: names(rel) for rid, rel in links.items()},
            wanted=target.get("transitionName"), ends=(source, dest),
            unnamed=[rid for rid, rel in links.items() if not agent_transition_trigger(rel)],
        )

    def _modification_failure_reply(self, exc, user_request, current_model, **kwargs) -> Dict[str, Any]:
        if isinstance(exc, ModelRefusal):
            return self._error_response(exc.user_message(), code="model_refusal", retryable=False)
        return self._clarify_response(
            "I couldn't process that modification. Please rephrase your request — "
            "for example: *'Add a new intent called OrderPizza'* or "
            "*'Add a transition from greeting to support'*. Your diagram is unchanged."
        )

    def _modification_crash_reply(self, exc, user_request, current_model, **kwargs) -> Dict[str, Any]:
        if isinstance(exc, _EmptyModificationError):
            # No safe, applicable change survived validation: leave the
            # diagram untouched and ask the user to clarify.
            return self._clarify_response(self._build_clarification_message(exc.skipped))
        return self.generate_fallback_modification(user_request)

    def _build_clarification_message(self, skipped: List[Dict[str, Any]]) -> str:
        """Build an honest clarification message from the validator's skip records."""
        reasons = {s.get("reason") for s in skipped if isinstance(s, dict)}

        if "exists" in reasons:
            return (
                "That element already exists in the agent diagram, so I didn't add a "
                "duplicate. Did you want to rename it, add replies/training phrases, or "
                "connect it to another state? Let me know what to change."
            )
        if "reasoning_state" in reasons:
            return (
                "That state is a reasoning state: it runs an LLM loop instead of sending "
                "fixed replies, so it has no reply rows to add to. Did you want to add the "
                "reply to a regular state, or add a transition from the reasoning state?"
            )
        if "missing_target" in reasons:
            return (
                "I couldn't find the element you referred to in the current agent diagram, "
                "so I didn't change anything. Please use the exact name of an existing state "
                "or intent — or tell me to create it first."
            )
        # Generic ambiguity / nonsense input (stray-word cases).
        return (
            "I'm not sure what change you'd like me to make to the agent diagram, so I left "
            "it unchanged. Try something specific like *'Add an intent called Greeting'*, "
            "*'Rename the welcome state to start'*, or *'Add a transition from greeting to "
            "support'*."
        )

    @staticmethod
    def _fix_code_replies_in_modifications(mod_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """post_processor for _execute_modification: guarantee every
        replyType="code" reply produced by add_state / add_state_body /
        modify_state is a proper `def name(session):` block (see
        _ensure_code_reply_is_function and modeling-agent#8)."""
        for mod in mod_list:
            changes = mod.get("changes")
            if not isinstance(changes, dict):
                continue

            target = mod.get("target") or {}
            name_hint = target.get("stateName") or "custom_action"

            if changes.get("replyType") == "code" and isinstance(changes.get("text"), str):
                changes["text"] = _ensure_code_reply_is_function(changes["text"], name_hint)

            replies = changes.get("replies")
            if isinstance(replies, list):
                for index, reply in enumerate(replies):
                    if (
                        isinstance(reply, dict)
                        and reply.get("replyType") == "code"
                        and isinstance(reply.get("text"), str)
                    ):
                        reply["text"] = _ensure_code_reply_is_function(reply["text"], f"{name_hint}_{index}")

        return mod_list

    def generate_fallback_modification(self, request: str) -> Dict[str, Any]:
        """Fallback when AI generation fails.

        IMPORTANT: this must NOT return a model-mutating payload. The previous
        implementation returned a ``modify_state`` on a fictional ``"unknown"``
        state, which (combined with the frontend's whole-model replace on
        ``modify_model``) was a data-loss hazard. We now return a non-mutating
        clarification so the existing diagram is always preserved.
        """
        return self._clarify_response(
            "I couldn't apply that modification automatically, so I left your agent diagram "
            "unchanged. Could you rephrase it? For example: *'Rename the greeting state to "
            "welcome'* or *'Add a new intent called OrderPizza'*."
        )
