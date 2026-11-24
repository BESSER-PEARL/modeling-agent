"""
Agent Diagram Handler
Handles generation of UML Agent Diagrams (multi-agent conversational flows)
"""

import logging
import re
from typing import Any

from llm.model_config import MODEL_GENERATION_LARGE, MODEL_GENERATION_SMALL
from prompts import agent_diagram as agent_prompts
from protocol.actions import (
    Action,
    assistant_message,
    inject_complete_system,
    inject_element,
)
from schemas import AgentModificationResponse, AgentSingleElementSpec, SystemAgentSpec
from utilities.model_context import agent_model_elements, detailed_model_summary

from ..core.base_handler import BaseDiagramHandler, ModelRefusal, ReplyNow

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

    def __init__(self, skipped: list[dict[str, Any]] | None = None):
        super().__init__()
        self.skipped = skipped or []


_UNUSABLE_KEY = "_unusable"  # internal marker on a transition whose trigger is chosen later


class AgentDiagramHandler(BaseDiagramHandler):
    """Handler for Agent Diagram generation"""

    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that agent system. Please try again or rephrase your request."
    _SINGLE_FAILURE_MESSAGE = "I couldn't generate that agent element. Please try again or rephrase your request."

    def get_diagram_type(self) -> str:
        return "AgentDiagram"

    def get_system_prompt(self) -> str:
        return agent_prompts.SYSTEM_PROMPT

    def _prepare_single_element(
        self, user_request: str, existing_model: dict[str, Any] | None = None, **kwargs
    ) -> tuple[str, str]:
        return self.get_system_prompt(), f"Create an agent diagram element specification for: {user_request}"

    def _build_single_element(
        self,
        user_request: str,
        existing_model: dict[str, Any] | None = None,
        *,
        prepared=None,
        **kwargs,
    ) -> dict[str, Any]:
        """Generate a single agent diagram element with deterministic positioning."""

        system_prompt, user_prompt = prepared

        # Single element → SMALL generation tier (latency-sensitive).
        parsed = self.predict_structured(
            user_prompt,
            AgentSingleElementSpec,
            system_prompt=system_prompt,
            model=MODEL_GENERATION_SMALL,
        )
        agent_spec = parsed.model_dump()

        normalized_spec = self._normalize_single_element_spec(agent_spec, user_request)

        # Remove any hallucinated position and apply deterministic layout
        normalized_spec.pop("position", None)
        self.apply_single_layout(normalized_spec, existing_model)

        message = self._build_single_element_message(normalized_spec)

        return inject_element(normalized_spec, self.get_diagram_type(), message)

    def _prepare_system(self, user_request: str, existing_model: dict[str, Any] | None = None, **kwargs) -> Any:
        # Multi-agent guard: the editor models ONE agent per Agent diagram, so
        # a "multi-agent system" request must not be silently flattened. Detect
        # it on the RAW user message (not the context-enriched prompt, which
        # mentions existing AgentDiagrams) and explain instead of misleading.
        import re as _re

        _raw = kwargs.get("raw_request") or user_request or ""
        if _re.search(
            r"\bmulti[\s-]?agents?\b|\bmultiple\s+agents?\b|\bseveral\s+agents?\b"
            r"|\b(?:two|three|four|five|\d+)\s+(?:separate\s+|different\s+|distinct\s+)?agents?\b"
            r"|\bagents?\s+that\s+(?:delegate|coordinate|communicate|hand\s*off|talk)\b",
            _raw,
            _re.IGNORECASE,
        ):
            return ReplyNow(
                assistant_message(
                    "BESSER's editor models **one agent per Agent diagram**, so I can't build "
                    "a true multi-agent system (agents delegating to each other) inside a single "
                    "diagram yet. I can either:\n\n"
                    "1. Build **one agent** that handles all those responsibilities as separate "
                    "conversation flows, or\n"
                    "2. Create **separate Agent diagrams** (one per agent) in their own tabs.\n\n"
                    "Which would you prefer? (For real agent-to-agent orchestration you'd wire "
                    "them together in Python with the BESSER Agentic Framework.)",
                )
            )

        return agent_prompts.COMPLETE_SYSTEM_PROMPT, f"{user_request}"

    def _build_system(
        self,
        user_request: str,
        existing_model: dict[str, Any] | None = None,
        *,
        prepared=None,
        **kwargs,
    ) -> dict[str, Any]:
        """Generate a complete agent conversation flow with deterministic positioning."""
        system_prompt, user_request_prompt = prepared

        # Complete-system generation → LARGE tier (see model_config).
        parsed = self.predict_structured(
            user_request_prompt,
            SystemAgentSpec,
            system_prompt=system_prompt,
            model=MODEL_GENERATION_LARGE,
        )
        system_spec = parsed.model_dump()

        normalized_system = self._normalize_system_spec(system_spec, user_request)

        # Strip any hallucinated positions and apply deterministic layout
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
        self.apply_system_layout(normalized_system, existing_model)

        states = normalized_system.get("states", [])
        intents = normalized_system.get("intents", [])
        sys_name = normalized_system.get("systemName", "AgentSystem")
        state_names = [s.get("stateName", "?") for s in states[:5]]
        intent_names = [i.get("intentName", "?") for i in intents[:5]]
        parts = [f"Built the **{sys_name}** agent system"]
        if state_names:
            parts.append(f" with states: {', '.join(f'**{n}**' for n in state_names)}")
        if intent_names:
            parts.append(f" and intents: {', '.join(f'**{n}**' for n in intent_names)}")
        component_counts = []
        for key, label in [
            ("llms", "LLM"),
            ("ragElements", "RAG DB"),
            ("tools", "tool"),
            ("skills", "skill"),
            ("workspaces", "workspace"),
            ("guis", "GUI"),
        ]:
            n = len(normalized_system.get(key, []))
            if n:
                component_counts.append(f"{n} {label}{'s' if n > 1 else ''}")
        if component_counts:
            parts.append(f", components: {', '.join(component_counts)}")
        parts.append(". Feel free to ask me to add more conversation flows or modify existing ones!")
        message = "".join(parts)

        return inject_complete_system(normalized_system, self.get_diagram_type(), message)

    def _system_crash_reply(self, exc, user_request, existing_model, **kwargs) -> dict[str, Any]:
        return self.generate_fallback_system(user_request)

    def generate_fallback_element(self, request: str) -> dict[str, Any]:
        """Generate a fallback agent element when AI generation fails"""
        state_name = self.extract_name_from_request(request, "support")
        fallback_spec = {
            "type": "state",
            "stateName": state_name.lower(),
            "replies": [
                {"text": f"How can I assist with {state_name}?", "replyType": "text"},
                {"text": "I'm here to help you move forward.", "replyType": "text"},
            ],
            "fallbackBodies": [{"text": "Let me know how else I can help.", "replyType": "text"}],
        }

        # Apply deterministic positioning so the element doesn't render at 0,0
        self.apply_single_layout(fallback_spec, None)

        return inject_element(
            fallback_spec,
            self.get_diagram_type(),
            f"I created a starter **{fallback_spec['stateName']}** agent state. Describe the conversation flow in more detail and I'll add intents, replies, and transitions!",
        )

    def generate_fallback_system(self, request: str = "Agent") -> dict[str, Any]:
        """Generate a fallback agent system"""
        base_name = self.extract_name_from_request(request, "Assistant")
        system_spec = {
            "systemName": f"{base_name}AgentSystem",
            "hasInitialNode": True,
            "intents": [
                {"type": "intent", "intentName": "Greeting", "trainingPhrases": ["hi", "hello", "hey"]},
                {
                    "type": "intent",
                    "intentName": "Support",
                    "trainingPhrases": ["I need help", "support please", "can you assist"],
                },
            ],
            "states": [
                {
                    "type": "state",
                    "stateName": "initialGreeting",
                    "replies": [
                        {"text": "Hi there!", "replyType": "text"},
                        {"text": "How are you doing today?", "replyType": "text"},
                    ],
                    "fallbackBodies": [{"text": "If you need help just ask.", "replyType": "text"}],
                },
                {
                    "type": "state",
                    "stateName": "supportResponse",
                    "replies": [
                        {"text": "I'm sorry you're facing trouble.", "replyType": "text"},
                        {"text": "Let me gather some details to help.", "replyType": "text"},
                    ],
                    "fallbackBodies": [{"text": "You can rephrase what you need help with.", "replyType": "text"}],
                },
            ],
            "transitions": [
                {
                    "source": "initial",
                    "target": "initialGreeting",
                    "condition": "when_intent_matched",
                    "conditionValue": "Greeting",
                    "label": "",
                },
                {
                    "source": "initialGreeting",
                    "target": "supportResponse",
                    "condition": "when_intent_matched",
                    "conditionValue": "Support",
                    "label": "",
                },
                {
                    "source": "supportResponse",
                    "target": "initialGreeting",
                    "condition": "auto",
                    "conditionValue": "",
                    "label": "",
                },
            ],
        }

        # Apply deterministic positioning so elements don't render at 0,0
        self.apply_system_layout(system_spec, None)

        return inject_complete_system(
            system_spec,
            self.get_diagram_type(),
            "I created a starter chatbot agent with greeting and support flows. Describe your conversation scenarios in more detail (e.g. *'Create a pizza ordering bot with menu browsing and checkout'*) and I'll build a richer system!",
        )

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    def _normalize_single_element_spec(self, spec: dict[str, Any], request: str) -> dict[str, Any]:
        """Ensure single element spec matches converter expectations"""
        element_type = str(spec.get("type") or spec.get("elementType") or "").lower()

        if element_type == "intent":
            normalized_intent = self._normalize_intent_spec(spec, request)
            if not normalized_intent:
                # A single-intent request with no usable training phrases used
                # to raise here, get swallowed by the broad except in
                # generate_single_element, and fall back to building a STATE —
                # the opposite of what the user asked for. Instead,
                # synthesize a couple of starter phrases from the intent name
                # so we still create an intent the user can flesh out.
                intent_name = (
                    spec.get("intentName") or spec.get("name") or self.extract_name_from_request(request, "Intent")
                )
                normalized_intent = {
                    "type": "intent",
                    "intentName": intent_name,
                    "trainingPhrases": self._default_training_phrases(intent_name),
                }
                position = self._normalize_position(spec)
                if position:
                    normalized_intent["position"] = position
            return normalized_intent

        if element_type in {"initial", "initialnode", "start"}:
            normalized_initial = {"type": "initial"}
            position = self._normalize_position(spec)
            if position:
                normalized_initial["position"] = position
            return normalized_initial

        # Default to state specification
        return self._normalize_state_spec(spec, request)

    def _normalize_state_spec(self, spec: dict[str, Any], request: str) -> dict[str, Any]:
        """Normalize a state specification"""
        state_name = spec.get("stateName") or spec.get("name")
        if not state_name:
            state_name = self.extract_name_from_request(request, "newState").lower()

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
            "fallbackBodies": fallback_bodies,
        }
        position = self._normalize_position(spec)
        if position:
            normalized_state["position"] = position
        return normalized_state

    def _normalize_intent_spec(self, spec: dict[str, Any], request: str) -> dict[str, Any]:
        """Normalize an intent specification. Returns None if no usable phrases."""
        intent_name = spec.get("intentName") or spec.get("name")
        if not intent_name:
            intent_name = self.extract_name_from_request(request, "Intent")

        raw_phrases = spec.get("trainingPhrases") or spec.get("intentBodies") or spec.get("examples") or []
        phrases: list[str] = []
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

        normalized_intent: dict[str, Any] = {
            "type": "intent",
            "intentName": intent_name,
            "trainingPhrases": phrases[:5],
        }
        intent_desc = spec.get("intentDescription") or spec.get("description")
        if intent_desc:
            normalized_intent["intentDescription"] = intent_desc
        position = self._normalize_position(spec)
        if position:
            normalized_intent["position"] = position
        return normalized_intent

    @staticmethod
    def _default_training_phrases(intent_name: str) -> list[str]:
        """Synthesize starter training phrases from an intent name.

        Used when the user asks to create an intent but provides no example
        utterances — an intent with zero phrases is unusable, so we seed a
        couple of sensible defaults derived from the (camelCase / snake_case)
        intent name instead of failing.
        """
        raw = (intent_name or "Intent").strip()
        # Split camelCase and snake/kebab-case into words.
        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw)
        spaced = re.sub(r"[_\-]+", " ", spaced)
        humanized = " ".join(spaced.split()).lower().strip() or "this"
        phrases = [humanized, f"I want to {humanized}"]
        # De-duplicate while preserving order.
        seen: set[str] = set()
        unique: list[str] = []
        for phrase in phrases:
            if phrase and phrase not in seen:
                seen.add(phrase)
                unique.append(phrase)
        return unique

    def _normalize_reply_list(
        self,
        replies: Any,
        default_text: str,
        name_hint: str = "custom_action",
    ) -> list[dict[str, Any]]:
        """Normalize reply/fallback entries into structured dictionaries, preserving all extra action fields."""
        normalized: list[dict[str, Any]] = []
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
                    result: dict[str, Any] = {
                        k: v
                        for k, v in entry.items()
                        if k not in {"text", "replyType", "type", "message", "name"} and v is not None
                    }
                    result["text"] = text
                    result["replyType"] = reply_type
                    normalized.append(result)

        if not normalized and default_text:
            normalized.append({"text": default_text, "replyType": "text"})

        return normalized

    def _normalize_system_spec(self, spec: dict[str, Any], request: str) -> dict[str, Any]:
        """Normalize a complete agent system specification"""
        system_name = spec.get("systemName") or self.extract_name_from_request(request, "AgentSystem")

        intents = [
            normalized
            for intent_spec in spec.get("intents", [])
            for normalized in [self._normalize_intent_spec(intent_spec, request)]
            if normalized
        ]

        states = [self._normalize_state_spec(state_spec, request) for state_spec in spec.get("states", [])]

        transitions: list[dict[str, Any]] = []
        for transition in spec.get("transitions", []):
            if not transition:
                continue
            normalized = self._normalize_transition_spec(transition, states)
            if normalized:
                transitions.append(normalized)
        self._resolve_unusable_transitions(transitions)

        has_initial = bool(spec.get("hasInitialNode", True))
        if has_initial and states:
            has_initial_transition = any(t.get("source") == "initial" for t in transitions)
            if not has_initial_transition:
                transitions.insert(
                    0,
                    {
                        "source": "initial",
                        "target": states[0]["stateName"],
                        "condition": "auto",
                        "conditionValue": "",
                        "label": "",
                    },
                )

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

    def _normalize_position(self, spec: Any) -> dict[str, int] | None:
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

    def _normalize_transition_spec(
        self, transition: dict[str, Any], states: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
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
            transition.get("conditionValue") or transition.get("intent") or transition.get("triggerValue") or ""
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
            "label": label,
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
    def _resolve_unusable_transitions(transitions: list[dict[str, Any]]) -> None:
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
                other is not transition and other.get("source") == transition.get("source") for other in transitions
            )
            transition["condition"] = "when_no_intent_matched" if has_siblings else "auto"
            transition["conditionValue"] = ""
            transition.pop("conditionCode", None)

    def _build_single_element_message(self, spec: dict[str, Any]) -> str:
        """Generate a friendly status message for a single element."""
        element_type = spec.get("type")

        if element_type == "intent":
            name = spec.get("intentName", "Intent")
            phrases = spec.get("trainingPhrases", [])
            phrase_preview = ", ".join(f'*"{p}"*' for p in phrases[:3])
            msg = f"Created the **{name}** intent"
            if phrase_preview:
                msg += f" with training phrases: {phrase_preview}"
                if len(phrases) > 3:
                    msg += f" (+{len(phrases) - 3} more)"
            msg += ". You can ask me to add more intents or connect them to states!"
            return msg

        if element_type == "initial":
            return (
                "Created the **initial node** for the agent flow. Add states and intents to build out the conversation!"
            )

        name = spec.get("stateName", "State")
        replies = spec.get("replies", [])
        msg = f"Created agent state **{name}**"
        if replies:
            msg += f" with {len(replies)} reply option(s)"
        msg += ". You can ask me to add transitions, intents, or more states!"
        return msg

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
        "add_state",
        "add_intent",
        "add_rag_element",
        "add_llm",
        "add_tool",
        "add_skill",
        "add_workspace",
        "add_gui",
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

    # Verbs/keywords that signal a genuine modeling instruction. A modify
    # request that contains none of these (and is just a stray word or two) is
    # treated as ambiguous: we ask for clarification rather than letting the
    # LLM invent an arbitrary add/remove.
    _MODIFY_INTENT_KEYWORDS = (
        "add",
        "create",
        "new",
        "make",
        "insert",
        "append",
        "remove",
        "delete",
        "drop",
        "erase",
        "rename",
        "change",
        "update",
        "modify",
        "edit",
        "set",
        "replace",
        "connect",
        "link",
        "transition",
        "branch",
        "route",
        "flow",
        "state",
        "intent",
        "reply",
        "response",
        "phrase",
        "training",
        "between",
        "from",
        "to",
        "rag",
        "knowledge",
        "fallback",
        "llm",
        "tool",
        "skill",
        "workspace",
        "gui",
    )

    @classmethod
    def _looks_like_actionable_request(cls, raw_request: str | None) -> bool:
        """Heuristic: does *raw_request* read like a real modeling instruction?

        Returns ``False`` for empty input, a single stray token, or a short
        phrase with no recognizable modeling verb/keyword (e.g. "ggg",
        "gggIntent", "dfdf"). Such inputs must NOT mutate the model — the
        caller turns a ``False`` here into a clarification prompt.

        Conservative by design: anything with a real keyword, or any
        multi-word request long enough to carry intent, passes through to the
        LLM so we don't block legitimate edits.
        """
        if not isinstance(raw_request, str):
            return False
        text = raw_request.strip()
        if not text:
            return False

        # Tokenise on word boundaries so a keyword must appear as a whole word.
        # This is deliberate: "gggIntent" must NOT match the keyword "intent"
        # (a stray-word case), while "add intent" does.
        import re

        tokens = {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}
        if tokens & set(cls._MODIFY_INTENT_KEYWORDS):
            return True

        # No keyword matched. A single token (or a very short, verbless blurt)
        # is treated as ambiguous. Longer free-text descriptions are allowed
        # through — they may describe a flow without using our keyword list.
        word_count = len(text.split())
        if word_count <= 2:
            return False
        # 3+ words with no keyword and short overall → still ambiguous.
        return len(text) >= 25

    @staticmethod
    def _index_existing_agent_model(current_model: dict[str, Any]) -> dict[str, set]:
        """Extract the names of existing states / intents / components.

        Reads every storage format (``elements``, ``agentComponents`` and the
        editor's new ``components`` section). Returns lowercase name sets so target matching is case-insensitive
        (mirrors the frontend modifier's ``findElementByName`` behaviour).
        Missing / malformed models yield empty sets — the validator then
        treats every target as absent, which is the safe (non-destructive)
        default.
        """
        states: set = set()
        intents: set = set()
        components: dict[str, set] = {}  # element type -> names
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
                elif el_type == "AgentIntent":
                    intents.add(key)
                elif isinstance(el_type, str):
                    components.setdefault(el_type, set()).add(key)
        rag = components.get("AgentRagElement", set())
        return {"states": states, "intents": intents, "rag": rag, "components": components}

    @staticmethod
    def _mod_target_names(mod: dict[str, Any]) -> dict[str, str | None]:
        """Pull the (lowercased) state / intent names a modification refers to."""
        target = mod.get("target") or {}
        changes = mod.get("changes") or {}

        def _norm(value: Any) -> str | None:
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
        self,
        mod_list: list[dict[str, Any]],
        current_model: dict[str, Any],
    ) -> dict[str, Any]:
        """Drop modifications that can't be safely applied to *current_model*.

        Guards against two failure classes:

        * Hallucinated removals / edits of elements that don't
          exist. We verify the target exists before keeping a destructive or
          editing modification, so the agent never claims to have removed
          something that was never there.
        * Re-adding an element that already exists. We drop duplicate
          ``add_*`` operations and report that it already exists.

        Returns ``{"kept": [...], "skipped": [{reason, mod}, ...]}``. The
        caller is responsible for turning an empty ``kept`` list into a
        non-mutating clarification instead of a destructive payload.
        """
        index = self._index_existing_agent_model(current_model)
        states, intents = index["states"], index["intents"]
        components = index.get("components", {})

        # --- First pass: names of states/intents ADDED in this same batch ----
        # A transition whose endpoint is a state/intent that is itself being
        # added in the SAME batch would otherwise be dropped as
        # "missing_target" (it isn't in the *existing* model yet), leaving the
        # new state silently orphaned. We collect the normalized names of add ops that
        # will survive their own add-validation and treat them as "pending"
        # endpoints when validating transitions below. Normalization matches
        # ``_index_existing_agent_model`` (lowercased) so membership works.
        pending: set = set()
        for mod in mod_list:
            if not isinstance(mod, dict):
                continue
            names = self._mod_target_names(mod)
            action = mod.get("action")
            if action == "add_state":
                # Duplicate of an existing state → skipped as "exists"; the name
                # is already in ``states`` so it must not join ``pending``.
                if names["stateName"] and names["stateName"] in states:
                    continue
                add_name = names["stateName"] or names["name"]
                if add_name:
                    pending.add(add_name)
            elif action == "add_intent":
                if names["intentName"] and names["intentName"] in intents:
                    continue
                add_name = names["intentName"] or names["name"]
                if add_name:
                    pending.add(add_name)

        kept: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for mod in mod_list:
            if not isinstance(mod, dict):
                skipped.append({"reason": "malformed", "mod": mod})
                continue
            action = mod.get("action")
            names = self._mod_target_names(mod)

            # --- Adds: refuse to duplicate an element that already exists ---
            if action in self._MODS_THAT_ADD:
                if action == "add_state" and names["stateName"] and names["stateName"] in states:
                    skipped.append({"reason": "exists", "mod": mod})
                    continue
                if action == "add_intent" and names["intentName"] and names["intentName"] in intents:
                    skipped.append({"reason": "exists", "mod": mod})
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
                if action in ("add_state",) and not names["stateName"] and not names["name"]:
                    skipped.append({"reason": "no_target", "mod": mod})
                    continue
                if action == "add_intent" and not names["intentName"] and not names["name"]:
                    skipped.append({"reason": "no_target", "mod": mod})
                    continue
                kept.append(mod)
                continue

            # --- Target-requiring actions: the element MUST already exist ---
            if action in self._MODS_REQUIRING_EXISTING_TARGET:
                state_target = names["stateName"]
                intent_target = names["intentName"]

                if action in ("remove_element", "modify_state", "add_state_body"):
                    if (
                        state_target
                        and state_target in states
                        or intent_target
                        and intent_target in intents
                        and action in ("remove_element", "modify_intent")
                    ):
                        kept.append(mod)
                    else:
                        skipped.append({"reason": "missing_target", "mod": mod})
                    continue

                if action in ("modify_intent", "add_intent_training_phrase"):
                    if intent_target and intent_target in intents:
                        kept.append(mod)
                    else:
                        skipped.append({"reason": "missing_target", "mod": mod})
                    continue

                if action in ("add_transition", "remove_transition"):
                    # Source may be a state, an intent, or the initial node.
                    src = names["sourceStateName"] or state_target or intent_target
                    tgt = names["targetStateName"]
                    # ``pending`` lets a transition into/out of a just-added
                    # state or intent survive (same-batch orphans).
                    known = states | intents | pending | {"initial"}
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

        # Stable reorder: every add_state / add_intent must appear BEFORE any
        # add_transition / remove_transition. The frontend applies kept mods in
        # array order and resolves a transition's endpoints by name at apply
        # time, so a transition referencing a just-added state must not precede
        # the add op that introduces it. Relative order within each group (and
        # among all other ops) is preserved (Python's sort is stable).
        def _reorder_rank(mod: Any) -> int:
            act = mod.get("action") if isinstance(mod, dict) else None
            if act in ("add_state", "add_intent"):
                return 0
            if act in ("add_transition", "remove_transition"):
                return 2
            return 1

        kept.sort(key=_reorder_rank)
        self._repair_added_transitions(kept, current_model)

        return {"kept": kept, "skipped": skipped}

    @staticmethod
    def _existing_transition_counts(current_model: dict[str, Any]) -> dict[str, int]:
        """Number of transitions leaving each state of *current_model* (lowercased state name)."""
        counts: dict[str, int] = {}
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

    def _repair_added_transitions(self, kept: list[dict[str, Any]], current_model: dict[str, Any]) -> None:
        """Give an ``add_transition`` that names no usable trigger the one it must have.

        Same rule as ``_resolve_unusable_transitions`` for a whole system: alone on its source
        state it continues (``auto``); next to other transitions (already in the model or added
        in this batch) it means "anything else" (``when_no_intent_matched``), because BAF does
        not allow ``auto`` next to another transition. Covers no condition at all, an
        intent-matched one that names no intent, and a custom condition without code.
        """
        counts = self._existing_transition_counts(current_model)
        added = [m for m in kept if m.get("action") == "add_transition"]

        def _source(mod: dict[str, Any]) -> str | None:
            names = self._mod_target_names(mod)
            return names["sourceStateName"] or names["stateName"] or names["intentName"]

        batch_counts: dict[str, int] = {}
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
    def _added_state_display_name(mod: dict[str, Any]) -> str | None:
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

    def _find_orphan_added_states(self, kept: list[dict[str, Any]]) -> list[str]:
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
        orphans: list[str] = []
        for mod in kept:
            if not isinstance(mod, dict) or mod.get("action") != "add_state":
                continue
            display = self._added_state_display_name(mod)
            if display and display.lower() not in connected:
                orphans.append(display)
        return orphans

    @staticmethod
    def _orphan_states_note(orphans: list[str]) -> str:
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

    def _clarify_response(self, message: str) -> dict[str, Any]:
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

    def _prepare_modification(self, user_request: str, current_model: dict[str, Any] | None = None, **kwargs) -> Any:
        """Generate modifications for existing agent diagram elements.

        Safety contract (never violate): a modify request must NEVER delete or
        empty an existing agent diagram. If the requested change can't be
        parsed or safely applied, we return a clarifying ``assistant_message``
        and leave the diagram unchanged.
        """

        # ── Ambiguity guard ──────────────────────────────────────────────
        # A stray word ("ggg", "gggIntent", "dfdf") is not an instruction.
        # Don't let the LLM invent an add/remove for it — ask what they mean.
        # Use the raw user message (not the context-enriched ``user_request``).
        raw_request = kwargs.get("raw_request")
        if raw_request is None:
            raw_request = user_request
        if not self._looks_like_actionable_request(raw_request):
            logger.info(
                "[AgentDiagram] Modify request looks ambiguous/non-actionable "
                "(%r) — asking for clarification, diagram left unchanged.",
                (raw_request or "")[:60],
            )
            return ReplyNow(
                self._clarify_response(
                    "I'm not sure what change you'd like me to make to the agent diagram. "
                    f'"{(raw_request or "").strip()[:60]}" doesn\'t map to a specific edit, so '
                    "I left the diagram unchanged. Try something like *'Add an intent called "
                    "Greeting'*, *'Rename the welcome state to start'*, or *'Add a transition "
                    "from greeting to support'*."
                )
            )

        system_prompt = agent_prompts.MODIFY_SYSTEM_PROMPT_AGENT

        # Build context from current model using centralized summariser
        context_block = ""
        if current_model and isinstance(current_model, dict):
            summary = detailed_model_summary(current_model, "AgentDiagram")
            if summary and "no model data" not in summary and "no structured model" not in summary:
                context_block = "\n\n" + summary

        return system_prompt, f"Modify the agent diagram: {user_request}{context_block}"

    def _build_modification(
        self,
        user_request: str,
        current_model: dict[str, Any] | None = None,
        *,
        prepared=None,
        **kwargs,
    ) -> dict[str, Any]:
        system_prompt, user_prompt = prepared
        # Per-request results of the post-processor, kept local: handlers
        # are singletons shared by every session.
        orphans: list[str] = []

        # Validate every LLM-proposed modification against the *real* model
        # before it is wrapped into the outgoing payload. This is what turns a
        # hallucinated / destructive batch into a safe, no-op clarification.
        def _post_processor(mod_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            result = self._validate_modifications(mod_list, current_model or {})
            kept = result["kept"]
            if not kept:
                # Nothing safe to apply. Abort here so the executor never sends
                # an empty / destructive modify_model payload — the diagram is
                # left exactly as-is. The skip records word an honest reply
                # ("X already exists", "couldn't find Y", …).
                raise _EmptyModificationError(result["skipped"])
            # Backstop: flag any just-added state that no kept transition wires
            # into the flow. Covers both the "LLM never emitted a connecting
            # transition" case and anything the pending-name pass couldn't rescue. We don't
            # invent an edge — we tell the user honestly (message appended below).
            orphans.extend(self._find_orphan_added_states(kept))
            # Guarantee every replyType="code" reply is a proper function block
            # before it is applied.
            return self._fix_code_replies_in_modifications(kept)

        spec = self._execute_modification(
            user_prompt,
            system_prompt,
            AgentModificationResponse,
            post_processor=_post_processor,
        )
        # Surface orphaned new states so a modify never silently leaves a
        # disconnected node with a misleading "Applied N changes" message.
        if orphans and isinstance(spec, dict) and spec.get("action") == Action.MODIFY_MODEL:
            existing = spec.get("message") or ""
            spec["message"] = (existing + self._orphan_states_note(orphans)).strip()
        return spec

    def _modification_failure_reply(self, exc, user_request, current_model, **kwargs) -> dict[str, Any]:
        if isinstance(exc, ModelRefusal):
            return self._error_response(exc.user_message(), code="model_refusal", retryable=False)
        return self._clarify_response(
            "I couldn't process that modification. Please rephrase your request — "
            "for example: *'Add a new intent called OrderPizza'* or "
            "*'Add a transition from greeting to support'*. Your diagram is unchanged."
        )

    def _modification_crash_reply(self, exc, user_request, current_model, **kwargs) -> dict[str, Any]:
        if isinstance(exc, _EmptyModificationError):
            # No safe, applicable change survived validation: leave the
            # diagram untouched and ask the user to clarify.
            return self._clarify_response(self._build_clarification_message(exc.skipped))
        return self.generate_fallback_modification(user_request)

    def _build_clarification_message(self, skipped: list[dict[str, Any]]) -> str:
        """Build an honest clarification message from the validator's skip records."""
        reasons = {s.get("reason") for s in skipped if isinstance(s, dict)}

        if "exists" in reasons:
            return (
                "That element already exists in the agent diagram, so I didn't add a "
                "duplicate. Did you want to rename it, add replies/training phrases, or "
                "connect it to another state? Let me know what to change."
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
    def _fix_code_replies_in_modifications(mod_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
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

    def generate_fallback_modification(self, request: str) -> dict[str, Any]:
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
