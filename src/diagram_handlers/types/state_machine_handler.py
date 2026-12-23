"""
State Machine Diagram Handler
Handles generation of UML State Machine Diagrams.

Enhanced with:
- Two-pass generation (reasoning → structured JSON)
- Behavioral pattern injection for common domains
- Validation-feedback loop for state machine quality
- Richer prompts with transition design guidance
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from ..core.base_handler import (
    BaseDiagramHandler,
)
from ..core.existing_links import ExistingLinks, links_between
from llm.model_config import MODEL_GENERATION_LARGE, MODEL_REASONING
from prompts import state_machine as state_machine_prompts
from schemas import SystemStateMachineSpec, StateMachineModificationResponse
from utilities.model_context import detailed_model_summary
from common.errors import ErrorCode
from protocol.actions import inject_complete_system


logger = logging.getLogger(__name__)

_PSEUDOSTATE_KEYWORDS = {
    "StateInitialNode": {"initial", "start", "[*]"},
    "StateFinalNode": {"final", "end", "[*]"},
}


def _find_state_ids(elements: Dict[str, Any], name: Optional[str]) -> List[str]:
    """Ids of the states a transition endpoint names: a State by name, else
    the initial / final pseudostate by keyword ("initial", "(final)", …)."""
    key = (name or "").strip()
    if not key:
        return []
    states = [(i, e) for i, e in elements.items() if isinstance(e, dict) and e.get("type") == "State"]
    exact = [i for i, e in states if e.get("name") == key]
    if exact:
        return exact
    folded = [i for i, e in states if (e.get("name") or "").strip().lower() == key.lower()]
    if folded:
        return folded
    keyword = key.strip("()").strip().lower()
    return [
        i for i, e in elements.items()
        if isinstance(e, dict) and keyword in _PSEUDOSTATE_KEYWORDS.get(e.get("type"), ())
    ]


def _name_transition_endpoints_in_changes(mods: List[Dict[str, Any]], current_model: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Also name an ``add_transition``'s endpoints where the v3 editor reads them.

    The production (v3) editor reads ``changes.source`` / ``changes.target`` and
    the label from ``changes.label``; with neither set its empty-name lookup hit
    the initial pseudostate and drew a self-loop on it. A pseudostate endpoint
    is sent as "" there (v3 matches the unnamed node) and as the keyword
    "initial" / "final" in ``target`` (the v4 editor's lookup). Mutates *mods*.
    """
    model = current_model if isinstance(current_model, dict) else {}
    elements = model.get("elements") if isinstance(model.get("elements"), dict) else {}
    for mod in mods:
        if not isinstance(mod, dict) or mod.get("action") != "add_transition":
            continue
        target = mod.get("target") if isinstance(mod.get("target"), dict) else {}
        changes = mod.get("changes") if isinstance(mod.get("changes"), dict) else {}
        for end, field, pseudo, keyword in (
            ("sourceState", "source", "StateInitialNode", "initial"),
            ("targetState", "target", "StateFinalNode", "final"),
        ):
            name = target.get(end)
            if not name or changes.get(field) is not None:
                continue
            # "[*]" names both pseudostates: the role picks initial or final.
            if any(elements[i].get("type") == pseudo for i in _find_state_ids(elements, name)):
                target[end] = keyword
                changes[field] = ""
            else:
                changes[field] = name
        if changes.get("trigger") and not changes.get("label"):
            changes["label"] = changes["trigger"]
        mod["target"], mod["changes"] = target, changes
    return mods


def _resolve_transition_removals(mods: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn transition removals into ``remove_transition`` ops keyed by id.

    The LLM removes a transition as ``remove_element`` naming its endpoints. The
    production (v3) editor's ``remove_element`` only looks at ``stateName``, so an
    empty one matches the unnamed initial pseudostate and deletes it. Both
    editors remove exactly ``target.transitionId`` under ``remove_transition``;
    the endpoint names stay for the reply and the v4 editor's own lookup. A
    ``remove_element`` with no state name and no endpoints is dropped.
    """
    out: List[Dict[str, Any]] = []
    for mod in mods:
        target = (mod.get("target") or {}) if isinstance(mod, dict) else {}
        if not isinstance(mod, dict) or mod.get("action") != "remove_element" or (target.get("stateName") or "").strip():
            out.append(mod)
            continue
        source, dest = target.get("sourceState"), target.get("targetState")
        if not (source and dest):
            logger.warning(f"[StateMachine] Dropping remove_element with no state or transition: {target}")
            continue
        named = {key: target.get(key) for key in ("transitionId", "transitionName")}  # set by _identify_links
        out.append({
            "action": "remove_transition", "changes": None,
            "target": {"sourceState": source, "targetState": dest, **{k: v for k, v in named.items() if v}},
        })
    return out


def _transitions_between(
    current_model: Optional[Dict[str, Any]], source: Optional[str], target: Optional[str],
) -> Dict[str, Dict[str, Any]]:
    """The transitions from the state *source* names to the one *target* names, by id."""
    model = current_model if isinstance(current_model, dict) else {}
    elements = model.get("elements") if isinstance(model.get("elements"), dict) else {}
    links = links_between(model, _find_state_ids(elements, source), _find_state_ids(elements, target))
    return {rid: rel for rid, rel in links.items() if rel.get("type") == "StateTransition"}


class StateMachineHandler(BaseDiagramHandler):
    """Handler for State Machine Diagram generation"""

    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that state machine. Please try again or rephrase your request."
    _LLM_FAILURE_CODE = "llm_failure"
    _LINK_ID_KEY = "transitionId"
    _LINK_NAME_KEY = "transitionName"
    _LINK_END_KEYS = ("sourceState", "targetState")

    def get_diagram_type(self) -> str:
        return "StateMachineDiagram"

    def get_system_prompt(self) -> str:
        return state_machine_prompts.SYSTEM_PROMPT

    def _get_system_generation_prompt(self) -> str:
        """Return the enhanced system prompt for complete state machine generation."""
        return state_machine_prompts.SYSTEM_GENERATION_PROMPT

    def _prepare_system(self, user_request: str, existing_model: Dict[str, Any] = None, **kwargs) -> str:
        return self._get_system_generation_prompt()

    def _build_system(
        self,
        user_request: str,
        existing_model: Dict[str, Any] = None,
        raw_request: Optional[str] = None,
        *,
        prepared=None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a complete state machine with two-pass structured outputs, pattern injection
        and a validation-feedback loop.

        ``raw_request`` is the original user message before context enrichment
        (conversation history / workspace block); it drives the fast-path
        length check and keeps the reasoning prompt lean. Falls back to the
        full ``user_request`` when not provided.
        """

        system_prompt = prepared

        # --- Two-pass structured: reason about behavior first, then produce validated model ---
        # The reasoning prompt uses the raw request only; the enriched
        # context (history + workspace block) reaches the structured pass
        # via ``user_request`` exactly once.
        reasoning_prompt = state_machine_prompts.reasoning_prompt(raw_request or user_request)

        # Complete-system generation → LARGE tier; reasoning pass on
        # the REASONING tier (see model_config).
        parsed = self.predict_two_pass_structured(
            user_request=user_request,
            system_prompt=system_prompt,
            reasoning_prompt=reasoning_prompt,
            response_schema=SystemStateMachineSpec,
            raw_request=raw_request,
            model=MODEL_GENERATION_LARGE,
            reasoning_model=MODEL_REASONING,
        )
        system_spec = parsed.model_dump()

        # --- Validation-feedback loop for state machine quality ---
        system_spec = self._validate_and_refine_state_machine(system_spec, user_request)

        # The editor arranges the diagram: drop positions the LLM made up.
        for s in system_spec.get("states", []):
            s.pop("position", None)

        return inject_complete_system(
            system_spec,
            "StateMachineDiagram",
            self._build_system_message(system_spec),
        )

    # ------------------------------------------------------------------
    # State Machine Validation & Refinement
    # ------------------------------------------------------------------

    def _validate_and_refine_state_machine(
        self, spec: Dict[str, Any], user_request: str,
    ) -> Dict[str, Any]:
        """Validate a generated state machine and fix common issues.

        Fixes:
        - Drops transitions whose source/target names don't exist (they would
          otherwise materialize as phantom states during layout).
        - Adds a missing initial / final state and wires it into the flow.

        A state with no transition is left as is: where it belongs is a guess,
        so the reply names it instead.
        """
        states = spec.get("states", [])
        transitions = spec.get("transitions", [])

        if not states:
            return spec

        state_names = {s.get("stateName") for s in states}

        # Validate transition endpoints: a transition referencing a state that
        # doesn't exist is dropped.
        valid_transitions = []
        for t in transitions:
            src = t.get("source")
            tgt = t.get("target")
            if src in state_names and tgt in state_names:
                valid_transitions.append(t)
            else:
                logger.info(
                    "[StateMachine] Validation: dropping transition with unknown "
                    "endpoint(s): source=%r target=%r", src, tgt,
                )
        transitions = valid_transitions

        # Check for missing initial state
        has_initial = any(s.get("stateType") == "initial" for s in states)
        has_final = any(s.get("stateType") == "final" for s in states)

        if not has_initial:
            # Pick a name that doesn't collide with existing states
            initial_name = "Initial"
            if initial_name in state_names:
                initial_name = "InitialNode"
            states.insert(0, {
                "stateName": initial_name,
                "stateType": "initial",
                "entryAction": "",
                "exitAction": "",
                "doActivity": "",
            })
            first_regular = next(
                (s.get("stateName") for s in states if s.get("stateType") == "regular"),
                None,
            )
            if first_regular:
                transitions.insert(0, {
                    "source": initial_name,
                    "target": first_regular,
                    "trigger": "start",
                    "guard": "",
                    "effect": "",
                })
            logger.info("[StateMachine] Validation: added missing initial state")

        if not has_final:
            final_name = "Final"
            if final_name in state_names:
                final_name = "FinalNode"
            states.append({
                "stateName": final_name,
                "stateType": "final",
                "entryAction": "",
                "exitAction": "",
                "doActivity": "",
            })
            last_regular = None
            for s in reversed(states):
                if s.get("stateType") == "regular":
                    last_regular = s.get("stateName")
                    break
            if last_regular:
                transitions.append({
                    "source": last_regular,
                    "target": final_name,
                    "trigger": "complete",
                    "guard": "",
                    "effect": "",
                })
            logger.info("[StateMachine] Validation: added missing final state")

        spec["states"] = states
        spec["transitions"] = transitions
        return spec
    

    # ------------------------------------------------------------------
    # Message Builders
    # ------------------------------------------------------------------

    def _build_system_message(self, spec: Dict[str, Any]) -> str:
        """Build a descriptive message for a complete state machine."""
        system_name = spec.get("systemName", "StateMachine")
        states = spec.get("states", [])
        transitions = spec.get("transitions", [])
        state_names = [s.get("stateName", "?") for s in states if s.get("stateType") == "regular"]
        msg = f"Built the **{system_name}** state machine with {len(state_names)} state(s)"
        if state_names:
            msg += f": {', '.join(f'**{n}**' for n in state_names[:6])}"
            if len(state_names) > 6:
                msg += f" (+{len(state_names) - 6} more)"
        if transitions:
            msg += f", connected by {len(transitions)} transition(s)"
        msg += ". Feel free to ask me to add or modify states and transitions!"
        connected = {t.get("source") for t in transitions} | {t.get("target") for t in transitions}
        orphans = [
            st.get("stateName") for st in states
            if st.get("stateType", "regular") == "regular" and st.get("stateName") not in connected
        ]
        if orphans:
            names = ", ".join(f"**{n}**" for n in orphans)
            one = len(orphans) == 1
            msg += (
                f"\n\nNote: {names} {'isn' if one else 'aren'}'t connected to any transition yet. "
                f"Tell me which state leads into {'it' if one else 'them'} and I'll wire {'it' if one else 'them'} up."
            )
        return msg

    # ------------------------------------------------------------------
    # Modification Support
    # ------------------------------------------------------------------

    def _prepare_modification(self, user_request: str, current_model: Dict[str, Any] = None, **kwargs) -> Tuple[str, str]:
        system_prompt = state_machine_prompts.MODIFY_SYSTEM_PROMPT_STATE_MACHINE

        # Build context from current model using centralized helper
        context_block = ''
        if current_model and isinstance(current_model, dict):
            summary = detailed_model_summary(current_model, 'StateMachineDiagram')
            if summary:
                context_block = f"\n\n{summary}"

        return system_prompt, f"Modify the state machine: {user_request}{context_block}"

    def _build_modification(
        self, user_request: str, current_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        """Generate modifications for existing state machine elements."""
        system_prompt, user_prompt = prepared
        return self._execute_modification(
            user_prompt, system_prompt, StateMachineModificationResponse,
            post_processor=lambda mods: _name_transition_endpoints_in_changes(
                _resolve_transition_removals(mods), current_model,
            ),
            links=kwargs.get("links"),
        )

    def _existing_links(self, mod: Dict[str, Any], model: Dict[str, Any]) -> Optional[ExistingLinks]:
        target = mod.get("target") or {}
        source, dest = target.get("sourceState"), target.get("targetState")
        is_removal = mod.get("action") == "remove_element" and not (target.get("stateName") or "").strip()
        if not is_removal and mod.get("action") != "modify_transition":
            return None

        def names(rel: Dict[str, Any]) -> List[str]:
            event, guard, effect = rel.get("name") or "", rel.get("guard") or "", rel.get("effect") or ""
            in_brackets = f"[{guard or 'no guard'}]"
            shown = f"{event or 'no event'} {in_brackets if guard else ''}".strip()
            printed = f"{event} {in_brackets if guard else ''} {'/' if effect else ''}{effect}"  # in the summary
            others = (event, printed, f"{event} {in_brackets}", in_brackets, guard, effect)
            return [shown, *(name for name in others if name.strip())]

        links = _transitions_between(model, source, dest)
        return ExistingLinks(
            "transition", f"from **{source}** to **{dest}**", {rid: names(rel) for rid, rel in links.items()},
            wanted=target.get("transitionName"), ends=(source, dest),
            unnamed=[rid for rid, rel in links.items() if not (rel.get("name") or rel.get("guard") or rel.get("effect"))],
        )

    def generate_fallback_modification(self, request: str) -> Dict[str, Any]:
        """The reply when ``_build_modification`` crashes. It applies nothing."""
        return self._error_response(
            "I couldn't apply that modification automatically. Could you rephrase it? For example: *'Add a transition from idle to active'* or *'Rename state X to Y'*.",
            code=ErrorCode.GENERATION_ERROR.value, retryable=False,
        )
