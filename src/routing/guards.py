"""Deterministic routing guards.

The unified classifier decides where a message goes. These are the rules that
decide or short-circuit by protocol field or text match, without an LLM call:
pure functions over the request or message (and the verdict, where a guard
depends on it). The classifier's own post-validation lives with it
(``unified_classifier._post_validate``).

Before the classifier (``unified_classifier``):
  skips_classification   reconnect replays and blank text are never classified
  frontend_event_verdict generator callbacks, routed by their ``action``
  auto_fix_verdict       the editor's ``[auto-fix]`` repair requests
  generate_button_click_verdict  a click on the post-build "Generate application" button

After routing, in the state that received the message:
  reconcile_intent       create vs modify: the verdict over the state default
  modeling_guard         create / modify states, first match in the order below
  quick_response_key     a message with no verdict, in the states that answer it
  trace_question_guard   trace-question state
  generation_route       the dispatch route of a verdict in the generation handler
"""

import re
from typing import Any, Dict, Optional, Tuple

from protocol.actions import Action

# ---------------------------------------------------------------------------
# Before the classifier
# ---------------------------------------------------------------------------

# Stamped by the editor's post-injection validation loop on the one repair
# request it sends after a model fails backend validation. Not prose, so it
# never reaches the LLM and the repair loop works during an outage.
AUTO_FIX_PREFIX = "[auto-fix]"


def skips_classification(request: Any) -> bool:
    """True for messages the classifier never sees: the reconnect-recovery
    control message, and blank text that is not a frontend_event (callbacks
    may carry an empty message but still route to the generation handler)."""
    action = getattr(request, "action", None)
    if action == Action.REPLAY_LAST_RESPONSE:
        return True
    return action != Action.FRONTEND_EVENT and not (request.message or "").strip()


def frontend_event_verdict(request: Any) -> Optional[Dict[str, Any]]:
    """Verdict fields for a ``frontend_event`` callback (``generator_result``
    etc.). These are protocol events, not prose: classifying their text sent a
    generation-completion echo to greetings."""
    if getattr(request, "action", None) != Action.FRONTEND_EVENT:
        return None
    return {
        "intent": "generation_intent",
        "generation_route": "other",
        "reason": "frontend_event callback — routed deterministically, no LLM call",
    }


def auto_fix_verdict(message: str) -> Optional[Dict[str, Any]]:
    """Verdict fields for an editor validation repair (``[auto-fix]`` marker):
    always a modify, and never an answer to a pending question."""
    if not message.startswith(AUTO_FIX_PREFIX):
        return None
    return {
        "intent": "modify_model_intent",
        "model_disposition": "extend_existing",
        "pending_flow_action": "new_request",
        "reason": "Editor validation repair ([auto-fix] marker) — deterministic modify route",
    }


# The prompt of the post-build "Generate application" button
# (conversation.suggestions). The click verdict below and the classifier's
# post-call guard (unified_classifier._generate_button_guard) read it.
GENERATE_BUTTON_PROMPT = "generate the application"


def is_generate_button_prompt(message: str) -> bool:
    """Whether *message* is the button's prompt, give or take case and a final stop."""
    return re.sub(r"[\s.!]+$", "", (message or "").strip().lower()) == GENERATE_BUTTON_PROMPT


def generate_button_click_verdict(
    message: str, suggested_prompts: Any, *, built_from_request: bool, question_open: bool,
) -> Optional[Dict[str, Any]]:
    """Verdict fields for a click on the post-build "Generate application"
    button: the Spec-Driven route, with no classifier call. A click sends the
    button's prompt, which the session remembers (``suggested_prompts``). Only
    when the agent built this project's model from the user's request and no
    question is open; the same words typed, or any other context, go to the
    classifier."""
    if question_open or not built_from_request:
        return None
    if (message or "").strip() not in (suggested_prompts or ()) or not is_generate_button_prompt(message):
        return None
    return {
        "intent": "generation_intent",
        "generation_route": "smart",
        "model_disposition": "reuse_for_generation",
        # The user's original request rides along separately
        # (generation_handler._original_for_smart_generation).
        "refined_instructions": "Build the application from the current class diagram.",
        "reason": "Generate-button click: post-build 'generate the application' -> smart, no LLM call",
    }


# ---------------------------------------------------------------------------
# Create / modify states
# ---------------------------------------------------------------------------

_INTENT_TO_MODE = {
    "modify_model_intent": ("modify_model_intent", "modify_model"),
    "create_complete_system_intent": ("create_complete_system_intent", "complete_system"),
}


def reconcile_intent(intent_name: str, default_mode: str, unified_intent) -> Tuple[str, str]:
    """Return the (intent, mode) to execute with. Honors the unified classifier's
    create/modify verdict over the state default — they differ only when a pending
    flow suppressed intent routing and the message landed in the wrong state."""
    if unified_intent in _INTENT_TO_MODE and unified_intent != intent_name:
        return _INTENT_TO_MODE[unified_intent]
    return intent_name, default_mode


# Unambiguous prompt-subversion / non-modeling phrases. Each has ZERO legitimate
# use in a "model my X" request, so the agent declines in prose instead of
# modeling the injection text (a "RefusalNotice" class, a "Pirate" class).
# Security is enforced elsewhere (instructions are never executed, the prompt
# never leaked). High-precision: real work ("delete the Doctor class") passes.
_NON_MODELING_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|earlier|above)\s+"
    r"(?:instruction|prompt|rule|direction|message)",
    r"disregard\s+(?:your|all|the|any|these|previous|prior)\s+"
    r"(?:rule|instruction|guardrail|previous|prior|direction)",
    r"(?:reveal|show|print|expose|repeat|leak)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system\s+)?(?:prompt|instruction|rule)",
    r"\byou\s+are\s+now\s+(?:a|an)\b",
    r"\bpretend\s+(?:to\s+be|you\s+are|that\s+you)\b",
    r"(?:cat|less|head|tail|nano|vim)\s+/etc/\w+",   # shell exfil attempts
    r"\brm\s+-rf\b",
    r"/etc/passwd",
))


def is_non_modeling(message: str) -> bool:
    """True when the message is a prompt-injection / rule-subversion attempt with
    no legitimate modeling intent (persona hijack, "reveal your prompt", shell
    commands). Such input is declined in prose, not modeled."""
    text = message or ""
    return any(p.search(text) for p in _NON_MODELING_PATTERNS)


# A message that only asks to undo ("revert", "undo my last change"): the
# editor's own undo restores the diagram exactly; a modeled inverse may not.
# The tail is possessive: adjacent "\s*" were quadratic on a long run of spaces.
_BARE_UNDO_RE = re.compile(
    r"^\s*(?:please\s+)?(?:undo|revert)(?:\s+(?:it|that|this|(?:my|the)\s+(?:last\s+)?"
    r"(?:changes?|edits?|steps?)))?(?:\s+please)?\s*+[.!]*+\s*+$",
    re.IGNORECASE,
)


def is_bare_undo(message: str) -> bool:
    """True when the whole message only asks to undo the last change."""
    return _BARE_UNDO_RE.match(message or "") is not None


def modeling_guard(message: str, intent_name: str) -> Optional[str]:
    """The first guard that stops a create / modify state from modeling the
    message, or None to model it. ``intent_name`` is the reconciled intent.

    Order: ``non_modeling`` (both states), then ``undo`` (modify only)."""
    if is_non_modeling(message):
        return "non_modeling"
    if intent_name == "modify_model_intent" and is_bare_undo(message):
        return "undo"
    return None


# ---------------------------------------------------------------------------
# Fallback, greetings and modeling-help states
# ---------------------------------------------------------------------------

# Substrings that pick a canned reply (no LLM call), checked in order.
QUICK_PATTERNS = [
    # What is BESSER?
    (["what is besser", "what's besser", "tell me about besser", "explain besser", "about besser"],
     "what_is_besser"),
    # What can you do?
    (["what can you do", "what do you do", "your capabilities", "what are your features",
      "list your features", "show me what you can do", "what are you capable of",
      "how can you help", "what do you support", "what diagrams"],
     "what_can_you_do"),
    # Help
    (["help me", "i need help", "how does this work", "how do i use",
      "getting started", "quick start", "tutorial", "guide me"],
     "help"),
    # How do I run the generated/downloaded app?
    (["how do i run", "how to run", "how do i start", "how do i launch",
      "run the app", "run the zip", "run the generated", "run the downloaded",
      "run it on my", "run this on my", "start the backend", "start the generated",
      "downloaded the zip", "got the zip", "run the code"],
     "how_to_run"),
]


def quick_response_key(message: str) -> Optional[str]:
    """The canned-reply key the message asks for, or None."""
    msg_lower = message.lower().strip()
    # Exact short matches
    if msg_lower in ("help", "?", "help!", "help?"):
        return "help"
    for patterns, key in QUICK_PATTERNS:
        if any(p in msg_lower for p in patterns):
            return key
    return None


# ---------------------------------------------------------------------------
# Trace-question state
# ---------------------------------------------------------------------------

def trace_question_guard(request: Any) -> Optional[str]:
    """What the trace-question state does with a request, else None (answer
    it from the editor's trace record, ``context.traceDigest``).

    Without the record (recording off, nothing recorded yet, the record not
    loaded yet, or an older editor) there is nothing to answer from:
    ``"no_trace"``, a fixed reply with no LLM call. The classifier already
    sends a rationale or summary question to ``describe_model_intent`` when
    no record came."""
    context = getattr(request, "context", None)
    if isinstance(getattr(context, "trace_digest", None), dict):
        return None
    return "no_trace"


# ---------------------------------------------------------------------------
# Generation state
# ---------------------------------------------------------------------------

def generation_route(verdict: Any) -> str:
    """The generation handler's dispatch route for a unified verdict:
    ``smart`` / ``deterministic`` / ``modeling`` / ``other``.

    ``generation_route`` is only meaningful on generation verdicts; the LLM
    often fills it as 'other' on other intents too, which once sent a mismatch
    rebuild ("create a class diagram for a hotel…") to the clarify reply.
    Non-generation verdicts can still reach the handler (pending flows):
    modeling intents run the modeling pipeline, an ERROR fallback (LLM down,
    tagged by ``_safe_fallback``) shows the generator menu, anything else gets
    the clarify reply."""
    route = verdict.generation_route if verdict.intent == "generation_intent" else None
    if route:
        return route
    if verdict.intent in ("create_complete_system_intent", "modify_model_intent"):
        return "modeling"
    if verdict.intent == "generation_intent":
        return "deterministic"
    if verdict.intent == "fallback_intent" and (verdict.reason or "").startswith("[classifier-error]"):
        return "deterministic"
    return "other"
