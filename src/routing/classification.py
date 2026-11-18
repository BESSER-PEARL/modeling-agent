"""The unified classifier's verdict: UnifiedClassification (the structured output of the one routing call) and its vocabularies."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

# Top-level intent — mirrors the ``new_intent`` declarations in
# ``modeling_agent.py``. If a new state is added there, mirror it here.
_INTENT_NAMES = Literal[
    "hello_intent",
    "create_complete_system_intent",
    "modify_model_intent",
    "modeling_help_intent",
    "describe_model_intent",
    "uml_spec_intent",
    "generation_intent",
    # User declines / opts out ("nothing", "no thanks", "never mind",
    # "I'm good") — acknowledge, do NOT build or modify anything.
    "decline_intent",
    # User asks for a non-software artifact (an actual image/picture, a poem,
    # a joke, general chit-chat) — redirect, do NOT model a diagram of it.
    "out_of_scope_intent",
    # User asks about the ASSISTANT itself — capabilities ("do you generate
    # websites?", "what can you do") or value ("why use you instead of
    # Claude/GPT?") — answer the pitch, do NOT build anything.
    "meta_question_intent",
    # Catch-all — BAF's own fallback state body runs when nothing
    # matches. Routed to whatever state fallback the current state
    # has (typically modeling_help_state).
    "fallback_intent",
]


# Deterministic generators BESSER has built-in. Must stay in sync with
# ``routing.generation_signals.GENERATOR_KEYWORDS`` and the TypeScript frontend.
_DETERMINISTIC_GENERATOR_TYPES = Literal[
    "django",
    "backend",
    "web_app",
    "sql",
    "sqlalchemy",
    "python",
    "java",
    "pydantic",
    "jsonschema",
    "smartdata",
    "agent",
    "qiskit",
    "rest_api",
    "rdf",
    "export",
    "deploy",
]


# Languages / frameworks BESSER has NO deterministic generator for. Its built-in
# language generators are only Python and Java (plus SQL / Django / FastAPI /
# SQLAlchemy / Pydantic / …). An explicit request for anything else must go the
# smart (from-scratch, LLM-written) route — the LLM classifier is unreliable
# here, mapping "c classes" -> java and "c++ classes" -> python. Distinctive
# tokens are matched on a word boundary; ambiguous single words ("c", "go") only
# count when a language noun follows.
_UNSUPPORTED_STACK_RE = re.compile(
    r"\b(rust|kotlin|swift|scala|elixir|golang|ruby|php|dart|perl|haskell|zig|"
    r"nim|crystal|cpp|csharp|dotnet|fsharp|rails|nestjs|nextjs|express|"
    r"springboot|spring|laravel|symfony|angular|vue|svelte|nuxt|flutter|"
    r"objective-?c)\b",
    re.I,
)
_UNSUPPORTED_STACK_LITERALS = ("c++", "c#", ".net", "f#")
# Words that explicitly ask for screens. Shared with the planner's
# from-scratch web-app route (orchestrator/request_planner.py).
EXPLICIT_SCREEN_VOCAB_RE = re.compile(
    r"\b(gui|screens?|ui|user interface|mockups?|wireframes?|"
    r"pages?|frontend|front-end)\b",
    re.I,
)
_BARE_LANG_RE = re.compile(
    r"\b(?:c|go)\b[\s\-]{0,3}(?:classes|class|code|program|programs|language|"
    r"structs?|headers?|files?|app|application)\b",
    re.I,
)


def _names_unsupported_stack(message: str) -> bool:
    """True when the message explicitly names a language/stack BESSER can't
    generate deterministically (so it belongs on the smart/from-scratch route)."""
    low = (message or "").lower()
    if any(tok in low for tok in _UNSUPPORTED_STACK_LITERALS):
        return True
    if _UNSUPPORTED_STACK_RE.search(low):
        return True
    if _BARE_LANG_RE.search(low):
        return True
    return False


# Which diagram the user is talking about, for create_complete_system /
# modify_model / describe_model routes.
_TARGET_DIAGRAM_TYPES = Literal[
    "ClassDiagram",
    "ObjectDiagram",
    "StateMachineDiagram",
    "AgentDiagram",
    "GUINoCodeDiagram",
    "QuantumCircuitDiagram",
    "BPMN",
    # User Profile must be nameable here too: otherwise a request only reaches
    # its handler when KEYWORD_TARGETS catch "user profile" / "persona" /
    # "target user" at layer 2, and other phrasing falls through to the fallback.
    "UserDiagram",
    "ComponentDiagram",
    "DeploymentDiagram",
]


class UnifiedClassification(BaseModel):
    """Everything the state machine needs to route a message — in one shot."""

    intent: _INTENT_NAMES = Field(
        ...,
        description=(
            "State-level intent — pick exactly one. The SYSTEM PROMPT is the "
            "authoritative rulebook (single source of truth); one-line "
            "summaries: hello_intent = greeting/small-talk/thanks; "
            "create_complete_system_intent = new diagram or system from "
            "scratch; modify_model_intent = add/remove/change elements of an "
            "existing diagram; describe_model_intent = question or advice "
            "about the current diagram; modeling_help_intent = conceptual "
            "help, or how to run already-generated code; uml_spec_intent = "
            "formal UML specification; generation_intent = source code / "
            "export / deploy; decline_intent = user opts out ('nothing', 'no "
            "thanks'); out_of_scope_intent = wants a non-software artifact "
            "(picture/poem/joke); meta_question_intent = asks what the "
            "assistant can do or why to use it; fallback_intent = none fit."
        ),
    )

    # --- Generation-only fields (populated when intent == 'generation_intent') ---

    generation_route: Literal["smart", "deterministic", "modeling", "other"] | None = Field(
        default=None,
        description=(
            "REQUIRED when intent='generation_intent'. Sub-routing:\n"
            "  'deterministic' — user wants ONE BESSER built-in with NO extras "
            "(auth, JWT, Docker, migrations, …). Pure scaffolding.\n"
            "  'smart' — user wants a non-BESSER stack (rails, rust, kotlin, "
            "...) OR a BESSER built-in PLUS extras the template can't produce "
            "(auth, JWT, OAuth, Docker, custom DB, migrations, tests, rate-"
            "limiting, custom middleware).\n"
            "  'modeling' — this is actually a 'generate a diagram' request "
            "misrouted here (use this to redirect).\n"
            "  'other' — not a code-generation request at all."
        ),
    )
    generator_type: _DETERMINISTIC_GENERATOR_TYPES | None = Field(
        default=None,
        description=("REQUIRED when generation_route='deterministic'. Name of the BESSER built-in generator to run."),
    )
    refined_instructions: str | None = Field(
        default=None,
        description=(
            "REQUIRED when generation_route='smart'. A polished prompt for the "
            "smart generator naming the stack (e.g. 'Rails 7, PostgreSQL via "
            "Active Record') and any non-functional requirements the user "
            "mentioned. Invent nothing: authentication, login, sign-up, "
            "roles, JWT, responsive design, styling and navigation go in "
            "only if the user's own words asked for them, because the "
            "generator builds whatever this field names. Keep the user's "
            "concrete nouns (status values, named operations, stated rules). "
            "Max 2000 chars. Do NOT describe the class diagram in detail — "
            "the generator has the domain model."
        ),
    )
    provider: Literal["anthropic", "openai"] = Field(
        default="anthropic",
        description=(
            "Suggested LLM provider when generation_route='smart'. Ignored "
            "for other routes. The frontend's BYOK dropdown can override."
        ),
    )

    # --- Target fields (any intent; see TARGET in the system prompt) ---

    target_kind: Literal["web_app", "backend", "other"] | None = Field(
        default=None,
        description=(
            "What KIND of software the user wants built, when the USER MESSAGE "
            "states it (any intent): 'web_app' = anything with a browser UI "
            "(incl. mobile-friendly/responsive web app, PWA, website, "
            "dashboard); 'backend' = API-only / headless service (incl. 'a REST "
            "API for my mobile app'); 'other' = a NAMED non-browser platform "
            "or form factor (native mobile, desktop/Windows/Mac, CLI, game, "
            "browser extension, embedded, library/SDK, bot). NULL unless the "
            "message names a platform or form factor: a bare 'app' / "
            "'application' plus a domain ('an app to manage a library') is NULL."
        ),
    )
    target_description: str | None = Field(
        default=None,
        description=(
            "When target_kind is set: a SHORT English noun phrase naming what "
            "will be built, e.g. 'native Android/iOS app', 'Windows 11 desktop "
            "app', 'Rust CLI', 'Chrome extension', 'web app'. Max 60 chars. "
            "NULL otherwise."
        ),
    )
    architecture: str | None = Field(
        default=None,
        description=(
            "A software architecture / pattern the USER MESSAGE explicitly "
            "asks for ('MVC', 'MVVM', 'hexagonal', 'clean architecture', "
            "'microservices'), as a short name. Any intent. NULL otherwise."
        ),
    )
    reply_language: str | None = Field(
        default=None,
        description=(
            "ISO 639-1 code (e.g. 'en', 'es', 'fr', 'de', 'it') of the "
            "language the USER MESSAGE is written in. For a message too short "
            "or language-neutral to tell ('ok', '1', a class name) use the "
            "CONVERSATION LANGUAGE line when present, else NULL."
        ),
    )

    # --- Domain-mismatch fields (populated when generation_route='smart') ---
    # Used to refuse silent code-rewrites when the user's request describes
    # a different domain than their existing class diagram.

    domain_mismatch: bool | None = Field(
        default=None,
        description=(
            "ONLY when generation_route='smart' AND a class diagram with at "
            "least one class is present in WORKSPACE CONTEXT. True if the "
            "user's request describes a domain that DOES NOT match the "
            "existing class diagram (e.g. classes are 'Team/Player' but the "
            "request is 'a shoe store'). False if the request fits the "
            "existing model OR the model is empty/absent. Be conservative: "
            "if unsure, return False. Leave NULL when route != 'smart' or "
            "when there's no existing class diagram to compare against."
        ),
    )
    suggested_new_domain: str | None = Field(
        default=None,
        description=(
            "When domain_mismatch=True, a SHORT noun phrase naming the "
            "domain the user actually wants (e.g. 'a shoe store', 'a hotel "
            "booking system', 'a blog platform'). Used in the agent's "
            "follow-up question. Max 80 chars. Leave NULL otherwise."
        ),
    )

    # --- Modeling-side fields (create / modify / describe) ---

    target_diagram_type: _TARGET_DIAGRAM_TYPES | None = Field(
        default=None,
        description=(
            "For create_complete_system_intent / modify_model_intent / "
            "describe_model_intent — which diagram the user is talking "
            "about. Leave NULL if the user didn't specify and the "
            "active diagram in the workspace context should be used."
        ),
    )

    model_disposition: (
        Literal["extend_existing", "replace_existing", "new_tab", "reuse_for_generation", "new_from_scratch"] | None
    ) = Field(
        default=None,
        description=(
            "How the request relates to the EXISTING workspace model — judge "
            "from WORKSPACE CONTEXT (does a usable model already exist?) plus "
            "the wording. Populate for create / modify / generation "
            "intents:\n"
            "  'extend_existing'      — add to / change the current model "
            "('add a Payment class', 'also include returns', 'expand this', "
            "'add auth to my model').\n"
            "  'replace_existing'     — user EXPLICITLY wants to discard the "
            "current model and start over ('scrap this and start fresh with', "
            "'replace it with a ...', 'redo it as').\n"
            "  'new_tab'              — build a SEPARATE new diagram alongside "
            "('in a new tab', 'a second diagram for', 'also model a ...').\n"
            "  'reuse_for_generation' — generate code / an app FROM the "
            "existing model WITHOUT changing it ('generate X from my model', "
            "'build an app from this', 'from my class diagram', 'use what I "
            "have', 'the diagram I've been working on').\n"
            "  'new_from_scratch'     — no usable model exists yet, OR the "
            "user clearly describes a brand-new system to build from nothing.\n"
            "Leave NULL ONLY when genuinely ambiguous — the agent will ask "
            "rather than guess destructively."
        ),
    )

    needs_clarification: bool = Field(
        default=False,
        description=(
            "Set True ONLY when acting would require a GUESS: no resolvable "
            "referent ('do the thing', 'make it better', 'fix it'), an "
            "unresolved pronoun with no antecedent ('rename it', 'connect "
            "them' with nothing prior to point at), two materially different "
            "readings, or a missing target the WORKSPACE CONTEXT cannot "
            "supply. Do NOT set it for requests you can reasonably act on, "
            "for plain confirmations ('yes'/'no'), or merely because a "
            "request is broad — bias toward acting when a sensible default "
            "exists. When True, also write clarifying_question."
        ),
    )
    clarifying_question: str | None = Field(
        default=None,
        description=(
            "REQUIRED when needs_clarification=True. ONE short, specific "
            "question that, once answered, lets you act — reference the "
            "workspace where useful (e.g. 'Which class should I add the email "
            "attribute to — Customer or Order?'). Max 200 chars. LEAVE NULL "
            "otherwise."
        ),
    )

    # --- Pending-flow fields (populated when the user block carries a
    # PENDING QUESTION — i.e. the assistant just asked something) ---

    pending_flow_action: Literal["answer", "new_request"] | None = Field(
        default=None,
        description=(
            "REQUIRED when the user block contains a PENDING QUESTION: "
            "'answer' if the USER MESSAGE replies to that question (however "
            "phrased); 'new_request' if it is an unrelated instruction or "
            "request. None when no question is pending."
        ),
    )
    pending_flow_answer: (
        Literal["replace", "keep", "new_tab", "auto", "llm", "confirm", "cancel", "other_answer"] | None
    ) = Field(
        default=None,
        description=(
            "When pending_flow_action='answer': the VALID ANSWER the message "
            "maps to (listed with the question). 'other_answer' for free-form "
            "values such as configuration input."
        ),
    )

    reason: str = Field(
        ...,
        description=(
            "One short sentence (max 160 chars) explaining the classification. "
            "Used for logs and surfaced to users as a hint."
        ),
    )


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------
