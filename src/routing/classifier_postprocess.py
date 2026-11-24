"""Deterministic checks on the unified classifier's verdict: post-validation, target normalization and the safe fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

from routing.classification import (
    EXPLICIT_SCREEN_VOCAB_RE,
    UnifiedClassification,
    _names_generator,
    _names_unsupported_stack,
)
from routing.generation_signals import (
    _GITHUB_CONTINUE_VERB_RE,
    _extract_github_reference,
    is_github_save_request,
    names_export_format,
)

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("routing.unified_classifier")


# Words that unambiguously signal a DEPLOY request in the safety nets
# below. Checked alongside "no export/save/download wording" so we never
# override a message that could genuinely mean export.
_DEPLOY_WORDS = ("deploy", "publish", "push", "ship", "go live", "launch")
_EXPORT_WORDS = ("export", "save", "download")


def _looks_like_unambiguous_deploy(lower_message: str) -> bool:
    """True when *lower_message* clearly means DEPLOY, not EXPORT.

    Used by :func:`_post_validate` to repair the classic mix-up where a
    deploy-shaped message ("deploy this model", "push this to prod") is
    mis-typed as ``generator_type='export'`` (structurally similar to
    "export the model") or dropped into the ``'other'`` (refusal) route.
    """
    return any(w in lower_message for w in _DEPLOY_WORDS) and not any(w in lower_message for w in _EXPORT_WORDS)


def _post_validate(
    result: UnifiedClassification,
    message: str = "",
    *,
    follow_up_target_kind: str | None = None,
    has_class_model: bool = True,
    linked_repo_has_app: bool = False,
    generated_app: bool = False,
) -> UnifiedClassification:
    """Defensive validation of LLM output.

    Catches the classic "LLM returned route='smart' but forgot to write
    instructions" and "intent='generation' but no generation_route"
    bugs. Repairs them in place rather than collapsing a valid intent to a
    worse one. Every rebuilt verdict keeps the target / language fields
    (see :func:`_rebuilt`).
    """
    result = _normalize_target_fields(result)
    # A "no" that names a non-web app to build instead ("no, una app nativa,
    # no una web app") is a correction, never a cancel. Live, the classifier
    # returned decline_intent for exactly that message while setting
    # target_kind, so its own field is the signal. Web and backend targets
    # have built-in generators and keep the classifier's verdict.
    if result.target_kind == "other" and (result.intent == "decline_intent" or result.pending_flow_answer == "cancel"):
        logger.warning(
            "decline_intent that names a non-web target; treating it as a corrected %s request",
            "generation" if has_class_model else "create",
        )
        if not has_class_model:
            return _rebuilt(
                result,
                intent="create_complete_system_intent",
                target_diagram_type="ClassDiagram",
                model_disposition="new_from_scratch",
                pending_flow_action="new_request",
                reason="Correction with no model yet: build the model for the new target",
            )
        return _rebuilt(
            result,
            intent="generation_intent",
            generation_route="smart",
            model_disposition="reuse_for_generation",
            refined_instructions=(result.refined_instructions or message or "").strip(),
            pending_flow_action="new_request",
            reason="Correction: 'no' followed by a new target updates the request",
        )
    # Continue-from-GitHub guard (chat path for "continue from a repo"):
    # "continue from github.com/x/y" carries no modeling vocabulary, so the
    # LLM parks it in fallback ("none fit") or reads "continue" as a modify
    # of the current model — either way it never reaches the generation
    # handler, whose own deterministic guard emits the trigger_github_import
    # action. A message naming BOTH a GitHub repo reference AND a
    # continuation verb is unambiguous; reroute it deterministically. The
    # verb requirement keeps e.g. "create a diagram like github.com/x/y"
    # on its classified intent. pending_flow_action='new_request' frees the
    # message from any pending question's answer gate.
    if result.intent != "generation_intent":
        if _GITHUB_CONTINUE_VERB_RE.search(message or "") and (_extract_github_reference(message or "") is not None):
            logger.warning(
                "Continue-from-GitHub message classified as %s; rerouting to "
                "generation_intent for the github-import guard",
                result.intent,
            )
            return _rebuilt(
                result,
                intent="generation_intent",
                generation_route="other",
                pending_flow_action="new_request",
                reason="GitHub-continuation guard: continue-from-repo routes to the generation handler",
            )
    # Data-model-first guard: a from-scratch build request can classify as
    # create_complete_system with target=GUINoCodeDiagram (the LLM inherits
    # the active tab / reads "app" as "screens"), which would jump straight to
    # AI-generating screens on an EMPTY data model — no class diagram, and
    # without asking the deterministic-vs-AI choice (that choice is gated on
    # an existing class diagram downstream).
    #
    # An APPLICATION request ("todo app", "webapp", "dashboard", "a system to
    # track X") is data-first: build the ClassDiagram (the specs) first; the user
    # reviews it, then generates the screens/code as an explicit next step (at
    # which point the GUI-mode choice fires because a class diagram now exists).
    # ONLY an explicit SCREEN/GUI request — naming screens, gui, ui, pages, a
    # mockup/wireframe, the frontend — goes straight to GUINoCodeDiagram.
    if (
        result.intent == "create_complete_system_intent"
        and result.target_diagram_type == "GUINoCodeDiagram"
        and result.model_disposition == "new_from_scratch"
        and not EXPLICIT_SCREEN_VOCAB_RE.search(message or "")
    ):
        logger.warning(
            "Data-model-first guard: from-scratch build request with no explicit "
            "screen/GUI vocabulary — retargeting create_complete_system "
            "GUINoCodeDiagram -> ClassDiagram (build the data model/specs first, "
            "not screens)"
        )
        return _rebuilt(
            result,
            intent="create_complete_system_intent",
            target_diagram_type="ClassDiagram",
            model_disposition=result.model_disposition,
            pending_flow_action=result.pending_flow_action,
            reason="Data-model-first: a from-scratch app/system request builds the ClassDiagram; screens come as an explicit next step",
        )
    if result.intent == "generation_intent":
        # GUI-diagram guard: "generate the GUI (model) / the
        # screens / the UI" means building the GUI DIAGRAM, but the LLM
        # sometimes reads it as web-app code generation — which then stashes
        # a smart-gen confirmation that re-creates itself on every retry
        # ("no, generate the gui model" loops the same prompt). Naming the
        # gui/screens/ui WITHOUT naming an app/code artifact is a modeling
        # request, deterministically.
        _low = (message or "").lower()
        # Both GUI-diagram guards below assume a web app: the GUI editor
        # designs web pages. A non-web app keeps its follow-ups in its code.
        _web_gui_guards = follow_up_target_kind != "other"
        if (
            _web_gui_guards
            and re.search(r"\b(gui|screens?|user interface|\bui\b)\b", _low)
            and re.search(r"\b(generate|create|build|make|design)\b", _low)
            and not re.search(
                r"\b(web ?app|application|app\b|code|backend|frontend|"
                r"django|sql|api)\b",
                _low,
            )
        ):
            logger.warning(
                "Request asks for the GUI diagram, not code; rerouting "
                "generation_intent -> create_complete_system_intent (GUI)"
            )
            return _rebuilt(
                result,
                intent="create_complete_system_intent",
                target_diagram_type="GUINoCodeDiagram",
                model_disposition=result.model_disposition,
                pending_flow_action="new_request",
                reason="GUI-diagram guard: 'generate the gui/screens' is modeling, not code generation",
            )
        # Same guard, EDIT form ("add a Reports page" with an existing GUI
        # must not stash a spec-driven web-app confirmation). Adding/
        # removing/renaming a page or screen edits the GUI DIAGRAM — unless a
        # recent run or a linked repo holds the app, whose pages live in its code.
        if (
            _web_gui_guards
            and not linked_repo_has_app
            and not generated_app
            and re.search(r"\b(pages?|screens?)\b", _low)
            and re.search(r"\b(add|insert|remove|delete|rename)\b", _low)
            and not re.search(
                r"\b(web ?app|application|code|backend|frontend|"
                r"django|sql|api)\b",
                _low,
            )
        ):
            logger.warning(
                "Request edits GUI pages, not code; rerouting generation_intent -> modify_model_intent (GUI)"
            )
            return _rebuilt(
                result,
                intent="modify_model_intent",
                target_diagram_type="GUINoCodeDiagram",
                model_disposition="extend_existing",
                pending_flow_action="new_request",
                reason="GUI-diagram guard: adding/removing a page edits the GUI diagram, not code",
            )
        # Unsupported-language guard (see _names_unsupported_stack): BESSER's
        # deterministic generators only cover Python/Java (+ SQL/Django/...).
        # When the user explicitly asks for a language BESSER can't generate
        # (C, C++, Rust, Kotlin, Go, ...), the LLM maps it to the nearest
        # built-in (c->java, c++->python). Force the smart / from-scratch route
        # so the LLM writes the actual language instead.
        # A technology the user named themselves is never overridden: the
        # stack words may be the app's domain ("an express delivery app").
        # A kind of output ("a backend in Rust", "a MySQL database") names no technology.
        if (
            result.generation_route in ("deterministic", "smart")
            and result.generator_type not in ("export", "deploy", "github")
            and not _names_generator(message, result.generator_type)
            and _names_unsupported_stack(message or "")
        ):
            if result.generation_route != "smart":
                logger.warning(
                    "Request names a language/stack with no BESSER generator; "
                    "forcing smart/from-scratch (was route=%s type=%s)",
                    result.generation_route,
                    result.generator_type,
                )
            result.generation_route = "smart"
            result.generator_type = None
            if not (result.refined_instructions or "").strip():
                result.refined_instructions = (message or "").strip() or (
                    "Generate the requested code from the current model."
                )
        if result.generation_route is None:
            logger.warning("LLM returned generation_intent with no generation_route; demoting to fallback_intent")
            return _rebuilt(
                result,
                intent="fallback_intent",
                reason="classifier missed generation sub-routing",
            )
        if result.generation_route == "smart":
            lower_msg = (message or "").lower()
            # Safety net: "smartdata" is a deterministic BESSER built-in
            # NAME that happens to contain the substring "smart" — the
            # LLM sometimes lexically confuses that with the 'smart'
            # (spec-driven) route. Only correct it when the message names
            # smartdata AND doesn't also ask for something the template
            # can't do (those genuinely belong on the smart path).
            _smart_extras = (
                "auth",
                "jwt",
                "oauth",
                "docker",
                "container",
                "migrat",
                "rate limit",
                "middleware",
                "cors",
                "ci/cd",
                "role",
                "permission",
                "login",
                "signup",
                "sign-in",
            )
            if re.search(r"\bsmart\s*data\b", lower_msg) and not any(w in lower_msg for w in _smart_extras):
                logger.warning(
                    "LLM routed 'smartdata' request to smart via substring "
                    "confusion; correcting to deterministic/smartdata"
                )
                result.generation_route = "deterministic"
                result.generator_type = "smartdata"
            elif not (result.refined_instructions or "").strip():
                # Keep the smart route — do NOT collapse to the
                # deterministic generator menu, which silently kills requests
                # like "dashboard pls" or "vibe-code me something cool from my
                # model". Fall back to the raw user message as the generator
                # instructions so the smart path still runs.
                logger.warning(
                    "LLM returned smart route with no refined_instructions; "
                    "synthesizing instructions from the user message"
                )
                result.refined_instructions = (
                    message or ""
                ).strip() or "Build a custom application from the current model."
        elif (
            (
                result.generation_route == "other"
                or (result.generation_route == "deterministic" and result.generator_type in (None, "export", "deploy"))
            )
            and is_github_save_request(message or "")
            and not (result.generator_type == "export" and names_export_format(message or ""))
        ):
            # Safety net: "save to github" is the editor's GitHub save. Live
            # 2026-11-20 it was typed 'deploy' and opened Render instead. An
            # export that names its format ("export to json and save it on
            # github") stays an export.
            logger.warning(
                "LLM routed a GitHub save to route=%s type=%s; correcting to github",
                result.generation_route,
                result.generator_type,
            )
            result.generation_route = "deterministic"
            result.generator_type = "github"
        elif result.generation_route == "deterministic":
            # Safety net: a DEPLOY-shaped message ("deploy this model",
            # "push this to prod") sometimes gets mis-typed as 'export'
            # (structurally similar to "export the model") or left with
            # generator_type=None (falls through to the generic menu).
            lower_msg = (message or "").lower()
            if result.generator_type in (None, "export") and _looks_like_unambiguous_deploy(lower_msg):
                logger.warning(
                    "LLM routed a deploy-shaped message to generator_type=%s; correcting to deploy",
                    result.generator_type,
                )
                result.generator_type = "deploy"
            # Otherwise generator_type may legitimately be None — the
            # caller will show the generator menu. That's fine; no
            # demotion needed.
        elif result.generation_route == "other":
            # Safety net: an unambiguous deploy request ("go ahead and
            # deploy it", "push this to prod") sometimes gets classified
            # as 'other' (no clear code-generation request) and the agent
            # refuses instead of deploying. Promote it the same way as
            # the 'deterministic' branch above.
            lower_msg = (message or "").lower()
            if _looks_like_unambiguous_deploy(lower_msg):
                logger.warning("LLM routed a deploy-shaped message to 'other'; correcting to deterministic/deploy")
                result.generation_route = "deterministic"
                result.generator_type = "deploy"
    return result


# ISO 639-1, optionally with a region ("es", "pt-BR").
_LANGUAGE_CODE_RE = re.compile(r"^([a-z]{2})(?:[-_][a-z]{2})?$")


def _normalize_target_fields(result: UnifiedClassification) -> UnifiedClassification:
    """Drop malformed target / language values (shape checks only)."""
    match = _LANGUAGE_CODE_RE.match((result.reply_language or "").strip().lower())
    result.reply_language = match.group(1) if match else None
    desc = (result.target_description or "").strip()
    result.target_description = desc[:120] if result.target_kind and desc else None
    arch = (result.architecture or "").strip()
    result.architecture = arch[:60] or None
    return result


def _rebuilt(result: UnifiedClassification, **fields: Any) -> UnifiedClassification:
    """A guard's replacement verdict, keeping what the user said about the
    target and the language they write in."""
    return UnifiedClassification(
        target_kind=result.target_kind,
        target_description=result.target_description,
        architecture=result.architecture,
        reply_language=result.reply_language,
        screens_listed=result.screens_listed,
        **fields,
    )


def _safe_fallback(reason: str) -> UnifiedClassification:
    """Safe default when the LLM is unavailable.

    Returns ``fallback_intent`` so the agent runs its existing
    fallback state body. This is the pre-LLM-classifier behaviour —
    user gets a helpful message asking them to rephrase.
    """
    # The "[classifier-error]" tag lets downstream adapters distinguish an
    # ERROR fallback (this function) from the LLM's deliberate
    # none-of-the-above verdict — see routing.guards.generation_route.
    return UnifiedClassification(intent="fallback_intent", reason=f"[classifier-error] {reason}")
