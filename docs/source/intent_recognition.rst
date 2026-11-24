Intent Recognition
==================

This document describes how the Modeling Agent recognizes user intent and routes
messages to the correct handler. It covers the full pipeline from raw user
input to state transition.

.. contents:: On this page
   :local:
   :depth: 2

Pipeline Overview
-----------------

Intent recognition is driven by a **unified classifier**: exactly *one*
structured-output LLM call per user message, cached for the whole message
cycle. That single call returns both the state-level intent and every
sub-routing field any downstream state body needs (generation route,
generator type, target diagram type, model disposition, pending-flow
answer, …), so no second prompt is ever needed to refine the verdict.

.. code-block:: text

   User message
       │
       ▼
   ┌──────────────────────────────────────────────┐
   │  Stage 1: Deterministic short-circuits       │  ← zero latency
   │  frontend_event callbacks                    │
   │  [auto-fix] repair marker                    │
   └──────────────┬───────────────────────────────┘
                  │ (normal conversational message)
                  ▼
   ┌──────────────────────────────────────────────┐
   │  Stage 2: Unified classifier                 │  ← ONE classifier-tier
   │  classify_message() → UnifiedClassification  │    LLM call, cached
   │  intent + sub-routing fields in one object   │    per message
   └──────────────┬───────────────────────────────┘
                  │
                  ▼
   ┌──────────────────────────────────────────────┐
   │  Stage 3: Post-validation & pending-flow gate│  ← zero latency
   │  _post_validate(), ActiveFlow suppression    │
   └──────────────┬───────────────────────────────┘
                  │
                  ▼
           State Transition
           → State body → Handler

**Location:** ``src/routing/unified_classifier.py`` (classifier),
``src/routing/guards.py`` (deterministic routing rules),
``src/conversation/session_helpers.py`` (transition conditions),
``src/app/state_bodies.py`` (transition wiring).


Stage 1: Deterministic Short-Circuits
--------------------------------------

Two message shapes never reach the LLM at all. The rules are
``frontend_event_verdict()`` and ``auto_fix_verdict()`` in
``src/routing/guards.py``; ``get_or_classify()`` applies the first and
``classify_message()`` the second (after its provider check, so with no LLM
configured at all an ``[auto-fix]`` message still gets the error fallback).

frontend_event callbacks
~~~~~~~~~~~~~~~~~~~~~~~~

Payloads whose ``action`` is ``"frontend_event"`` (e.g. a
``generator_result`` echo after a generator finishes) are protocol events,
not prose. Classifying their text is both wasteful and wrong — a
generation-completion echo was once classified as ``hello_intent`` and
routed to greetings. They are pinned deterministically:

.. code-block:: python

   UnifiedClassification(
       intent="generation_intent",
       generation_route="other",
       reason="frontend_event callback — routed deterministically, no LLM call",
   )

Two more shapes never reach the classifier at all
(``guards.skips_classification()``, checked by
``_ensure_unified_classification``): the ``replay_last_response`` control
message, which is pure reconnect recovery and must not consume a turn, and a
blank message that is not a ``frontend_event``.

The ``[auto-fix]`` repair marker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Messages the editor itself sends to repair a validation error start with
``AUTO_FIX_PREFIX``. They are pinned to ``modify_model_intent`` with
``model_disposition="extend_existing"`` and
``pending_flow_action="new_request"``, so a machine repair is never
mistaken for an answer to a question the assistant happened to be asking.
When the repair fails with a reply that asks to rephrase (the LLM call
failed, ``llm_failure``, or the handler crashed, ``generation_error``, or an
exception escaped it), ``model_operations`` replies that the diagram is
unchanged (``reply_copy.AUTO_FIX_UNFIXED``) instead, since the editor wrote
that message. Any other reply is kept: a model refusal, a key or rate-limit
error, the duplicate-end repair's guidance and the class handler's
"couldn't find" notes. The editor lists the issues still open in its own
status line, so the reply does not repeat them.


Stage 2: The Unified Classifier
--------------------------------

``classify_message(request, llm_provider, history, recent_smart_gen, pending_flow)``
makes one structured-output call on the **classifier tier**
(``MODEL_CLASSIFIER``, see :doc:`configuration`) at ``temperature=0.0``, with
``UnifiedClassification`` as the Pydantic response schema. It **never
raises** — on any failure it returns a safe ``fallback_intent``
classification and the agent degrades to its own fallback body.

The user block passed to the classifier carries the workspace context, the
recent conversation history (so referents like "the same", "it", "do that
for all" resolve), whether a smart generation just ran for this project, and
any pending question the assistant is currently awaiting an answer to.

Per-message caching
~~~~~~~~~~~~~~~~~~~

``get_or_classify(session, request, llm_provider)`` wraps the call in a
cache keyed on the BAF event id. The first transition condition or state
body to ask triggers the classification; every later caller on the same
message reads the cached object. One incoming WebSocket message therefore
consumes **exactly one** classification call.

The cache is primed by ``_ensure_unified_classification``, registered as a
transition condition that always returns ``False`` — it is a pure
side-effect hook, so it runs before any ``json_intent_matches`` condition
without ever causing a transition itself.

The 12 intents
~~~~~~~~~~~~~~

``_INTENT_NAMES`` in ``src/routing/unified_classifier.py`` mirrors the
``new_intent`` declarations in ``modeling_agent.py``. Adding a state there
means mirroring it here.

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Intent
     - State
     - When to Use
   * - ``hello_intent``
     - ``greetings_state``
     - An actual greeting / small-talk / thanks from the user
   * - ``create_complete_system_intent``
     - ``create_complete_system_state``
     - A NEW diagram or complete system from scratch.
       **Includes** "generate a class diagram" and "generate the GUI".
   * - ``modify_model_intent``
     - ``modify_model_state``
     - Add / remove / change elements of an existing diagram, including
       single-element creation
   * - ``modeling_help_intent``
     - ``modeling_help_state``
     - Conceptual modeling help, or how to run already-generated code
   * - ``describe_model_intent``
     - ``describe_model_state``
     - A question or advice request about the diagram on the canvas
   * - ``uml_spec_intent``
     - ``uml_rag_state``
     - The formal UML specification document (rare)
   * - ``generation_intent``
     - ``generation_state``
     - Source code in any stack, export, or deploy
   * - ``decline_intent``
     - ``decline_state``
     - User opts out ("nothing", "no thanks", "never mind")
   * - ``out_of_scope_intent``
     - ``out_of_scope_state``
     - A non-software artifact (an actual picture, a poem, a joke)
   * - ``meta_question_intent``
     - ``meta_question_state``
     - A question about the assistant itself — what it can do, why use it
   * - ``traceability_question_intent``
     - ``trace_question_state``
     - A question about the project's history or provenance, answered from
       the editor's trace record (``context.traceDigest``): which code came
       from an element, which requirement it realizes, who changed what and
       when, what is out of date, requirement coverage, a history summary;
       design-rationale questions ("why does the Loan class exist?") only
       when WORKSPACE CONTEXT lists the record, else they stay
       ``describe_model_intent``. What the model *is* stays
       ``describe_model_intent``; the outcome of the last generation run
       ("what did you generate?") and re-running it stay
       ``generation_intent``. Never plans a generation
   * - ``fallback_intent``
     - (state's own fallback)
     - Nothing fits; BAF's fallback body runs

**Intent declarations:** ``modeling_agent.py``.
**Authoritative rulebook:** ``prompts.classifier.SYSTEM_PROMPT`` — the
one-line ``description=`` strings on each ``new_intent`` are summaries for
the local fallback classifier, not the rules the router actually follows.

Sub-routing fields
~~~~~~~~~~~~~~~~~~

The schema is deliberately wide so no downstream state body needs a second
LLM call:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Purpose
   * - ``generation_route``
     - ``smart`` / ``deterministic`` / ``modeling`` / ``other`` — which
       generation path to take (or that this is a misrouted modeling request)
   * - ``generator_type``
     - Which BESSER built-in to run when ``generation_route="deterministic"``
   * - ``refined_instructions``
     - The polished prompt handed to the Spec-Driven Agent when
       ``generation_route="smart"``
   * - ``provider``
     - Suggested LLM provider for a smart run (``anthropic`` / ``openai``);
       the frontend's BYOK selection can override it
   * - ``domain_mismatch`` / ``suggested_new_domain``
     - Guards a smart run whose request describes a different domain than the
       existing class diagram
   * - ``target_diagram_type``
     - Which diagram a create / modify / describe request is about. The
       ``_TARGET_DIAGRAM_TYPES`` literal currently lists 7 of the 8 supported
       tokens — ``UserDiagram`` is **missing**, so the classifier can never
       name a User Profile target and those requests fall through to the
       orchestrator's keyword cascade (which does resolve them). Adding the
       token here is the outstanding follow-up.
   * - ``model_disposition``
     - ``extend_existing`` / ``replace_existing`` / ``new_tab`` /
       ``reuse_for_generation`` / ``new_from_scratch``
   * - ``start_over``
     - ``generation_intent`` only: the user asks to rebuild the generated app
       from scratch. The run is sent with ``mode: "generate"`` after a
       confirmation that says changes made in earlier runs are dropped
   * - ``states_requirements``
     - ``generation_intent`` only: false when the message only asks to run,
       continue, retry or fix earlier work. It is sent to the run as the
       newest message but not kept in the project's request
   * - ``needs_clarification`` / ``clarifying_question``
     - Set when acting would require a guess; the agent asks instead
   * - ``pending_flow_action`` / ``pending_flow_answer``
     - Whether this message ANSWERS the assistant's pending question, and
       which valid answer it maps to
   * - ``target_kind`` / ``target_description``
     - What kind of software the user wants built, when the message says so
       (any intent): ``web_app`` (anything in a browser, including a
       mobile-friendly web app), ``backend`` (API-only, including "a REST API
       for my mobile app") or ``other`` (native mobile, desktop, CLI, game,
       extension, …), plus a short name such as "Windows 11 desktop app".
       ``None`` when the message names no kind. See *Target and reply
       language* below
   * - ``architecture``
     - A software architecture the user asked for (MVC, MVVM, …)
   * - ``reply_language``
     - ISO 639-1 code of the language the message is written in
   * - ``trace_view``
     - ``traceability_question_intent`` only: the Traceability page view the
       question is about (``lineage`` / ``coverage`` / ``timeline``), sent
       as the ``show_trace`` button's ``view``. The user block carries a
       ``traceability record: sent (...)`` workspace line when the request
       has a digest
   * - ``reason``
     - One short sentence, used in logs and surfaced as a hint

Deterministic guards inside the classifier
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A few decisions are too unreliable to leave to the LLM and are settled by
regex before or after the call:

- ``_names_unsupported_stack()`` — a message naming a language or framework
  BESSER has no deterministic generator for (rust, kotlin, rails, next.js,
  C++, C#, …) is forced onto the ``smart`` route. The LLM mapped
  "c classes" → ``java`` and "c++ classes" → ``python`` often enough that
  this had to become deterministic. It never overrides a generator the
  message names itself by one of that generator's keywords ("Django",
  "SQL", "JSON schema", "SQL Alchemy"): in "the Django backend for my
  express delivery app" the stack word is the app's domain. A kind of output
  (``backend``, ``web_app``, ``rest_api``, "database" for ``sql``, "agent"
  or "quantum code" for ``agent`` and ``qiskit``) names no technology, so "a
  Spring Boot backend", "a web app with Angular", "a MySQL database for my
  Rails app" or "agents for my Kotlin service" still goes to ``smart``. A mixed request that names both ("generate java and kotlin
  classes") keeps the classifier's verdict; so does a request that names the
  supported technology only as the one to convert away from ("port the Java
  classes to Kotlin"), which goes to ``smart`` only when the classifier says so.
- The GUI-diagram edit guard — "add / remove / rename a page or screen"
  with no app or code word edits the GUI diagram, unless a recent run or a
  linked repo holds the app (``generated_app``): the generated app's pages
  live in its code.
- A click on a quick action whose prompt answers the open question by its
  exact words (the run confirmation's "continue with the generation", a
  screen-choice label) is decided by that dialog (``dialog_answer_verdict``
  in ``src/app/confirmation.py``): no classifier call.
- ``_generate_button_guard()`` — "generate the application" (typed by the
  user, or the prompt of the "Generate application" button offered when the
  user's own request asked to generate) goes to the ``smart`` route when the agent built this project's
  class diagram from the user's request (``original_request_for_project``).
  gpt-6-luna sent it to the generator menu in 4 of 12 live runs, and a
  rulebook rule limited to "right after a build" also changed the
  hand-drawn and empty-workspace readings of the same words. Without that
  project-scoped build record, the classifier's verdict stands.
- ``_GITHUB_URL_RE`` + ``_GITHUB_CONTINUE_VERB_RE``
  (``src/routing/generation_signals.py``) — "continue from
  github.com/owner/repo" must always produce a ``trigger_github_import``
  action, so it is matched deterministically rather than inferred.


Target and reply language
~~~~~~~~~~~~~~~~~~~~~~~~~~

``get_or_classify()`` remembers the stated target and architecture per project
next to the original request (``remember_target`` /
``target_for_project`` in ``src/utilities/original_request.py``); the latest
statement wins, and a message that names no target keeps the remembered one.
The classifier sees it as a ``REMEMBERED TARGET`` line, so
``refined_instructions`` always name it. For ``target_kind="other"`` the
request planner never plans ``web_app`` and never adds the GUI diagram on its
own (the GUI editor designs web pages); it keeps the GUI diagram only when the
user asks for it (``target_diagram_type="GUINoCodeDiagram"``). The
smart-generation confirmation names the target
and says the code is AI-written and not compiled on the build server. A
"no, X instead" in any language is a correction of the pending generation,
not ``decline_intent``.

``reply_language`` is kept in ``REPLY_LANGUAGE`` (a quick-action click, which
sends the button's English prompt, does not change it). LLM-written replies
are asked to answer in that language; templated replies are translated at the
reply choke point in ``src/conversation/session_helpers.py`` by ``src/conversation/reply_language.py``:
one classifier-tier call per reply for the message and its labels, cached for
the shared key only and per call input, so a label translated next to one
user's text is never reused in another user's reply.
Only the ``message`` and the quick-action ``label`` are translated, never a
``prompt``, a model payload or an error reply; a translation that adds or
changes a link is discarded; on failure the English text is sent and
translation pauses briefly.


Stage 3: Post-Validation and the Pending-Flow Gate
---------------------------------------------------

``_post_validate()`` (``src/routing/classifier_postprocess.py``) runs on the returned
object before it is cached, correcting verdicts the rulebook says must hold
(for example rerouting a continue-from-GitHub message).

The pending-flow gate lives in ``json_intent_matches`` /
``json_no_intent_matched`` (``src/conversation/session_helpers.py``). When the assistant
is awaiting a reply to a question — replace/keep, the GUI generation-mode
choice, a smart-gen confirmation, a generator config prompt — the
classifier decides, *with that pending question in its context*, whether
the message answers it:

- ``pending_flow_action == "answer"`` (or no verdict at all) → intent
  matching is suppressed and the message stays in the current state, where
  ``_common_preamble()`` hands it to the flow handler.
- ``pending_flow_action == "new_request"`` → routing proceeds normally, so
  an unrelated instruction can never be swallowed by a half-finished flow.


Transition Priority System
--------------------------

State transitions are checked in this order (first match wins).

**Location:** ``src/app/state_bodies.py`` → ``add_unified_transitions()``

.. code-block:: text

   Priority 0: _ensure_unified_classification(session)
       Side-effect hook — primes the per-message classification cache.
       ALWAYS returns False, so it never transitions.

   Priority 1: Intent-matched transitions
       json_intent_matches(session, {'intent_name': 'X'})
       → Reads the unified classifier's verdict

   Priority 2: route_to_generation(session)
       → frontend_event callbacks and pending generator/smart-gen flows

   Priority 3: Fallback transition
       json_no_intent_matched(session) → the state's fallback state

All four transitions listen for ``ReceiveMessageEvent``, which matches both a
typed message (a JSON event) and a spoken one (BAF transcribes the audio into a
plain-text event), so voice and typing share one path.

Priority 2 is deliberately cheap: ``should_route_to_generation()``
(``src/codegen/generation_handler.py``) makes **no** LLM call and runs
**no** text heuristics. It returns ``True`` only for ``frontend_event``
payloads and for messages arriving while a generator config or smart-gen
confirmation is pending. The older keyword safety nets
(``_is_modeling_request``, ``_is_diagram_creation_request``, phrase lists)
have been removed — the classifier's rulebook covers those cases directly.


BAF's Own Classifier Is Not Used
---------------------------------

No state has an intent (``add_unified_transitions`` never calls
``when_intent_matched``), so BAF builds and trains **no** intent classifier at
startup. The intents declared in ``modeling_agent.py`` are only referenced by
name in the ``json_intent_matches`` conditions; their training sentences are
not used by routing.

Voice messages take the same path as typed ones. The editor sends the
workspace context as a ``user_set_variable`` right before the audio; after
speech-to-text the transcript arrives as a plain-text event, and
``parse_assistant_request`` rebuilds the request from that context. If the
unified call fails (``fallback_intent``), the message goes to the state's
fallback.


Deterministic Guards After Routing
----------------------------------

A few decisions are settled by text match in the state that received the
message. The rules live in ``src/routing/guards.py`` as pure functions over
the message (and the cached verdict where they depend on it); the state body
or handler only maps the decision to a reply. The tables in
``tests/test_routing_guards.py`` pin each one.

.. list-table::
   :header-rows: 1
   :widths: 34 26 40

   * - Guard
     - Where it runs
     - What it decides
   * - ``reconcile_intent()``
     - create / modify states
     - The classifier's create-vs-modify verdict over the state's default
       (they differ when a pending flow suppressed intent routing)
   * - ``modeling_guard()``
     - create / modify states
     - First match wins: ``non_modeling`` (prompt injection, persona
       hijack, shell commands; both states), the classifier-outage net
       ``outage_decline`` / ``outage_artifact`` (only when the verdict is
       missing or ``fallback_intent``), then ``undo`` (modify only: a message
       that only asks to undo or revert is pointed to the editor's undo),
       then ``self_contradictory`` and ``too_vague`` (create only: no word
       is left once filler words are removed)
   * - ``quick_response_key()``
     - global fallback, greetings, modeling help
     - A canned capability / help / how-to-run reply, no LLM call
   * - ``is_mixed_modeling_and_generation()``
     - generation state
     - "create a class diagram and generate Django": build the model first,
       generation waits for the go-ahead
   * - ``is_past_generation_question()``
     - generation handler
     - "what did you generate?" after a run is answered from its outcome
   * - ``trace_question_guard()``
     - trace-question state
     - Without a trace record in the request: ``no_trace`` for an explicit
       trace question (``is_explicit_trace_question()``: generated code, out
       of date, requirement coverage, who / when, the project's history), a
       fixed reply (no record arrived; check or turn recording on in the
       Traceability page), no LLM call; ``describe_model`` for a rationale or
       summary question about the model, answered by the describe-model body
   * - ``generation_route()``
     - generation handler
     - The dispatch route of a verdict: ``generation_route`` on generation
       verdicts; ``modeling`` for create/modify; the generator menu on a
       classifier error; ``other`` otherwise

The diagram-type keywords (layer 2) stay in the workspace orchestrator, see
below. Answers to a pending question (replace/keep, GUI choice, generator
confirmations) are parsed by the pending-flow handlers, not by these guards.


Diagram Type Resolution
-----------------------

Once the intent is classified and the state body executes, the system still
needs to decide **which diagram type** to target. The classifier's
``target_diagram_type`` is the primary signal; when it is ``None`` the
workspace orchestrator's keyword / pattern / context cascade resolves it.

See :doc:`orchestration` for the full three-level resolution system.


Debugging Intent Recognition
------------------------------

When routing goes wrong, check in this order:

1. **Read the classification.** Every classification logs its ``reason``
   field. That one sentence usually explains the whole routing decision.

2. **Check which classifier answered.** If the log shows a
   ``fallback_intent`` with a reason like "LLM provider unavailable" or
   "LLM returned no result", the unified call failed and BAF's local Simple
   classifier decided instead — expect lower accuracy.

3. **Check the pending-flow gate.** If the assistant had a question
   outstanding, look at ``pending_flow_action``. An ``answer`` verdict
   keeps the message in the current state by design; a ``new_request``
   verdict lets it route away.

4. **Check the rulebook, not the intent descriptions.** Routing rules live
   in ``prompts.classifier.SYSTEM_PROMPT``. The ``description=`` strings on
   ``new_intent`` only feed the local fallback classifier.

5. **Check the deterministic guards.** ``_names_unsupported_stack()`` forces
   the smart route; the GitHub-continue regexes force an import. Neither
   can be overridden by the LLM verdict. In a create / modify state,
   ``guards.modeling_guard()`` may answer instead of modeling.

6. **Check diagram type resolution.** Does the classifier's
   ``target_diagram_type`` match what you expect? If it is ``None``, step
   through ``determine_target_diagram_type()`` (explicit keywords, then
   discriminating patterns, then context fallback).

.. code-block:: python

   # Quick diagnostic snippet (no agent runtime needed):
   from routing.unified_classifier import _names_unsupported_stack
   from routing.generation_signals import detect_generator_type

   msg = "your test message here"
   print(f"Generator keyword:  {detect_generator_type(msg)}")
   print(f"Unsupported stack:  {_names_unsupported_stack(msg)}")
