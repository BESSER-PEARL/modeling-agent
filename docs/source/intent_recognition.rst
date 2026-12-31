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

**The verdict is final.** Code after the classifier may complete a verdict
from facts: what the workspace holds, protocol fields, the open dialog,
session records. It never re-reads the user's wording to send the message to
another intent or another diagram. A routing mistake is fixed in the rulebook
(``SYSTEM_PROMPT``) and measured with the routing scoreboard (see
`Changing Routing`_).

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
   │  Stage 3: Completion & pending-flow gate     │  ← zero latency
   │  _post_validate() (shape only),              │
   │  _generate_button_guard(), pending gate      │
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

Three message shapes never reach the LLM at all. The rules are
``frontend_event_verdict()``, ``generate_button_click_verdict()`` and
``auto_fix_verdict()`` in ``src/routing/guards.py``; ``get_or_classify()``
applies the first two and ``classify_message()`` the third (after its provider
check, so with no LLM configured at all an ``[auto-fix]`` message still gets
the error fallback). ``generate_button_click_verdict()`` takes a click on the
post-build "Generate application" button (see `Rules around the call`_).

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

``classify_message(request, llm_provider, history, recent_smart_gen,
pending_flow, remembered_target, conversation_language)`` makes one
structured-output call on the **classifier tier** (``MODEL_CLASSIFIER``, see
:doc:`configuration`) at ``temperature=0.0``, with ``UnifiedClassification``
as the Pydantic response schema. It **never raises**: on any failure it
returns a ``fallback_intent`` verdict tagged ``[classifier-error]``, and the
message goes to the state's fallback.

The user block passed to the classifier carries:

- ``WORKSPACE CONTEXT``: the open diagram, then one line per diagram type
  with its element count and up to eight names, or "not present". GUI
  diagrams count pages with components (``GUI page(s)``), not the editor's
  empty default page. Then every class name (up to 30), and a
  ``traceability record`` line when the editor sent one.
- ``RECENT CONVERSATION``, so referents like "the same", "it", "do that for
  all" resolve.
- ``RECENT SMART GENERATION`` when a Spec-Driven run finished in this
  project, or the linked repository holds the generated app.
- ``CHANGE TARGET`` when the editor sent ``context.changeTarget``: the
  project has a generated app and the user's next change goes to it (``the
  app``) or to the diagrams (``the model``). It decides only a change that
  could go to either; a request that names the app or a diagram goes there
  whatever the line. Once an app exists (this line or ``RECENT SMART
  GENERATION``), a question about how to run, install, configure, deploy,
  find or understand the generated code is ``modeling_help_intent`` and never
  starts a run. A question whether the app offers a feature ("can people
  sign in with Google now?") asks for it: a follow-up run.
- ``REMEMBERED TARGET``, the platform the user stated earlier for this
  project, and ``CONVERSATION LANGUAGE`` for messages too short to tell.
- ``MODEL BUILT FROM``, the user's request the assistant built this
  project's model from (the session's record of it). With it, "can you
  generate the app" asks for that described app and takes the smart route;
  for a model the user drew, the line is absent.
- ``PENDING QUESTION``, the open dialog the assistant is waiting on, with
  its ``VALID ANSWERS``.

The rulebook
~~~~~~~~~~~~

``SYSTEM_PROMPT`` in ``src/prompts/classifier.py`` is the only place routing
rules live. It has six short sections, and each schema field's
``description=`` in ``unified_classifier.py`` is one line that points at
one of them:

1. **intent**: what the user wants, with the tie-breaks between close
   intents (diagram or code, edit or advice, one page or the whole GUI).
2. **generation_intent**: the route (``deterministic`` / ``smart``), the
   three fixed actions (``export``, ``deploy``, ``github``), the smart-gen
   follow-up, ``refined_instructions`` and ``domain_mismatch``.
3. **Which diagrams**: ``target_diagram_type``, ``target_tab``, ``also_diagram_types``,
   ``then_generate`` and ``model_disposition``.
4. **What kind of software**: ``target_kind``, ``target_description``,
   ``architecture`` and the remembered target.
5. **PENDING QUESTION**: ``pending_flow_action`` / ``pending_flow_answer``.
6. **Small fields**: ``needs_clarification``, ``reply_language``,
   ``screens_listed``, ``reason``.

The prompt asks the model to judge what a message means, not which words it
contains: a domain word ("a travel agent", "a cinema's screens") is not a
request for that diagram or generator.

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

``_INTENT_NAMES`` in ``src/routing/unified_classifier.py`` lists them, and
``register_all()`` in ``src/app/state_bodies.py`` maps each one to its state.
A new intent goes in both.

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

**Intent → state map:** ``register_all()`` in ``src/app/state_bodies.py``.
**Authoritative rulebook:** ``prompts.classifier.SYSTEM_PROMPT``.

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
     - ``generation_intent`` only: ``deterministic`` (a built-in generator or
       action), ``smart`` (the Spec-Driven Agent) or ``other`` (a
       continue-from-GitHub import, a ``frontend_event`` callback). The
       generation handler's dispatch route adds ``modeling`` for a create or
       modify verdict that reaches it (``guards.generation_route()``)
   * - ``generator_type``
     - Which BESSER built-in to run when ``generation_route="deterministic"``
   * - ``generator_options``
     - The options of that built-in the message states: ``sign_in``, ``docker``,
       ``read_only``, ``tests``, ``extra_routes``, ``list_search`` (``web_app``,
       ``backend``; ``django`` has ``docker`` only, ``rest_api`` ``read_only`` only).
       ``no_`` in front switches one off, except ``sign_in``. They become
       the generator's config (``generation_handler.with_asked_options``)
   * - ``refined_instructions``
     - The polished prompt handed to the Spec-Driven Agent when
       ``generation_route="smart"``
   * - ``domain_mismatch`` / ``suggested_new_domain``
     - Guards a smart run whose request describes a different domain than the
       existing class diagram
   * - ``target_diagram_type``
     - Which diagram a create / modify / describe / help request is about.
       Always set for ``create_complete_system_intent`` (``ClassDiagram`` for
       a new system or app). ``None`` on a modify keeps the open diagram.
       ``_TARGET_DIAGRAM_TYPES`` lists every supported token
   * - ``target_tab``
     - The title of the tab the message names when it is not the open one
       ("in the warehouse diagram, rename Shelf to Rack"). WORKSPACE CONTEXT
       lists the tabs of a type that has several. An edit then works on that
       tab (``execution.tabs.aim``) and the editor opens it. When no tab or
       several have that title, nothing is changed and the user is asked;
       screens are edited in the open tab only
   * - ``also_diagram_types``
     - Further diagrams the same message asks for, in order: "a class
       diagram and a state machine for orders". A new app is ``ClassDiagram``
       plus ``[GUINoCodeDiagram]`` when the message, in any wording or
       language, describes software people use: they sign in, add, book,
       browse or vote in it ("an app to manage my tasks", "something my
       customers can use to book a table"), with or without the words web,
       screens or UI. It stays ``ClassDiagram`` only for a request for a
       diagram or model, one that only lists the data, "only the data model",
       an API or backend, or a non-web target (stated or remembered). After a
       class diagram built without screens, the reply offers a **Create the
       screens** chip (``suggestions.get_suggested_actions``), unless the
       project has a GUI diagram or a non-web target
   * - ``then_generate``
     - Create / modify only: the built-in generator the same message asks to
       run once the model is built ("design a library and generate
       django"). The plan pauses before it for the user's go-ahead
   * - ``screens_listed``
     - True when the message names or counts the screens to build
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
   * - ``about_last_run``
     - True when the message only asks what the last generation run produced
       ("what did you generate?"). The generation handler answers it from the
       run's outcome or the linked repository's recap instead of arming a run
   * - ``undo_last_change``
     - ``modify_model_intent`` only: true when the message only asks to take
       back the assistant's last change as a whole. The editor undoes it
       (``undo_last_change`` action); undoing one named part is an edit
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

Rules around the call
~~~~~~~~~~~~~~~~~~~~~

Three rules work next to the classifier. None of them overrules it on the
user's free wording: two match the exact prompt of a button the agent
offered, and one reads a repository reference out of a message the
classifier already sent to generation.

- A click on a quick action whose prompt answers the open question by its
  exact words (the run confirmation's "continue with the generation", a
  screen-choice label, the replace / keep / new-tab and confirm / cancel
  buttons of an existing-model question) is decided by that dialog (``dialog_answer_verdict``
  in ``src/app/confirmation.py``): no classifier call.
- ``_generate_button_guard()``: the exact prompt of the post-build "Generate
  application" button ("generate the application") goes to the ``smart``
  route when the agent built this project's class diagram from the user's
  request (``original_request_for_project``). Without that project-scoped
  build record, the classifier's verdict stands. A click on the button (its
  prompt is one of the session's ``LAST_SUGGESTED_PROMPTS``) in that case,
  with no question open, gets the same verdict without a classifier call
  (``guards.generate_button_click_verdict()``); the guard covers the same
  words typed.
- Continue from GitHub: the classifier routes "continue from
  github.com/owner/repo" to ``generation_intent`` (route ``other``). The
  generation handler then reads owner, repo and branch with
  ``_extract_github_reference()`` (``src/routing/generation_signals.py``)
  and emits ``trigger_github_import`` before any sub-route dispatch.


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
smart-generation confirmation names the target and the architecture, and the
run's instructions carry a line for each (``_agreed_target`` in
``src/codegen/generation_handler.py`` makes the two together). An update of an
existing app sends only what the message itself states, never a remembered
target or architecture. Another language or framework states the target
again, so the new stack replaces the remembered one. A script, job, bot or API that the application gets is
a feature of it and leaves the remembered target as it is. A "no, X instead"
in any language is a correction of the pending generation, not
``decline_intent``.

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


Stage 3: Completion and the Pending-Flow Gate
---------------------------------------------

``_post_validate()`` (``src/routing/unified_classifier.py``) runs on the
returned object before it is cached. It checks shape only and never reads the
message to change the intent or a target:

- It drops a malformed ``reply_language``, ``target_description`` or
  ``architecture``.
- A ``generation_intent`` verdict with no ``generation_route`` gets one from
  the fields the model did fill in: ``smart`` when it wrote
  ``refined_instructions`` and named no generator, else ``deterministic``.
- A ``smart`` verdict with no ``refined_instructions`` uses the user's own
  message as the brief.

``get_or_classify()`` then applies ``_generate_button_guard()`` (see `Rules
around the call`_), logs one ``[classify]`` line, and remembers the stated
target and reply language.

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
confirmation is pending.


BAF's Own Classifier Is Not Used
---------------------------------

No state has an intent (``add_unified_transitions`` never calls
``when_intent_matched``), so BAF builds and trains **no** intent classifier at
startup. Each transition names its intent as a string in its
``json_intent_matches`` condition.

Voice messages take the same path as typed ones. The editor sends the
workspace context as a ``user_set_variable`` right before the audio; after
speech-to-text the transcript arrives as a plain-text event, and
``parse_assistant_request`` rebuilds the request from that context. If the
unified call fails (``fallback_intent``), the message goes to the state's
fallback. In the create and modify states a ``fallback_intent`` verdict is
answered (a quick response, else the fallback LLM reply), never modelled:
building or editing a model on a guess is never right.


Deterministic Guards After Routing
----------------------------------

A few decisions are settled by text match in the state that received the
message. They choose how that state answers (a canned reply, a decline, an
answer instead of a model); none moves the message to another intent. The
rules live in ``src/routing/guards.py`` as pure functions over the message
(and the cached verdict where they depend on it); the state body or handler
only maps the decision to a reply. The tables in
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
   * - ``modeling_guard(message, verdict, intent_name)``
     - create / modify states
     - First match wins: ``non_modeling`` (prompt injection, persona
       hijack, shell commands; both states), then ``undo`` (modify only: the
       verdict's ``undo_last_change`` is the editor's to do). An empty or contentless create is the classifier's
       ``needs_clarification``
   * - ``quick_response_key()``
     - a message with no verdict (``fallback_intent``) in the global
       fallback, greetings, modeling-help and create / modify states
     - A canned capability / help / how-to-run reply, no LLM call
   * - ``trace_question_guard()``
     - trace-question state
     - Without a trace record in the request: ``no_trace``, a fixed reply
       (no record arrived; check or turn recording on in the Traceability
       page), no LLM call. Without a record the classifier sends a rationale
       or summary question to ``describe_model_intent`` itself
   * - ``generation_route()``
     - generation handler
     - The dispatch route of a verdict: ``generation_route`` on generation
       verdicts; ``modeling`` for create/modify; the generator menu on a
       classifier error; ``other`` otherwise

Answers to a pending question (replace/keep, GUI choice, generator
confirmations) are parsed by the pending-flow handlers, not by these guards.


Diagram Type Resolution
-----------------------

The classifier picks the diagrams: ``target_diagram_type`` first, then
``also_diagram_types``. The request planner turns them into steps and adds
only what follows from facts (see :doc:`orchestration`). When the verdict
names no diagram, ``default_diagram_type()`` in
``src/orchestrator/workspace_orchestrator.py`` decides from the workspace: a
create starts with ``ClassDiagram``, a modify stays on the open diagram.
Nothing after the classifier picks a diagram from the user's words.


Changing Routing
----------------

A routing change follows one loop:

1. **Fix the rule in the prompt.** Add or reword the rule in the right
   section of ``SYSTEM_PROMPT`` (``src/prompts/classifier.py``). Keep the
   schema field descriptions to one line.
2. **Add rows** to ``tests/routing_eval/cases/*.jsonl``: the message that
   went wrong, and near neighbours that must keep their current routing.
   The row format and labelling rules are in ``tests/routing_eval/README.md``.
3. **Run the scoreboard** against the real classifier and compare the
   totals with the previous run:

   .. code-block:: bash

      PYTHONPATH=src python tests/routing_eval/run.py --dry-run      # rows load, no LLM call
      PYTHONPATH=src python tests/routing_eval/run.py --oracle       # code after the classifier, no LLM call
      PYTHONPATH=src python tests/routing_eval/run.py --repeats 3 --out run.json

   ``--oracle`` answers every row with its own label, so a failing row
   points at the planner or the code after the classifier, not at the
   model. ``--rescore run.json`` scores saved verdicts against edited
   labels without an LLM call. The report gives a ``raw`` score (the
   model's answer) and a ``final`` score (after ``_post_validate()``), and
   reports rows seen as examples in the prompt separately.

A deterministic rule is allowed only when it reads facts: workspace
content, protocol fields, the open dialog, session records. A rule that
re-reads the user's wording to overrule the verdict is not: fix the prompt
instead. Pin a new rule in ``src/routing/guards.py`` with a row in
``tests/test_routing_guards.py``.


Debugging Intent Recognition
------------------------------

When routing goes wrong, check in this order:

1. **Read the classification.** Every classification logs its ``reason``
   field. That one sentence usually explains the whole routing decision.

2. **Check whether the classifier answered.** A ``fallback_intent`` whose
   reason starts with ``[classifier-error]`` ("LLM provider unavailable",
   "LLM returned no result") means the call failed. The message went to the
   state's fallback; a create or modify state answered it instead of
   modelling.

3. **Check the pending-flow gate.** If the assistant had a question
   outstanding, look at ``pending_flow_action``. An ``answer`` verdict
   keeps the message in the current state by design; a ``new_request``
   verdict lets it route away.

4. **Check the rulebook.** Routing rules live in
   ``prompts.classifier.SYSTEM_PROMPT``.

5. **Check the guards.** In a create / modify state,
   ``guards.modeling_guard()`` may answer instead of modelling.

6. **Check the diagrams and the plan.** The ``[classify]`` line shows
   ``target=``. If the verdict is right and the steps are wrong, the
   request planner logs its plan at debug level (``Plan: [...]``).

To reproduce a misroute, add the message as a scoreboard row and run it
alone with ``--only <row id>``.
