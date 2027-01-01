Orchestration
=============

The orchestration layer turns the classifier's verdict into an ordered list
of model and generation operations, and picks a default diagram when the
verdict names none.

.. contents:: On this page
   :local:
   :depth: 2

Request Planner
---------------

**Location:** ``src/orchestrator/request_planner.py``

``plan_assistant_operations()`` turns the classifier's verdict into an ordered
list of operations. The classifier names the diagrams and the generator; the
planner adds only what follows from facts. It reads no regex, makes no LLM
call, and never reads the user's wording to add or drop a step.

Inputs
~~~~~~

``execute_planned_operations()`` (``src/execution/planning.py``) reads the
cached verdict and passes:

- ``targets``: ``target_diagram_type`` followed by ``also_diagram_types``,
  the main diagram first.
- ``then_generate``: the built-in generator the same message asks to run
  after the model is built.
- ``app_target_kind``: the platform remembered for this project
  (``web_app`` / ``backend`` / ``other``).
- ``default_mode``: ``complete_system`` from the create state,
  ``modify_model`` from the modify state.

A request that is not the message the verdict classified (a stashed rebuild
prompt sent from the generation handler) is planned with
``use_verdict=False``: no targets, so the default plan.

What the planner adds
~~~~~~~~~~~~~~~~~~~~~

- **A default diagram.** With no target named, ``default_diagram_type()``
  (see `Default Diagram Type`_) picks one from the workspace.
- **One model step per named diagram**, deduplicated, in the verdict's
  order. With several steps, each step's ``request`` is the user's message
  plus a line saying which diagram this step covers.
- **The web-app route.** A new system whose targets are exactly
  ``ClassDiagram`` and ``GUINoCodeDiagram``, in a workspace that holds
  neither, becomes: the class diagram (domain data only, no UI classes), then
  the GUI, then ``web_app``. ``execute_planned_operations()`` holds the
  ``web_app`` step and asks the user once the screens are built; settings the
  message named ("without Docker") wait with it. The
  classifier names both diagrams when the message describes software people
  use, whether or not it says "web" (:doc:`intent_recognition`,
  ``also_diagram_types``), so the screens step and the generation each wait
  for the user's confirmation; an inferred web app is not remembered as the
  project's target.
- **The follow-up generator.** ``then_generate`` becomes a generation step
  when it is a generator that runs on diagrams (``ALLOWED_GENERATORS``: the
  classifier's ``_PLAN_GENERATOR_TYPES``).
  ``export``, ``deploy`` and ``github`` are never a plan step. The step
  pauses for the user's go-ahead after the model is built, with the settings
  the message named ("generate postgres sql", "django without docker").
- **The app update.** ``then_generate="smart"`` (modify only) is not a plan
  step: once the whole edit is applied, the turn ends on the Spec-Driven
  Agent's card. When a step asks for a confirmation first, the card follows
  the confirmed edit; a cancel or a failed step drops it.
- **Prerequisites** (``_with_prerequisites()``): a diagram a step needs and
  neither the workspace nor the plan has. A generator needs its
  ``GENERATOR_PREREQUISITES``; a new GUI needs a class diagram, since screens
  bind to its classes.
- **Order**: ``ClassDiagram`` first, the other model steps in their order,
  generation last.

For ``app_target_kind="other"`` (native, desktop, CLI, …) a new system drops
the GUI diagram unless it is the main target, and ``web_app`` is never
planned: the GUI editor designs web pages, so the smart generator builds that
app from the class diagram.

Operation Format
~~~~~~~~~~~~~~~~

Each operation is a dict with one of two types:

**Model operation:**

.. code-block:: json

   {
     "type": "model",
     "diagramType": "ClassDiagram",
     "mode": "complete_system",
     "request": "create a bookstore class diagram"
   }

``mode`` is the state's ``default_mode`` (``complete_system`` or
``modify_model``); a step added as a prerequisite is always
``complete_system``.

**Generation operation:**

.. code-block:: json

   {
     "type": "generation",
     "generatorType": "django",
     "config": {}
   }

Generator Prerequisites
~~~~~~~~~~~~~~~~~~~~~~~

When a generation operation is planned, the planner checks whether the required
diagram types exist. Missing prerequisites are added as modeling operations
before the generation step.

A diagram type exists when one of its tabs has content: a new editor project
sends every tab with an empty model, and those do not count. For the planner
the GUI diagram exists once a page has components; the direct generation check
(``_missing_generator_prerequisites``) accepts the empty default page, because
the editor builds basic screens itself for a ``web_app`` trigger.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Generator
     - Required Diagram Types
   * - ``web_app``
     - ClassDiagram, GUINoCodeDiagram
   * - ``django``
     - ClassDiagram
   * - ``backend``
     - ClassDiagram
   * - ``sql``
     - ClassDiagram
   * - ``sqlalchemy``
     - ClassDiagram
   * - ``python``
     - ClassDiagram
   * - ``java``
     - ClassDiagram
   * - ``pydantic``
     - ClassDiagram
   * - ``jsonschema``
     - ClassDiagram
   * - ``smartdata``
     - ClassDiagram
   * - ``rest_api``
     - ClassDiagram
   * - ``rdf``
     - ClassDiagram
   * - ``agent``
     - AgentDiagram
   * - ``qiskit``
     - QuantumCircuitDiagram

``export``, ``deploy`` and ``github`` have no prerequisites.
``GENERATOR_PREREQUISITES`` (``src/routing/generation_signals.py``) is the
source of truth for the planner and the generation handler.

Example
~~~~~~~

User message: ``"create a bookstore class model and then generate django"``

Verdict: ``create_complete_system_intent``,
``target_diagram_type="ClassDiagram"``, ``then_generate="django"``.

Planned operations:

1. ``{ "type": "model", "diagramType": "ClassDiagram", "mode": "complete_system", "request": "create a bookstore class model and then generate django" }``
2. ``{ "type": "generation", "generatorType": "django", "config": {} }``

The model step runs; the ``django`` step waits for the user's go-ahead.

Default Diagram Type
--------------------

**Location:** ``src/orchestrator/workspace_orchestrator.py``

``default_diagram_type(request, mode)`` answers one question: which diagram
does a step work on when the verdict named none? It reads only the workspace.

1. ``mode == "complete_system"``: ``ClassDiagram``, whatever tab is open. A
   GUI tab left open from an earlier flow must not make a new system start
   with screens on the old model.
2. Otherwise the open diagram (``active_diagram_type`` from the
   ``WorkspaceContext``).
3. Else the first type in ``FALLBACK_PRIORITY`` that the project snapshot
   holds:

   ``ClassDiagram > ObjectDiagram > StateMachineDiagram > AgentDiagram >
   GUINoCodeDiagram > QuantumCircuitDiagram > BPMN > UserDiagram >
   ComponentDiagram > DeploymentDiagram``

4. Else the request's ``diagram_type``, then the first diagram summary.
5. Last resort: ``ClassDiagram``.

``execute_model_operation()`` uses the same function when an operation
carries no ``diagramType``, and ``modeling_help_body`` uses it when the
verdict names no diagram. ``resolve_diagram_id(request, diagram_type)``, in
the same file, returns the id of the tab an operation targets: the active
tab for the open type, else the type's active index in the snapshot, else its
first tab.

.. note::

   Earlier versions resolved the diagram type from keyword tables
   (``KEYWORD_TARGETS``, ``_IMPLICIT_PATTERNS``) and split requests with a
   regex and LLM planner. Those are gone: the classifier names every diagram.
   A new diagram type is taught to the classifier's prompt, not to a table
   here.

Execution Flow
--------------

The orchestration and execution layers work together:

.. mermaid::

   flowchart TD
       UM["User Message"] --> PARSE["parse_assistant_request()"]
       PARSE --> IC["Intent Classifier → State Body"]
       IC --> EPO["execute_planned_operations()"]
       EPO --> PLAN["plan_assistant_operations()<br/>(verdict targets + then_generate)"]
       PLAN --> PRE["Add prerequisites, class diagram first"]
       PRE --> LOOP{"For each operation"}
       LOOP -->|"type == model"| EMO["execute_model_operation()"]
       EMO --> R1["Resolve diagram type"]
       R1 --> R2["Resolve target model"]
       R2 --> R3["Build workspace context"]
       R3 --> R4["Dispatch to handler"]
       R4 --> R5["Send reply"]
       LOOP -->|"type == generation"| PAUSE["Stash it and ask first<br/>(web-app prompt or plan pause)"]

Common Preamble
---------------

Every state body starts with ``_common_preamble()``
(``src/app/state_bodies.py``), which runs these checks in order:

1. **Reconnect replay** — a ``replay_last_response`` action re-sends the
   buffered terminal reply and stops. It never re-runs generation or consumes
   a pending flow.
2. **Pending dialogs** — ``resume_pending()`` (``src/app/confirmation.py``)
   hands the message to each open dialog in ``pending_dialogs.PRECEDENCE``
   order until one consumes it (see `Pending Dialogs`_).
3. **Parse** the request into an ``AssistantRequest``
4. **File attachments** — ``handle_file_attachments()``
5. **Record** the user message in conversation memory, keyed on the stable
   payload ``sessionId`` under the BAF session (``memory_session_key``) so it
   survives reconnects
6. **Ask instead of guess** — if the cached classification set
   ``needs_clarification``, the preamble streams ``clarifying_question`` and
   stops rather than guessing a destructive mutation. It reads the cached
   verdict, so this costs no extra LLM call, and it never fires on a
   ``frontend_event``.

It returns the parsed ``AssistantRequest`` when the message should be handled
normally, or ``None`` when a pending flow, an attachment, or a clarifying
question already consumed it — in which case the state body short-circuits.

Pending Dialogs
~~~~~~~~~~~~~~~

A turn that ends on a question stores what the answer needs in one session
variable, ``PENDING_DIALOGS``, through ``src/common/pending_dialogs.py``
(``get`` / ``put`` / ``clear``; never ``session.get`` on a slot name). Several
dialogs can be open at once — the domain-mismatch "Update model + generate"
chain keeps its Spec-Driven stash while the rebuild asks replace-or-keep, and a
"design X and generate Y" plan keeps its paused generator while its model step
asks the same — so the order is fixed in ``PRECEDENCE``:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Dialog
     - Question
     - Resume handler (``RESUME_HANDLERS``)
   * - ``GUI_CHOICE``
     - Basic CRUD pages or experimental AI design?
     - ``handle_pending_gui_choice``
   * - ``SYSTEM_CONFIRMATION``
     - Replace, keep or new tab (no keep for a quantum circuit: the editor shows
       one per tab); or confirm a destructive modify
     - ``handle_pending_system_confirmation``
   * - ``SMART_GEN``
     - Run the Spec-Driven Agent? (exact phrases confirm; the classifier may
       only cancel, and a yes it reads in other words is asked again with the
       run kept, or gets a new card when it adds a requirement; a new request, except the mismatch card's rebuild or an
       off-topic aside, and an expired run close it)
     - ``handle_pending_smart_gen_confirmation``
   * - ``GENERATOR``
     - Continue with the paused generator? (exact yes/ok/generate/no only,
       because the classifier has stamped a bare "ok" as ``decline_intent``.) A
       new request routed outside generation closes it, and an open generator
       menu or settings question too (a question or an off-topic aside leaves
       those two open)
     - ``handle_pending_plan_generation_confirmation``

The editor's own ``[auto-fix]`` message is nobody's answer: no handler sees it,
and ``pending_dialogs.set_aside`` hides every open dialog while the repair runs
and restores it afterwards. A repair that would need a question of its own then
changes nothing.

A handler returns ``True`` when it consumed the message and ``False`` when the
message is not its answer, after either leaving its dialog open or abandoning
it; the next open dialog is then tried. The classifier is shown the same first
open dialog (``_pending_flow_context``). Answers no handler consumes — the
generator menu, generator settings, a non-exact reply to a Spec-Driven or
plan-pause question — reach ``handle_generation_request`` through routing: the
pending gate in ``json_intent_matches`` keeps them out of intent routing,
``should_route_to_generation`` sends them to the generation state, and
``decline_body`` hands a decline to it while a generator dialog is open.

A message from another editor conversation (a payload ``sessionId`` other than
the last turn's: a project switch, a new chat, or the editor restarting the
conversation after another tab changed it) closes every open dialog
(``follow_conversation``) and drops the last suggested prompts. A Spec-Driven
card closed this way gives back the request it replaced, as a cancel does.

Cancelling a replace/keep or destructive-modify question also drops the rest of
its plan: the queued steps, and the paused generator when it needs one of the
diagrams that are not made.

A plan's model operations on independent diagram types run in parallel, but
open at most one replace/keep, GUI-choice or destructive-modify question
(``pending_dialogs.one_per_plan``): an operation whose question would come
second stops before asking and is queued in the open dialog's
``remaining_operations``, so it asks once that dialog is answered. A queued
destructive modify keeps the change it already computed, so asking later makes
no second LLM call. If the operation that claimed the dialog fails before
opening it, the queued operations run in plan order right away and the first
of them that has a question asks it.
