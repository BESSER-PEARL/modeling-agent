Architecture
============

This document describes the internal architecture of the Modeling Agent. For the
full reference including all schemas, see :doc:`schema`.

System Overview
---------------

The BESSER Modeling Agent is a WebSocket-based conversational AI system built on
the `BESSER Agentic Framework <https://besser-agentic-framework.readthedocs.io/latest/>`_. It
serves the `BESSER Web Modeling Editor <https://editor.besser-pearl.org>`_ (a
React/TypeScript SPA). Calls on the shared server key go to OpenAI, with the
model chosen per call site from the tier table in ``src/llm/model_config.py``;
a user who supplies their own key is served by OpenAI, Anthropic, Mistral,
Nebius or a gateway of the deployment's model catalog instead (``src/llm/byok.py``).
The agent does not run code generators itself: it replies with a
``trigger_generator`` or ``trigger_smart_generator`` action, and the editor runs
the `BESSER generators <https://besser.readthedocs.io/en/latest/generators.html>`_
or the Spec-Driven Agent on the BESSER backend and reports the outcome back as a
``frontend_event``.

.. figure:: _static/architecture.svg
   :alt: Architecture of the BESSER Modeling Agent. The Web Modeling Editor sends a v2
         envelope over the WebSocket to the patched BAF WebSocket platform, which raises
         an event in the BAF agent. A priority-0 transition hook parses the envelope into
         an AssistantRequest (protocol.adapters) and makes one structured-output call to
         the unified classifier (routing.unified_classifier). Its verdict picks one of the
         11 BAF states. Every state body first runs a preamble that replays dropped
         replies, resumes open dialogs (app.confirmation, common.pending_dialogs), hands
         attachments to file ingestion and records the turn in conversation memory. Create
         and modify go to the request planner (orchestrator), the execution engine and the
         diagram handlers (registry, per-type handlers, layout engine); generation goes to
         codegen, which emits trigger actions for the editor; help, describe, trace and UML
         questions are answered by streamed LLM replies or the BAF RAG over the UML
         specification. All replies pass through conversation.session_helpers back to the
         platform. LLM calls go through the llm layer to OpenAI on the server key or to the
         user's own provider. A strip at the bottom lists the import layers that
         lint-imports enforces.
   :width: 100%
   :target: _static/architecture.svg

   The modeling agent, from an editor message to the reply. Click the figure to
   open it at full size.

**How to read it.** Follow the arrows from the editor at the top left: the
platform turns the frame into a BAF event, the classifier makes the turn's one
routing call, its verdict picks a state, and the state's work (below the
"request + verdict" bus) produces the payload that the reply choke point sends
back. Colours mark layers; dashed boxes are systems outside this repository. The
``LLM`` badge marks a box that calls a model through ``llm.provider``; the BAF
agent also calls OpenAI directly for the UML RAG answer, its embeddings and
speech-to-text. The strip at the bottom is the package order that
``lint-imports`` enforces (contracts in ``pyproject.toml``): a package imports
only the packages to its right.

Technology Stack
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Technology
     - Notes
   * - Agent Framework
     - ``besser-agentic-framework == 4.5.3``
     - State machine, WebSocket platform.
       One file is vendored over the pip install — see
       ``patches/websocket_platform.py``.
   * - Routing LLM
     - ``MODEL_CLASSIFIER`` (default ``gpt-6-luna``)
     - One structured-output call per message (the unified classifier)
   * - Generation LLMs
     - ``MODEL_GENERATION_LARGE`` / ``_GUI`` / ``_SMALL``, ``MODEL_REASONING``
     - Structured diagram output; gpt-5 / o-series use ``reasoning_effort``
       instead of ``temperature``
   * - Vision LLM
     - ``MODEL_VISION`` (default ``gpt-4o``)
     - Image / PDF → diagram conversion
   * - RAG
     - LangChain + ChromaDB
     - Vector store over UML 2.5.1 specification
   * - Speech-to-text
     - OpenAI ``whisper-1``
     - Voice messages; language auto-detected unless pinned
   * - Transport
     - WebSocket
     - Port 8765 (configurable)
   * - Runtime
     - Python 3.11
     - ``python:3.11-slim`` base image

Architectural Layers
--------------------

The system is organized into these layers, processed in order for each request:

1. **Protocol Layer** (``src/protocol/``): Parses raw WebSocket messages into
   canonical ``AssistantRequest`` objects.

2. **Classification Layer** (``src/routing/unified_classifier.py``): One
   structured-output LLM call per message, cached, returning the state-level
   intent plus every sub-routing field downstream code needs. See
   :doc:`intent_recognition`.

3. **State Machine** (``modeling_agent.py`` + ``src/app/state_bodies.py``): Routes
   requests to the appropriate handler based on that classification.

4. **Orchestration Layer** (``src/orchestrator/``): Plans multi-step operations
   and resolves target diagram types.

5. **Execution Engine** (``src/execution/``): Dispatches operations to diagram
   handlers and manages confirmation flows.

6. **Diagram Handler System** (``src/diagram_handlers/``): Ten specialized
   handlers that generate diagram JSON via LLM calls. See :doc:`diagram_handlers`.

7. **Utility Layer** (``src/utilities/``): Model resolution, context building,
   metadata extraction, and layout helpers.

8. **LLM Abstraction** (``src/llm/``): ``llm.provider.LLMProvider`` is the
   only code that calls the model SDKs: free text and JSON (``complete()``),
   structured outputs (``parse()``), streaming (``stream()``) and the
   file-conversion vision call (``vision()``), each with BYOK routing, retry,
   token tracking and the per-model sampling rules. Handlers and helpers get
   the shared ``LLMOpenAI`` instance injected and call it through the provider.

9. **BYOK Routing** (``src/llm/byok.py``): Per-request routing of generation,
   structured-output, classification and conversational calls through a
   user-supplied API key, driven by a context var set at the WebSocket
   request boundary.

10. **Conversation Memory** (``src/memory/``): Per-session conversation
    history with a rolling LLM summary of everything older than the verbatim
    window.

11. **Schemas** (``src/schemas/``): Pydantic models for each diagram type,
    used by the structured-output pass of diagram handlers.

12. **Token Tracking** (``src/llm/tracking/``): Process-wide token usage and
    estimated cost, logged periodically at INFO — see
    :ref:`cost-and-model-routing`.

13. **Suggestion Engine** (``src/conversation/suggestions.py``): Contextual next-step
    action suggestions returned to the frontend after each operation.

Every module lives in a top-level package under ``src/``, and each package is
one import layer: ``app`` → ``ingestion`` → ``execution`` → ``codegen`` /
``orchestrator`` → ``conversation`` → ``routing`` → ``memory`` /
``diagram_handlers`` → ``prompts`` → ``llm`` → ``utilities`` → ``protocol`` →
``common`` / ``schemas``. A package imports only the ones below it (packages on one level do
not import each other); ``lint-imports`` enforces this from the contracts in
``pyproject.toml``. The one exception is a known cycle: a confirmed generation
in ``codegen.generation_handler`` re-runs the planned operations in
``execution``.

Prompts
-------

The text sent to the model lives in ``src/prompts/``, one module per diagram
type or state: ``classifier`` (the routing rulebook), ``class_diagram``,
``object_diagram``, ``state_machine``, ``agent_diagram``, ``bpmn``, ``gui``,
``quantum_circuit``, ``user_profile``, ``component_diagram``,
``deployment_diagram``, ``fragments`` (rules several handlers share),
``modeling_help``, ``describe_model``, ``fallback``,
``uml_rag``, ``file_conversion`` (file-upload schemas and conversion prompts),
``reply_language``, ``spec_driven``, ``model_operations`` and
``conversation_memory``. A prompt that never changes is a constant
(``bpmn.MODIFY_SYSTEM_PROMPT_BPMN``); one built from the request is a function
of exactly those values (``bpmn.reasoning_prompt(user_request)``). Call sites
import the module and look the prompt up by name
(``from prompts import bpmn as bpmn_prompts``).

To change wording, edit the prompt module, never a call site. System prompts
are composed once at import time and must stay byte-identical across calls
(see :ref:`static-prefix-first`); ``tests/test_prompt_snapshots.py`` pins a
hash of every prompt, so update the hash in the same change. The package sits
above ``schemas`` because some prompts embed schema vocabulary (component
stereotypes, agent reply types).

Entry Point
-----------

``modeling_agent.py`` performs the following startup sequence:

1. Creates the BESSER ``Agent`` object and the WebSocket platform (``use_ui=False``)
2. Calls the ``init_*`` functions from ``agent_setup`` — ``init_llm``,
   ``init_stt``, ``init_rag``, ``init_diagram_factory``
3. Populates ``agent_context`` module-level globals
4. Defines the 11 states (no state has a BAF intent, so BAF trains no classifier)
5. Calls ``state_bodies.register_all()`` to wire state bodies and transitions
6. Starts the session reaper thread
7. Calls ``agent.run()``

It imports the agent's packages by top-level name (``from conversation import
agent_context``, ``from app.state_bodies import register_all``). They resolve because the agent is
installed with ``pip install -e .``: ``pyproject.toml`` makes ``src/`` the
import root, locally, in CI and in the Docker image.

Shared Runtime Context
----------------------

``src/conversation/agent_context.py`` stores module-level globals populated at startup:

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Variable
     - Type
     - Description
   * - ``gpt``
     - ``LLMOpenAI``
     - Structured / JSON call path. Defaults to the ``MODEL_CLASSIFIER``
       tier, temp=0.2; generation-quality call sites override the model
       per call via the ``model=`` plumbing.
   * - ``gpt_text``
     - ``LLMOpenAI``
     - Free-text mode, ``MODEL_CLASSIFIER`` tier, temp=0.4. Registered
       under the key ``<model>-text`` because BAF keys LLMs by name.
   * - ``gpt_predict_json``
     - ``Callable``
     - ``LLMProvider(gpt).complete(..., json_mode=True)``, with an
       optional per-call model override
   * - ``uml_rag``
     - ``RAG | None``
     - ChromaDB-backed RAG, None if unavailable
   * - ``diagram_factory``
     - ``DiagramHandlerFactory``
     - Factory for all 8 diagram handlers
   * - ``openai_api_key``
     - ``str``
     - Server API key from config.yaml

All modules import these at call-time (not import-time) to ensure they are
populated when user messages arrive.

State Machine and Intent Classification
----------------------------------------

The agent uses 10 states with corresponding intents. The authoritative
classification comes from ``src/routing/unified_classifier.py`` — one structured-output
LLM call per message, cached, read by the ``json_intent_matches`` transition
condition, for typed and spoken messages alike. BAF's own intent classifier is
not used. See :doc:`intent_recognition`.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Intent
     - Target State
     - Behavior
   * - ``hello_intent``
     - ``greetings_state``
     - Welcome message, quick patterns
   * - ``create_complete_system_intent``
     - ``create_complete_system_state``
     - Multi-element system design
   * - ``modify_model_intent``
     - ``modify_model_state``
     - Single element creation and editing existing elements
   * - ``modeling_help_intent``
     - ``modeling_help_state``
     - Conceptual Q&A with LLM
   * - ``describe_model_intent``
     - ``describe_model_state``
     - Analyze current project
   * - ``uml_spec_intent``
     - ``uml_rag_state``
     - UML spec lookups via RAG
   * - ``generation_intent``
     - ``generation_state``
     - Code generation routing (deterministic, smart, export, deploy,
       GitHub import)
   * - ``decline_intent``
     - ``decline_state``
     - Acknowledge an opt-out without building anything
   * - ``out_of_scope_intent``
     - ``out_of_scope_state``
     - Redirect a request for a non-software artifact
   * - ``meta_question_intent``
     - ``meta_question_state``
     - Answer "what can you do / why use you" questions
   * - ``traceability_question_intent``
     - ``trace_question_state``
     - Answer history / provenance questions from the editor's trace record

Both modeling states (``create_complete_system``, ``modify_model``) share the
same body function ``_modeling_state_body()`` with different ``default_mode``
parameters.

Execution Engine
----------------

``src/execution/`` is the core dispatch layer (package with ``planning.py`` and
``model_operations.py``; file attachments go through
``src/ingestion/file_handling.py`` first).

**execute_planned_operations():**

1. Calls ``plan_assistant_operations()`` to get operation list
2. Loops over the model operations (``execute_model_operation()``). Every
   plan has one, so its generation step never runs here: a web-app plan asks
   "generate the web app?" once the screens are built, any other plan stashes
   the generator and asks first (the plan pause); the answer reaches
   ``handle_generation_request()``.

3. If an operation returns ``None`` (pending confirmation), saves remaining ops

**execute_model_operation()** — the most complex function:

1. Resolve diagram type (the operation's, else ``default_diagram_type()``)
2. Resolve operation mode (``complete_system`` / ``modify_model`` — a
   ``modify_model`` op on a flow-style diagram that does not exist yet is
   promoted to ``complete_system``)
3. Existing-model guard (complete_system only)
4. GUI generation-mode choice (GUINoCodeDiagram only)
5. Handler lookup via ``diagram_factory``
6. Build modeling prompt (request + workspace context)
7. Dispatch to handler method
8. Inject metadata (diagramType, diagramId, replaceExisting)
9. Send reply payload to frontend
10. Run quality review

Confirmation Flows
~~~~~~~~~~~~~~~~~~

Several confirmation flows pause execution and resume on the next user
message. Their state lives in one session variable (``common.pending_dialogs``);
``resume_pending()`` in ``_common_preamble()`` hands the next message to the
open dialogs in a fixed precedence (GUI choice, replace/keep or destructive
confirmation, Spec-Driven confirmation, generator), and a generator menu or
settings answer reaches the generation state body through routing.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Flow
     - Question asked
   * - Complete-system confirmation (``src/app/confirmation.py``)
     - A model already exists — replace it, keep it, or use a new tab?
   * - GUI generation-mode choice (``src/app/confirmation.py``)
     - "Basic CRUD pages" (one page per class, no LLM) or
       "Experimental AI design"?
   * - Spec-Driven Agent confirmation (``src/codegen/generation_handler.py``)
     - Confirm before handing off to the LLM-authored Spec-Driven Agent
   * - Plan-generation pause (``src/codegen/generation_handler.py``)
     - A mixed modeling + generation plan pauses after the modeling step and
       waits for an explicit "generate" before running the generator
   * - Destructive-modification confirmation (``src/execution/model_operations.py``)
     - A ``modify_model`` plan that would delete most or all of the existing
       diagram asks before applying
   * - Domain-mismatch confirmation
     - The smart request describes a different domain than the existing class
       diagram — confirm before rewriting

Whether the classifier treats the next message as an **answer** to a pending
question or as an unrelated **new request** is itself part of the
classification (``pending_flow_action``), so an off-topic instruction can
never be swallowed by a half-finished flow.

Progress Events
~~~~~~~~~~~~~~~

For multi-step plans (2+ operations), progress events are sent to the frontend
via ``reply_progress()`` so that the user sees real-time step indicators (e.g.,
"Step 1 of 3: Creating class diagram...").

Request Planner
----------------

``src/orchestrator/request_planner.py`` turns the classifier's verdict into
an ordered list of operations, with no regex and no LLM call. The verdict
names the diagrams (``target_diagram_type``, ``also_diagram_types``) and the
generator to run afterwards (``then_generate``). The planner adds only what
follows from facts: a default diagram when none is named, prerequisite
diagrams the workspace lacks, the class diagram first, and the web-app route
(class diagram, then GUI, then ``web_app``). See :doc:`orchestration`.

Two-Pass Generation
-------------------

Diagram handlers use a two-pass strategy for complex requests
(``predict_two_pass_structured``): a reasoning pass (free-text LLM call on the
``MODEL_REASONING`` tier to plan the design) followed by a structured pass
(OpenAI Structured Outputs with Pydantic schema validation on a generation
tier).

For simple requests the reasoning pass is skipped entirely, saving one full
LLM round-trip. "Simple" is judged by the length of the **raw** user message
(``_TWO_PASS_MIN_LENGTH = 250`` characters) rather than the enriched prompt —
otherwise conversation history and the workspace-context block would push a
trivial request onto the expensive path.

Session Identity
-----------------

Conversation memory is keyed on ``memory_session_key()``
(``src/memory/__init__.py``), which prefers the v2 payload's ``sessionId``
(``AssistantRequest.session_id``) because it survives WebSocket reconnects,
namespaced by the BAF session it arrives on (the stable ``?user_id=``), so a
``sessionId`` sent on another user's socket reaches a different conversation.
It falls back to the BAF session id only when no parsed request is available
— the BAF id changes on every reconnect without a stable user query param,
which would silently drop all conversation context.

A memory lives as long as its conversation is in use: the reaper drops it after
an hour with no new message and no keep-alive heartbeat from the tab that holds
it (``touch_memory``; the heartbeat's ``user_id`` is the tab's ``sessionId``).
If the server lost it anyway (a restart, a tab left closed for over an hour),
the client's ``recentHistory`` on its first message after a reconnect rebuilds
it (:doc:`websocket_protocol`).

The frontend keeps that continuity by appending a persisted ``?user_id=``
query parameter to the WebSocket URL. Because the two sockets a browser tab
opens (the assistant widget and the workspace drawer) then share one session
key, stock BAF (still in 4.5.3) would evict the live connection when either closed;
``patches/websocket_platform.py`` vendors an ownership-guarded delete plus
reply-route-to-sender to fix this.

Rate Limiting, Retries and Caching
-----------------------------------

**Rate Limiting:** Handled by the provider API directly. HTTP 429, 5xx and
connect timeouts are treated as transient by the retry layer; a read timeout
(the provider took the connection and did not answer) and other 4xx are
permanent and fail fast.

**Shared-client retry** (``src/llm/retry.py``): the shared server
LLM's raw SDK call is patched once, at the client's network-call layer, so
every path through it — BAF ``predict``/``chat`` and every ``LLMProvider``
call on the server key, vision included — inherits the same bounded
backoff. ``MAX_ATTEMPTS = 4`` (1 try + 3 retries), base delay 0.6 s, per-attempt
cap 6 s, ±0.3 s jitter — roughly 5 s of backoff sleep per call, on top of the
failed attempts themselves. The SDK's own retries are disabled on these
clients (``max_retries=0``) so the two do not multiply, and each call waits at
most 300 s for a reply (connect 5 s). BYOK's per-request client is a separate
object this patch never touches; it has the same 300 s bound and 1 SDK retry.

**Handler-level retry** (``base_handler.predict_with_retry``): jittered
exponential backoff over ``1 + max_retries`` attempts (default 1 retry),
then the graceful-degradation chain below. Rate-limit, authentication,
bad-request, model-not-found (404) and timeout errors are not retried here and
skip the degradation chain, so the user sees them. Worst cases are in :ref:`cost-and-model-routing`.

**Parsed-Request Cache:** ``parse_assistant_request()`` caches its result
per-event using ``id(session.event)`` as the key, avoiding redundant JSON
parsing within a single message cycle (it is called 3–5 times per message).

**Classification Cache:** ``get_or_classify()`` caches the unified
classification on the same event-id key, so one incoming message costs exactly
one classification call regardless of how many transition conditions ask.

Graceful Degradation
--------------------

Every modeling operation follows a 4-level degradation chain:

1. Primary LLM call (with retry)
2. JSON repair via LLM
3. Type-specific fallback generator
4. Error response with ``retryable: true``

No exceptions propagate to the caller, except provider rate-limit,
authentication, bad-request, model-not-found (404) and repeated-truncation
errors: those reach ``execution/model_operations.py``, which replies with an
``agent_error`` (``rate_limit`` on the shared key offers adding an own API key;
a 404 is ``model_unavailable``, not retryable).

Design Patterns
---------------

**Module-Level Globals:** All LLM handles and the diagram factory are stored in
``agent_context.py`` to avoid circular imports.

**Protocol Decoupling:** ``AssistantRequest`` separates protocol parsing from
execution. Downstream code works only with typed Python objects.

**Handler Extensibility:** Adding a new diagram type requires implementing the
4 abstract methods of ``BaseDiagramHandler`` and registering the class in
``HANDLER_CLASSES``. Layout, retry, structured output, and two-pass generation
are inherited. See :doc:`diagram_handlers` for the full checklist.

**Per-Request BYOK Isolation:** A user's own API key never touches the shared
LLM objects. It lives in a ``contextvars.ContextVar`` set and reset at the
WebSocket request boundary, so concurrent sessions can never cross keys.

**Deterministic Layout:** LLMs never emit positions. The layout engine runs
after every generation, ensuring collision-free visual presentation.
