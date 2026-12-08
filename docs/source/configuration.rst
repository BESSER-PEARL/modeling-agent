Configuration
=============

The Modeling Agent reads two kinds of configuration:

- ``config.yaml`` at the repository root — the BESSER Agentic Framework
  (BAF) settings: NLP, the WebSocket platform, and the server OpenAI key.
  Copy ``config_example.yaml`` to ``config.yaml`` and edit the values.
- **Environment variables** — everything the agent itself added on top:
  the per-call-site model routing table, the backend URL, and a handful of
  behavioral switches. Each one is declared once on ``AgentSettings`` in
  ``src/common/settings.py``; read the environment only through it.

.. contents:: On this page
   :local:
   :depth: 2

config.yaml Reference
---------------------

The configuration file uses YAML format. Below is the full structure with
all supported keys.

.. code-block:: yaml

   agent:
     check_transitions_delay: 5

   nlp:
     language: en
     openai:
       api_key: your-api-key

   platforms:
     websocket:
       host: localhost
       port: 8765
       # CORS: browser origins allowed to open a WebSocket to this agent.
       origins:
         - "https://editor.besser-pearl.org"
         - "http://localhost:3000"
         - "http://localhost:5173"
         - "http://localhost:8080"

Agent
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Key
     - Default
     - Description
   * - ``agent.check_transitions_delay``
     - ``5``
     - Delay (seconds) before checking state transitions

WebSocket Platform
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Key
     - Default
     - Description
   * - ``platforms.websocket.host``
     - ``localhost``
     - Bind address for the WebSocket server (``0.0.0.0`` in Docker)
   * - ``platforms.websocket.port``
     - ``8765``
     - Port for the WebSocket server
   * - ``platforms.websocket.origins``
     - production hosts + localhost
     - CORS whitelist of browser origins. BAF passes this to
       ``websockets.serve(origins=...)``. When the key is **absent**, any
       origin is accepted. The Docker entrypoint writes it, so containers
       are restricted by default; override the two production entries with
       ``BESSER_AGENT_WS_ORIGIN`` and ``BESSER_AGENT_WS_ORIGIN_ALT``.

NLP / LLM
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Key
     - Default
     - Description
   * - ``nlp.language``
     - ``en``
     - Language code for NLP processing
   * - ``nlp.openai.api_key``
     - (required)
     - The **server** OpenAI key. A user's own key (BYOK) is routed
       separately per request — see below.


.. _model-routing:

Model Routing
-------------

**Location:** ``src/llm/model_config.py``

Every LLM call in the agent belongs to a *tier*, and each tier is
independently env-overridable so a deployment (e.g. a gateway exposing
different model names) can re-point one tier without a code change. The
variable name is the tier name prefixed with ``BESSER_AGENT_MODEL_``.

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Constant
     - Default
     - Used by
   * - ``MODEL_CLASSIFIER``
     - ``gpt-6-luna``
     - The unified classifier, JSON repair /
       self-correction / name-extraction recovery, the memory summarizer,
       UML RAG, help and fallback streaming, and ``gpt_predict_json``.
       Also the default model of the shared ``gpt`` / ``gpt_text``
       instances, which is what BPMN and User Profile complete-system
       generation run on (those handlers pass no model override).
   * - ``MODEL_GENERATION_LARGE``
     - ``gpt-5-mini``
     - Complete-system generation for class, state machine, object, agent
       and quantum circuit diagrams, where output quality *is* the product
   * - ``MODEL_GENERATION_GUI``
     - ``gpt-6-sol``
     - GUI complete-system generation. Its own knob because design quality
       tracks the model's taste far more than diagram generation does.
   * - ``MODEL_GENERATION_SMALL``
     - ``gpt-6-luna``
     - Single-element and modification structured calls,
       ``describe_model`` streaming, and the file-conversion text path
   * - ``MODEL_REASONING``
     - ``gpt-5-mini``
     - The free-text design-reasoning pass of two-pass generation
   * - ``MODEL_VISION``
     - ``gpt-4o``
     - File-conversion vision calls (image / PDF → diagram)
   * - ``MODEL_EMBEDDINGS``
     - ``text-embedding-3-small``
     - RAG embeddings. Pinned explicitly so a silent library default bump
       can never invalidate the persisted vector store.

Example: point the classifier tier at a different model without touching
code::

   BESSER_AGENT_MODEL_CLASSIFIER=gpt-4o
   BESSER_AGENT_MODEL_GENERATION_LARGE=gpt-5.6-sol

Temperature vs. reasoning_effort
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The gpt-5 and gpt-6 families and the o-series reject an explicit
``temperature`` other than the default — the API returns HTTP 400. Call
sites must therefore omit the parameter for those models and pass
``reasoning_effort`` instead. They also take only ``max_completion_tokens``
(``max_tokens`` is a 400). Claude generation 5 and later (Opus 5.5,
Opus 5, Sonnet 5, Fable 5 / 5.1), Opus 4.7 / 4.8 and Mythos reject
``temperature`` / ``top_p`` / ``top_k`` as well; a user's Anthropic key sends
them an ``output_config.effort`` instead. A user's Anthropic key sends no
sampling parameters to any Claude model: the ``anthropic`` SDK removed them
in 1.0, and API version 2026-10-21 rejects them on every model.
``model_config`` holds the rule:

.. code-block:: python

   supports_custom_temperature(model) -> bool
       # False for gpt-5 and later (gpt-6, ...), o1 / o3 / o4, and the
       # Claude models listed above

   reasoning_effort_for(model) -> str | None
       # None for models that accept a temperature (they reject the param);
       # otherwise MODEL_REASONING_EFFORT

   sampling_params(model, temperature) -> dict
       # {"temperature": t}, {"reasoning_effort": e} or {}

``llm/provider.py`` applies it to every shared-client call (the BYOK client in
``llm/byok.py`` applies it per provider), and ``app/agent_setup.py`` to the
BAF constructor parameters. Call sites never pass either parameter themselves.

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Variable
     - Default
     - Description
   * - ``BESSER_AGENT_MODEL_REASONING_EFFORT``
     - ``low``
     - ``reasoning_effort`` passed for gpt-5 / gpt-6 / o-series calls. ``low``
       keeps hidden reasoning small — structured diagram specs do not need
       deep chain-of-thought, and it is a level every such model
       accepts (``minimal`` is rejected by gpt-5.5 and gpt-6, ``none`` by
       gpt-6-astra).


Environment Variables
---------------------

**Location:** ``src/common/settings.py`` (``AgentSettings``). Variables
marked *at import* are read once when their module loads; the others at each
use.

.. list-table::
   :header-rows: 1
   :widths: 38 14 48

   * - Variable
     - Default
     - Description
   * - ``OPENAI_API_KEY``
     - —
     - Server OpenAI key. The Docker entrypoint writes it into the
       generated ``config.yaml`` as ``nlp.openai.api_key``.
   * - ``BESSER_AGENT_WS_ORIGIN`` / ``BESSER_AGENT_WS_ORIGIN_ALT``
     - ``https://editor.besser-pearl.org`` /
       ``https://experimental.besser-pearl.org``
     - The two host entries of ``platforms.websocket.origins`` in the
       container's ``config.yaml``; blank means the default.
   * - ``OPENAI_BASE_URL``
     - unset
     - Endpoint of the shared OpenAI client (read by the SDK). The agent
       reads it to price calls on that route (see
       :ref:`cost-and-model-routing`).
   * - ``BESSER_AGENT_MODEL_*``
     - see above
     - Per-tier model overrides (at import; blank means the default)
   * - ``BESSER_BACKEND_URL``
     - ``http://localhost:3001``
     - Base URL of the BESSER backend, used by the opt-in study telemetry
       collector (``src/conversation/telemetry.py``).
   * - ``BESSER_DESKTOP_LLM_KEY`` / ``BESSER_DESKTOP_LLM_PROVIDER``
     - unset
     - Desktop app only: the user's LLM key and its provider (``openai`` when
       blank, or another BYOK provider). Read once at startup by
       ``app/desktop_key.py``, which removes both from the environment (no child
       process inherits them): an OpenAI key becomes the server key
       (``nlp.openai.api_key``, never written to ``config.yaml``), any other
       provider's the default key of every request that brings none (a key typed
       in the assistant's dialog still wins). Never logged.
   * - ``BESSER_LOCAL_TOKEN``
     - unset (no check)
     - The desktop app's per-launch local-service token (``common/local_token.py``).
       When set and non-empty, the WebSocket handshake must carry
       ``?token=<token>`` (else HTTP ``401`` before the upgrade), ``GET /health``
       needs it as ``?token=`` or the ``X-BESSER-Local-Token`` header, and every
       call to the backend sends that header. Compared in constant time, never
       logged, never passed to an assistant-engine CLI. Never set it on the
       hosted deployment (the editor sends no token there).
   * - ``BESSER_AGENT_ALLOW_CUSTOM_BASE_URL``
     - unset (off)
     - Whether a BYOK request may specify its own API base URL. Set to
       ``"false"`` on the hosted deployment. Set to ``1`` for a local run that
       uses Ollama or another OpenAI-compatible endpoint (it arrives as
       ``provider=openai`` plus ``user_api_base``); when off, such a request
       silently falls back to the shared server LLM. A gateway from the model
       catalog does not need it.
   * - ``BESSER_MODEL_CATALOG``
     - unset
     - Path to the deployment's model catalog, the JSON file the BESSER
       backend reads too (mount the same file into both; format in BESSER's
       ``docs/source/spec_driven_agent/models.rst``). The agent takes from it
       the endpoint of each gateway provider, so a key sent as
       ``user_api_provider=pia`` runs against the gateway without the browser
       knowing its host, and the rates a model bills on a gateway or a vendor
       API (see :ref:`cost-and-model-routing`). Read once at startup; a
       malformed file stops the agent. The agent names no model when it hands
       a request to the Spec-Driven Agent (``trigger_smart_generator``), so
       without a pick in the editor the run uses the catalog's default for the
       provider.
   * - ``BESSER_AGENT_COMPACT_SPEC``
     - ``1`` (on)
     - Use the compact class-diagram spec schema for generation (at
       import); only ``0`` turns it off.
   * - ``BESSER_AGENT_COST_LOG_INTERVAL``
     - ``600``
     - Seconds between the INFO log lines with the token and cost totals
       (see :ref:`cost-and-model-routing`). ``0`` turns them off. At
       import; a value that is not a number stops the agent.
   * - ``LOG_PROMPTS``
     - unset (off)
     - Log full LLM prompts (``1``, ``true`` or ``yes``; at import). Leave
       off outside local debugging.
   * - ``BESSER_AGENT_CHAT_CAP_WINDOW_SECONDS``
     - ``3600``
     - The rolling window of the chat caps below (see :ref:`chat-caps`).
   * - ``BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION`` /
       ``BESSER_AGENT_CHAT_CAP_USD_PER_CONNECTION``
     - ``1200`` / ``10``
     - Server-key LLM calls and estimated USD one connection may spend per
       window.
   * - ``BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS`` /
       ``BESSER_AGENT_CHAT_CAP_USD_PER_ADDRESS``
     - ``6000`` / ``60``
     - The same for all connections from one client address; applied only
       when ``BESSER_TRUSTED_PROXIES`` is set.
   * - ``BESSER_TRUSTED_PROXIES``
     - unset
     - Comma-separated IPs or CIDRs of the proxies in front of the agent,
       whose ``X-Forwarded-For`` names the client (repeated headers read as
       one list). One entry that is not an
       address trusts none, with a warning.
   * - ``ANONYMIZED_TELEMETRY`` / ``CHROMA_TELEMETRY_ENABLED``
     - ``False``
     - Set defensively at startup by ``modeling_agent.py`` to disable
       Chroma telemetry.


.. _chat-caps:

Chat caps on the server key
---------------------------

**Location:** ``src/llm/tracking/usage_caps.py``, checked in
``patches/websocket_platform.py`` and at the start of each turn in
``src/app/state_bodies.py``.

The chat runs on the server's key unless the user armed their own. Before a
``user_message`` starts a turn, and before a ``user_voice`` message is
transcribed, the platform checks the sender's accounts. Past a cap the sender
gets an ``agent_error`` with ``errorCode: "usage_cap"`` and
``retryAfterSeconds`` (see :doc:`websocket_protocol`), and no turn runs, so no
model is called. A ``replay_last_response`` is always admitted: it calls no
model.

- **Accounts.** The connection is the platform's session key, the editor's
  stable ``?user_id=``, so the count holds across reconnects. The client
  chooses that id (``?user_id=``, a header, else the socket's own id), so a
  client that changes it gets a new count: the per-connection cap, the only
  one on by default, limits an honest editor and is not abuse protection. The
  per-address cap is, once ``BESSER_TRUSTED_PROXIES`` turns it on. The address is
  the socket's peer, or, when the peer is in ``BESSER_TRUSTED_PROXIES``, the
  rightmost ``X-Forwarded-For`` hop that is not a trusted proxy; IPv6 counts
  by /64, and a header from any other peer is ignored. Without trusted proxies
  the per-address cap is off: behind the deployment's nginx every user shares
  its address. Set ``BESSER_TRUSTED_PROXIES`` together with the
  ``X-Forwarded-For`` line in :doc:`deployment`.
- **What counts.** Every LLM call the token tracker records on the server key
  during the turn, at the tracker's estimated price (see
  :ref:`cost-and-model-routing`). Calls on the user's own key do not count;
  server-key calls inside a BYOK turn (the RAG answer, an image the user's
  provider cannot read) do. Whisper and the RAG query embedding record no
  usage, so they do not count.
- **A turn on the user's own key** is never refused, even when the accounts
  are past a cap (a refused user who adds a key is served on the next
  message). Past a cap, its server-key calls are not made: the UML answer
  comes from the user's key without the knowledge base, and an image the
  user's provider cannot read fails with a "try again later" reply.
- **When.** When a message arrives, and again when its turn starts (before
  its classification and before its state body): BAF queues turns on the
  session's thread, so messages sent while earlier turns wait or run arrive
  before those turns charge anything. A turn whose body has started finishes
  even if it ends above a cap; the next one is refused.
- **Defaults.** One message a minute for an hour, each a large
  multi-diagram turn of 10 calls with a GUI generation every fifth turn,
  is about 612 calls and $2.30; the per-connection defaults are twice and
  four times that. ``0`` turns one cap off; a value that is not a number of
  at least 0 reads as the default. The counts live in the process's memory: a
  restart clears them, and two agent processes count separately.

Bring Your Own Key (BYOK)
--------------------------

**Location:** ``src/llm/byok.py``, plus the request boundary in
``patches/websocket_platform.py``.

A user can paste their own API key in the frontend. It arrives through
``user_set_variable`` (``user_api_key``, ``user_api_provider``,
``user_api_model``, ``user_api_base``), stays with the socket that sent it, and
is *never* written to the BAF session, ``config.yaml`` or the shared LLM objects.

Routing is driven by a ``contextvars.ContextVar`` (``current_byok``). The
WebSocket request boundary sets it just before ``agent.receive_event`` and
resets it after. Because ``loop.call_soon_threadsafe`` copies the calling
thread's context, the value propagates into that session's event-loop
thread for that turn only — so two concurrent users can never cross keys,
and the shared server LLM is never mutated.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Property
     - Value
   * - Supported providers
     - ``openai``, ``anthropic``, ``mistral``, ``nebius`` (Mistral and Nebius
       speak the OpenAI Chat Completions protocol at
       ``https://api.mistral.ai/v1`` and
       ``https://api.tokenfactory.nebius.com/v1/``)
   * - Routed call shapes
     - Every ``llm.provider.LLMProvider`` call: free text and JSON
       (generation, ``gpt_predict_json``), structured output
       (``base_handler.predict_structured`` and the intent classifier;
       ``.parse()`` on a user's OpenAI key, JSON mode + schema validation for
       the other providers), streaming replies (streamed on OpenAI-compatible
       keys, one chunk on Anthropic), the memory
       summarizer, the no-RAG UML answer, image/PDF vision and a GUI mockup
       (see the ``vision`` column below)
   * - Images on a key that cannot read them
     - Nebius, a catalog gateway and a custom endpoint have no known
       image-capable model, so image/PDF conversion and a GUI mockup run on
       the server key (logged as a WARNING). A provider that rejects the image
       input (an HTTP 400 whose error names the image) gets a "can't read this
       image" reply; any other 400 (context length, a bad parameter) gets the
       generic conversion error. The provider's reason is logged either way.
   * - Not routed
     - The local BAF fallback classifier (no LLM), BAF's own RAG and
       intent-classifier calls, RAG embeddings and speech-to-text
   * - Per-request timeout
     - 300 s with one SDK retry (without it the SDKs default to several
       minutes, letting one hung call stall a whole turn; 120 s cut long-spec
       reasoning passes short)
   * - Error handling
     - Provider call errors (auth, rate limit) propagate so the existing
       ``errors.classify_error`` taxonomy can surface them. Only
       configuration problems (unknown provider, missing SDK) raise
       ``BYOKError``.

Because BYOK bypasses any gateway, the agent's per-call tiers are collapsed
into two and mapped to each provider's equivalent (``_PROVIDER_TIER_MODELS``
in ``src/llm/byok.py``). A model the user explicitly chose is used for every call;
only without one does ``small`` use the provider's cheap sibling, so small
edits, routing and repair calls stay inexpensive on the user's key. The
mapping and its cost effect are in :ref:`cost-and-model-routing`.


.. _assistant-engines:

Assistant Engines: the User's Installed AI CLI
----------------------------------------------

**Location:** ``src/llm/cli_engine.py`` (calls), ``src/llm/cli_output.py``
(output parsing).

For a single local user (the BESSER desktop app), the agent can answer
through an AI command-line tool the user installed and signed in to
themselves, instead of an API key: Claude Code (``claude -p``) or Codex
(``codex exec``). The agent never handles credentials: it starts the CLI as a
subprocess with the user's own environment (``HOME``, ``CLAUDE_CONFIG_DIR``,
``CODEX_HOME`` untouched), and the CLI authenticates however the user set it
up. Nothing in the agent reads, copies or parses a credential file or signs
anyone in. **Never configure an engine on a shared server**: every user's
request would run on the operator's own CLI account.

``LLMProvider`` uses the engine for every call that carries no key of its own
(a key typed in the assistant's dialog still wins). Each call is a pure
completion: no saved session, no tools, MCP servers or slash commands
(Claude Code), a read-only sandbox in an empty working directory (Codex). The
prompt goes on stdin, images as Claude content blocks or Codex ``--image``
files, structured output as JSON mode plus local validation (as for the
non-OpenAI BYOK providers; JSON an answer wraps in prose or a code fence is
extracted first). Claude Code's own ``--json-schema`` is not used: it could not
be checked against the real CLI here, and the agent validates locally anyway. Failures become ``EngineNotInstalled`` /
``EngineNotSignedIn`` / ``EngineRateLimited`` / ``EngineTimeout`` /
``EngineFailed`` (``common.errors``). Each call runs in its own process group
(a process tree on Windows): a timeout or the agent's shutdown kills the CLI and
everything it started, and an answer longer than 16 MB stops it (``EngineFailed``).
The CLI's environment is the agent's minus the agent's own secrets
(``BESSER_LOCAL_TOKEN``, ``BESSER_DESKTOP_LLM_KEY``/``_PROVIDER``) and a host Claude
Code session's variables. Claude Code also gets ``CLAUDE_CODE_DISABLE_CLAUDE_MDS=1``
and ``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1``: ``--setting-sources user`` keeps the
user's own auth settings but would also load their ``CLAUDE.md`` files and
auto-memory, which then leaked into the assistant's replies. A model name that is not one (for example one starting
with ``-``, which the CLI would read as an option) is ignored with a warning.
The first three reach the user as an
``agent_error`` that names the command to run (``claude auth login``,
``codex login``) and carries ``engineStatus`` (``not-installed``,
``needs-sign-in``, ``rate-limited``) and ``engine`` for the editor
(:doc:`websocket_protocol`, "agent_error").

The engine answers the assistant only. Code generation (the Spec-Driven
Agent) runs in the BESSER backend, which has its own Claude Code provider
behind the same flag (the desktop app gives the backend the same variables
when Claude Code is chosen; there is no Codex provider there). When the editor
says the next run will use it (``context.generationKey`` with ``tier``
``"local"``), the run confirmation names the engine instead of a key
(:doc:`websocket_protocol`).

.. list-table::
   :header-rows: 1
   :widths: 38 14 48

   * - Variable
     - Default
     - Description
   * - ``BESSER_LLM_PROVIDER``
     - unset
     - ``claude-code`` or ``codex``; anything else keeps the API-key path.
   * - ``BESSER_ENABLE_CLAUDE_CODE_PROVIDER`` / ``BESSER_ENABLE_CODEX_PROVIDER``
     - unset (off)
     - Feature flags: an engine is only used when its flag is ``1``. The
       desktop app sets them from its own build-time flags, which are off in
       release builds until each vendor has approved the integration.
   * - ``BESSER_LLM_MODEL``
     - CLI default
     - Model passed to the CLI (``--model``) for every call: the user's own
       choice, e.g. an alias their CLI accepts.
   * - ``BESSER_LLM_SMALL_MODEL``
     - ``BESSER_LLM_MODEL``
     - Model for the small tier (routing, edits, repairs).
   * - ``BESSER_LLM_CLI_PATH``
     - ``claude`` / ``codex`` on ``PATH``
     - Path of the executable.
   * - ``BESSER_LLM_CLI_TIMEOUT``
     - ``300``
     - Seconds a call may take before the CLI is stopped.
   * - ``BESSER_CLI_ENV_<NAME>``
     - —
     - Passed to the CLI as ``<NAME>`` and to nothing else (the desktop app
       forwards the user's own ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` this
       way, so the agent itself never sees them).


.. _cost-and-model-routing:

Cost and Model Routing
----------------------

What a message costs is decided by which call sites it reaches and which
tier each one requests. This section is the reference for keeping that cost
down without losing output quality.

Calls per turn
~~~~~~~~~~~~~~

Counts are for the shared server key and a request that succeeds first time.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Turn type
     - LLM calls
   * - Every user message
     - One unified-classifier call (``MODEL_CLASSIFIER``), cached per BAF
       event so no transition condition repeats it. ``frontend_event``
       messages and ``[auto-fix]`` repair requests skip it.
   * - Greeting, help, "what can you do"
     - Canned replies cost nothing more. Free-form help and fallback replies
       stream one more ``MODEL_CLASSIFIER`` call; describing a model streams
       one ``MODEL_GENERATION_SMALL`` call.
   * - Single element or modification
     - One structured call on ``MODEL_GENERATION_SMALL``. JSON repair or
       self-correction adds a ``MODEL_CLASSIFIER`` call only when the output
       fails to parse or validate.
   * - Complete system: class diagram, state machine, GUI
     - One structured call (``MODEL_GENERATION_LARGE``, or
       ``MODEL_GENERATION_GUI`` for a GUI) below the two-pass gate; above it, a
       ``MODEL_REASONING`` pass first, so two calls.
   * - Complete system: object, agent, quantum circuit
     - One structured call on ``MODEL_GENERATION_LARGE``.
   * - Complete system: BPMN
     - Two calls, both on the ``MODEL_CLASSIFIER`` tier (the handler passes no
       model override). The gate is measured on the enriched prompt, so in
       practice it almost always runs both passes.
   * - Complete system: User Profile
     - One structured call on the ``MODEL_CLASSIFIER`` tier.
   * - Multi-step request
     - No extra call: the classifier names the diagrams and the planner adds
       none. One of the rows above per planned operation.
   * - Long conversation
     - One ``MODEL_CLASSIFIER`` summarizer call each time the verbatim window
       fills (16 messages), not every turn.
   * - Reply in a language other than English
     - One ``MODEL_CLASSIFIER`` call per templated reply (the message and its
       quick-action labels together) and per progress text. Results from the
       shared key are cached per call input and language, so a repeated reply
       costs nothing; results from a user's own key are not cached. Error
       replies are not translated, and after a failed call translation pauses
       for 60 seconds.

Tiers
~~~~~

Routing is by call site: each call names the tier it needs (see
:ref:`model routing <model-routing>` above for the overrides). Prices are USD
per million tokens, from the model catalog (``BESSER_MODEL_CATALOG``) when it
prices the model on the endpoint the call goes to (a gateway bills its own
rates), else from the vendor price file (see
:ref:`where prices come from <agent-prices>`).

.. list-table::
   :header-rows: 1
   :widths: 24 18 22 36

   * - Tier
     - Default
     - Input / cached / output
     - Why this tier
   * - ``MODEL_CLASSIFIER``
     - ``gpt-6-luna``
     - 0.10 / 0.01 / 0.50
     - Runs on every message with a small, schema-constrained output, so it
       is the cheapest model that routes reliably.
   * - ``MODEL_GENERATION_LARGE``
     - ``gpt-5-mini``
     - 0.25 / 0.025 / 2.00
     - Complete-system diagrams, where output quality is the product.
   * - ``MODEL_GENERATION_GUI``
     - ``gpt-6-sol``
     - 2.00 / 0.20 / 10.00
     - GUI design quality tracks the model's taste far more than diagram
       generation does.
   * - ``MODEL_GENERATION_SMALL``
     - ``gpt-6-luna``
     - 0.10 / 0.01 / 0.50
     - Single-element and modification calls: latency-sensitive and
       schema-constrained.
   * - ``MODEL_REASONING``
     - ``gpt-5-mini``
     - 0.25 / 0.025 / 2.00
     - The free-text design analysis of two-pass generation.
   * - ``MODEL_VISION``
     - ``gpt-4o``
     - 2.50 / 1.25 / 10.00
     - Image and PDF input for file conversion.
   * - ``MODEL_EMBEDDINGS``
     - ``text-embedding-3-small``
     - 0.02 / — / —
     - RAG vectors; pinned so the persisted store keeps matching.

``gpt-6-sol`` and ``gpt-6-luna`` are not in the price file yet; their cached
rates assume the 10 % that ``gpt-6-astra`` lists.

.. _static-prefix-first:

Static prefix first
~~~~~~~~~~~~~~~~~~~

Both providers bill a repeated prompt prefix at the cached rate (OpenAI
caches automatically from 1024 prompt tokens; Anthropic needs a
``cache_control`` marker and caches from 1024 tokens on Sonnet 5 and from 4096
on Haiku 4.5). A cache hit needs the prefix to be byte-identical, so:

- put the static instructions (system prompt, JSON schema) first and the
  per-message content (history, workspace context, the user's message) last;
- never interpolate a timestamp, id or other per-request value into a system
  prompt.

The unified classifier follows this rule: its ~9k-token system prompt is a
separate system message ahead of the per-message user block. On a user's
Anthropic key, ``LLMProvider.parse`` sends that prompt plus the schema as a
``system`` block with ``cache_control: {"type": "ephemeral"}``; the first
message in a five-minute window writes it at 1.25x the input rate and later
ones read it at 0.1x.

Every prompt lives in ``src/prompts/`` and ``tests/test_prompt_snapshots.py``
pins a hash of each, so a byte that changes by accident fails the suite.

Output caps, reasoning effort and the two-pass gate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Output caps** (``src/common/agent_config.py``): ``LLM_MAX_TOKENS_LARGE`` 8192 for
  complete-system schemas, ``LLM_MAX_TOKENS_SMALL`` 2048 for
  modification schemas, ``LLM_MAX_TOKENS_TEXT`` 4096 for free text, and
  ``GUI_COMPLETE_SYSTEM_MAX_TOKENS`` 16384 for multi-page GUI output. The
  classifier gets 800 tokens on a non-reasoning model and 4000 on a reasoning
  model, whose hidden reasoning draws on the same budget. A structured call
  that hits its cap is retried once with an instruction to be concise; a
  second truncation fails the call instead of falling back to per-element
  generation.
- **Reasoning effort**: ``BESSER_AGENT_MODEL_REASONING_EFFORT`` (``low``) is
  sent as ``reasoning_effort`` to gpt-5 / gpt-6 / o-series models and as
  ``output_config.effort`` to Claude models that take no sampling
  parameters. Hidden reasoning is billed as output, so raising it raises the
  cost of every generation call.
- **Two-pass gate**: the reasoning pass runs only when the raw user message
  is at least ``_TWO_PASS_MIN_LENGTH`` (250) characters. The handler must pass
  ``raw_request`` to ``predict_two_pass_structured``; without it the gate
  measures the enriched prompt (history plus workspace context), which is
  almost always longer, so the extra pass runs on trivial requests too. The
  class diagram and state machine handlers pass it; the BPMN and GUI
  handlers do not.

Retries
~~~~~~~

- **Shared server clients**: ``src/llm/retry.py`` is the only
  transport retry. The SDK's own retries are turned off (``max_retries=0``) so
  they do not nest under it. A 429 or 5xx is tried up to ``MAX_ATTEMPTS`` (4)
  times with 0.6 / 1.2 / 2.4 s backoff (about 5 s of sleep in the worst case,
  on top of the failed attempts' own duration). ``insufficient_quota``,
  ``invalid_api_key`` and other permanent codes fail on the first attempt.
- **Handler retries**: ``predict_with_retry`` and ``predict_structured`` make
  at most one more attempt, never for a rate-limit, authentication or
  bad-request error. A 5xx that outlasts the transport retry can therefore
  cost up to 8 HTTP requests for one logical call; it was 24 when the SDK
  retries were nested in.
- **No fan-out on provider errors**: a rate-limit, authentication,
  bad-request or repeated-truncation error reaches the user (for a rate limit
  on the shared key, the reply offers adding an own API key). It does not
  trigger the two-pass single-pass fallback or the class diagram's per-class
  fallback, which used to repeat the failing call up to 11 more times.
- **BYOK clients** are not wrapped: the SDK default of 2 retries applies, so a
  5xx costs at most 3 HTTP requests per attempt and 6 per logical call.

BYOK cost behaviour
~~~~~~~~~~~~~~~~~~~

With a user's key the user pays for every routed call. Without a chosen model
the tiers map as follows; a chosen model is used for every call. A call with
images (file conversion, a GUI mockup) follows the ``vision`` column: "chosen
model" keeps the pick (else the tier model), because every current OpenAI and
Claude chat model reads images; a model name replaces the pick, which may be
text-only (Mistral's ``codestral``).

.. list-table::
   :header-rows: 1
   :widths: 16 30 30 24

   * - Provider
     - ``large``: GENERATION_LARGE, GENERATION_GUI, REASONING, VISION
     - ``small``: GENERATION_SMALL, CLASSIFIER
     - ``vision``: calls with images
   * - ``openai``
     - ``gpt-6-sol``
     - ``gpt-6-luna``
     - chosen model
   * - ``anthropic``
     - ``claude-sonnet-5-5``
     - ``claude-haiku-5-5``
     - chosen model
   * - ``mistral``
     - ``mistral-large-latest``
     - ``mistral-small-latest``
     - ``mistral-large-latest``
   * - ``nebius``
     - ``Qwen/Qwen3-30B-A3B-Instruct-2507``
     - same model
     - none (server key)

The tier is read from the model the call site requests, not from whether
that model is a reasoning model. A small edit on an OpenAI key therefore runs
on ``gpt-6-luna`` ($0.10 / $0.50) rather than ``gpt-6-sol`` ($2 / $10), and on
an Anthropic key on ``claude-haiku-5-5`` ($0.10 / $0.50) rather than
``claude-sonnet-5-5`` ($2 / $10). BPMN
and User Profile complete-system generation request the classifier tier, so
they map to ``small``.

Where to see spend
~~~~~~~~~~~~~~~~~~

``src/llm/tracking/token_tracker.py`` accumulates the tokens and estimated cost
of every recorded call for the whole process since it started. Every
``BESSER_AGENT_COST_LOG_INTERVAL`` seconds (600 by default) the next call logs
one INFO line, for example::

   [TokenTracker] totals since start: calls=412 prompt=1893120 (cached=1204480) completion=96210 est_cost=$0.8123

Real provider usage is recorded wherever the SDK returns it, cached prompt
tokens are priced at the cached rate, and a truncated call is counted. Only
the UML-spec answer of BAF's RAG engine, which returns no usage, is estimated
from text length. The figures are estimates: the provider's billing dashboard
is authoritative.

.. _agent-prices:

Where prices come from
~~~~~~~~~~~~~~~~~~~~~~

A call is priced, in order, from:

1. the deployment's model catalog, for the endpoint the call goes to;
2. ``src/llm/tracking/data/model_prices.json``, a copy of the price file BESSER
   vendors (``besser/llm/data/model_prices.json``,
   reduced from litellm's ``model_prices_and_context_window.json``), so the
   agent and the backend price a model the same way;
3. ``_UNPUBLISHED`` in ``src/llm/tracking/token_tracker.py``: the few current
   models the price file does not list yet. A test fails once a refresh lists
   one, so its row is deleted.

A gateway's rates, and a new model, belong in the deployment's model catalog:
an edit there and a restart, no release. Refresh the price file in BESSER and
copy it here in the same change; with BESSER checked out next to this repo
(or at ``BESSER_CHECKOUT``, where CI checks out the branch it tests against),
``tests/test_token_tracker.py`` fails while the two differ. An id that extends a listed id by a gateway
prefix or a snapshot suffix (``claude-haiku-4-5-20251001``,
``us.anthropic.claude-opus-5-5``) is priced as that id, unless the file lists
it under its own rate; a different variant such as ``gpt-6-sol-pro`` is not.
A model nothing prices is costed at placeholder rates and logged once as a
warning.


Tunable Constants
-----------------

**Location:** ``src/common/agent_config.py`` — values that are not env-driven but
live in one place instead of being scattered across modules.

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Constant
     - Value
     - Description
   * - ``MAX_TABS``
     - ``5``
     - Maximum diagram tabs per type in a workspace
   * - ``MAX_USER_MESSAGE_CHARS``
     - ``64_000``
     - Hard cap applied at the protocol boundary, so a huge paste cannot
       reach memory or an LLM prompt untruncated
   * - ``GRACE_PERIOD_SECONDS``
     - ``300``
     - How long a disconnected session survives before the reaper closes it
   * - ``STREAM_BUFFER_THRESHOLD``
     - ``200``
     - Streaming chunk buffer size in characters
   * - ``LLM_TEMPERATURE`` / ``LLM_TEXT_TEMPERATURE``
     - ``0.2`` / ``0.4``
     - Structured vs. free-text temperature (ignored for gpt-5 / o-series)
   * - ``LLM_MAX_TOKENS_LARGE`` / ``_SMALL`` / ``_TEXT``
     - ``8192`` / ``2048`` / ``4096``
     - Completion budgets
   * - ``CONVERSATION_HISTORY_DEPTH``
     - ``10``
     - Recent messages fed verbatim each turn. The rolling summary in
       ``memory/conversation_memory.py`` covers everything older, so the
       agent remembers the whole session, not just this window.


RAG Configuration
-----------------

**Location:** ``agent_setup.init_rag()``

- **Vector store:** ChromaDB, persisted in ``uml_vector_store/`` (auto-created)
- **Source documents:** ``uml_specs/formal-17-12-05.pdf`` (OMG UML 2.5.1),
  indexed in a background thread on the first start: about 2,270 chunks, one
  embedding pass (~460k tokens). ``uml_vector_store/.indexed`` marks a complete
  index; without it the store is cleared and rebuilt, so an interrupted run
  never leaves a partial index. A new container rebuilds it unless
  ``/app/uml_vector_store`` is a volume.
- **Embedding model:** ``MODEL_EMBEDDINGS`` (``text-embedding-3-small``)
- **Chunking:** ``RecursiveCharacterTextSplitter``, chunk size 1000, overlap 100
- **Retrieval:** ``k=4``, with 6 previous messages of context
- **Answering model:** ``MODEL_CLASSIFIER`` tier

If RAG initialization fails (missing store, missing key, import error), the
agent logs a warning and continues **without** RAG — UML spec queries fall
back to LLM-only responses. Until the first index finishes, the store is empty
and answers carry no retrieved context.


Research Study Mode
-------------------

**Location:** ``src/conversation/telemetry.py``, with the label parsed in
``src/protocol/adapters.py``.

Study mode is an opt-in usage recording for facilitated research sessions. It
is off unless the editor tab was opened with a study link
(``?study=<label>``; ``?pilot=<label>`` is still accepted for links already
handed out). The editor then adds ``context.pilotParticipant`` to every
message. Without that field the agent records nothing.

For a tagged message, the agent posts one ``prompt`` event to
``{BESSER_BACKEND_URL}/besser_api/telemetry/event`` containing:

- the per-tab session id and the participant label (a short token such as
  ``P3``, validated against ``^[A-Za-z0-9_-]{1,16}$``, never a name or email);
- the message text, truncated to 2000 characters;
- what the agent did with it (the reply action, e.g. ``assistant_message``)
  and the active diagram type.

The post runs on a short-timeout background thread and every failure is
swallowed, so a reply is never delayed or broken by it. The agent keeps no
copy. The BESSER backend stores the event only when its own switch
(``BESSER_TELEMETRY_ENABLED``) is on; storage and retention are described in
the BESSER backend documentation. A participant stops the recording by
closing the tab.


Security Notes
--------------

- **Never** commit real API keys to the repository.
- Use ``config_example.yaml`` and ``.env.example`` as templates.
- ``config.yaml`` is listed in ``.gitignore``.
- The Docker entrypoint (``src/app/container_config.py``) prints the
  generated config for debugging but **redacts** the ``api_key`` line, so the
  key never lands in container logs.
- A user's BYOK key lives only with its socket and in the per-request context
  var; it is never logged or persisted. A context copy can outlast the socket:
  BAF's transition timer re-arms inside the last turn's context, so that copy
  goes at the session's next message, or when the reaper closes the session.
- In production, use environment variables or secrets management.
