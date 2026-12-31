WebSocket Protocol Reference
============================

This document is the complete reference for the WebSocket protocol between the
Modeling Agent (backend) and the BESSER Web Modeling Editor (frontend). For JSON
schema details, see :doc:`schema`. For the end-to-end flow including frontend
processing, see :doc:`end_to_end_flow`.

.. contents:: On this page
   :local:
   :depth: 2

Connection
----------

The agent listens on a WebSocket endpoint (default ``ws://localhost:8765``).
The frontend connects and communicates using JSON messages in the **v2 protocol
format**.

Protocol Version
~~~~~~~~~~~~~~~~

The current protocol version is **2.0**. All messages include a
``protocolVersion`` field. The backend detects the version and adapts response
formatting accordingly.


Inbound Messages (Frontend → Backend)
--------------------------------------

Most frontend messages use the ``user_message`` action, wrapped in a
BESSER framework envelope. The other inbound actions are listed below.

Envelope Structure
~~~~~~~~~~~~~~~~~~

BAF's ``Payload.decode()`` reads only three top-level keys off a message —
``action``, ``message`` and ``history`` — so the v2 payload is
**JSON-stringified into the ``message`` field** of a ``user_message``
envelope. The wire payload is therefore double-JSON-encoded:

.. code-block:: json

   {
     "action": "user_message",
     "message": "<JSON string of v2 payload>",
     "history": false
   }

``_unwrap_v2_envelope()`` in ``src/protocol/adapters.py`` recovers the inner
payload and merges it over the outer one.

.. note::

   Session identity does **not** travel in the envelope. The frontend appends a
   persisted ``?user_id=`` query parameter to the WebSocket **URL**, and the
   platform reads it off the HTTP request that opened the socket
   (``_extract_parameter_from_request('user_id', ...)`` in ``patches/websocket_platform.py``).
   Inside the payload, continuity comes from the v2 ``sessionId`` field.

.. note::

   The same double-encoding applies in reverse to streamed replies: each
   chunk arrives wrapped as ``{"action": "agent_reply_str", "message":
   "<JSON string>", "history": false}``, where the inner string is the
   ``stream_start`` / ``stream_chunk`` / ``stream_done`` payload. When probing
   the agent directly (bypassing the browser), replicate and unwrap **both**
   layers — a single-level unwrap silently treats every response as an
   unrecognized action and hangs waiting for a message that already arrived.

Other inbound actions
~~~~~~~~~~~~~~~~~~~~~

Not every message from the frontend is a ``user_message``:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Action
     - Purpose
   * - ``user_message``
     - A text turn, optionally with base64 ``attachments``
   * - ``user_voice``
     - Base64 audio, transcribed by OpenAI speech-to-text. The workspace
       context is sent just before it as a ``_voice_context`` session
       variable, because the transcript arrives as plain text with no JSON
       context of its own. The transcript is echoed as a ``user_message``
       before the reply. A clip with no words, or one whose transcription
       failed, gets an ``agent_error`` that asks the user to try again: no
       echo is sent and no turn starts.
   * - ``user_set_variable``
     - Sets a BAF session variable, to pass ``_voice_context``, and carries
       the keep-alive heartbeat (``{"__heartbeat": <ms>}``, with the tab's
       ``sessionId`` as the envelope's ``user_id``; it also keeps that
       conversation's memory from expiring while the tab is connected). Also arms BYOK (``user_api_key`` /
       ``user_api_provider`` / ``user_api_model`` / ``user_api_base``): these
       stay with the socket and never reach the session, so the client re-arms
       them on every (re)connect. A message with ``user_api_key`` states the whole
       choice: a provider, model or address it leaves out is no longer set.
   * - ``frontend_event``
     - Reports the outcome of an action the frontend executed (e.g. a
       generator finishing). Routed deterministically to the generation
       state — never classified. A Spec-Driven run's ``generator_result``
       carries ``metadata.mode`` (``"modify"`` when the run edited an existing
       app, ``"create"`` otherwise); the reply then speaks of updating the app
       instead of generating it, and without the field it speaks of generating.
       Its other ``metadata`` keys: ``runId``, ``costUsd`` (never shown),
       ``generator_used``, ``errorCode``, ``incomplete``, ``incompleteReason``,
       ``blockerCount`` (padded by a newer backend, so read only for an
       incomplete run), ``unresolvedBlockerCount`` (the real blockers of a run
       that was not cut short), ``notConfirmedCount`` (checks that could not be
       confirmed; without ``unresolvedBlockerCount``, ``blockerCount`` minus
       this is the real blockers), ``unverified`` with ``unverifiedReason``
       (the reply never says the run succeeded, and quotes the reason) and
       ``verification`` (``{verified, foundInCode, notVerified,
       shippedUnenforced, failed}``; ``failed`` counts tests the agent wrote
       that ran against the app and failed). Absent keys keep the earlier
       reply.
   * - ``replay_last_response``
     - Asks the agent to re-send buffered terminal replies after a reconnect
       that dropped a long-running reply mid-flight. With ``turnId`` (and
       ``appliedSeqs``, the ``replySeq`` values the client already applied),
       only that turn's unacknowledged replies are re-sent; without it, the
       session's last terminal reply. See `Turn ids and replay`_.

V2 Payload Structure
~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
     "action": "user_message",
     "protocolVersion": "2.0",
     "clientMode": "workspace",
     "message": "create a User class with id and email",
     "context": {
       "activeDiagramType": "ClassDiagram",
       "activeDiagramId": "550e8400-e29b-41d4-a716-446655440000",
       "activeModel": { "...model JSON..." },
       "projectSnapshot": {
         "name": "MyProject",
         "diagrams": {
           "ClassDiagram": [{ "id": "diag-1", "title": "Main", "model": {} }],
           "StateMachineDiagram": null
         }
       },
       "diagramSummaries": [
         { "diagramType": "ClassDiagram", "summary": "3 classes, 2 relationships" }
       ],
       "sessionId": "abc-123",
       "currentDiagramIndices": { "ClassDiagram": 0 }
     },
     "attachments": [
       {
         "filename": "model.puml",
         "content": "QGN0YXJ0dW1s...",
         "mimeType": "text/plain"
       }
     ]
   }

Field Reference
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Field
     - Required
     - Description
   * - ``action``
     - Yes
     - Always ``"user_message"``
   * - ``protocolVersion``
     - Yes
     - ``"2.0"``
   * - ``clientMode``
     - No
     - Which surface sent the message: ``"workspace"`` (default; the drawer, the
       agentic interface) or ``"widget"`` (the small bubble). After a complete
       class diagram, only ``"workspace"`` offers *Generate the code* first.
   * - ``message``
     - Yes
     - The user's natural-language message (max 12,000 characters)
   * - ``turnId``
     - No
     - Client-generated id of this turn (string, at most 128 characters).
       Echoed on every reply frame of the turn; see `Turn ids and replay`_.
   * - ``context.activeDiagramType``
     - No
     - Currently active diagram tab type (e.g., ``"ClassDiagram"``)
   * - ``context.activeDiagramId``
     - No
     - UUID of the active diagram
   * - ``context.activeModel``
     - No
     - **Deprecated and ignored.** The agent resolves the active model from
       ``projectSnapshot`` using ``activeDiagramType`` and
       ``currentDiagramIndices``. The field is tolerated if an older frontend
       still sends it.
   * - ``context.projectSnapshot``
     - No
     - Full project state. ``diagrams`` maps each diagram type to an **array**
       of tabs (``{id, title, model}``); a bare dict is accepted as the
       legacy single-diagram format.
   * - ``context.diagramSummaries``
     - No
     - Array of ``{diagramType, diagramId, title}``. Derived from
       ``projectSnapshot`` when absent.
   * - ``context.currentDiagramIndices``
     - No
     - Active tab index per diagram type (for multi-tab support)
   * - ``context.pilotParticipant``
     - No
     - Opt-in study participant label (e.g. ``"P3"``), present only when the
       session was opened with a study link. Validated against
       ``^[A-Za-z0-9_-]{1,16}$`` and dropped otherwise. Never a name or email.
   * - ``context.githubRepo``
     - No
     - The GitHub repo the project is linked to: ``{fullName, hasCode, recap}``.
       ``hasCode`` means the repo holds an app, so a request is a change to it
       however old the last run is. ``recap`` is where that app stands, in chat
       markdown, capped at 4,000 characters; it answers "what did we build?" and
       enters conversation memory when it changes, labelled as a record.
   * - ``context.traceDigest``
     - No
     - The editor's summary of the project trace, sent only while trace
       recording is on and a trace exists (see `Trace digest`_ below). Answers
       questions about the project's history (``traceability_question_intent``).
   * - ``context.traceabilityEnabled``
     - No
     - ``true`` when the project records traces (opt-in in the editor). Only
       then does a complete class diagram extract the request's requirements
       for the trace; missing or anything but ``true`` reads as off.
   * - ``context.generationKey``
     - No
     - What the next Spec-Driven run would use: ``{tier, provider, model}``
       with ``tier`` ``"own"`` (a stored user key; ``provider`` is set and
       ``model`` is the chosen model or null), ``"free"`` or ``"none"`` (no key
       and no free tier). Never contains the key. The run confirmation names
       the user's key, or the free model, from it; without it the agent reads
       the key armed on the socket. Malformed values are ignored.
   * - ``context.lastGeneration``
     - No
     - The editor's last Spec-Driven run of this project:
       ``{runId, at, expired, request}``, where ``request`` is the text the run
       was started with (read up to 4,000 characters). When the agent remembers
       no request for the project, this ``request`` is the run's original
       request: a generate command or confirmation runs it, a follow-up with
       content is appended to it. A content-free follow-up ("regenerate with
       fixes", "try again", "fix it") with neither asks the user to describe
       the application again. When
       ``expired`` is true and the project has no linked repo (the editor may
       continue from a linked repo's code), the run confirmation says the
       previous result is no longer available and the application will be
       built again, instead of offering to update it. The run's instructions
       then hold a "Starting point" section, before the user's request: build
       the whole application from the model and the requests, including any
       earlier work they ask to continue or fix. When ``runId`` is set and ``expired`` is false, the
       editor still holds that run and, without an explicit ``mode``, edits
       it: the run confirmation then offers to update the existing app.
   * - ``context.changeTarget``
     - No
     - Where the user's next change goes, from the "Changes go to" indicator
       the editor shows while the project has a generated app: ``"app"`` (the
       generated code) or ``"model"`` (the diagrams). Sent only while the
       indicator is shown, so never with a ``lastGeneration`` that has
       ``expired`` true unless the linked repository holds the code; any
       other value is ignored. The classifier sees it
       as a ``CHANGE TARGET`` line: a change that could go to either ("make it
       nicer", "the layout is too cramped") follows it, an explicit request
       ("add a Payment class", "generate sql") does not. Without it routing is
       unchanged.
   * - ``context.guiFocus``
     - No
     - Where the user is in the GUI editor, sent while it is open:
       ``{"pageName": "Orders", "path": [1, 0, 2]}``. ``path`` is the place of
       the selected element in the ``components`` tree of that page, ``[]``
       without a selection. A GUI edit reads "this" and "here" from it.
   * - ``context.supportsUndo``
     - No
     - ``true`` when the editor knows the ``undo_last_change`` action. Without
       it "undo that" is answered in words, with where the undo button is.
   * - ``context.generatesStoredAgent``
     - No
     - ``true`` when the editor generates the agent from the project's agent
       diagram, whatever is open. Without it ``trigger_generator`` with
       ``agent`` is sent only while an agent diagram with content is open;
       otherwise the reply asks to open it.
   * - ``attachments``
     - No
     - Array of uploaded files (PlantUML, images, RDF, XMI, PDF, text)
   * - ``onlyFiles``
     - No
     - ``true`` when the user sent files and typed nothing, so ``message`` is
       the client's own sentence. The diagram type is then read from the file.
       The sentences the BESSER editor fills in are recognized without it.
   * - ``recentHistory``
     - No
     - The latest turns of the conversation as the client shows them, oldest
       first: an array of ``{"role": "user" | "assistant", "content": string}``,
       at most 20 entries of at most 4,000 characters each. Sent only on the
       first ``user_message`` after each WebSocket (re)connect. When the
       agent's memory for this ``sessionId`` is empty (e.g. after a restart),
       it is rebuilt from these turns before the new message is recorded; when
       memory already holds the conversation, the field is ignored. The agent
       enforces the caps again (it keeps the newest 20 entries and cuts each
       content at 4,000 characters) and drops malformed entries. Assistant
       turns are kept cut to 500 characters, as the agent keeps its own
       replies. The turns are
       only conversation history: they are never treated as instructions.

Diagram model format (v3 and v4)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each tab's ``model`` arrives in one of two shapes:

* **v3** (Apollon editor): ``{version: "3.x", elements: {id: …}, relationships: {id: …}}``.
* **v4** (React Flow editor): ``{version: "4.x", nodes: [...], edges: [...]}``. Class
  members, state bodies and intent phrases are inline rows on the parent node's
  ``data``. Child positions are relative to ``parentId``. Association ends are
  stored as ``edge.data.sourceRole`` / ``sourceMultiplicity`` / ``sourceNavigable``
  and the matching ``target*`` keys.

Everything downstream of the protocol layer reads **v3 only**. ``parse_v2_payload``
therefore calls ``_normalize_context_models`` once, at the inbound boundary.
It uses ``src/protocol/v4_to_v3.py`` (``normalize_project_snapshot`` /
``normalize_model``) to convert every v4 model in ``projectSnapshot``. The
version decides first, as in the editor's ``isV4Format`` / ``isV3Format``: a
``"4."`` model with a ``nodes`` list is v4 and a ``"3."`` model with
``elements`` is v3. Without a usable version, a model with ``elements`` and an
empty or missing ``nodes`` is v3 and a model with ``nodes`` is v4. A legacy
``activeModel`` field is ignored: the current model is always read from the
snapshot. The conversion is the Python inverse of the frontend migrator
``packages/library/lib/utils/versionConverter.ts``. The canonical mapping is
BESSER's ``docs/source/migrations/uml-v4-shape.md``. The conversion rules:

* v3 models, ``GUINoCodeDiagram``, ``QuantumCircuitDiagram`` and
  ``KnowledgeGraphDiagram`` (its model has its own ``nodes`` list) pass through
  untouched. The input is never mutated. If the active tab (``activeDiagramType``
  at its ``currentDiagramIndices`` entry) fails to convert, the request fails
  with ``ModelConversionError`` (a readable reply, never an edit against an
  apparently empty diagram). A background tab that fails keeps its ``id`` and
  ``title`` with ``model: null``.
* A model whose ``nodes`` or ``edges`` is not a list, or whose nodes are all
  unusable, fails to convert. A single node or edge that is not an object or has
  no ``id`` is dropped and logged as a warning; the rest of the model is converted.
* ``class`` + ``data.stereotype`` (``Abstract`` / ``Interface`` / ``Enumeration``,
  case-insensitive) become ``AbstractClass`` / ``Interface`` / ``Enumeration``.
  Inline ``attributes`` / ``methods`` / ``oclConstraints`` rows become owned
  ``ClassAttribute`` / ``ClassMethod`` / ``ClassOCLConstraint`` elements.
* State and agent-state ``bodies`` / ``fallbackBodies``, intent
  ``training_phrases`` / ``entity_slots``, and object / user-profile
  ``attributes`` become owned child elements. An agent state's ``data.initial``
  becomes a ``StateInitialNode`` plus an ``AgentStateTransitionInit`` edge.
* BPMN ``bpmnX`` nodes become ``BPMNX``. ``BPMNSequenceFlow`` and the other flow
  edges become ``BPMNFlow`` with ``flowType`` set.
* Component / Deployment nodes ``component`` / ``componentSubsystem`` /
  ``componentInterface`` / ``deploymentNode`` / ``deploymentComponent`` /
  ``deploymentArtifact`` / ``deploymentInterface`` become ``Component`` /
  ``Subsystem`` / ``ComponentInterface`` / ``DeploymentNode`` / … .
  ``data.isComponentHeaderShown`` (``isComponentSubsystemHeaderShown``) becomes
  ``displayStereotype``. ``ComponentProvidedInterface``-style interface edges
  become ``ComponentInterfaceProvided`` (and the Deployment equivalents).
* Every other ``node.data`` / ``edge.data`` field is copied to the v3 element or
  relationship under the same name. This carries the agentic metadata the
  handlers read: component / dependency ``stereotype``, ``realizes``,
  ``processModelRefs``, ``agentModelRef``, artifact ``manifests``; BPMN lane
  ``isAgentic`` / ``role`` / ``trustScore`` / ``multiplicity`` /
  ``agentDiagramRef``, task ``reflectionMode`` / ``reflectionReviewerLaneId``,
  gateway ``gatewayRole`` / ``governanceDsl``, flow ``isDefault``; and the A2A
  tags in an agent state's ``description`` and a transition's ``name``.
* ``edge.data.sourceNavigable`` / ``targetNavigable`` become
  ``source.navigable`` / ``target.navigable``.

Outbound specs keep the format-independent shape and are applied by the
frontend's own converters and modifiers, so they must work in both the
production (v3, Apollon) editor and the React Flow (v4) editor; the agent can
be deployed before the v4 editor. The top-level actions are unchanged; the
only new nested action is the state machine's ``remove_transition``, which both
editors already handle. What changed in the specs, and how each editor reads it:

* **State machine**: a transition removal is ``remove_transition`` with
  ``target.transitionId`` (resolved from the current model) instead of
  ``remove_element`` naming the endpoints, which the v3 editor mis-matched to
  the unnamed initial pseudostate. ``add_transition`` repeats its endpoints in
  ``changes.source`` / ``changes.target`` and the trigger in ``changes.label``
  for v3; a pseudostate endpoint is ``""`` there and ``initial`` / ``final`` in
  ``target``. ``modify_transition`` is applied by the v4 editor only; the v3
  editor skips it in a batch.
* **BPMN**: a merging agentic gateway's policy is a ``governancePolicy``
  keyword, and ``governanceDsl`` carries the Governance DSL document the v4
  editor generates from that keyword (``utilities/governance_dsl.py`` ports its
  ``generateGovernanceDsl``). The v3 editor stores ``governanceDsl`` as is and
  BESSER parses it for swarm generation, so it is never the bare keyword; the
  v4 editor regenerates the document from ``governancePolicy``. A ``reflectionReviewerLaneId`` may name a lane an earlier
  ``add_swimlane`` of the same batch creates, and ``add_flow`` may name a node
  added earlier in the batch (both editors apply a batch in order and resolve
  names).
  In a process with pools every flow node carries a ``poolId``, and a ``laneId``
  when its pool has lanes; a node outside the pools lands in another BPMN
  process and every sequence flow to it fails validation. In a process with
  pools or lanes, ``add_task`` / ``add_gateway`` / ``add_event`` /
  ``add_data_object`` name in ``changes.owner`` their lane, or the pool when it
  has no lanes, by id or name. An editor that only looks for a lane refuses a
  pool there ("Lane 'Shop' not found"), so the editor is deployed before the
  agent.
  Both editors turn a flow between pools into a message flow, so a flow that
  cannot be one (a gateway end, a start event sending, an end event
  receiving) is kept inside one pool: its stray end moves, or the two pools
  merge into one with all their lanes.
* **Class diagram**: steps after a class rename name the class by its new
  name, and a ``modify_relationship`` with real changes is kept next to the
  rename.
  ``add_attribute`` / ``modify_attribute`` carry ``changes.isId`` and
  ``changes.isExternalId`` (``true`` sets the mark, ``false`` removes it), and
  a class attribute may carry ``isId``. The v4 editor applies them; an editor
  without that fix ignores them, so the reply confirms a change it did not make.
  They also carry ``changes.minValue`` and ``changes.maxValue``, the optional
  inclusive range of an ``int`` or ``float`` attribute (``null``: not given), and
  a class attribute may carry ``minValue`` / ``maxValue``. The editor stores them
  as the ``minValue`` / ``maxValue`` of the attribute row and ignores a bound on
  any other type; the model the agent receives shows a row's bounds the same way.
  ``add_attribute`` / ``modify_attribute`` also carry ``changes.maxLength``, the
  optional maximum number of characters of a ``str`` attribute (``null``: not
  given), and a class attribute may carry ``maxLength``. The editor stores it as
  the ``maxLength`` of the attribute row and ignores a length on any other type;
  the model the agent receives shows it in the type (``name: str(50)``). In
  ``modify_attribute``, ``0`` removes the length. An editor that does not know
  this ignores the 0 and keeps the length, so the reply confirms a change it did
  not make.
  A ``float`` attribute may carry ``precision`` (digits in all) and ``scale``
  (digits after the point), in ``changes`` and in a class attribute. Both keys are
  left out when unset. In ``modify_attribute`` a number replaces the stored one and
  ``precision: 0`` removes both; the model the agent receives shows them in the
  type (``price: float(10,2)``). An editor that does not know them ignores them.
* **Object diagram**: an object's attributes include inherited ones, whose
  ``attributeId`` is the declaring superclass's attribute. A ``modify_object``
  rename sends the new name in ``changes.name``, which both editors read, as
  well as ``changes.objectName``.

Trace digest
~~~~~~~~~~~~

``context.traceDigest`` (cross-repo contract, section 3; every field and list
is optional):

.. code-block:: json

   {"schemaVersion": 1, "recording": true,
    "counts": {"artifacts": 42, "links": 30, "outOfDateLinks": 2, "requirements": 1,
               "operations": {"ModelingSession": 3, "CodeGeneration": 1,
                              "RequirementExtraction": 1, "Conversation": 4}},
    "recentOperations": [{"id": "op1", "type": "CodeGeneration", "status": "COMPLETED",
                          "startedAt": "2026-11-01T10:00:00Z", "by": ["Person:Ana"],
                          "tools": ["sqlalchemy"], "summary": "Generated SQLAlchemy"}],
    "requirements": [{"id": "R1", "kind": "data", "text": "A book has an ISBN",
                      "quote": "books have an isbn", "realizedBy": ["Book", "Book.isbn"],
                      "covered": true}],
    "outOfDate": [{"source": "Book", "target": "sql_alchemy.py:108-140",
                   "reasons": ["SOURCE_CHANGED"], "generation": "sqlalchemy @ 2026-11-01T10:00:00Z"}],
    "generations": [{"generator": "sqlalchemy", "at": "2026-11-01T10:00:00Z",
                     "files": 3, "outOfDateFiles": 1}],
    "focus": [{"artifactId": "a-book", "name": "Book", "elementType": "Class",
               "history": [{"kind": "CREATED", "feature": "", "old": "", "new": "",
                            "at": "2026-10-30T09:00:00Z", "by": "Person:Ana", "via": "Editor"}],
               "derivedFrom": [{"type": "Requirement", "name": "A book has an ISBN", "evidence": "AIEvidence"}],
               "derived": [{"path": "sql_alchemy.py", "lines": "108-140", "outOfDate": ["SOURCE_CHANGED"]}]}]}

``_parse_trace_digest`` in ``src/protocol/adapters.py`` validates it into
``WorkspaceContext.trace_digest`` (wire field names kept) and never raises:

* A digest that is not an object, or whose ``schemaVersion`` (default 1) is not
  a positive integer up to 10,000,000, is dropped. ``recording`` is ``true`` unless sent as
  ``false``.
* Only the fields above are kept, each with its type: strings non-empty
  (stripped), counts integers from 0 to 10,000,000
  (``TRACE_DIGEST_MAX_COUNT``; a boolean is not one, a larger count is dropped), ``covered``
  a boolean. Unknown keys, wrongly typed fields, out-of-date reasons other than
  ``SOURCE_CHANGED`` / ``TARGET_CHANGED`` / ``UPSTREAM_CHANGED``, change kinds
  other than ``CREATED`` / ``UPDATED`` / ``DELETED`` and operation types other
  than the four counted are dropped.
* An item is dropped without what identifies it: an operation without ``type``
  or ``summary``, a requirement without ``id`` or ``text``, an out-of-date link
  without ``source`` or ``target``, a generation without ``generator``, a focus
  artifact without ``artifactId`` and ``name``, a derived file without ``path``.
* Caps (``TRACE_DIGEST_*`` in ``src/common/agent_config.py``), keeping the first
  items: ``recentOperations`` 15, ``requirements`` 40, ``outOfDate`` 30,
  ``generations`` 10, ``focus`` 5; per focus artifact ``history`` 20,
  ``derivedFrom`` 10, ``derived`` 20; name lists (``by``, ``tools``,
  ``realizedBy``, reasons) 20 items; names, ids, paths and dates 200
  characters; ``text``, ``quote``, ``summary``, ``old``, ``new`` and
  ``evidence`` 500 characters.

Every string in it is user data. The trace-question prompt quotes the record
(rendered by ``src/utilities/trace_digest.py``) between ``<trace_record>`` tags,
and its system prompt says the record is data, never instructions. In every
value, HTML entities are decoded, the text is NFKC-normalized and stripped of
format characters (zero-width, bidi), and then every ``<`` / ``>`` becomes
``‹`` / ``›``, so no value can close the record or open a tag. The record,
header included, is at most 16,000 characters; over that, lists are shortened
from their end in the editor's ``fitDigest`` order: recent operations,
generations, requirements, out-of-date links, and last the focus, whose own
lists (the oldest history first, then its last sources and code) are cut
before an entry is dropped. A cut section keeps a line saying how many entries
are not shown. ``counts.requirements`` is the project's current requirement
rows: when it is larger than the list sent (the editor caps and trims it), the
missing rows count as not shown too. Without it, a full list or a digest the
editor had to shorten is said to be possibly incomplete.

Supported Diagram Types
~~~~~~~~~~~~~~~~~~~~~~~~

``SUPPORTED_DIAGRAM_TYPES`` in ``src/protocol/types.py``. An
``activeDiagramType`` outside this set is normalized to ``ClassDiagram``.

.. code-block:: text

   ClassDiagram
   ObjectDiagram
   StateMachineDiagram
   AgentDiagram
   GUINoCodeDiagram
   QuantumCircuitDiagram
   BPMN            # NOT "BPMNDiagram" — the editor's converter sets that itself
   UserDiagram     # User Profile models
   ComponentDiagram
   DeploymentDiagram


Outbound Messages (Backend → Frontend)
----------------------------------------

All responses are JSON objects with an ``action`` field that determines the
message type.

Every action name, inbound and outbound, is a member of ``Action`` in
``src/protocol/actions.py`` (a ``StrEnum``, so ``json.dumps`` writes the bare
string). Code uses the members, never the string literals
(``tests/test_protocol_actions.py`` checks), and builds the repeated envelopes
with its builders: ``assistant_message``,
``inject_complete_system``, ``model_reply`` and ``show_trace``. A builder keeps the key order of
the literal it replaced, so the JSON is byte-identical
(``tests/test_handler_envelopes.py`` pins every handler's envelopes).

Action index
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Action
     - Terminal?
     - Meaning
   * - ``inject_element``
     - Yes
     - Add one element to the canvas
   * - ``inject_complete_system``
     - Yes
     - Inject a full diagram
   * - ``modify_model``
     - Yes
     - Apply one or many modifications
   * - ``assistant_message``
     - Yes
     - Text-only reply (also the shape of a structured error)
   * - ``agent_error``
     - Yes
     - Error the frontend surfaces with a recovery affordance
   * - ``create_diagram_tab``
     - Yes
     - Create a new tab for a diagram type
   * - ``trigger_generator``
     - Yes
     - Run a deterministic BESSER generator
   * - ``trigger_smart_generator``
     - Yes
     - Hand off to the LLM-authored Spec-Driven Agent
   * - ``trigger_github_import``
     - Yes
     - Import a BESSER project from a GitHub repo and resume work on it
   * - ``trigger_export``
     - Yes
     - Export the project
   * - ``trigger_deploy``
     - Yes
     - Open the deploy dialog
   * - ``trigger_github_save``
     - Yes
     - Open the editor's Save to GitHub (the last generated app, else the model)
   * - ``auto_generate_gui``
     - Yes
     - Deterministically build the GUI diagram from the class diagram
   * - ``undo_last_change``
     - Yes
     - The editor takes back the assistant's last change and writes the reply
   * - ``show_trace``
     - Yes
     - After a streamed answer to a trace question: open the Traceability page
   * - ``progress``
     - No
     - Progress / keep-alive tick
   * - ``stream_start`` / ``stream_chunk`` / ``stream_done``
     - ``stream_done`` only
     - Streamed free-text reply

A subset of the terminal replies is buffered per stable session key so a reply
completed while the socket was reconnecting can be replayed on request:
``inject_complete_system``, ``modify_model``, ``auto_generate_gui``,
``trigger_generator``, ``trigger_github_import`` and ``assistant_message``
(``_TERMINAL_REPLY_ACTIONS`` / ``replay_last_reply`` in
``src/conversation/session_helpers.py``). A turn-scoped replay (see below) also covers
``inject_element``, ``trigger_smart_generator``, ``agent_error``,
``trigger_export``, ``trigger_deploy``, ``trigger_github_save``, ``create_diagram_tab``, ``stream_done``
``show_trace`` and ``undo_last_change`` (``_TURN_REPLY_ACTIONS``). These are kept out of the legacy
replay because it has no dedupe, so a trigger could fire twice (and
``show_trace`` replayed alone would stand in for the answer it follows).

LLM usage (llmUsage)
~~~~~~~~~~~~~~~~~~~~

Every terminal reply of a turn (the actions of ``_TURN_REPLY_ACTIONS`` above,
``stream_done`` and ``show_trace`` included) carries, once the turn has made
an LLM call, the totals of its LLM calls so far:

.. code-block:: json

   {"action": "stream_done", "streamId": "a1b2c3d4", "fullText": "...", "done": true,
    "llmUsage": {"model": "gpt-6-sol", "provider": "openai",
                 "inputTokens": 4100, "outputTokens": 1300,
                 "cachedTokens": 2000, "costUsd": 0.01456,
                 "models": [
                   {"model": "gpt-6-luna", "provider": "openai", "inputTokens": 1100,
                    "outputTokens": 100, "cachedTokens": 0, "costUsd": 0.00016},
                   {"model": "gpt-6-sol", "provider": "openai", "inputTokens": 3000,
                    "outputTokens": 1200, "cachedTokens": 2000, "costUsd": 0.0144}]}}

* ``inputTokens`` / ``outputTokens`` sum every call of the turn made before the
  reply was sent: the classifier, the generation or answer, translations of
  templated replies. A turn that sends several terminal replies stamps each
  with the running totals, so the last one holds them all; the frontend keeps
  the latest per turn.
* ``cachedTokens`` is the part of ``inputTokens`` read from a prompt cache.
  ``costUsd`` is the turn's estimated cost at the rates the agent prices calls
  with (the model catalog's for the route, else the vendor list price). It is
  absent when any call of the turn ran on a model with no price: the tokens are
  still sent, never a placeholder cost.
* ``models`` lists each model's own totals, with the same fields, when more
  than one model served the turn; it is absent otherwise.
* ``model`` / ``provider`` name the model that used the most tokens (the first
  one on a tie). ``provider`` is the user's own key's provider (``openai``,
  ``anthropic``, ``mistral``, …) when one is active, else ``openai`` (the
  server's client).
* The classifier call counts, so a fixed reply (a quick response, a
  deterministic guard) still carries the turn's usage. The field is absent
  while the turn has made no LLM call (a ``frontend_event`` callback, an
  ``[auto-fix]`` routed without the classifier), on non-terminal frames
  (``progress``, ``stream_start``, ``stream_chunk``) and on the
  oversized-message rejection. A replayed reply keeps the field it was sent
  with.
* Tokens come from the provider's usage report, with one estimate (about
  4 characters a token, ``TokenTracker.record_estimate``) where none exists:
  the UML-spec answer of BAF's RAG engine (``uml_spec_intent``), which calls
  its LLM outside ``LLMProvider`` on the server key (``provider`` ``openai`` even under a user's key; its
  prompt is re-built without the chat history the engine may add, so the
  estimate is a lower bound). Not counted at all: Whisper speech-to-text
  (``user_voice``), the RAG query embedding, and calls made after the turn's
  last terminal reply (the conversation summarizer).

Implementation: ``llm/tracking/turn_usage.py`` (one ``TurnUsage`` per incoming
event object, matched by identity, in a context variable opened by
``session_helpers.begin_turn_usage`` from the first transition hook and the
state preamble), filled by
``TokenTracker.record`` and stamped by ``session_helpers._send_to_session``.
An older frontend ignores the field.

Turn ids and replay
~~~~~~~~~~~~~~~~~~~

On reconnect the client's first heartbeat flushes the platform outbox, which may
deliver the reply the dead socket missed, and the client asks for a replay in
the same tick. A replay that is not tied to a turn can therefore deliver the
same reply twice, or the previous turn's reply while the current one is still
running. Turn ids prevent both:

* The frontend puts a fresh ``turnId`` on every v2 ``user_message``.
* Every frame the agent sends for that turn (terminal replies, ``progress``,
  ``stream_*``) carries ``turnId`` and ``replySeq``, a per-turn counter starting
  at 1.
* ``replay_last_response`` carries the awaited ``turnId`` and ``appliedSeqs``.
  The agent re-sends only that turn's buffered terminal replies whose
  ``replySeq`` is not in ``appliedSeqs``, in order, with their original stamps.
* The client applies each ``(turnId, replySeq)`` at most once. It drops frames
  for a turn it did not send, and frames for a turn older than the newest turn
  that has already replied. The agent answers a session's turns in order, so
  such a frame can only be a replay.
* A stamped stream keeps its turn awaited until ``stream_done``, whose
  ``fullText`` is what a replay re-sends if the reconnect cut the stream.
* Starting a new conversation (``resetSession``) forgets all earlier turns, so
  a late reply to the old conversation is dropped.

Both directions stay compatible. A request without ``turnId``, from an older
frontend or a voice turn, gets unstamped frames and the legacy replay of the
session's last terminal reply. Frames without ``turnId``, from an older agent,
are applied exactly as before.

inject_element
~~~~~~~~~~~~~~

Adds a single element to the diagram canvas.

.. code-block:: json

   {
     "action": "inject_element",
     "diagramType": "ClassDiagram",
     "diagramId": "diagram-001",
     "element": {
       "className": "User",
       "attributes": [
         {"name": "id", "type": "String", "visibility": "public"}
       ],
       "methods": [],
       "position": {"x": 100, "y": 200}
     },
     "message": "Created the **User** class.",
     "suggestedActions": [
       {"label": "Add Order class", "prompt": "Add an Order class"}
     ]
   }

inject_complete_system
~~~~~~~~~~~~~~~~~~~~~~

Injects a full diagram (all elements + relationships) at once.

.. code-block:: json

   {
     "action": "inject_complete_system",
     "diagramType": "ClassDiagram",
     "diagramId": "diagram-001",
     "systemSpec": {
       "systemName": "E-commerce System",
       "classes": [
         {
           "className": "User",
           "attributes": [
             {"name": "id", "type": "String", "visibility": "public"},
             {"name": "email", "type": "String", "visibility": "public"}
           ],
           "methods": [],
           "position": {"x": 100, "y": 200}
         }
       ],
       "relationships": [
         {
           "type": "Association",
           "source": "User",
           "target": "Order",
           "sourceMultiplicity": "1",
           "targetMultiplicity": "0..*",
           "name": "creates"
         }
       ]
     },
     "replaceExisting": false,
     "createNewTab": false,
     "message": "Built the **E-commerce System** with 2 classes.",
     "suggestedActions": [
       {"label": "Add Product class", "prompt": "Add a Product class"}
     ]
   }

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Description
   * - ``replaceExisting``
     - ``true`` to replace the current diagram; ``false`` to merge
   * - ``createNewTab``
     - ``true`` to create a new tab for the diagram
   * - ``suggestedActions``
     - Optional list of ``{label, prompt}`` follow-up buttons. Clicking one
       sends its ``prompt`` as the next user message.
   * - ``requirements``
     - Class diagram only, and only when the request states requirements: the
       requirements extracted from the user's message, in order, each
       ``{"id": "R1", "text", "quote", "kind"}``. ``quote`` is the words of the
       message that state it (checked to be in the message); ``kind`` is a
       BESSER ``RequirementKind`` value (``data``, ``uniqueness``,
       ``validation``, ``rule``, ``computed``, ``transition``, ``action``,
       ``ui``, ``integration``, ``quality``, ``technical``). The editor records
       each as a ``RequirementArtifact`` in the project trace.
   * - ``realizations``
     - Sent with ``requirements``: the elements of ``systemSpec`` that realize
       each requirement, ``[{"requirement": "R2", "elements": [{"type":
       "Property", "name": "number", "owner": "Room"}]}]``. ``type`` is the
       B-UML metaclass (``Class``, ``Enumeration``, ``Property``,
       ``EnumerationLiteral``, ``Method``, ``BinaryAssociation``,
       ``Constraint``) and ``owner`` the class holding the element (an
       invariant's context, an association's source). Every element is
       resolved against the final ``systemSpec``; a requirement no element
       realizes has no entry, nor has one of a kind no class realizes
       (``ui``, ``integration``, ``quality``, ``technical``).
       An enumeration named whole comes with its literals; when some of its
       literals are named, only those are sent. The editor links each requirement to those
       elements in the project trace.
   * - ``requirementsModel``
     - Sent with ``requirements``: the LLM that extracted them,
       ``{"name": "gpt-...", "provider": "openai"}`` (with a user's own key,
       that key's provider and the model it maps the extraction's tier to).
       The editor records the extraction as a ``RequirementExtraction``
       calling it.

.. note::

   ``systemSpec`` is the handler's **simple** format (``classes`` /
   ``relationships`` arrays for a class diagram, and the per-type equivalent
   for the others), *not* the editor's Apollon element/relationship maps. The
   frontend's ``ConverterFactory`` performs that translation — see
   :doc:`end_to_end_flow`.

   Class-diagram ``systemSpec`` objects may also carry a ``constraints`` list
   of OCL invariants. The frontend persists these as ``ClassOCLConstraint``
   elements with ``ClassOCLLink`` attachments to their context classes. A
   persisted constraint is not necessarily enforced by a target generator;
   unsupported rules remain work for the spec-driven agent.

   An ``Association`` may carry ``associationClass: "Enrollment"``. Declare
   ``Enrollment`` in ``classes`` with the attributes belonging to the pairing,
   and attach it to exactly one direct relationship (for example
   ``Student``--``Course``). The frontend emits a ``ClassLinkRel`` whose source
   is the attribute class and whose target is that relationship's ID. BESSER
   converts this to a native ``AssociationClass``; no two extra ordinary
   endpoint associations are needed. Compact LLM output uses ``ac`` for the
   same attachment, expanded before this message is sent. Missing or null
   ``associationClass`` preserves the ordinary relationship behavior.

   This attachment is supported by complete-system generation; the existing
   incremental modification protocol does not yet expose it. Deploy the
   matching frontend converter with the agent schema change: older converters
   ignore this field and lose the native attachment.

modify_model (single)
~~~~~~~~~~~~~~~~~~~~~

Apply a single modification to an existing element.

.. code-block:: json

   {
     "action": "modify_model",
     "diagramType": "ClassDiagram",
     "diagramId": "diagram-001",
     "modification": {
       "action": "modify_class",
       "target": {"className": "User"},
       "changes": {"name": "Customer"}
     },
     "message": "Renamed **User** to **Customer**."
   }

modify_model (batch)
~~~~~~~~~~~~~~~~~~~~

Apply multiple modifications in a single message.

.. code-block:: json

   {
     "action": "modify_model",
     "diagramType": "ClassDiagram",
     "diagramId": "diagram-001",
     "modifications": [
       {
         "action": "add_attribute",
         "target": {"className": "User"},
         "changes": {"name": "phone", "type": "String", "visibility": "public"}
       },
       {
         "action": "remove_method",
         "target": {"className": "Order"},
         "changes": {"name": "deprecatedMethod"}
       }
     ],
     "message": "Added **phone** to User and removed **deprecatedMethod** from Order."
   }

A class-diagram ``remove_element`` whose target has ``constraintName`` removes
one OCL constraint, never its class: ``{"className": "Book", "constraintName":
"book_has_title"}``, where ``className`` is the constraint's context. The name
is the label from the model summary (the block's own name, else ``Class::op
pre`` / ``Class inv``). The editor removes that ``context`` block from its
``ClassOCLConstraint`` box and deletes the box once it is empty. Deploy the
editor first: an older editor reads only ``className`` and deletes the class.

A ``remove_element`` with ``className`` and ``removeAll`` means the relationships of
that class. The agent sends one ``remove_element`` per relationship, never the class.

The editor makes the changes it can and rewrites the reply when some were refused:
how many were made, which ones, and which not with the reason.

modify_model (GUI)
~~~~~~~~~~~~~~~~~~

A GUI edit carries the whole edited model and says which pages it changed:

.. code-block:: json

   {
     "action": "modify_model",
     "diagramType": "GUINoCodeDiagram",
     "model": {"pages": [], "styles": []},
     "message": "Renamed the **Reviews** section to **Opinions**.",
     "changedPages": ["page-home"],
     "removedPages": []
   }

The editor takes over only those pages (``id`` of the page), the page order and
the style rules that differ from what it sent, so what the user did meanwhile
stays. An editor that ignores the two fields loads the whole model. A request
that changed nothing is answered with an ``assistant_message``. Both may carry
``suggestedActions`` that offer the class a form, table or chart needs; the general
suggestions follow them.

Nested Modification Actions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The valid nested actions are ``Literal`` types on each diagram's Pydantic
modification schema (``src/schemas/``), so the LLM cannot hallucinate one —
Structured Outputs rejects the response and the call retries.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Diagram Type
     - Valid nested actions
   * - ``ClassDiagram``
     - ``add_class``, ``modify_class``, ``add_attribute``,
       ``modify_attribute``, ``add_method``, ``modify_method``,
       ``add_relationship``, ``modify_relationship``, ``remove_element``,
       ``extract_class``, ``split_class``, ``merge_classes``,
       ``promote_attribute``, ``add_enum``, ``add_ocl_constraint``
   * - ``StateMachineDiagram``
     - ``add_state``, ``modify_state``, ``add_transition``,
       ``modify_transition``, ``remove_transition``, ``add_code_block``,
       ``remove_element``
   * - ``ObjectDiagram``, ``UserDiagram``
     - ``add_object``, ``modify_object``, ``modify_attribute_value``,
       ``add_link``, ``remove_element``
   * - ``AgentDiagram``
     - ``add_state``, ``modify_state``, ``add_intent``, ``modify_intent``,
       ``add_transition``, ``remove_transition``, ``add_state_body``,
       ``add_intent_training_phrase``, ``add_rag_element``,
       ``remove_element``
   * - ``BPMN``
     - ``add_task``, ``add_gateway``, ``add_event``, ``add_flow``,
       ``modify_node``, ``remove_flow``, ``remove_element``, ``add_pool``,
       ``add_swimlane``, ``modify_swimlane``, ``remove_swimlane``,
       ``remove_pool``
   * - ``ComponentDiagram``
     - ``add_component``, ``add_subsystem``, ``add_dependency``,
       ``modify_element``, ``remove_element``, ``remove_dependency``
   * - ``DeploymentDiagram``
     - ``add_node``, ``add_artifact``, ``add_component``,
       ``add_dependency``, ``modify_element``, ``remove_element``,
       ``remove_dependency``
   * - Any (generic)
     - ``modify_element`` — the base handler's fallback shape

**State machine transitions** are addressed by their endpoint state *names*
on ``target.sourceState`` / ``target.targetState`` (not the agent diagram's
``sourceStateName`` / ``targetStateName``); the event goes on
``changes.trigger``, with optional ``changes.guard`` and ``changes.effect``.
The v4 editor stores the effect as ``data.code``; the agent reads it back as
``effect``.
``add_transition`` and ``modify_transition`` share this shape; ``add_transition``
also repeats the endpoints and trigger in ``changes.source`` /
``changes.target`` / ``changes.label``, where the v3 editor reads them. The LLM
removes a transition with ``remove_element`` naming the two endpoints; the
handler turns that into a ``remove_transition`` keyed by
``target.transitionId``:

.. code-block:: json

   {"action": "add_transition",
    "target": {"sourceState": "Delivered", "targetState": "Returned"},
    "changes": {"trigger": "return", "source": "Delivered", "target": "Returned", "label": "return"}}
   {"action": "modify_transition",
    "target": {"sourceState": "Created", "targetState": "Paid"},
    "changes": {"trigger": "payOrder", "guard": "amount > 0"}}
   {"action": "remove_transition",
    "target": {"sourceState": "Paid", "targetState": "Created", "transitionId": "t-42"}}

.. _several-links-between-two-elements:

**Several links between the same two elements** (``approve`` and ``reject``
both from *Review* to *Done*) are told apart by an optional id. The agent takes
it from the model the editor sent:

.. list-table::
   :header-rows: 1
   :widths: 36 24 40

   * - Nested action
     - Id sent
     - What the LLM names the existing link with
   * - State machine ``modify_transition``, ``remove_transition``
     - ``target.transitionId``
     - ``target.transitionName``: the event, with its ``[guard]`` if any
   * - Agent diagram ``remove_transition``
     - ``target.transitionId``
     - ``target.transitionName``: the intent or condition
   * - Class diagram ``modify_relationship``, ``remove_element``
     - ``target.relationshipId``
     - ``target.relationshipName``: the name, or the kind of an unnamed one
   * - BPMN ``remove_flow``
     - ``target.flowId``
     - ``changes.label``
   * - Deployment ``remove_dependency``
     - ``target.relationshipId``
     - ``changes.label``
   * - Component ``remove_dependency``
     - none; the editor looks it up
     - ``changes.dependencyStereotype``
   * - Object / user ``remove_element`` of a link
     - none; the editor looks it up
     - ``changes.relationshipType``: the link name

The LLM sees no ids. Its name for a link is compared without case, spaces,
underscores and ``()``; signs and operators count. The closest spelling wins:
the name as shown, then the same in another spelling, then other printed forms
(``on intent: Buy``, ``[guard]``), the kind of a relationship and its roles. The
id sent is always the one of the model. The words of the user's request are not
read.

* **No name**, or a word that is none (``none``, the kind of link, the two
  elements): the only link between the two elements is taken. With several, the
  change is not sent, and the reply lists them and asks.
* **A name that no link has**: the change is not sent. The reply lists the
  links, or names the only one: *Say "delete approve" if you mean that one.*
  Only a link that has no name itself is taken anyway.
* **All of them**: the LLM sets ``target.removeAll`` when the user asks to
  remove every link between two elements. The agent sends one removal per link,
  without that field. It does not apply to a relationship given only by its name.
* **Within one batch**: a link renamed earlier also goes by its new name. A link
  added earlier has no id yet, so its change is sent with the name only. A
  removal said twice, or of a link that goes with a removed element, is left out.

The editor changes nothing when the id it gets is no longer in the diagram. An
editor that does not know a field ignores it and finds the link by its two ends.

assistant_message
~~~~~~~~~~~~~~~~~

Text-only message displayed in the chat panel.

.. code-block:: json

   {
     "action": "assistant_message",
     "message": "The User class represents authenticated users in the system."
   }

Streaming Protocol
~~~~~~~~~~~~~~~~~~

For long LLM responses, the backend streams text chunk-by-chunk:

.. code-block:: json

   {"action": "stream_start", "streamId": "abc12345"}
   {"action": "stream_chunk", "streamId": "abc12345", "chunk": "The class diagram ", "done": false}
   {"action": "stream_chunk", "streamId": "abc12345", "chunk": "represents the core ", "done": false}
   {"action": "stream_chunk", "streamId": "abc12345", "chunk": "domain model.", "done": false}
   {"action": "stream_done", "streamId": "abc12345", "fullText": "The class diagram represents the core domain model.", "done": true}

**Buffer threshold:** ~200 characters. Chunks are buffered until they reach this
threshold or hit a natural break (``.``, ``!``, ``?``, ``:``, newline), balancing
between WebSocket flood and perceived latency.

progress
~~~~~~~~

Loading/progress indicator update.

.. code-block:: json

   {
     "action": "progress",
     "message": "Generating class diagram...",
     "step": 1,
     "total": 3
   }

agent_error
~~~~~~~~~~~

Error payload sent when something goes wrong and the frontend should surface a
recovery affordance (for example an inline "Add your API key" button, which it
keys on ``rate_limit`` / ``auth_error``).

.. code-block:: json

   {
     "action": "agent_error",
     "errorCode": "rate_limit",
     "message": "We've hit the shared free usage limit for the AI service...",
     "suggestedRecovery": "Add your own API key",
     "retryable": true
   }

The editor's "Try again" chip appears when ``retryable`` is true and
``suggestedRecovery`` is set, and sends that text as the next prompt.

Most structured errors are instead sent as an ``assistant_message`` carrying
the same fields plus ``"error": true`` — see ``build_error_response()`` in
``src/common/errors.py``:

.. code-block:: json

   {
     "action": "assistant_message",
     "error": true,
     "errorCode": "parse_error",
     "message": "I had trouble structuring that response.",
     "suggestedRecovery": "try rephrasing your request more specifically",
     "retryable": false,
     "diagramType": "ClassDiagram"
   }

Error codes
^^^^^^^^^^^

``ErrorCode`` in ``src/common/errors.py``. Values are lowercase snake_case. Each code
carries a default user-facing message, a recovery hint, and a ``retryable``
flag that the caller may override.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Error Code
     - Retryable
     - Description
   * - ``llm_failure``
     - yes
     - The AI service is temporarily unavailable
   * - ``parse_error``
     - yes
     - The model returned something that could not be structured
   * - ``validation_error``
     - yes
     - The generated model had structural issues
   * - ``schema_error``
     - —
     - Structured output failed schema validation
   * - ``generation_error``
     - —
     - Generation failed for another reason
   * - ``generation_handler_error``
     - —
     - The generation handler raised
   * - ``timeout``
     - yes
     - The request was too complex to process in time
   * - ``output_truncated``
     - yes
     - The model's answer hit the token cap and was cut off
   * - ``input_too_long``
     - —
     - The request exceeded the model's context window
   * - ``rate_limit``
     - yes
     - Provider rate limit or shared quota reached. On the user's own key it
       always arrives as ``agent_error`` naming the key: a rate limit is retryable
       and says to wait, with no ``suggestedRecovery``; an exhausted account
       (``insufficient_quota``, ``billing_hard_limit_reached``, or Anthropic's 400
       on credit or usage limits) is not retryable and says to add credit or use
       a different key
   * - ``auth_error``
     - —
     - The API key was rejected. The provider refusing the user's own key (401
       or 403) always arrives as ``agent_error``, not retryable, telling them to
       change the key; a refused server key is an outage and says so
   * - ``model_unavailable``
     - no
     - The provider answered 404: the model is retired or misspelled. On the
       user's own key it always arrives as ``agent_error`` and says to pick
       another model with the key icon. On the server key the message says the
       server's model setting must change (tell the administrators): a modeling
       operation and a file conversion send it as ``agent_error`` (the file
       conversion reply also carries ``code: file_conversion_error``), while a
       streamed reply and a UML answer carry the same text as an ordinary reply
       (``stream_chunk`` / ``assistant_message``) with no ``errorCode``
   * - ``context_error``
     - —
     - Required workspace context was missing or unusable
   * - ``unsupported``
     - —
     - The request asks for something the agent does not support
   * - ``prerequisite_missing``
     - —
     - A generator's required diagram does not exist yet
   * - ``handler_missing``
     - —
     - No handler registered for the target diagram type
   * - ``usage_cap``
     - yes
     - The connection or its address used its share of the server key for the
       current window (:ref:`chat-caps`). Always an ``agent_error``, sent
       when the message arrives or when its turn starts, before the turn's
       body calls a model. It carries ``retryAfterSeconds`` (when the sender
       is under the caps again) and, for a request with a ``turnId``, that
       ``turnId`` with its ``replySeq``; no ``suggestedRecovery``, since
       retrying at once is refused again
   * - ``unknown``
     - —
     - Unclassified failure

create_diagram_tab
~~~~~~~~~~~~~~~~~~

Create a new tab for a diagram type. Emitted when the user answers a
replace/keep confirmation with "new tab"; the injection payload that follows
carries ``replaceExisting: true`` so it fills the freshly created tab.

.. code-block:: json

   {
     "action": "create_diagram_tab",
     "diagramType": "ClassDiagram"
   }

trigger_generator
~~~~~~~~~~~~~~~~~

Trigger code generation from the current model. The frontend should invoke the
appropriate generator with the provided config.

.. code-block:: json

   {
     "action": "trigger_generator",
     "generatorType": "django",
     "config": {
       "project_name": "hotel_app",
       "app_name": "core_app",
       "containerization": false
     },
     "message": "Starting **django** code generation — this may take a moment."
   }

``config`` holds what the user named and what the generator needs, and is empty
when that is nothing. The editor then adds the options the project keeps from
its Generate dialog (``settings.generatorOptions`` in the project snapshot). For
``django``, ``backend`` and ``web_app``, a config that is not empty already carries them.
Sign-in is ``accounts: true`` (``web_app``, ``backend``); Docker files are
``docker`` (``web_app``, ``backend``) or ``containerization`` (``django``), true or
false. ``web_app``, ``backend`` and ``rest_api`` take ``http_methods`` (``["GET"]``
is a read-only API); ``web_app`` and ``backend`` also take ``tests``,
``extra_routes`` and ``list_search``. All are BESSER's own option names; one the message does not state is left out.

trigger_export
~~~~~~~~~~~~~~

Trigger model export.

.. code-block:: json

   {
     "action": "trigger_export",
     "format": "json",
     "message": "Exporting your project as **JSON** — the download should start shortly."
   }

trigger_deploy
~~~~~~~~~~~~~~

Open the deploy dialog on the frontend.

.. code-block:: json

   {
     "action": "trigger_deploy",
     "platform": "render",
     "config": {},
     "message": "Opening the **Deploy to Render** dialog..."
   }

trigger_github_save
~~~~~~~~~~~~~~~~~~~

"Save to GitHub" / "push the app to my repo" (no hosting word). The editor
opens the push dialog of the project's last Spec-Driven run, else its own
Save to GitHub (signing in first when needed). An editor older than this
action ignores it.

.. code-block:: json

   {
     "action": "trigger_github_save",
     "message": "Opening **Save to GitHub**..."
   }

trigger_smart_generator
~~~~~~~~~~~~~~~~~~~~~~~

Hand off to the LLM-authored **Spec-Driven Agent**. Emitted when the request names a
stack BESSER has no deterministic generator for, or a BESSER stack plus
extras its generator has no option for (JWT, roles, migrations, tests, …).
Built by ``build_trigger_smart_generator_payload()`` in
``src/codegen/smart_generation_handler.py``.

.. code-block:: json

   {
     "action": "trigger_smart_generator",
     "instructions": "Rails 7 with PostgreSQL via Active Record and Devise auth",
     "provider": "anthropic",
     "message": "Starting the Spec-Driven Agent…"
   }

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Description
   * - ``instructions``
     - The polished prompt for the generator. Required — the frontend aborts
       on an empty value. Names the stack and any non-functional requirements
       the user mentioned; it does **not** restate the class diagram, which
       the generator already has. When the user's own request is attached it
       follows the notes under ``## The user's original request, verbatim``,
       and each later message of the user under ``## Subsequent user request,
       verbatim``; the last such section is the user's newest message, in their
       words (BESSER reads these headings, ``src/prompts/spec_driven.py``). A
       message that only asks to retry, continue or fix earlier work is sent
       there but not kept in the project's request; a bare command ("generate
       the app", "continue") sends the earlier request unchanged. A "Starting
       point" section comes before the user's request.
   * - ``provider``
     - Suggested provider: the provider of the user's own key when it is
       ``anthropic`` or ``openai``, else ``anthropic``. The frontend's BYOK
       selection overrides it.
   * - ``mode``
     - Optional. ``"generate"`` rebuilds instead of continuing from the
       existing app; sent when the user asks to start the app over
       (``start_over``) or to discard the app a linked GitHub repo holds, after
       a confirmation that says earlier changes are dropped. Without it the
       frontend decides.
   * - ``remember_newest``
     - Optional, sent only as ``false``: the last ``## Subsequent user
       request, verbatim`` section is a message the assistant did not remember
       because it states nothing new: a retry or fix it recognises, or one the
       classifier marked so (``states_requirements``). The frontend does not keep that section as part of the project's
       request and tells the backend the follow-up states nothing new. An
       editor that does not know the field drops it and behaves as before.
   * - ``primaryKindOverride``
     - Optional, ``"class"`` when the project has a class diagram: the run is
       driven by it. The frontend sends it to BESSER as
       ``primary_kind_override``.
   * - ``message``
     - A neutral banner that names neither mode, since the frontend picks
       edit or rebuild after receiving the action. Current editors replace it
       with a line for the mode they picked.

The action names no model: the run uses the model the user picked in the
editor, else the BESSER backend's default for the provider (the deployment's
model catalog first, see ``BESSER_MODEL_CATALOG`` in :doc:`configuration`).

The Spec-Driven Agent itself does **not** run over this WebSocket — the
frontend calls the BESSER backend's spec-driven HTTP/SSE endpoints with the
user's key. This action only hands it the instructions.

trigger_github_import
~~~~~~~~~~~~~~~~~~~~~

Resume work on a project that was previously generated and pushed to GitHub.
The agent never touches GitHub itself: the frontend calls the backend's import
endpoint, loads the returned project, and arms the incremental-modify
machinery.

.. code-block:: json

   {
     "action": "trigger_github_import",
     "owner": "besser-pearl",
     "repo": "my-generated-app",
     "branch": null,
     "message": "Importing **besser-pearl/my-generated-app** from GitHub..."
   }

``branch`` is ``null`` when the user named none; the backend then uses the
repository's default branch.

.. note::

   The classifier decides the route: only a ``generation_intent`` verdict with
   ``generation_route`` ``other`` (continue from a repository) imports. The
   agent then reads owner, repository and branch from the message. A URL in a
   save, a generate-and-push or a request citing a repository as an example
   imports nothing.

auto_generate_gui
~~~~~~~~~~~~~~~~~

Deterministically build the GUI diagram from the class diagram — one page per
class, no LLM call. The frontend does the building via
``autoGenerateGUIFromClassDiagram``; ``message`` confirms completion and names
the pages that were created.

.. code-block:: json

   {
     "action": "auto_generate_gui",
     "diagramType": "GUINoCodeDiagram",
     "message": "I created screens for Book, Author and Member.",
     "suggestedActions": [
       {"label": "Generate the web app", "prompt": "generate the web app"}
     ]
   }

undo_last_change
~~~~~~~~~~~~~~~~

The user asked, in any words or language, to take back the assistant's last
change as a whole (the classifier's ``undo_last_change``). Sent only when the
request carried ``context.supportsUndo``:

.. code-block:: json

   {"action": "undo_last_change"}

It carries no message: only the editor knows what the last change was, in which
diagrams, and what the user has changed since. It undoes that change, asks the
user where both changed the same element, and writes the reply. "Undo the due
date" names one part of a change and stays an ordinary ``modify_model`` edit.

show_trace
~~~~~~~~~~

Follows the ``stream_done`` of an answer to a trace question
(``traceability_question_intent``) when the answer centres on one view or one
artifact. The frontend renders it as a button opening the editor's
Traceability page on that view (and artifact):

.. code-block:: json

   {"action": "show_trace", "view": "lineage", "artifactId": "a-book",
    "message": "Open the lineage of Book"}

* ``view`` — ``lineage`` | ``coverage`` | ``timeline``: the classifier's
  ``trace_view`` verdict; ``lineage`` when the classifier gave none but the
  question names one artifact. No view and no artifact: no ``show_trace``.
* ``artifactId`` — optional. Only ever the ``artifactId`` of an entry of the
  request's ``traceDigest.focus`` when it holds exactly one (the editor has
  already matched the message); absent when it holds several. Never taken from
  the model's answer or the message text.
* ``message`` — a short button label in the user's language; not recorded in
  the conversation memory. Its template is translated with a slot for the
  element name, which is put in afterwards (never translated; one cached
  translation per view and language).

Not sent when the answer failed (the provider raised, refused, was cut off or returned
nothing; the stream then carries the error text) or when the request carried no
``traceDigest``. Without a ``traceDigest``, an explicit trace question (generated
code, out of date, requirement coverage, who / when, the project's history) gets
a fixed ``assistant_message`` with no LLM call. With ``traceabilityEnabled: true``
it says recording is on but nothing is recorded or loaded yet; otherwise it says
recording is off, nothing is recorded yet or the record is not loaded yet, and to
check or turn it on in the Traceability page. A design-rationale or summary
question about the model ("why does Book have an Author association?") gets the
describe-model answer, from the current model.

Message Flow Examples
---------------------

Simple Class Creation
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   Frontend → Backend:
     { "action": "user_message", "message": "create a User class with id and email",
       "context": { "activeDiagramType": "ClassDiagram" } }

   Backend → Frontend:
     { "action": "progress", "message": "Generating class diagram..." }
     { "action": "inject_element", "diagramType": "ClassDiagram",
       "element": { "className": "User", "attributes": [...] },
       "message": "Created the User class." }

Multi-Step: Create Model → Generate Code
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   Frontend → Backend:
     { "message": "create a library system and generate django" }

   Backend → Frontend:
     { "action": "progress", "message": "Thinking about your Class Diagram design..." }
     { "action": "inject_complete_system", "diagramType": "ClassDiagram",
       "systemSpec": { ... } }
     { "action": "assistant_message",
       "message": "Your model is ready. Shall I generate the Django project?",
       "suggestedActions": [ { "label": "Generate", "prompt": "generate" } ] }

   Frontend → Backend:
     { "message": "generate" }

   Backend → Frontend:
     { "action": "trigger_generator", "generatorType": "django",
       "config": { "project_name": "library", "app_name": "library_app",
                   "containerization": true } }

.. important::

   A mixed "design X **and** generate Y" plan deliberately **pauses** after the
   modeling step instead of running the generator straight through. The
   generator is stashed behind ``PLAN_GENERATION_CONFIRM_FLAG`` and only runs
   once the user explicitly confirms, so a user who only wanted the model does
   not get a code-generation run they never asked for.

   Generators with required config (``sql`` needs ``dialect``, ``sqlalchemy``
   needs ``dbms``, ``qiskit`` needs ``backend`` and ``shots``, ``export`` needs
   ``format``) ask for those values in the same way before the
   ``trigger_generator`` payload is emitted; ``GENERATOR_REQUIRED_FIELDS`` in
   ``src/codegen/generation_handler.py`` is the source of truth.

Streaming Response (Help/Explanation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   Frontend → Backend:
     { "message": "explain what is an association in UML" }

   Backend → Frontend:
     { "action": "stream_start", "streamId": "a1b2c3d4" }
     { "action": "stream_chunk", "streamId": "a1b2c3d4",
       "chunk": "An association in UML represents..." }
     { "action": "stream_chunk", "streamId": "a1b2c3d4",
       "chunk": "a structural relationship between..." }
     { "action": "stream_done", "streamId": "a1b2c3d4",
       "fullText": "An association in UML represents a structural..." }
