Diagram Handlers
================

The diagram handler system is the core of the Modeling Agent. Each supported
diagram type has a specialized handler that inherits from ``BaseDiagramHandler``
and implements type-specific generation logic. For the Pydantic schemas each
handler uses, see :doc:`schema`. To add a new handler, see
:doc:`contributing/howto_guides`.

.. contents:: On this page
   :local:
   :depth: 2

Handler Class Hierarchy
-----------------------

.. code-block:: text

   BaseDiagramHandler (abstract)
   │
   ├── ClassDiagramHandler          # UML class diagrams            → "ClassDiagram"
   ├── ObjectDiagramHandler         # UML object diagrams           → "ObjectDiagram"
   ├── StateMachineHandler          # UML state machines            → "StateMachineDiagram"
   ├── AgentDiagramHandler          # BESSER agent diagrams         → "AgentDiagram"
   ├── GUINoCodeDiagramHandler      # GrapesJS GUI models           → "GUINoCodeDiagram"
   ├── QuantumCircuitDiagramHandler # Quirk quantum circuits        → "QuantumCircuitDiagram"
   ├── BPMNDiagramHandler           # BPMN process diagrams         → "BPMN"
   ├── UserProfileDiagramHandler    # BESSER user-profile models    → "UserDiagram"
   ├── ComponentDiagramHandler      # UML component diagrams        → "ComponentDiagram"
   └── DeploymentDiagramHandler     # UML deployment diagrams       → "DeploymentDiagram"

.. note::

   The string on the right is the value returned by ``get_diagram_type()`` —
   the **WME storage-bucket token**, which is what the protocol, the factory
   and ``SUPPORTED_DIAGRAM_TYPES`` all key on. Two of them do not follow the
   ``<Name>Diagram`` convention: BPMN's token is ``"BPMN"`` (the editor's
   converter sets ``model.type`` to ``"BPMNDiagram"`` itself),
   and the User Profile handler's token is ``"UserDiagram"``.

BaseDiagramHandler
------------------

**Location:** ``src/diagram_handlers/core/base_handler.py``

Abstract base class providing shared infrastructure for all handlers.

Abstract Methods (must override)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Method
     - Description
   * - ``get_diagram_type() -> str``
     - Return the diagram type string (e.g., ``"ClassDiagram"``)
   * - ``get_system_prompt() -> str``
     - Return the LLM system prompt for this handler
   * - ``_build_system(request, model, *, prepared, **kw) -> dict``
     - LLM call, repair and reply envelope for a complete diagram
   * - ``_build_modification(request, model, *, prepared, **kw) -> dict``
     - LLM call, validation and ``modify_model`` envelope for an edit

Template Methods
~~~~~~~~~~~~~~~~

The public entry points are template methods on the base class. Each runs
the handler's ``_prepare_*`` hook (everything before the LLM call: prompts,
model normalisation) and then its ``_build_*`` hook (LLM call, repair,
reply), and turns the failures of ``_build_*`` into replies, so a
handler only writes the part that differs. An exception raised by
``_prepare_*`` is not caught: it propagates to ``model_operations``, whose
error reply answers it. ``_prepare_*`` returns what ``_build_*`` needs, which
every later hook receives as ``prepared``, or a ``ReplyNow(reply)`` to answer
without an LLM call (the class duplicate-association-end repair). Every hook
takes the entry point's arguments.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Entry point
     - Hooks
     - Failure replies (overridable)
   * - ``generate_complete_system(request, model, **kw)``
     - ``_prepare_system``, ``_build_system``
     - LLM failure: ``_system_failure_reply`` (``_SYSTEM_FAILURE_MESSAGE``,
       ``_LLM_FAILURE_CODE``); other exception: ``_system_crash_reply``
       (``_SYSTEM_CRASH_MESSAGE``, ``generation_error``; nothing is applied)
   * - ``generate_modification(request, model, **kw)``
     - ``_prepare_modification``, ``_build_modification``
     - LLM failure: ``_modification_failure_reply`` (``_MODIFY_FAILURE_MESSAGE``,
       ``_MODIFY_FAILURE_CODE``); other exception: ``_modification_crash_reply``
       (``generate_fallback_modification(request)``, which a handler needs
       only while it keeps this default)

An LLM failure is any ``LLMPredictionError``, model refusals included
(``_error_response`` turns a refusal into the ``model_refusal`` reply). The
Quantum Circuit modification replies, failures included, carry the model
being edited, which their reply hooks take from ``prepared``; a GUI
modification carries it only when it changed something. Handlers
are singletons shared by every session, so per-request values travel through
``prepared`` and locals, never handler attributes. Reply envelopes are built
with ``protocol.actions`` (see :doc:`websocket_protocol`).

Shared Concrete Methods
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Method
     - Description
   * - ``_execute_modification()``
     - Structured modification call, ``modify_model`` envelope and friendly
       message, shared by every ``_build_modification``. A change to an
       attribute or method names the member and its owner ("Updated attribute
       **aliases** in **Brand**.", ``_describe_member_change``). A handler
       whose ``_known_member_names`` indexes the model (the class diagram)
       quotes a member name only when it is an identifier or a member of the
       model, so prose or garbled tokens the model wrote into a name field are
       never repeated; other handlers quote names as written. Any other action
       names its target (``_build_mod_target_name``)
   * - ``predict_with_retry()``
     - Free-text LLM call with jittered exponential backoff. Routed through
       the user's BYOK client when one is active for this request.
   * - ``predict_structured()``
     - OpenAI Structured Outputs call validated against a Pydantic schema.
       Omits ``temperature`` and passes ``reasoning_effort`` for gpt-5 /
       o-series models.
   * - ``predict_two_pass_structured()``
     - Two-pass generation: free-text reasoning, then a structured pass.
       Skips the reasoning pass for raw requests shorter than
       ``_TWO_PASS_MIN_LENGTH`` (250 chars).
   * - ``_error_response()``
     - Standard error format with ``retryable`` flag

Retry Strategy
~~~~~~~~~~~~~~

- **Handler retry:** ``predict_with_retry()`` runs ``1 + max_retries``
  attempts (default 1 retry) with jittered exponential backoff.
- **Shared-client retry:** underneath that, the shared server LLM's SDK client
  is patched once (``src/llm/retry.py``) to retry transient upstream
  failures — 429 and 5xx — up to ``MAX_ATTEMPTS = 4`` with a bounded backoff
  (~5 s worst case). Non-429 4xx responses fail fast.
- **Fallback:** graceful degradation through multiple levels (primary LLM →
  self-correct / JSON repair → type-specific fallback → error response with
  ``retryable``).

ClassDiagramHandler
-------------------

**Location:** ``src/diagram_handlers/types/class_diagram_handler.py``

Generates UML class diagrams with classes, attributes, methods, and relationships.

Features
~~~~~~~~

- **Domain Pattern Injection:** Detects 10 pre-defined domain patterns (ecommerce,
  hospital, university, etc.) and injects expert knowledge into the prompt.
- **Two-Pass Generation:** Pass 1 produces free-text reasoning; Pass 2 produces
  structured JSON.
- **Validation Loop:** LLM self-critique to catch structural issues.
- **Incremental Fallback:** If the model's answer for the full diagram is unusable, generates
  class-by-class: one attempt per call, at most ``_FALLBACK_MAX_CLASSES`` (6) classes, so
  at most 7 calls, and a stop after two failed classes in a row. The reply names the classes
  it did not get to. When no class comes back, or on a crash, a provider outage or a rejected
  request (4xx), it applies nothing.
- **Schema-Enforced Naming:** Class names capped at 30 chars, attribute/method names
  at 50 chars via Pydantic ``max_length``; a class rename through ``changes.name``
  (member-sized) keeps the class cap via ``cap_class_renames``. Prevents runaway LLM names.
- **Missing Targets:** An edit whose attribute or method is not on the class it
  names, nor on that class's generalization line, is dropped
  (``_drop_phantom_target_ops``, ``_members_by_class``); the editor would take a
  member whose name merely contains the wanted one. When another class has it,
  the reply is "**Customer** has no **name** field to remove. It has
  **fullName**: say so if you meant that one." For a class the model does not
  have, a member counts as missing when no class has it. The member is looked up
  as the editor does: by
  ``target.attributeName`` / ``methodName``, then ``changes.name`` (a removal: the
  target only). The reply is "I couldn't find a **x** field to …", or "I couldn't
  tell which attribute of **Class** to …" when the name is not a name. Classes,
  abstract classes, interfaces and enumerations all count as existing, and the
  rest of the reply describes only the operations that remain.
- **Edits Are Checked Before They Are Sent:** ``_check_edits``
  (``class_edit_checks.py``) reads the edits of an answer in the order the editor
  applies them, against the model and the edits before them. Types and defaults
  are judged by the model as it is after all edits, so an attribute may come
  before the enumeration it is typed by. It repairs what has
  one right reading: a name of a new class, attribute or method becomes an
  identifier (names of existing elements are never touched), a multiplicity is
  read like one of a new diagram (``many`` -> ``0..*``), and an enumeration
  "added" under the name of one the diagram has becomes the addition of its
  values, and a constraint given under the name of one its class has replaces
  that one (the old block is removed first; there is no edit of a constraint's
  text). It takes out, with a sentence that says why: an attribute, method,
  constraint or relationship on a class that does not exist (the editor would
  create an empty class for a link, and refuse the rest), an attribute the
  class already has (the editor skips it while the reply said "Added"), an
  attribute typed by a class or by a type the diagram does not have, a second
  identical link between two classes, a rename to the name of another class, an
  inheritance that closes a circle, a constraint that is not OCL, a default that
  does not fit the type of its attribute (the attribute stays, without it), an
  edit that sets nothing, and a class made abstract that already is. A name
  given twice inside a new class or enumeration is added once, and an
  enumeration "added" under the name of a class turns that class into it, or the
  reply says what stands in the way. At the end ``_settle`` repairs what the
  edits leave behind on other elements and would make BESSER refuse the diagram:
  a default whose value or type is gone, an attribute typed by a deleted
  enumeration, a method type BESSER cannot read.
- **An Edit Of A Relationship Is Turned To The Stored Direction:** a link is
  found whichever way round the model names its two classes, but the editor
  applies ``sourceMultiplicity``, ``targetMultiplicity`` and ``roleName`` to the
  ends as drawn. ``_orient_relationship_edits`` exchanges the classes and the
  multiplicities of an edit written the other way round. A role that then
  belongs to the source end (also when the model names the link by that end's
  role) is not sent, since the editor renames the target end only, and the reply
  says where to rename it (the edit schema has ``sourceRole`` for that end, so the
  model can name it; it is held back until the editor applies it). A change to a kind whose ends differ (inheritance,
  composition, aggregation) written the other way round becomes a removal and a
  new relationship in the direction asked for; the end it points at keeps its
  role, and the reply says that the other end lost its name. When that direction
  would give a part several wholes, the kind changes in place instead and both
  ends keep their names. A target written
  with accents (``Élève``) finds the element stored with plain letters
  (``_find_plain_spellings``). A new association with a side left
  blank gets ``0..*`` there, as a new diagram does.
- **One Correction Call, Only For The Wrong Part:** when a part that was taken
  out is one the model may know better (a class to add first, a relationship
  instead of an attribute, a name it made up, an edit it wrote in a form that
  cannot be read), the model is asked once more. The second request is the
  first one plus ``correction_request``: the edits that are kept and the reasons
  of those that are not, so both calls share their beginning and the answer
  holds only the replacements. The kept edits are sent first, then the new
  ones, then the refused ones that nothing replaces and that can be applied by
  now (the second answer added the class they need); a refused edit is applied,
  replaced by an edit for the same part, or told. If the second call fails, the
  kept edits are still sent. A missing element whose name the user wrote (unless
  it is a form of a name the diagram has: "Customers" for ``Customer``), a
  duplicate and a rename clash are told to the user without a second call.
- **The Reply Is Written Last, From The Edits That Are Sent:** after every guard
  has run, each edit becomes one sentence with the values it sets
  (``_describe_modification``): "Updated attribute **age** in **Customer**:
  optional, from 18 to 130.", "Added an association **Order** (0..*) →
  **Product** (1..*), named **items**.", "Removed **Order** and its 1
  relationship (with **Customer**).", "Added value **REFUNDED** to
  **OrderStatus**." (a value of an enumeration is not called an attribute).
  A refactoring keeps its own sentence and no longer hides the other edits of
  the batch. Nothing in the reply is taken from the model's prose.
- **Compact Edits:** with ``BESSER_AGENT_COMPACT_SPEC`` on (the default), and
  where the provider enforces the schema (structured outputs: there every key of
  the long form is written, set or not), the
  model answers an edit through ``CompactClassModificationResponse``: ``target``
  and ``changes`` are lists of ``{field, value}`` pairs holding only the fields
  that are set, and the members of a new class are the strings of the compact
  class schema. ``expand_compact_modifications`` turns the answer into the
  canonical ``ClassModificationResponse``, whose validators then run; every
  guard above works on the canonical form. Under strict structured outputs one
  ``add_attribute`` is about 70 tokens instead of about 220 and the schema sent
  with every call about 940 tokens instead of about 4,100. A model that only reads the schema as
  text (JSON mode: a user's Anthropic, Mistral or custom key) leaves unset keys
  out by itself and keeps the long form (``_answers_compact``). When nothing of
  a compact answer can be read, the request is made once more in the long form,
  which the correction call then uses too: three calls at most.
- **What The Edit Call Reads:** the summary of the diagram
  (``_summarize_class_diagram``) writes an attribute as ``name: type`` with marks
  only for what it carries, in the notation of the compact schema: ``/`` derived,
  ``- `` private, ``(n)`` maximum length, ``(precision,scale)`` digits,
  ``[min..max]`` value range, ``?``
  optional, ``!`` identifier, ``{id}`` primary key, ``= value`` default. A
  relationship lists each end as ``Class multiplicity role <name>`` and names its
  association class. ``CLASS_MODEL_NOTATION`` in the edit prompt explains it.
  Before, flags, defaults, visibility, end roles and association classes were
  not shown, so "remove the default" or "make it required again" were edits on
  something the model could not see.
- **Next Steps From The Change:** after an edit, ``get_change_suggestions``
  (``conversation/suggestions.py``) offers what the edits that were sent leave
  open, ahead of the general chips: a new class nothing links yet ("Connect
  Invoice"), an enumeration no attribute uses yet, and, in a project with
  screens, a page for a new class or showing a new attribute.
- **OCL Constraints:** The model summary lists every OCL constraint, one per
  ``context`` block (a box may hold several), under its label: the block's own
  name, else ``Class::op pre`` / ``Class inv`` (``ocl_constraint_blocks``). A
  ``remove_element`` with ``target.constraintName`` removes that block only, never
  its class; the editor deletes the box once it is empty. A label not in the model
  is dropped with "I couldn't find an OCL constraint named **x** to remove."
- **Repairs Of A New Diagram That Changed:**
  two relationships may share a name (the role of the target end: ``customer``
  from Order and from Review); the step that renamed the second one is gone, as
  it broke the rules that read it. Parallel associations are merged only when
  they restate one fact: links whose end carries two different names of its own,
  or whose four named ends differ where one end is "many" in one link and "one"
  in the other, or that are written in the same direction with a named end beside
  the plain one and another count there (``room`` 1, ``backupRoom`` 0..1), stay
  apart (``_are_different_facts``). A class with two parents
  that share an ancestor is multiple inheritance as written and is not turned
  round. A name with accented Latin letters gets their base letters (``Élève`` ->
  ``Eleve``, ``Straße`` -> ``Strasse``), on both ends of a relationship and in the
  rules that read the name; quoted values in a rule stay.
- **Steps Of One Message:** a later step of the same message reads the class
  diagram as the earlier step left it: a new diagram is copied with the role and
  multiplicity of both ends of each relationship (``_relationships_from_spec``),
  and the edits of a class step are applied to the class metadata the screen step
  reads (``apply_class_edits``).
- **Merge, Split, Extract:** the members that move keep every stored flag,
  the primary key and the identifier included; a primary key that moves into a
  class which has one stays an identifier.
- **Existing Classes:** A class given by its element id in ``className`` /
  ``sourceClass`` / ``targetClass`` is replaced by its name (the editor finds
  classes by name). An ``add_class`` of a class the diagram already has (the
  editor would skip it, members and all) becomes ``add_attribute`` /
  ``add_method`` for the members neither the class nor its generalization line
  has, without a surrogate ``id``; the reply says when nothing was new. Left as
  is for an enumeration and when the batch removes or renames the class first.
- **Identifiers Stay Required:** ``modify_attribute`` with ``isOptional: true``
  on an attribute marked ``isId`` / ``isExternalId`` keeps it required (an
  optional identifier fails validation) and the reply says how to remove the
  identifier mark first, unless the same edit removes that mark. An optional
  attribute made an identifier also gets ``isOptional: false``, and making an
  attribute the primary key (``isId``) clears the class's previous one with an
  added ``modify_attribute``; the reply names both repairs.
- **Value Ranges:** an ``int`` or ``float`` attribute can carry an inclusive
  range, ``minValue`` and/or ``maxValue`` (both optional, either one alone).
  The prompts tell the model that a plain lower or upper bound on one such
  attribute ("age must be at least 18", "a rating is between 1 and 5") is a
  range of that attribute, not an OCL invariant, even when the user calls it a
  constraint; OCL stays for the other rules. ``AttributeSpec`` and
  ``ClassModificationChanges`` drop a range the attribute's type cannot carry
  (anything but ``int`` / ``float``, a fractional bound on an ``int``, a
  minimum above the maximum) and log a warning for it, the compact encoding
  writes it as a suffix (``age: int [0..130]``, ``[18..]``, ``[..100]``; read
  before or after a ``= default``), and the model description the LLM reads
  shows it the same way, by the same rule (``clean_value_range``). A stored
  bound that is not a number is ignored with a warning. Refactorings that move
  an attribute carry its range. For ``add_attribute`` /
  ``modify_attribute`` the handler also checks the bounds against the attribute
  in the model (its stored type and its other bound): a bound that breaks a rule
  is removed from the op, an op left with no change is dropped, and the reply
  says why. ``null`` leaves a bound as it is; removing a range is not an
  assistant action.
- **Precision And Scale:** a ``float`` attribute can carry ``precision`` (digits
  in all, at least 1) and ``scale`` (how many of them come after the point, 0 to
  ``precision``; without it none do). Both are left out of the spec when nobody
  stated them. The schemas read them from the fields or from the type
  (``price: float(10,2)``, as the model description writes it) and keep them as
  written; the handler judges them (``_keep_digits_valid``, and
  ``_keep_new_digits_valid`` for new classes) with the type and the other number
  the attribute has. A pair that does not fit is taken out and the reply says
  why. ``precision: 0`` in a ``modify_attribute`` removes both.
- **Maximum Length:** a ``str`` attribute can carry a maximum number of
  characters, ``maxLength`` (optional; a whole number of at least 1). The
  prompts tell the model that a stated character limit on one such attribute
  ("name is at most 50 characters") is the length of that attribute, not an OCL
  invariant. ``AttributeSpec`` and ``ClassModificationChanges`` drop a length
  the attribute's type cannot carry (anything but ``str``, a number below 1)
  and log a warning for it (``clean_max_length``), the compact encoding writes
  it after the type (``name: str(50)``), and the model description the LLM reads
  shows it the same way. Refactorings that move an attribute carry its length.
  For ``add_attribute`` / ``modify_attribute`` the handler also checks the
  length against the attribute in the model (its stored type): a length that
  breaks a rule is removed from the op, an op left with no change is dropped,
  and the reply says why. In ``modify_attribute``, ``0`` removes the length and
  the reply says so; ``null`` leaves it as it is.
- **Edits That Change Nothing:** a ``modify_attribute`` with no change, or only
  values the attribute already has, is dropped and the reply says nothing
  changed, instead of confirming it.
- **Literal Action Types:** Modification actions (``add_class``, ``modify_attribute``,
  etc.) are ``Literal`` types — the LLM cannot hallucinate invalid actions.
- **Enum Type Safety:** The LLM prompt requires every referenced enum type
  (e.g. ``OrderStatus``) to be created as an Enumeration in the same response.
- **Requirements and their realizations:** for a project that records traces
  (``context.traceabilityEnabled``, passed as ``record_requirements``), a complete
  system built from the user's own message (``raw_request``) first extracts the requirements that
  message states, one call on the ``MODEL_GENERATION_SMALL`` tier
  (``diagram_handlers/types/class_diagram_requirements.py``, prompt in
  ``prompts/requirements.py``). An item whose ``quote`` is not in the message, or
  is longer than ``MAX_REQUIREMENT_CHARS``, is dropped; the list is then capped at
  ``MAX_REQUIREMENTS``. The requirements of a kind a class diagram can realize
  (``data`` to ``action``) are appended, numbered, to the structured pass's
  request, never to the cached system prompt, and the model reports in
  ``realizations`` which elements realize each one (``'Room.number'``,
  ``'Booking.checkOut()'``, ``'inv guestsWithinCapacity'``); each listed one adds
  ``REALIZATION_TOKENS_PER_REQUIREMENT`` to that pass's completion budget. Those
  references are resolved against the final spec after every guard, and both
  lists ride on the ``inject_complete_system`` reply for the editor's trace, with
  the extraction's LLM in ``requirementsModel`` (see :doc:`websocket_protocol`).
  A failed extraction, a reply cut off at the token cap included, only logs a
  warning: the diagram is built without requirements.

Guards after generation
~~~~~~~~~~~~~~~~~~~~~~~

``_build_system`` runs deterministic guards on the structured output before it
is sent to the editor. Each one repairs a model that would fail validation or
break code generation; none decides what the user wanted modeled. Three rules
hold for the guards below:

- an id attribute the request names as written (``customerId``,
  ``customer_id``) is the user's field and is left alone;
- a member an OCL constraint or a method body reads is neither removed nor
  renamed, unless the constraint certainly does not fit the spec
  (``_mismatched_constraints``: it reads ``self.<name>`` that no member, end
  or class of the context's generalization line has, or applies ``->`` to a
  class name). The reply names such rules so the user can correct them;
- running the guards on their own output changes nothing
  (``tests/test_class_pipeline_idempotence.py``).

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Guard
     - What it does
   * - ``_rewrite_class_typed_attributes``
     - An attribute typed as a class, or as a collection of it
       (``List[Item]``), becomes an association, unless the owner already
       reaches that class through an end of that name. A type naming
       nothing becomes ``String``.
   * - ``_fix_inverted_inheritance``
     - Turns round a hierarchy stated backwards. Runs before the guards
       that read the direction of the hierarchy.
       A class with several unrelated parents may also be what the user asked for;
       one small call on the request tells the two apart.
   * - ``_rewrite_foreign_key_attributes``
     - A string or integer ``<x>Id`` / ``<x>_id`` is removed only when, among
       the ends of the owner and its ancestors, exactly one is named ``<x>``
       (or, when none is, exactly one reaches class ``<x>``), that end is
       to-one and required exactly when the attribute is, and ``<x>`` is not
       a class of the owner's own hierarchy. Every other ``<x>Id`` stays: an
       id beside a link with another role (an optional ``referredBy`` beside
       a required ``customerId``), beside a to-many link, beside two links,
       or naming a class the owner is not linked to, and an ``isExternalId``
       attribute. The guard never adds an association.
   * - ``_ensure_unique_association_ends``
     - One member per name: duplicate ends, and an end named like an
       attribute, get a ``_1`` suffix. Dropped instead: an integer attribute
       named like a to-one end, and a text attribute named like a to-many
       end of the class or an ancestor whose class keeps text (``tags: str``
       or ``List[str]`` beside ``tags`` to ``Tag``).
   * - ``_strip_surrogate_ids``
     - Removes an attribute named ``id`` unless the request asks for an id:
       the generators create the primary key, and the spec cannot mark an
       identifier. Also applied to a single class and to ``add_class``
       modifications.
   * - ``_unify_enum_literal_style``
     - An enumeration whose literals mix naming styles (``low``, ``Medium``,
       ``veryHigh``) gets them in UPPER_SNAKE_CASE, with the defaults typed
       by it and the literals its realizations name. Runs only when every
       diagram of the project is empty (``new_project``, set by
       ``model_operations`` from ``project_is_empty``): elsewhere a screen,
       object, state machine or stored record may name a literal. Left alone:
       an enumeration in one style, one whose new names would collide, and
       one an OCL constraint or method body names.

The reply (``_build_system_message``) explains each renamed association end:
which class's link to which class, its new name, and the attribute or link it
met (the first three; any others are counted).

StateMachineHandler
-------------------

**Location:** ``src/diagram_handlers/types/state_machine_handler.py``

Generates UML state machine diagrams with states, transitions, guards, and actions.

Features
~~~~~~~~

- **State Pattern Injection:** 8 behavioral patterns (order processing,
  authentication, task management, etc.)
- **Specialized Validation:** Checks for initial state and final state; orphan
  states (no incoming or outgoing transitions) are named in the reply, not wired.
- **Fallback:** Generates a minimal 3-state machine (initial -> active -> final).

State Patterns
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Pattern
     - State Flow
   * - ``order_processing``
     - new -> payment_pending -> confirmed -> shipped -> delivered
   * - ``authentication``
     - idle -> authenticating -> authenticated -> expired
   * - ``document_workflow``
     - draft -> review -> approved / rejected
   * - ``task_management``
     - todo -> in_progress -> review -> done
   * - ``booking_reservation``
     - requested -> confirmed -> checked_in -> completed
   * - ``user_registration``
     - initiated -> email_verification -> profile_setup -> active
   * - ``payment_processing``
     - initiated -> processing -> authorized -> captured
   * - ``support_ticket``
     - open -> assigned -> in_progress -> resolved -> closed

ObjectDiagramHandler
--------------------

**Location:** ``src/diagram_handlers/types/object_diagram_handler.py``

Generates UML object (instance) diagrams based on a ClassDiagram reference.

Features
~~~~~~~~

- **Class Reference Required:** Always resolves the ClassDiagram to use as a
  reference catalog for valid class names and attribute types.
- **Reference Catalog Extraction:** Builds a structured catalog of available
  classes, their attributes, and relationships.
- **Heuristic Value Generator:** Fills in the attributes the LLM left out. The
  attribute type decides the value (an ``int`` id gets ``1``, ``2``, ...); the
  words of the name are used only for text (e.g., ``email`` gets
  ``"book1@example.com"``).

AgentDiagramHandler
-------------------

**Location:** ``src/diagram_handlers/types/agent_diagram_handler.py``

Generates BESSER conversational agent diagrams with states, transitions, and
agent components (intents, LLMs, RAG databases, tools, skills, workspaces, GUIs).

Elements
~~~~~~~~

- **State:** Named state with ``replies[]`` (actions run on entry) and
  ``fallbackBodies[]`` (actions run when no intent matches). Each action has a
  ``text`` and a ``replyType`` (see below).
- **Initial:** Starting pseudo-element
- **Transition:** Links states; ``condition`` is ``when_intent_matched`` (with
  the intent name), ``when_no_intent_matched``, or ``auto``
- **Components:** Intents (``trainingPhrases[]``), LLMs, RAG databases, tools,
  skills, workspaces, and GUIs. They have no canvas bounds.

.. note::

   Components are read from the editor's ``components`` section. Older projects
   keep them in ``elements`` (intents on the canvas) or in a legacy top-level
   ``agentComponents`` map; all three are merged when reading
   (``agent_model_elements()`` in ``src/utilities/model_context.py``, in the
   order ``elements``, ``agentComponents``, ``components``; later sections win
   on duplicate ids).

Reply Types
~~~~~~~~~~~

``ReplyType`` in ``src/schemas/agent_diagram.py`` is the single source of truth
for both the schemas and the handler prompts.

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - ``replyType``
     - Purpose
     - Key fields
   * - ``text``
     - Scripted text reply (default)
     - ``text``
   * - ``llm``
     - LLM-generated reply
     - ``system_message``, ``llm_name``, ``inputPromptMode``,
       ``customInputPrompt``, ``storeInSession``, ``sendReply``
   * - ``llm_chat``
     - LLM reply with conversation history
     - same as ``llm``
   * - ``rag``
     - RAG knowledge-base lookup
     - ``ragDatabaseName``, ``llm_name``
   * - ``db_reply``
     - Database query
     - ``dbSelectionType`` (``default``/``custom``), ``dbCustomName``,
       ``dbQueryMode`` (``llm_query``/``sql``), ``dbOperation``
       (``any``/``select``/``insert``/``update``/``delete``),
       ``dbSqlQuery``, ``llm_name``
   * - ``code``
     - Custom Python function
     - ``text`` must be a complete ``def <name>(session):`` function (bare
       code is wrapped automatically)
   * - ``web_crawl_llm``
     - Crawl a URL, then reply via LLM
     - ``initial_url``
   * - ``ws_markdown``, ``ws_html``, ``ws_speech``
     - WebSocket Markdown, HTML, or text-to-speech reply
     - ``ws_message``
   * - ``ws_options``
     - WebSocket option buttons
     - ``ws_options`` (newline-separated)
   * - ``ws_location``
     - WebSocket GPS location
     - ``ws_latitude``, ``ws_longitude``
   * - ``ws_file``, ``ws_image``, ``ws_dataframe``, ``ws_plotly``
     - WebSocket file, image, dataframe, or Plotly chart
     - none
   * - ``gui_reply``
     - Show a GUI page
     - ``guiId`` (the ``gui_id`` of an ``AgentGUI`` component)

Component Specs
~~~~~~~~~~~~~~~

``SystemAgentSpec`` carries ``states`` and ``transitions`` plus one list per
component type: ``intents``, ``llms``, ``ragElements``, ``tools``, ``skills``,
``workspaces``, and ``guis``.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Spec
     - List
     - Fields (defaults)
   * - ``AgentIntentSpec``
     - ``intents``
     - ``intentName``, ``intentDescription``, ``trainingPhrases``
   * - ``AgentLLMSpec``
     - ``llms``
     - ``name``, ``provider`` (``openai``), ``num_previous_messages`` (1),
       ``global_context``
   * - ``AgentRagSpec``
     - ``ragElements``
     - ``name``, ``llm_name``, ``llm_prompt``, ``k`` (4),
       ``embedding_provider`` (``openai``)
   * - ``AgentToolSpec``
     - ``tools``
     - ``name``, ``description``, ``code`` (Python function source)
   * - ``AgentSkillSpec``
     - ``skills``
     - ``name``, ``content``, ``description``
   * - ``AgentWorkspaceSpec``
     - ``workspaces``
     - ``name``, ``path``, ``description``, ``writable`` (true),
       ``max_read_bytes`` (200000)
   * - ``AgentGUISpec``
     - ``guis``
     - ``gui_id``, ``persist`` (true), ``width``, ``is_form`` (false)

Modification Actions
~~~~~~~~~~~~~~~~~~~~

``AgentModification.action`` is a ``Literal``, so the LLM cannot produce any
other action. Component actions take the component name in ``target.name`` and
their fields in ``changes``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Action
     - Target / changes
   * - ``add_state``
     - ``target.stateName``; ``changes.replies``
   * - ``modify_state``, ``modify_intent``
     - ``target.stateName`` / ``target.intentName``; ``changes.name``
   * - ``add_intent``
     - ``target.intentName``; ``changes.trainingPhrases``,
       ``changes.intentDescription``
   * - ``add_transition``
     - ``target.sourceStateName``, ``target.targetStateName``;
       ``changes.condition``, ``changes.intentName``
   * - ``remove_transition``
     - ``target.sourceStateName``, ``target.targetStateName``;
       ``target.transitionName`` (its intent or condition) when more than one
       transition joins the two states, see
       :ref:`several links between two elements <several-links-between-two-elements>`
   * - ``add_state_body``
     - ``target.stateName``; ``changes.text``, ``changes.replyType`` and the
       reply type's fields
   * - ``add_intent_training_phrase``
     - ``target.intentName``; ``changes.trainingPhrase``
   * - ``add_rag_element``
     - ``target.name``; ``changes.llm_name``, ``changes.llm_prompt``,
       ``changes.k``, ``changes.embedding_provider``
   * - ``add_llm``
     - ``target.name``; ``changes.provider``,
       ``changes.num_previous_messages``, ``changes.global_context``
   * - ``add_tool``
     - ``target.name``; ``changes.description``, ``changes.code``
   * - ``add_skill``
     - ``target.name``; ``changes.content``, ``changes.description``
   * - ``add_workspace``
     - ``target.name``; ``changes.path``, ``changes.description``,
       ``changes.writable``
   * - ``add_gui``
     - ``target.name``; ``changes.gui_id``, ``changes.persist``,
       ``changes.is_form``, ``changes.width``
   * - ``remove_element``
     - ``target.stateName`` or ``target.intentName``; no ``changes``. Removes
       a state with its bodies, fallback bodies, and connected transitions, or
       an intent with its training phrases. Other components (LLMs, RAG
       databases, tools, skills, workspaces, GUIs) cannot be removed with it.

.. code-block:: json

   {
     "action": "add_llm",
     "target": {"name": "gpt4"},
     "changes": {"provider": "openai", "num_previous_messages": 3}
   }

``_validate_modifications`` checks a batch in the order the editor applies it:
new states and intents first, transitions last. An operation may use a name that
an earlier one adds or renames. A name means the element that has it at that
moment; an old name that no element has any more is replaced by the new one. A
new state or intent may take a name that the same batch frees by a rename or a
removal, and is then added after that operation. The reply names every operation
that was left out, for example a transition to a state that does not exist. The
one exception is an ``add_state`` or ``add_intent`` that repeats an existing
element without content.

The model summary sent to the LLM (``_summarize_agent_diagram()`` in
``src/utilities/model_context.py``) lists states, every component type, and
transitions, so modifications can reference existing components by name.

Features
~~~~~~~~

- **Rich Normalization Pipeline:** 7 normalizers ensure well-formed output:

  1. Ensure all states have replies
  2. Leave out intents without training phrases; a transition that waited for one
     becomes ``when_no_intent_matched``, or is left out when its state already has
     such a transition, and the reply says so
  3. Remove duplicate transitions
  4. Validate source/target references
  5. Ensure unique element names
  6. Auto-insert initial transition if missing
  7. Fix orphan elements

GUINoCodeDiagramHandler
-----------------------

**Location:** ``src/diagram_handlers/types/gui_nocode_diagram_handler.py``

Generates GrapesJS-compatible GUI models for no-code web application design.

Features
~~~~~~~~

- **Auto-Generate Mode:** Creates one page per ClassDiagram class with CRUD
  forms and tables — no LLM call needed.
- **LLM Mode:** Generates customized pages with charts, dashboards, and
  complex layouts via LLM.
- **Per-Domain Design System** (``gui_design_system.py``): a set of design
  themes — ``government``, ``finance``, ``health``, ``startup``, ``default``
  — each a bundle of concrete tokens (palette, type scale, spacing, radius,
  shadow, font stack). ``stylesheet_rules(domain)`` emits GrapesJS CSS rule
  objects in the exact shape ``editor.loadProjectData`` consumes, so a
  generated app actually *looks* like its domain instead of shipping the same
  slate-blue skin every time. ``block_exemplars(domain)`` supplies proven,
  editable-safe HTML composition patterns built from reusable ``.ds-*``
  component classes.
- **HTML → GrapesJS converter** (``gui_html_converter.py``): turns rich themed
  markup written by the LLM into the nested component-definition tree the GUI
  editor loads. Tag identity is preserved (an ``<h2>`` stays ``tagName:"h2"``
  so the frontend's ``markTextEditable`` can make it double-click editable);
  ``<script>``/``<style>``, ``on*`` handlers and external ``href``/``src``
  values are stripped.
- **Widget splicing:** the LLM writes only the page *chrome*, leaving a
  ``<!--WIDGET:kind-->`` marker where data should go. The server splices the
  real, data-bound widget (table, card list, record details, bar/pie/line/radar
  chart, metric card, form, dashboard) into that slot from typed Python builders. LLM markup can
  never masquerade as a widget — ``data-gjs-type``/``data-source`` attributes
  are dropped on parse.
- **Class Metadata Injection:** Extracts class attributes and types to
  auto-populate form fields, table columns, and chart axes.

.. note::

   Generated apps are served under a strict Content-Security-Policy that
   blocks external stylesheets, webfonts and remote images. Every font stack
   in the design system is therefore system-fonts-only, and all imagery in
   the exemplars is a CSS gradient or inline SVG.

What a Designed Screen Binds and Wires
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. important::

   The page routes and the designed forms kept as authored rely on the
   matching BESSER generator change (URL-safe page routes and the automatic
   parent select in bound forms): release this behaviour together with that
   BESSER change or after it.

The LLM states intent (a ``bind`` spec, ``<a href>``, ``<button data-page>``,
``<form data-class>``); the handler turns it into the encodings BESSER's GUI
converter and web-app generator read. With a ClassDiagram:

- **Tables.** The designed ``columns`` that name an attribute or a related
  class are kept, in the designed order, when at least half of them do;
  otherwise the table shows every attribute, inherited ones included. The
  surrogate ``id`` is a column only when the design asks for it. Labels are
  split into words (``dueDate`` → "Due date"), and a related record is shown
  by its ``name`` / ``title`` / ``label``, else its first text attribute,
  else its natural key.
- **Relations.** Both classes of an association know it, by the role at the
  other end (without one, by the name of the class it leads to), so a table
  can show the related record whichever class the line was drawn from.
- **Record pages.** A page with ``recordClass`` shows one record: a
  ``record-details`` widget, an edit form, tables of related records. It is
  saved as ``record_class`` on the page, stays out of the menus, and opens from
  the table or card list whose ``rowPage`` names it; when none does, from every
  table and card list of the class.
- **Filters.** A table, card list, chart or metric card over only some records
  carries a ``filter``: one
  attribute compared with a fixed value (enumeration literal, boolean,
  number, ISO date, text). It is checked against the class diagram and
  written as the widget's ``filter`` attribute, in the grammar the generated
  app parses. A number needs a ``.`` decimal point and no grouping and is
  written out in full; a value the text grammar would split (``,``, ``;``,
  ``&&``, ``and``, or ``in`` / ``contains`` before more text) is written in
  the JSON form the app also reads
  (``{"field": ..., "op": ..., "value": ...}``). A widget whose filter cannot
  be used is left out, and the reply names it.
- **Charts.** ``groupBy`` (``day``, ``week``, ``month``, ``year``) puts the dates
  of a chart together, stored as ``group-by`` on its series, only for a
  ``labelField`` that is a date. ``palette`` holds the slice colours of a pie chart.
  Label and value fields may be inherited. A chart may show several classes, one per
  series: an edit changes the series of the class that has the fields it names, and the
  reply names the ones it left alone.
  Only the colours that were chosen are stored; when a list of values has more of them,
  the reply says so.
- **Forms.** A ``<form data-class>`` whose inputs cover the attributes a new
  record needs is bound to the class and kept as authored; for a record that
  must be linked to another one, the generated app adds the select of that
  record. A form is a search only when its markup declares it: ``role="search"``, a search
  box as its only input to type into, or the class, id or name of a search box when it states no
  ``data-class``; a form widget declares ``formMode: "search"`` when it is added. A form that saves
  cannot be changed to search with ``update_widget`` or ``edit_section``: it stays unchanged, and the
  reply says to add a new search form. Its labels are never read. Every other form saves, and the reply names it once. The fields of a search are renamed
  (``input-title``), as BESSER binds a form by the names of its fields too. Password fields hide
  what is typed on every form. A form that cannot be bound, but for a search or login form, saves nothing: the reply says
  why and offers the class it needs. It keeps its ``data-class``, and the first edit
  after the class is there binds it. An edit form (``data-mode="edit"``) may leave
  out what a new record needs. ``update_widget`` adds, removes and orders the fields
  of a form in place, also those put in with the editor; a section written again keeps
  what its form did (edit or create, message, page after saving). A create form keeps
  the fields a new record needs, and the reply says so. Without sign-in (a login component or the
  ``accounts`` option), whoever opens a generated app can read what such a form collects.
- **Buttons.** ``data-action="create|update|delete"`` with ``data-class`` says
  what a button does whatever its label; ``data-page`` naming the id of a
  section on the same page makes it jump there. The methods of a class get
  buttons under its editable table only.
- **What the design asked for and did not get** (an unknown class, column or
  method, a button without an action) is said in the reply, at most four notes.
- **Links and routes.** A page's route is the one BESSER assigns: its stored
  ``route_path`` when it is URL-safe and free, else ``/`` and the name in
  lower case, each run of characters that are not letters, digits or ``_``
  as one ``-``. A route already taken is numbered (``-2``) in page id order,
  a name that leaves no route becomes ``/page-<position>``, and a page
  without a name, or with a blank one, is named ``Page_<n>`` / ``Screen_<n>``
  first. Renaming a page keeps its route, as in the editor. Removing a page
  points every link whose page changed route at its new route.
- **Static copy.** The design and modification prompts forbid model paths,
  invented values and promised behaviour in authored text.
- **Stylesheet.** The design's CSS keeps its source order (a ``@media`` rule
  stays after the rule it refines), up to 160 rules, an animation counting as
  one; the rules past that are not applied, and the log says how many. A
  declaration that loads or runs something (a ``url()`` other than a data
  image, ``expression()``) is left out, not the sheet; an inline style leaves it out too. ``--ds-*`` values it sets
  on ``:root`` move to the theme.
- **Classes** are written as the editor saves them, in ``classes``: in
  ``attributes`` an element that also has an id lost them on load.
- **Nested grids.** A multi-column grid that is a direct item of another
  multi-column grid and has fewer children than columns gets one column per
  child (``_fit_nested_grids``), so a card is not squeezed to a fraction of
  its cell. Column counts come from the plain (non-media) single-class rules
  of the design system and the design's CSS. A grid whose columns come from a
  class gets a ``<class>--fit-<k>`` class whose rules copy that class's media
  rules, so it still drops to the class's phone layout; a grid with inline
  columns gets inline columns. Compound selectors are not read.

Editing a GUI
~~~~~~~~~~~~~

An edit is one to five operations (``GUIModificationSpec``). They change the
model in place, and only the part they name:

- A section, or a widget by its own title, is found by its exact name. Several
  matches are a question in the reply, never a guess; the outline numbers
  sections of one name (``Reviews (2)``).
- ``update_widget`` changes settings of an existing table, chart, card list,
  metric card, form, map (``fitToData``) or login and keeps the rest. A table that ``edit_section``
  rebuilds keeps its id and every setting the edit does not state.
- Signing in is a widget of its own, ``bind`` kind ``login`` (``gui_sign_in.py``): a
  component of type ``login`` with ``data-providers`` (a comma list out of ``google``
  and ``microsoft``), ``data-password`` and an optional ``data-title``. An app has one:
  asked for another, the assistant changes the one that is there (``addProviders``,
  ``removeProviders``, ``password``). A provider that is not offered is named in the
  reply with those that are, and the last way to sign in is never taken away.
  When Google or Microsoft is added, the reply says that the button appears once the app has its keys.
  When no page links to a new login page, the reply says so and offers a button.
  When edits remove the login, it stays removed and the reply says that the app has none.
  Renaming it changes its visible title.
- ``set_theme`` (``gui_theme_edit.py``) changes the ``:root`` tokens and the
  values of the design system that repeat them; a colour the user gave a rule
  or an element stays.
- A colour is a hex, ``rgb()`` or ``hsl()`` value or a CSS name ("dark green" is
  ``darkgreen``), a corner size is a length. Any other value is left out and named.
- A page is found by its whole name, else by the one name that differs only in
  case, separators or a plural; the name of a new page is cut to 40 characters. A name
  that no page has changes nothing, except that a new section for it comes on a new
  page of that name, which the reply says. ``rowPage`` must be a record page of the class.
- A menu is found by its links, not only its labels, so a translated menu follows
  added, removed and moved pages. ``set_texts`` on one page changes the menu and
  footer only for a text the page has nowhere else, and then on every page.
  An edit of the menu or footer that names no page is made on every page.
- ``rename_page`` also renames the page's own heading and its entry in every menu;
  the page keeps its address.
- A link without a page is written ``#``, and an edit leaves the ones it did not make alone. ``data-navigate-to`` (``page:<id>``), set in
  the editor, wins over ``href``. An edit sets no address outside the app: the reply says to enter it in the editor.
- A class the class diagram does not have is not faked: the reply offers to add it
  (``suggestedActions``), also next to changes that were made.
- After an edit that changed the app, the reply offers one next step read from the
  result: a page for the first class of the class diagram that no table, list, form,
  chart or card shows yet (``_unshown_class_offers``).
- The request puts the outline and the markup of the pages first, then the earlier
  turns, the open page and the request (``modification_request``): the long part is the
  same bytes from one message to the next up to the section that was edited.
- A question, or a request no operation can do, comes back as ``answer`` without
  operations. A bare "undo" that gets this far is answered with where the button is: the editor takes a change back.
- When nothing changed the reply is an ``assistant_message`` without a model;
  otherwise it names the ``changedPages`` and ``removedPages``.

GUINoCodeDiagram Generation Modes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a ClassDiagram exists in the project, the agent asks which mode to use
and offers the choice as two quick actions:

1. **Basic CRUD pages:** pages to list, create, edit and delete the
   records. No LLM call.
2. **Experimental AI design:** custom-designed screens with navigation,
   styling, and realistic content.

If the user message already contains a customization hint (``chart``,
``dashboard``, ``custom``, ``sidebar``, ``metric``, ``kpi``, ``landing``,
``hero``, ``theme``, ``color``, ``dark``, ``tailored``, …) the AI-generated
path is taken without asking. The choice is stored as a pending flow and
resolved by ``confirmation.handle_pending_gui_choice``.

BPMNDiagramHandler
------------------

**Location:** ``src/diagram_handlers/types/bpmn_diagram_handler.py``

Generates BPMN process diagrams — start/end events, tasks, exclusive /
parallel / inclusive gateways and sequence flows — optionally grouped into
pools (participants) and lanes (roles within a pool).

Features
~~~~~~~~

- **Reasoning-prompt completeness rules:** the two-pass reasoning prompt
  explicitly forbids silently merging several described decision points into
  one gateway — a failure mode found by statistical probing, not by a single
  manual test.
- **Deterministic post-generation repair** (``_validate_and_refine``): pure
  Python fixes for structural invariants the LLM violates despite the system
  prompt — ``_connect_orphaned_nodes`` reattaches a node with no incoming
  flow from a split gateway or the previous node in its pool (never into a
  start event or out of an end event), ``_normalize_pool_refs`` and
  ``_place_nodes_in_pools`` fix pool/lane membership (every node of a pooled
  process gets a pool, and a lane when its pool has lanes;
  ``_place_added_nodes`` gives added nodes a lane, or a pool without lanes),
  ``_keep_sequence_flows_in_one_pool`` keeps a flow that cannot be a message
  flow inside one pool, ``_unique_id`` de-duplicates ids.
- **Reference validation on modification** (``_validate_mod_refs``): a
  modification naming a node that does not exist is rejected rather than
  applied to an arbitrary substitute. When only some modifications of a batch
  are dropped, the reply ends with "I skipped N change(s) that referred to
  elements I couldn't find."
- **Positions are not generated here.** The editor's injector lays out the
  process (and any pools/lanes) and routes the flows itself. Flow *type*
  (message vs. sequence) is likewise derived on the editor side from pool
  membership — the agent never sets it.

Agentic BPMN
~~~~~~~~~~~~

``_is_agentic_bpmn_request`` switches the handler into **agentic mode** only on
explicit agentic intent in the user's own message (word-boundary matches such
as "agentic", "multi-agent", "agent swarm", "AI agent lane", "lane role",
"trust score", "Governance DSL") or when the current model already contains a
lane with ``isAgentic: true``. Pools, participants or orchestration wording
alone stay on the base path, so collaboration processes such as the editor's
Pizza Store and Car Wash templates are not treated as agent swarms.

- **Prompts compose, they do not replace.** Agentic generation appends
  ``AGENTIC_DESIGN_RULES`` to the base system prompt, and the agentic
  modification prompt appends ``AGENTIC_MODIFY_RULES`` (pool / lane actions:
  ``add_pool``, ``add_swimlane``, ``modify_swimlane``, ``remove_swimlane``,
  ``remove_pool``) to the base modification prompt.
- **Same repair pass.** Agentic generation runs ``_validate_and_refine`` too.
- **Editor vocabulary.** Lane roles are ``solution`` / ``supervision``; lane
  ``multiplicity`` is the integer swarm size; tasks carry ``reflectionMode``
  and, for ``cross`` reflection, ``reflectionReviewerLaneId``; agentic
  gateways carry ``gatewayRole`` and, when merging, a ``governancePolicy``
  keyword (``MajorityPolicy``, ``AbsoluteMajorityPolicy``,
  ``LeaderDrivenPolicy``, ``ConsensusPolicy``) that the v4 editor expands into
  the gateway's Governance DSL; the LLM never writes DSL text. For the v3
  editor, which reads only ``governanceDsl``, the handler also sends the
  document the v4 editor would generate (``utilities/governance_dsl.py``, a
  port of the editor's ``generateGovernanceDsl``).
- **Project-scoped references.** ``agentDiagramRef`` is a project AgentDiagram
  id in the editor. ``model_operations`` passes the ids of the project's
  non-empty AgentDiagrams (``resolve_agent_diagram_refs``) to the handler, the
  prompt lists them, and any other value is cleared after generation or
  modification. A ``reflectionReviewerLaneId`` must name an existing lane or a
  lane an earlier ``add_swimlane`` of the same batch creates.

UserProfileDiagramHandler
-------------------------

**Location:** ``src/diagram_handlers/types/user_profile_handler.py``

Generates BESSER **User Profile** models (diagram type ``UserDiagram``). A
user-profile model describes a *target user* as a set of class-instance boxes
drawn from a fixed metamodel (``User``, ``Personal_Information``,
``Competence``, ``Language``, …). Each attribute row is a matching
**criterion** carrying a comparison operator (``age >= 18``, ``level == B2``)
rather than a plain instance value.

It mirrors ``ObjectDiagramHandler``, with two differences:

1. **The reference catalog is bundled, not transmitted.** The editor does not
   send the metamodel, so the handler loads it from disk via
   ``utilities.user_metamodel.load_user_metamodel()`` (cached; degrades to an
   empty catalog if the resource is missing). A curated
   ``load_user_metamodel_semantics()`` supplies element and attribute
   descriptions for the prompt.
2. **Attributes carry an inferred operator** from ``<``, ``<=``, ``==``,
   ``>=``, ``>``. The editor's form and BESSER read one criterion per
   attribute, so of a range ("between 18 and 30") the first bound is kept and
   the reply names the missing one.

The handler also understands the metamodel's structure: it builds an
association graph, knows which classes are singletons, computes each class's
path to the ``User`` root, and assembles the required intermediate boxes and
links so a generated profile is always structurally connected.

ComponentDiagramHandler
-----------------------

**Location:** ``src/diagram_handlers/types/component_diagram_handler.py``

Generates UML **component diagrams**: ``Subsystem`` containers, ``Component``
elements and ``ComponentDependency`` edges. Stereotypes follow the editor's
agentic vocabulary (``agentic-tokens.ts``, ``component-tokens.ts``): agent
categories ``solution`` / ``supervision``, capabilities ``skill`` / ``tool`` /
``llm`` / ``db`` / ``rag``, and dependency kinds ``knows`` (agent to skill),
``uses`` (agent to llm, db, rag or tool), ``supervises`` (supervision to
solution agent), ``submits`` (solution to supervision agent) and
``collaborates`` (two distinct agents of the same role, one per pair, with an
optional ``collaborationDirection`` of ``directed`` or ``reciprocal``). Any
other dependency has no stereotype.
Modification actions: ``add_component``, ``add_subsystem``,
``add_dependency``, ``modify_element``, ``remove_element``,
``remove_dependency``. Positions are computed by the editor's converter.

The editor refuses a typed dependency whose roles do not fit, and BESSER
refuses to export one, so the handler fits every generated or added
dependency to these rules and lists each change in the reply: a retired kind
(``has``, ``revises``, ``delegates``) becomes ``knows`` / ``submits`` /
``supervises`` only where the endpoints fit, otherwise (and for ``granted`` /
``implements``) a plain dependency; ``knows`` and ``uses`` follow the target;
a reversed ``supervises`` / ``submits`` is turned around; a second
collaboration between the same two agents is merged into the first, and a
collaboration of an agent with itself is dropped. The schema still parses the
retired kinds (it offers only the five) so a model answering in JSON mode with
one does not lose the whole diagram.

DeploymentDiagramHandler
------------------------

**Location:** ``src/diagram_handlers/types/deployment_diagram_handler.py``

Generates UML **deployment diagrams**: ``DeploymentNode`` execution
environments, ``DeploymentArtifact`` packages hosted inside a node, logical
``DeploymentComponent`` elements linked to their artifact via
``manifestedBy``, and ``DeploymentDependency`` communication paths.
Modification actions: ``add_node``, ``add_artifact``, ``add_component``,
``add_dependency``, ``modify_element``, ``remove_element``,
``remove_dependency``.

Both handlers extend ``ArchitectureDiagramHandler``
(``src/diagram_handlers/core/architecture_handler.py``), which owns the shared
complete-system / modification / fallback flow and the shared modification
rules. They also use the base handler's **reference guardrail**
(``_validate_mod_refs``, shared with BPMN): a modification naming an element
that is neither in the current model nor added or renamed earlier in the same
batch is dropped instead of being applied to a substitute, and the reply
notes how many changes were skipped. The element map is
passed to it explicitly per request — handlers are singletons shared by every
session, so no request state is kept on the handler.

A handler whose diagram can have several links between the same two elements
returns the candidates from ``_existing_links``
(``src/diagram_handlers/core/existing_links.py``). The base handler then puts
the id of the one the request names on the modification, or drops it and lists
the candidates (:ref:`several links between two elements <several-links-between-two-elements>`).

QuantumCircuitDiagramHandler
----------------------------

**Location:** ``src/diagram_handlers/types/quantum_circuit_diagram_handler.py``

Generates quantum circuit diagrams in Quirk JSON format.

Features
~~~~~~~~

- **Gate Mapping:** 60+ quantum gate symbol mappings (H, X, Y, Z, CNOT, SWAP,
  Toffoli, etc.)
- **Algorithm Detection:** Recognizes named algorithms (Grover's search, QFT,
  Bell state, teleportation) and generates optimized circuits.
- **Quirk Output:** Produces column-based circuit representation compatible with
  the Quirk quantum circuit simulator.
- **Edits:** Gates are added after the circuit; any other change rewrites it, so
  the prompt shows every column and the reply (and the question before it) names
  the gates the new circuit no longer has.
- **The circuit that is there is kept.** An edit adds to it, with its own gates,
  start states and width. A gate that an answer writes again where it was keeps its
  ``gateMetadata`` (the circuit inside a function gate). When the answer no longer
  holds every gate where it was, with all of it, the user is asked first (``utilities.model_utils.keeps_circuit``).

Positions
---------

Specs carry no positions. The LLM is told not to produce any, the handlers drop
those it makes up, and the editor arranges a generated diagram with its own
auto-layout (the one behind its auto-layout button).

DiagramHandlerFactory
---------------------

**Location:** ``src/diagram_handlers/registry/factory.py``

Registry that maps diagram type strings to handler instances.

Handlers are registered by listing the **class** in the module-level
``HANDLER_CLASSES`` tuple; the factory instantiates each one and keys the
registry on its own ``get_diagram_type()`` return value, so the token can
never drift from the handler that owns it.

.. code-block:: python

   HANDLER_CLASSES = (
       ClassDiagramHandler,
       ObjectDiagramHandler,
       StateMachineHandler,
       AgentDiagramHandler,
       GUINoCodeDiagramHandler,
       QuantumCircuitDiagramHandler,
       BPMNDiagramHandler,
       UserProfileDiagramHandler,
       ComponentDiagramHandler,
       DeploymentDiagramHandler,
   )


   class DiagramHandlerFactory:
       def __init__(self, llm):
           self.llm = llm
           self._handlers = {}
           for handler_class in HANDLER_CLASSES:
               handler = handler_class(llm)
               self._handlers[handler.get_diagram_type()] = handler

       def get_handler(self, diagram_type: str) -> Optional[BaseDiagramHandler]:
           """Return handler for type, or None if unsupported."""

       def get_supported_types(self) -> list[str]:
           """Return all registered diagram type strings."""

Adding a New Diagram Type
~~~~~~~~~~~~~~~~~~~~~~~~~

A diagram type has to be registered in **every** one of these places. Missing
one produces a stale-list bug that manual testing tends not to catch, because
testing from inside the new diagram's own tab never exercises routing or
discoverability.

1. **Schemas** — add ``src/schemas/<type>.py`` (complete-system spec,
   modification actions) and export them from
   ``src/schemas/__init__.py``.
2. **Handler** — add ``src/diagram_handlers/types/<type>_diagram_handler.py``
   extending ``BaseDiagramHandler`` and implementing the 4 abstract methods:
   ``get_diagram_type``, ``get_system_prompt``, ``_build_system`` and
   ``_build_modification``, with the ``_prepare_*`` hooks for the work
   before the LLM call. Implement ``generate_fallback_modification`` for
   edits, and set the failure texts (``_SYSTEM_FAILURE_MESSAGE`` …, see
   `Template Methods`_). Build replies with
   ``protocol.actions``, never action string literals. Its prompt text goes in
   ``src/prompts/<type>.py``, not in the handler.
3. **Factory** — add the class to ``HANDLER_CLASSES`` in
   ``src/diagram_handlers/registry/factory.py``.
4. **Protocol** — add the token to ``SUPPORTED_DIAGRAM_TYPES`` in
   ``src/protocol/types.py``.
5. **Metadata** — add display metadata in
   ``src/diagram_handlers/registry/metadata.py``.
6. **Classifier**: add the token to ``_TARGET_DIAGRAM_TYPES`` and
   ``_RELEVANT_DIAGRAM_TYPES`` in ``src/routing/unified_classifier.py`` and
   teach section 3 of ``SYSTEM_PROMPT`` (``src/prompts/classifier.py``) the
   type's vocabulary. The classifier is the only code that picks a diagram
   from the user's words. Add rows for it to ``tests/routing_eval/cases/``.
7. **Orchestrator**: append the type to ``FALLBACK_PRIORITY`` in
   ``src/orchestrator/workspace_orchestrator.py`` and give it a label in
   ``_DIAGRAM_LABELS`` in ``src/orchestrator/request_planner.py``.
8. **Capability copy** — supported types are enumerated in more than one
   place (the quick-response capability text in ``src/app/state_bodies.py``,
   the global fallback prompt in ``src/prompts/fallback.py``). Grep for an existing type's name to find them all.
9. **Suggestions** — add a suggestion list in ``src/conversation/suggestions.py`` and wire
   it into ``_DIAGRAM_SUGGESTION_HANDLERS``.
10. **Docs** — this page, the README table, and
    :doc:`websocket_protocol`'s supported-types list.
11. **Frontend** (separate repo) — the type must exist in the editor's own
    diagram-type union and be a valid ``activeDiagramType`` context value.

Layout, retry, structured output, two-pass generation, and validation are
inherited automatically from ``BaseDiagramHandler``.
