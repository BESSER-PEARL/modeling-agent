How-To Guides
=============

Step-by-step guides for the most common contribution scenarios: adding diagram
types, generators, intents, and modifying intent recognition.

.. contents:: On this page
   :local:
   :depth: 2


How to Add a New Diagram Type
-----------------------------

Adding a new diagram type touches every list below. Missing one produces a
stale-list bug that manual testing tends not to catch — testing from inside
the new diagram's own tab never exercises routing or discoverability, because
``context.activeDiagramType`` already gives the answer away. Test from a
*different* tab, with phrasing that does not literally name the type.

0. **Create the schemas** in ``src/schemas/<type>.py`` (single-element spec,
   complete-system spec, modification actions with ``Literal`` action names)
   and re-export them from ``src/schemas/__init__.py``.

1. **Create the handler** in ``src/diagram_handlers/types/``, with its prompt
   text in ``src/prompts/<type>.py``:

   .. code-block:: python

      class MyDiagramHandler(BaseDiagramHandler):
          def get_diagram_type(self) -> str:
              return "MyDiagram"

          def get_system_prompt(self) -> str:
              return my_prompts.SYSTEM_PROMPT  # src/prompts/my_diagram.py

          _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that diagram. Please try again or rephrase your request."

          # The base class's generate_* template methods call these: the
          # optional _prepare_* hooks build the prompts (a crash there
          # propagates), the _build_* hooks call the LLM, and their failures
          # become replies. Build replies with protocol.actions.
          def _prepare_system(self, user_request: str, existing_model=None, **kwargs): ...
          def _build_single_element(self, user_request: str, existing_model=None, *, prepared=None, **kwargs) -> dict: ...
          def _build_system(self, user_request: str, existing_model=None, *, prepared=None, **kwargs) -> dict: ...
          def _build_modification(self, user_request: str, current_model=None, *, prepared=None, **kwargs) -> dict: ...
          def generate_fallback_element(self, request: str) -> dict: ...
          def generate_fallback_system(self) -> dict: ...
          def generate_fallback_modification(self, request: str) -> dict: ...

2. **Register** in ``src/diagram_handlers/registry/factory.py`` — add your
   handler class to the ``HANDLER_CLASSES`` tuple at module level.

3. **Add type** to ``SUPPORTED_DIAGRAM_TYPES`` in ``src/protocol/types.py``

4. **Add display metadata** in ``src/diagram_handlers/registry/metadata.py``

5. **Register the default order**: append the type to ``FALLBACK_PRIORITY``
   in ``src/orchestrator/workspace_orchestrator.py``, the order in which
   ``default_diagram_type()`` looks through the project snapshot when no
   diagram is named and none is open. Add its name to ``_DIAGRAM_LABELS`` in
   ``src/orchestrator/request_planner.py``, used in the step text of a plan
   with several diagrams.

   There are no keyword tables to extend: the classifier is the only code
   that picks a diagram from the user's words (see :doc:`../orchestration`).

6. **Teach the classifier**: add the token to ``_TARGET_DIAGRAM_TYPES`` and a
   unit to ``_RELEVANT_DIAGRAM_TYPES`` (the WORKSPACE CONTEXT lines) in
   ``src/routing/unified_classifier.py``, and add the type's vocabulary to
   section 3 ("Which diagrams") of ``SYSTEM_PROMPT`` in
   ``src/prompts/classifier.py``. Without this no message reaches the new
   type except from its own open tab.

7. **Add scoreboard rows** to ``tests/routing_eval/cases/`` for requests
   that name the type, requests that only describe it, and domain words that
   must *not* reach it, sent from another open tab. Run the scoreboard (see
   `Fixing a Misrouted Message`_).

8. **Update the capability copy**: the ``_QUICK_RESPONSES`` capability text
   in ``src/app/state_bodies.py`` *and* the global fallback prompt in
   ``src/prompts/fallback.py`` both enumerate supported types independently. Grep for an existing
   type's name (e.g. ``"quantum"``) to find every place.

9. **Add suggestions** in ``src/conversation/suggestions.py`` and wire them into
   ``_DIAGRAM_SUGGESTION_HANDLERS``.

10. **Add tests** in ``tests/test_diagram_handlers.py`` plus a dedicated
    ``tests/test_<type>.py``. Handler-level tests instantiate the handler with
    ``MyDiagramHandler(None)`` — the LLM argument is only needed by methods
    that actually call the model, so deterministic repair logic can be tested
    as a pure function against hand-built dicts.

11. **Update docs**: ``docs/source/diagram_handlers.rst``,
    ``docs/source/websocket_protocol.rst``, ``docs/source/getting_started.rst``
    and the README table.

12. **Frontend** (separate repo): the type must exist in the editor's own
    diagram-type union and be a valid ``activeDiagramType`` context value.


How to Add a New Generator
--------------------------

1. **Add keywords** to ``GENERATOR_KEYWORDS`` in
   ``src/routing/generation_signals.py``:

   .. code-block:: python

      GENERATOR_KEYWORDS: Dict[str, List[str]] = {
          ...
          "my_gen": ["my generator", "generate my_gen"],
      }

   .. warning::

      Dict ordering matters. If your keyword is a substring of another
      (e.g. ``"sql"`` vs ``"sqlalchemy"``), place the longer keyword first.

2. **Add required fields** (if any) to ``GENERATOR_REQUIRED_FIELDS`` in
   ``src/codegen/generation_handler.py``:

   .. code-block:: python

      GENERATOR_REQUIRED_FIELDS["my_gen"] = ["setting1", "setting2"]

3. **Add inline config parsing** in ``parse_inline_generator_config()``

4. **Add prerequisites** to ``GENERATOR_PREREQUISITES`` in
   ``src/routing/generation_signals.py``. The request planner and the
   generation handler both read it, and a generator with prerequisites can
   be a plan step (``then_generate``):

   .. code-block:: python

      GENERATOR_PREREQUISITES["my_gen"] = ["ClassDiagram"]

5. **Add config prompt** in ``_build_config_prompt()`` and defaults in
   ``_normalize_defaults()``

6. **Mirror the name** in the two ``_DETERMINISTIC_GENERATOR_TYPES``
   ``Literal`` lists (``src/routing/unified_classifier.py`` and
   ``src/codegen/smart_generation_handler.py``) and in the list of built-in
   generators in section 2 of ``SYSTEM_PROMPT``
   (``src/prompts/classifier.py``). A generator the classifier cannot name is
   a generator it will never route to. Add scoreboard rows for it.

7. **Add tests** in ``tests/test_generation_handler.py``

8. **Update docs** in ``docs/source/usage.rst``


How to Add a New Intent
-----------------------

1. **Define the intent** in ``modeling_agent.py``:

   .. code-block:: python

      my_intent = agent.new_intent(
          name="my_intent",
          description="User wants to do X.",   # ONE line — see below
          training_sentences=["do x for me"],   # one representative sentence
      )

   .. warning::

      Neither ``description`` nor ``training_sentences`` drives routing. No
      state uses ``when_intent_matched``, so BAF trains no intent classifier.
      Keep ``description`` to **one line** and add one representative
      training sentence as documentation. See :doc:`../intent_recognition`.

2. **Mirror the name** in ``_INTENT_NAMES`` in
   ``src/routing/unified_classifier.py`` and write the real routing rule in
   ``SYSTEM_PROMPT`` (``src/prompts/classifier.py``). This is the step that actually makes the intent
   reachable — include positive examples, what it is *not*, and
   disambiguation against confusable intents.

3. **Create a state** in ``modeling_agent.py``:

   .. code-block:: python

      my_state = agent.new_state("my_state")

4. **Write the state body** in ``src/app/state_bodies.py``:

   .. code-block:: python

      def my_body(session: Session):
          request = _common_preamble(session)
          if request is None:
              return          # a pending flow or attachment consumed it
          # ... handle the intent ...
          reply_message(session, "Done!")

5. **Register** in ``register_all()`` (same file):

   - Add to ``states`` dict
   - Add to ``intents`` dict
   - Add to ``intent_map``
   - Add a ``(state_name, fallback_name)`` entry to the transition-wiring loop

6. **Add tests** for the state body logic and for the classifier verdict
   (``tests/test_unified_classifier.py``), and scoreboard rows for the new
   intent and its confusable neighbours (``tests/routing_eval/cases/``)


How to Modify Intent Recognition
---------------------------------

The classifier's verdict is final. Code after it may complete a verdict from
facts but never re-reads the user's wording to route a message elsewhere, so
almost every routing change is a change to the prompt.

Fixing a Misrouted Message
~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Fix the rule in the prompt.** Edit the right section of
   ``SYSTEM_PROMPT`` (``src/prompts/classifier.py``): section 1 for the
   intent, 2 for the generation route, 3 for the diagrams, 4 for the kind of
   software, 5 for the pending question, 6 for the small fields. State the
   rule by meaning, not by keyword, with a short example. Update the hash in
   ``tests/test_prompt_snapshots.py``.
2. **Add rows** to ``tests/routing_eval/cases/*.jsonl``: the message that
   went wrong, plus near neighbours that must keep their routing. The row
   format and labelling rules are in ``tests/routing_eval/README.md``.
3. **Run the scoreboard** and compare the totals with the last run:

   .. code-block:: bash

      PYTHONPATH=src python tests/routing_eval/run.py --dry-run
      PYTHONPATH=src python tests/routing_eval/run.py --oracle
      PYTHONPATH=src python tests/routing_eval/run.py --repeats 3 --out run.json

   ``--dry-run`` and ``--oracle`` make no LLM call. ``--oracle`` answers
   each row with its own label, so a failure there is in the planner or the
   code after the classifier. The ``--repeats`` run calls the real
   classifier, which costs tokens.

.. warning::

   Do **not** put the rule in the ``description=`` string of
   ``agent.new_intent()`` in ``modeling_agent.py``, or in a field
   ``description=`` of ``UnifiedClassification``. Both stay one line; the
   rules live only in ``SYSTEM_PROMPT``.

Adding a Deterministic Rule
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A deterministic rule is allowed only when it reads facts: workspace
content, protocol fields, the open dialog, session records. A rule that
re-reads the user's wording to overrule the verdict is not allowed; fix the
prompt instead. Existing examples:

- ``frontend_event_verdict()`` and ``auto_fix_verdict()`` in
  ``src/routing/guards.py``: protocol events and the editor's own repair
  marker never reach the LLM.
- ``_generate_button_guard()`` in ``src/routing/unified_classifier.py``: the
  exact prompt of the post-build button goes to the smart route when this
  project's model was built by the agent.
- ``_post_validate()``: fills a missing ``generation_route`` or
  ``refined_instructions`` from the fields the model did set. It is shape
  only.

A text rule that decides how a state answers a message it received (the
injection guard, the create-vagueness check, quick replies) goes into
``src/routing/guards.py`` as a pure function, with a row in the tables of
``tests/test_routing_guards.py``; the state body only maps the decision to
its reply. Such a rule never sends the message to another intent.

Adding a Generator Keyword
~~~~~~~~~~~~~~~~~~~~~~~~~~

``GENERATOR_KEYWORDS`` in ``src/routing/generation_signals.py`` feeds
``detect_generator_type()``, which the generation handler, the pending flows
and some reply copy use once a message is already routed. It does not route
messages: teach the classifier in section 2 of ``SYSTEM_PROMPT``.

If the keyword is short or ambiguous (≤6 chars), add it to
``_BOUNDARY_KEYWORDS`` for word-boundary matching to avoid substring collisions:

.. code-block:: python

   _BOUNDARY_KEYWORDS = {"sql", "backend", "your_short_keyword"}

Changing Transition Routing
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Modify ``add_unified_transitions()`` in ``src/app/state_bodies.py``.

.. warning::

   Always test with both the intended phrase AND similar phrases that should
   NOT match. For example, when adding "backend" as a generator keyword,
   verify that "go back to the backend concept" does NOT trigger generation.
