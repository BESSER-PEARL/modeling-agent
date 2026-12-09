Testing
=======

This section covers how to run the test suite, what each test file covers,
the test infrastructure (fakes and fixtures), and how to write new tests.

.. contents:: On this page
   :local:
   :depth: 2

Running Tests
-------------

The tests import the agent by top-level name (``from protocol.types import ...``),
so install it once, editable, next to the test tools:

.. code-block:: bash

   pip install -r requirements-dev.txt
   pip install -e .

.. code-block:: bash

   # Full suite
   python -m pytest

   # Verbose with test names
   python -m pytest -v

   # Specific file
   python -m pytest tests/test_generation_handler.py

   # Specific test class
   python -m pytest tests/test_generation_handler.py::TestDetectGeneratorType

   # Specific test
   python -m pytest tests/test_generation_handler.py::TestDetectGeneratorType::test_detects_django -v


Test Suites
-----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - What It Tests
   * - ``test_protocol.py``
     - Request parsing, v2 envelope unwrapping, diagram type extraction
   * - ``test_generation_handler.py``
     - Generator detection, keyword matching, config parsing, prerequisite
       checks, plan-pause and smart-gen confirmation flows
   * - ``test_unified_classifier.py``
     - The routing verdict: the error fallback, ``_post_validate()``
       filling missing fields and never overriding the verdict, schema
       literals, per-message caching, the workspace context (GUI pages
       included)
   * - ``test_routing_guards.py``
     - The deterministic rules in ``routing/guards.py``, one table per
       decision, and that a fallback verdict in a modeling state is answered
   * - ``test_orchestrator.py``
     - ``default_diagram_type()`` and ``resolve_diagram_id()``
   * - ``test_request_planner.py``
     - The plan built from a verdict: targets, ``then_generate``, the
       web-app route, non-web targets, prerequisites, and that the planner
       does not read the wording
   * - ``test_diagram_handlers.py``
     - Handler generation for all 8 diagram types
   * - ``test_schemas.py``
     - Pydantic schema validation for all diagram types
   * - ``test_base_handler.py``
     - Base handler utilities (cache stubs, JSON parsing, error classification)
   * - ``test_conversation_memory.py``
     - Conversation memory (sliding window, summarization, thread safety)
   * - ``test_file_conversion.py``
     - PlantUML, KG, image, text file conversions
   * - ``test_gui_chart_generation.py``
     - GUI chart binding and color palettes
   * - ``test_model_helpers.py``
     - Utility function correctness
   * - ``test_llm_provider.py``
     - LLM provider abstraction
   * - ``test_suggestions.py``
     - Suggestion engine (context-aware, per-diagram-type)
   * - ``test_token_tracker.py``
     - Token counting and cost tracking
   * - ``test_confirmation.py``
     - Confirmation flow logic (replace/keep/merge)


Routing Scoreboard
------------------

Unit tests stub the LLM, so they cannot see how the classifier itself
routes. ``tests/routing_eval/`` holds labelled user messages
(``cases/*.jsonl``) that ``run.py`` scores against the real classifier, by
calling ``classify_message`` directly: no agent, no WebSocket. It is not part
of ``pytest`` or CI; run it by hand before merging a routing change.

.. code-block:: bash

   PYTHONPATH=src python tests/routing_eval/run.py --dry-run            # every row loads, no LLM call
   PYTHONPATH=src python tests/routing_eval/run.py --oracle             # rows answered with their own labels, no LLM call
   PYTHONPATH=src python tests/routing_eval/run.py --repeats 3 --out run.json
   PYTHONPATH=src python tests/routing_eval/run.py --rescore run.json   # saved verdicts against current labels
   PYTHONPATH=src python tests/routing_eval/run.py --only plans         # one cases file, or row ids containing a substring

- ``--oracle`` checks the code after the classifier: if a row fails when the
  verdict is its own label, the planner or a guard is wrong, not the model.
- A row may expect a ``plan`` (``["model:ClassDiagram",
  "generation:django"]``), which the scoreboard builds with the real
  request planner.
- The report gives ``raw`` (the model's answer) and ``final`` (after
  ``_post_validate()``) per row, and scores rows whose message is an example
  in the prompt (``seen_in_prompt``) separately, since they prove nothing
  about new phrasings.

Every routing change adds rows here: the message that went wrong and near
neighbours that must not move. The row format and labelling rules are in
``tests/routing_eval/README.md``.


NL-to-Model Scoreboard
----------------------

``tests/nl_model_eval/`` scores the class diagram the agent builds from a
written description against a hand model of the same description: 30
specifications (``specs/*.json``; a first cut of 10, then 20 more of which 19
are held out from tuning), a structural scorer (class, attribute,
association, generalization and enumeration F1, attribute-type and
association-end accuracy) and its calibration. ``run.py`` calls
``ClassDiagramHandler.generate_complete_system`` directly, without the
classifier.

.. code-block:: bash

   python -m tests.nl_model_eval.run --dry-run          # every hand model is a valid class diagram, no LLM call
   python -m tests.nl_model_eval.run --calibrate        # reference 1.0, perturbations lower, replay, ceilings, no LLM call
   python -m tests.nl_model_eval.run --live --max-usd 10 --out nl-round.jsonl   # the real model (paid calls)
   python -m tests.nl_model_eval.run --rescore nl-round.jsonl

``tests/test_nl_model_eval.py`` runs the calibration in ``pytest``: each
hand model scores 1.0, each seeded defect scores lower, a rewrite that changes
nothing keeps 1.0, and each hand model sent through the handler with a canned
model, in the compact and the canonical encoding, still scores 1.0. The scoring rules and the row format are in
``tests/nl_model_eval/README.md``.


Test Infrastructure
-------------------

All tests use lightweight fakes from ``tests/conftest.py``. These avoid the
need for a running LLM, WebSocket server, or the BESSER framework at test time.

FakeSession
~~~~~~~~~~~

Stand-in for ``besser.agent.core.session.Session``. Stores key-value pairs and
captures replies for assertion:

.. code-block:: python

   session = FakeSession()
   session.set("my_key", "my_value")
   assert session.get("my_key") == "my_value"

   # Capture replies
   session.reply("hello")
   assert session.replies == ["hello"]
   assert session.last_reply_json() == None  # not valid JSON

FakeLLM
~~~~~~~

Stub LLM that returns canned responses. Logs all prompts it receives:

.. code-block:: python

   llm = FakeLLM('{"classes": []}')
   result = llm.predict("generate a class diagram")
   assert result == '{"classes": []}'
   assert llm.call_log == ["generate a class diagram"]

make_session()
~~~~~~~~~~~~~~

Create a ``FakeSession`` pre-loaded with a v2 payload:

.. code-block:: python

   session = make_session("create a User class", diagram_type="ClassDiagram")

_make_request()
~~~~~~~~~~~~~~~

Create an ``AssistantRequest`` for direct function testing:

.. code-block:: python

   from protocol.types import AssistantRequest, WorkspaceContext

   def _make_request(message, action="user_message"):
       return AssistantRequest(
           action=action,
           message=message,
           context=WorkspaceContext(
               project_snapshot={"name": "TestProject", "diagrams": {}},
           ),
       )


Writing New Tests
-----------------

Guidelines
~~~~~~~~~~

1. Import from the module under test by its top-level name (never ``src.``,
   never a ``sys.path`` insert) and from ``tests.conftest``
2. Use ``_make_request()`` helpers for creating ``AssistantRequest`` objects
3. Use ``FakeSession`` for session state
4. **Test both positive and negative cases** — every ``is True`` needs a
   corresponding ``is False``
5. Test edge cases: empty strings, ``None`` values, plurals, unusual phrasing

Test Organization
~~~~~~~~~~~~~~~~~

- Group related tests in a ``class Test<Feature>``
- Name tests descriptively: ``test_generate_class_diagram_not_routed``
- Use docstrings for non-obvious test rationale

Example: Testing a Pure Guard
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   class TestMyNewFilter:
       def test_positive_case(self):
           """Describe what should match."""
           assert my_filter("create a class diagram") is True

       def test_negative_case(self):
           """Describe what should NOT match."""
           assert my_filter("generate django code") is False

       def test_edge_case_empty(self):
           assert my_filter("") is False

       def test_edge_case_none(self):
           assert my_filter(None) is False

       def test_similar_phrase_that_should_not_match(self):
           """Regression guard for known confusable phrase."""
           assert my_filter("go back to the backend") is False
