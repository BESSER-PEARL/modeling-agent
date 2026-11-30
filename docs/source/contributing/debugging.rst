Debugging & Common Pitfalls
===========================

This section covers how to debug intent recognition issues, routing problems,
and diagram type resolution, plus a list of known pitfalls.

.. contents:: On this page
   :local:
   :depth: 2


Debugging Intent Recognition
-----------------------------

When a user message is handled by the wrong state, check in this order:

Step 1: Read the classification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every ``UnifiedClassification`` carries a ``reason`` field — one sentence
explaining the verdict — and it is logged. That is usually the whole answer.
Enable debug logging for more:

.. code-block:: python

   import logging
   logging.getLogger("besser").setLevel(logging.DEBUG)

Step 2: Check which classifier answered
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``fallback_intent`` verdict whose reason starts with ``[classifier-error]``
("LLM provider unavailable", "LLM returned no result") means the unified call
failed. The message went to the state's fallback; in the create and modify
states a fallback verdict is answered, never modelled.

Step 3: Check the pending-flow gate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the assistant had a question outstanding, look at ``pending_flow_action``.
An ``"answer"`` verdict deliberately keeps the message in the current state so
``_common_preamble()`` can hand it to the flow handler (``resume_pending``); only
``"new_request"`` lets it route away. A message that seems "stuck" in a state
is usually this working as designed.

Step 4: Check transition priority
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Is the message hitting **Priority 1** (``json_intent_matches``, reading the
classifier verdict) or **Priority 2** (``route_to_generation``)? Priority 2
fires only for ``frontend_event`` payloads and pending generator / smart-gen
flows — it runs no LLM call and no text heuristics.

Step 5: Check the guards
~~~~~~~~~~~~~~~~~~~~~~~~

In a create or modify state, ``guards.modeling_guard(message, intent_name)``
may answer instead of modelling (injection text, a bare undo, a
self-contradictory or contentless create). These guards choose the reply;
they never move the message to another intent.

Step 6: Check the diagrams and the plan
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``[classify]`` log line shows ``target=``, the verdict's
``target_diagram_type``. The planner builds its steps from it, from
``also_diagram_types`` and from ``then_generate``, and logs the result at
debug level (``Plan: [...]``). If the verdict is right and the plan is wrong,
the bug is in ``src/orchestrator/request_planner.py``; if the verdict is
wrong, fix the prompt. With no target, ``default_diagram_type()`` picks
``ClassDiagram`` for a create and the open diagram for a modify.

Step 7: Reproduce it on the scoreboard
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add the message as a row in ``tests/routing_eval/cases/`` with the workspace
it was sent from, then run it alone:

.. code-block:: bash

   PYTHONPATH=src python tests/routing_eval/run.py --only <row-id> --repeats 5

A row that fails only some repeats is classifier drift: tighten the rule in
``SYSTEM_PROMPT``. A row that fails with ``--oracle`` is a bug in the code
after the classifier.


Debugging Request Routing
--------------------------

Request Not Reaching the Right Handler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Check transition priority:

   - **Priority 0**: ``_ensure_unified_classification`` (primes the
     cached verdict, never transitions)
   - **Priority 1**: the verdict's intent (``json_intent_matches``)
   - **Priority 2**: ``route_to_generation`` (``frontend_event`` payloads and
     pending generator flows only; no LLM call, no text heuristics)
   - **Priority 3**: Fallback (``json_no_intent_matched``)

2. Check whether a dialog is pending — an open dialog **suppresses** intent
   matching unless the classifier said ``new_request``:

   .. code-block:: python

      from common import pending_dialogs

      pending_dialogs.current(session)   # first open dialog, or None
      session.get("_pending_dialogs")    # every slot, as one dict


Common Pitfalls
----------------

1. **"generate" is ambiguous**

   ``"generate django"`` = code generation, but ``"generate a class diagram"`` =
   diagram creation. Always test both when changing generation-related code.

2. **Substring matching**

   ``"sql"`` matches inside ``"sqlalchemy"``. Use ``_BOUNDARY_KEYWORDS`` for
   short keywords that might be substrings of other keywords.

3. **A pending flow can suppress intent matching**

   When the assistant is awaiting an answer, ``json_intent_matches()`` returns
   ``False`` for ALL intents *unless* the classifier labelled the message
   ``pending_flow_action="new_request"`` — so an answer stays in the current
   state for ``_common_preamble`` to handle, while an unrelated instruction
   still routes normally.

4. **Frontend context can be stale**

   After injecting a diagram, the next message from the frontend may carry the
   pre-injection model snapshot. The agent resolves the model from
   ``projectSnapshot`` (``activeModel`` is ignored), but the snapshot itself
   can still lag an injection.

5. **Dict ordering in GENERATOR_KEYWORDS matters**

   Keywords are checked in insertion order. ``"sqlalchemy"`` must come before
   ``"sql"`` to avoid the shorter keyword matching first.

6. **Routing rules live in one place**

   The classifier's verdict is final. A routing change belongs in
   ``prompts.classifier.SYSTEM_PROMPT``, with rows in
   ``tests/routing_eval/cases/`` and a scoreboard run. A deterministic rule
   may read facts (workspace content, protocol fields, the open dialog), never
   the user's wording, and it goes in ``src/routing/guards.py``.

7. **No layer rescues a misclassification**

   Nothing after the classifier turns, say, a ``create_complete_system_intent``
   back into ``modify_model_intent``, or picks a different diagram from the
   wording. Fix the rule in the prompt.
