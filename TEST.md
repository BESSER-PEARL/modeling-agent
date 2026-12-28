# Testing the Modeling Agent

This document describes how the `modeling-agent` test suite is organized, how to run it,
and what each test file covers.

## How the tests are organized

Tests live in two places with very different characters:

| Location | Character | Runs in CI? | Cost |
| --- | --- | --- | --- |
| `tests/*.py` | Deterministic unit / integration tests. No live LLM — everything is stubbed (`FakeSession`, `FakeLLM`, recording fakes, monkeypatched classifiers). | Yes: `.github/workflows/tests.yml` on every PR and push. | Free, fast. |
| `tests/live/*.py` | **LIVE** harnesses that open a real WebSocket to a running agent (`AGENT_WS_URL`, required) and drive real generations. | **Never** — they hit a paid model. | Cost tokens; run manually before a release. |
| `tests/routing_eval/` | **Routing scoreboard**: labelled messages (`cases/*.jsonl`) scored against the real classifier by calling `classify_message` directly. No agent, no WebSocket. | **Never**: it calls the classifier model. | Costs tokens (except `--dry-run`, `--oracle`, `--rescore`); run by hand before merging a routing change. |

`tests/conftest.py` provides the shared scaffolding used across the flat suite:
`FakeSession` (a stand-in for BAF's `Session`), `FakeLLM` (canned-response stub),
`make_v2_payload` / `make_session` (build the double-JSON-encoded v2 wire payload the
frontend sends), and the `MINIMAL_CLASS_MODEL` / `EMPTY_CLASS_MODEL` fixtures. Tests import the agent the way it
imports itself, by top-level name (`from protocol.types import ...`), never `src.`: the
agent is installed with `pip install -e .`, which puts `src/` on the path.

## Running the tests

```bash
# Once: test tools and the agent (editable install)
pip install -r requirements-dev.txt
pip install -e .

# Full deterministic suite
python -m pytest

# Focused suites
python -m pytest tests/test_bpmn.py                  # one diagram type
python -m pytest tests/test_diagram_handlers.py       # cross-handler contract tests
python -m pytest tests/test_request_planner.py
python -m pytest tests/test_protocol.py
```

`pyproject.toml` declares the package but has no pytest section: tests are discovered with
pytest defaults (`test_*.py`). Without the editable install they fail with
`ModuleNotFoundError`.

### The routing scoreboard

Unit tests stub the LLM, so they cannot see how the classifier itself routes. Every
routing change adds rows to `tests/routing_eval/cases/` (the message that went wrong and
near neighbours that must not move) and runs the scoreboard. The row format and labelling
rules are in `tests/routing_eval/README.md`.

```bash
PYTHONPATH=src python tests/routing_eval/run.py --dry-run            # every row loads, no LLM call
PYTHONPATH=src python tests/routing_eval/run.py --oracle             # rows answered with their own labels: checks the code after the classifier
PYTHONPATH=src python tests/routing_eval/run.py --repeats 3 --out run.json   # the real classifier
PYTHONPATH=src python tests/routing_eval/run.py --rescore run.json   # saved verdicts against edited labels, no LLM call
```

The report gives `raw` (the model's answer) and `final` (after `_post_validate`) per row,
and scores rows that are examples in the prompt separately. Compare the totals with the
previous run before merging.

### CI status

`.github/workflows/tests.yml` runs `python -m pytest tests -q --tb=short --ignore=tests/live`
on Python 3.11, `ruff check src patches modeling_agent.py` (rules in `ruff.toml`) and
`lint-imports` (layer contracts in `pyproject.toml`) on every
PR and on pushes to `develop` and `main`. `docs.yml` builds the documentation. The live
harnesses in `tests/live/` are never run in CI.

The job also checks out BESSER's `development` branch to `.besser` (the packages
`besser/BUML`, `generators`, `llm`, `utilities` and `spec_driven_agent`) and puts it on
`PYTHONPATH`, so `test_followup_contract.py` checks the follow-up headings against
BESSER's real requirements ledger. A skip there fails the job. Locally the same tests
skip unless BESSER is importable (`PYTHONPATH=src:../BESSER`).
`test_hotel_model_contract.py` is a local-only check: its probe needs BESSER's own
dependencies (`rdflib` and the editor backend's converters), which CI does not install,
so it skips there. Run it with a BESSER checkout at `../BESSER` and its requirements
installed.

### Running the live sweeps

The `tests/live/` harnesses are **run by hand** (usually before a release) and print a
categorized `ok / FLAW / FAIL` report to stdout. They are `__main__` scripts, not pytest
tests (the exceptions are the pytest wrappers in `test_nl_generation_scenarios.py` and
`test_trace_routing_scenarios.py`, which are
**skipped unless `RUN_LIVE_AGENT_TESTS=1`**). Every harness requires `AGENT_WS_URL`;
the WebSocket `Origin` header is derived from it (`wss://host` → `https://host`, otherwise
`http://localhost:8080`) and can be overridden with `AGENT_WS_ORIGIN`.

```bash
# Comprehensive ~97-scenario release sweep
AGENT_WS_URL=wss://<your-host>/agent CONC=4 \
    python tests/live/wme_100_sweep.py

# Focused subset (comma-separated categories)
AGENT_WS_URL=ws://localhost:8765 ONLY=system,modify,edge python tests/live/wme_100_sweep.py

# NL→generator routing matrix (as a pytest deploy gate)
AGENT_WS_URL=ws://localhost:8765 RUN_LIVE_AGENT_TESTS=1 python -m pytest tests/live/test_nl_generation_scenarios.py
```

Environment knobs (defaults in parentheses):

| Knob | Used by | Meaning |
| --- | --- | --- |
| `AGENT_WS_URL` | all live harnesses | Target agent, e.g. `ws://localhost:8765` or `wss://<your-host>/agent` (required, no default). |
| `CONC` | `wme_100_sweep` (4), `wme_release_sweep` (3) | Parallel WebSocket connections — kept low to protect the single live agent. |
| `GEN_TIMEOUT` | `wme_100_sweep`, `wme_release_sweep` (150) | Per-reply timeout, seconds. |
| `ONLY` | `wme_100_sweep`, `wme_release_sweep` | CSV filter of scenario categories (`system,webapp,other,modify,generate,vague,edge,meta`). |
| `REPEAT` | `wme_release_sweep` (1) | Repeat the whole scenario set N times. |
| `REPEATS` | `test_nl_generation_scenarios`, `test_trace_routing_scenarios` (2) | Probes per scenario (classifier is non-deterministic; a pass threshold applies). |
| `RUN_LIVE_AGENT_TESTS` | `test_nl_generation_scenarios`, `test_trace_routing_scenarios` (unset) | Gate for the pytest wrapper — unset ⇒ skipped. |

## Inventory

Counts below are the tests `python -m pytest tests --collect-only -q --ignore=tests/live`
collects per file, each parametrized case counted: **5,276** in all. Without BAF 4.5 the
eight files that import `patches.websocket_platform` are skipped at import, leaving 5,235.

### Routing, classification & planning

| File | Tests | What it verifies |
| --- | --- | --- |
| `test_non_modeling_guard.py` | 2 | `routing.guards.is_non_modeling` — injection / persona-hijack / shell-command text is declined; real (even non-English) modeling requests pass. |
| `test_routing_guards.py` | 110 | `routing.guards` tables: classification skips and the `frontend_event` / `[auto-fix]` verdicts, `modeling_guard` precedence (and the reply each decision gets in the modeling state), a `fallback_intent` verdict in a modeling state answered instead of modelled, quick-response keys, the trace-question guard, `generation_route`, and transitions that route typed and spoken messages through the unified classifier with no BAF classifier trained. |
| `test_unified_classifier.py` | 58 | `unified_classifier`: `classify_message`, the error fallback, `_post_validate` filling missing fields and never overriding the verdict, `get_or_classify` event-id caching, schema literals (`also_diagram_types`, `then_generate`), the workspace context (GUI pages included), trace verdicts and smart-gen follow-up routing. |
| `test_orchestrator.py` | 21 | `orchestrator/workspace_orchestrator.py`: `default_diagram_type` (create starts with the class diagram, modify stays on the open one, snapshot order) and `resolve_diagram_id`. |
| `test_request_planner.py` | 127 | `orchestrator/request_planner.py`: the plan built from the verdict: targets, `then_generate`, the web-app route, non-web targets, step requests, prerequisites, workspace content, that the planner never reads the wording, and that `execute_planned_operations` reads the verdict. |
| `test_two_pass_fast_path.py` | 4 | `base_handler.predict_two_pass_structured` fast-path — trivial (<250-char) requests skip the reasoning pass (one LLM call), keyed on `raw_request`. |
| `test_trace_question.py` | 40 | Trace questions (`traceability_question_intent`): the classifier schema, rulebook tie-breaks (rationale only with a record) and workspace line, wiring, the no-record reply without an LLM call (explicit trace questions) or the describe-model answer (rationale questions), the prompt quoting the record, and `show_trace` (view, an `artifactId` only from the digest's focus, never after a failed or cut stream, turn-scoped replay, label template translated with a slot for the name, the name never translated, and kept out of memory). |
| `test_routing_eval_oracle.py` | 5 | The scoreboard's `--oracle` builds the verdict each row's label describes, so a failing row means the planner or a guard is wrong, never the oracle. |
| `test_help_follows_classifier.py` | 4 | A modeling-help answer is prepared for the diagram the classifier named; the User Profile guide joins a describe prompt only for a project with profiles. |

### Diagram handlers — class diagram, guards & constraints

| File | Tests | What it verifies |
| --- | --- | --- |
| `test_class_typed_attribute_guard.py` | 26 | `ClassDiagramHandler._rewrite_class_typed_attributes` — class-typed attributes become associations; enums/primitives handled; unknown PascalCase → String. |
| `test_enum_relationship_guard.py` | 12 | `_rewrite_enum_relationships` (system) + `_rewrite_enum_relationship_mods` (modify) — enums never appear as relationship endpoints. |
| `test_relationship_name_dedup.py` | 7 | `_dedupe_relationship_names` — duplicate association names made unique (camelCase then numeric fallback); unnamed left alone. |
| `test_class_modification_missing_target.py` | 29 | `_build_model_index` / `_drop_phantom_target_ops` — deterministic missing-target detection for class removals/modifies (adds never validated). |
| `test_class_modification_names.py` | 40 | `schemas.class_diagram._is_placeholder` / `_clean_name` + `add_class` name resolution — junk placeholder names nulled, real names promoted. |
| `test_ocl_constraint_capture.py` | 10 | OCL constraint capture — `OCLConstraintSpec`, `_validate_constraints` (drops unknown-context/empty), end-to-end into `inject_complete_system`. |
| `test_prompt_snapshots.py` | 1 | Pins a hash of every prompt in `src/prompts/` (constants as they are, functions rendered with fixed samples); an unmeant byte change fails. |
| `test_prompt_caching.py` | 8 | Modification prompts are static module-level constants (no UUID/timestamp), clear the ~1024-token cache threshold, and are passed separately (not concatenated). |
| `test_class_modify_prompt.py` | 3 | The class modify prompt carries the model once. |

### Diagram handlers — agent, BPMN, base & factory

| File | Tests | What it verifies |
| --- | --- | --- |
| `test_agent_diagram.py` | 28 | `AgentDiagramHandler` code-reply wrapping — `replyType="code"` replies always wrapped into `def name(session):`, with name-hint sanitization. |
| `test_agent_modification_safety.py` | 34 | Agent modification data-loss guards — validate mods against the *current* model; no hallucinated targets; clarify on vague input. |
| `test_agent_orphan_transition.py` | 17 | Agent `_validate_modifications` same-batch pending-rescue + orphan backstop + inherited friendly-message helpers. |
| `test_bpmn.py` | 35 | BPMN end-to-end — routing, schemas, `_validate_and_refine` structural repair, add/remove modifications, suggestions. |
| `test_base_handler.py` | 38 | `BaseDiagramHandler` utilities in depth — `validate_spec`, `clean_json_response`, `parse_json_safely`, `classify_error`, `validate_modification_spec`. |
| `test_diagram_handlers.py` | 31 | `DiagramHandlerFactory` (+ `get_diagram_type_info` / metadata) plus a slice of the base-handler utilities. |
| `test_model_helpers.py` | 101 | `utilities.model_context` (compact/detailed summaries across all types, `is_diagram_nontrivial`) + `utilities.model_resolution` resolvers. |
| `test_modification_crash_reply.py` | 3 | A modification that crashes after the LLM call leaves the diagram alone. |
| `test_model_context.py` | 4 | The model summary an edit prompt carries lists every relationship of a mid-size model. |
| `test_quantum_circuit.py` | 4 | Quantum circuit placement: where appended and freshly built gates land. |
| `test_state_machine.py` | 1 | State machine post-generation repair. |

### GUI (no-code web app)

| File | Tests | Markers | What it verifies |
| --- | --- | --- | --- |
| `test_auto_gui_message.py` | 3 | — | `confirmation._build_auto_gui_message` — the reply once the editor made the screens says what they do, without counting or naming pages. |
| `test_gui_chart_generation.py` | 45 | — | Chart/table/dashboard section generation + `utilities.class_metadata` binding. |
| `test_gui_design_system.py` | 57 | — | `gui_design_system` — every domain resolves a full theme; `stylesheet_rules`/`block_exemplars` emit `.ds-*` output; CSP-safety (no webfonts/`@import`/`url(`). |
| `test_gui_html_converter.py` | 44 | — | `gui_html_converter` — LLM HTML → GrapesJS tree, tag/class/style retention, sanitisation (script/on*/external stripped), widget-slot helpers. |
| `test_gui_modification.py` | 28 | — | GUI modification ops — simple edits (rename/recolor/reorder) applied from the LLM's batch, spec application, and the "LLM failure never empties the model" safety net. |
| `test_gui_phase0.py` | 11 | 1× `importorskip("openai.lib._pydantic")` | Phase 0 quick-wins — `two_column`, `stats_grid` value/binding preservation. |
| `test_gui_phase3.py` | 23 | 1× `importorskip("openai.lib._pydantic")` | Phase 3 — LLM-authored `.ds-*` HTML sections + structured widget binding spliced at `<!--WIDGET:-->`, domain styles, graceful fallback. |

### Generation & Spec-Driven Agent hand-off flow

| File | Tests | What it verifies |
| --- | --- | --- |
| `test_generation_handler.py` | 62 | `generation_handler` — config parse/prompt, `should_route_to_generation` gatekeeper, dispatch, Django→SQL pivot-mid-config fix. |
| `test_smart_generation_handler.py` | 21 | Generation sub-routing via the unified classifier (fallback safety, dispatch) and `build_trigger_smart_generator_payload`. |
| `test_pending_dialogs.py` | 20 | `common.pending_dialogs`: every slot under one session key, `PRECEDENCE` shared by `resume_pending` and the classifier's pending question, resume fall-through, thread-safe puts, and no slot read as a session key in `src/`. |
| `test_routing_cleanup.py` | 47 | Behavioral pins for the routing cleanup: confirmation pivots, config-flow suppression + cancel, a fallback verdict matching no intent, structured smart-gen recency. |
| `test_followup_contract.py` | 39 | A retry, fix or follow-up reaches the Spec-Driven Agent with the user's newest message under the heading BESSER's requirements ledger parses; the contract half runs against BESSER when it is importable (CI fails on a skip). |
| `test_smart_generation_handler_gate.py` | 36 | The "confirm-before-smart" gate — never fires on first contact; stashes with a 30-min TTL; explicit/natural confirm fires, cancel/mixed never do. |
| `test_smart_generator_result_event.py` | 50 | `generator_result` frontend event with `metadata.smart=True` — hides cost/internal name, records outcome to memory, maps error codes to tone. |
| `test_webapp_generation_gate.py` | 89 | The web-app auto-generation **pause** — a GUI-create + `web_app` plan has the generation op stripped at source (`execution/planning.py`) and shows a generate nudge. Distinct from the smart-gen gate. |
| `test_empty_workspace_bridge.py` | 11 | Same-turn create→generate bridging — an in-turn create is written back into the snapshot so a later generate step isn't wrongly refused as "empty workspace". |
| `test_confirmation.py` | 56 | `confirmation.py` — `keyword_matches` (whole-word `\b`-bounded), `utilities.model_utils.model_has_elements`, and the known answers in the REPLACE/KEEP/CANCEL/NEW_TAB keyword lists. |
| `test_suggestions.py` | 109 | `suggestions.get_suggested_actions` per diagram type/mode, with `{label,prompt}`-only and ≤4-suggestions invariants. |
| `test_post_generation_chips.py` | 2 | The chips offered after a generation: one that edits the model is not labelled as a generation. |

### Protocol, memory, LLM & tracking

| File | Tests | Markers | What it verifies |
| --- | --- | --- | --- |
| `test_protocol.py` | 59 | — | v2 wire-payload parsing (`protocol/adapters.py`). |
| `test_trace_digest.py` | 83 | — | `context.traceDigest`: validated, capped (absurd counts dropped) and stripped of unknown keys, malformed input dropped without raising; the rendered record (content, every angle bracket defused after entities, NFKC and invisible characters, fuzzed; the header charged to the budget; the editor's cut order with the focus last and trimmed before it is dropped) and `pick_focus_artifact`. |
| `test_llm_usage.py` | 26 | — | `llmUsage`: the turn's LLM totals (per-event turn matched by identity, never `id()`: id reuse and two interleaving session threads; pool threads, BYOK provider; the UML RAG answer counted as an estimate on the server key; stamped on terminal replies only, running totals, absent without a call or a turn, kept on replay. |
| `test_conversation_memory.py` | 14 | — | `ConversationMemory` sliding window, summarizer trigger, the global registry and its reaper, seeding, and thread safety. |
| `test_memory_session_key.py` | 8 | — | `memory_session_key` derivation chain — `request.session_id` → payload `sessionId` → BAF `session.id` → `id(session)`. |
| `test_llm_provider.py` | 16 | — | `LLMProvider` — construction, `complete`/`parse`/`stream` delegation, token recording, error propagation, no-client fallbacks. |
| `test_llm_provider_calls.py` | 42 | — | Every migrated call site sends the request it sent before (vision, `gpt_predict_json`, handler free text, stream, structured); a call without a model runs on the instance's model, with real usage and the refusal check; images (vision and GUI mockups) keep the user's OpenAI / Anthropic model, go to Mistral's image model, and to the server key for Nebius / gateway keys, a 400 about the image says the model can't read it, any other 400 keeps its own error, the provider's reason is logged, and images moved to the server key log a warning; one usage record per call; no LLM host outside `llm/`. |
| `test_byok_reach.py` | 11 | — | A user's key reaches the memory summarizer, the no-RAG UML answer and parallel plan groups (pool threads get the request's context); vision is offered only when some key can read images. |
| `test_byok_rejected_key.py` | 60 | — | A provider refusing the user's own key (401/403) tells them to change it, on every path (streaming, each handler's entry points, file conversion), never echoes the key; a refused server key or a real outage keeps the generic message. |
| `test_byok_key_limits.py` | 227 | — | A 429 on the user's own key names the key on every path: a rate limit says to wait, an exhausted account (OpenAI quota and spend caps, Anthropic's 400s) says to add credit or use a different key; real SDK errors are told apart; no reply offers the chip that would send recovery text as a prompt; the UML answer no longer ends a failed-key turn in silence; a server key's limit keeps its own replies. |
| `test_llm_retry.py` | 8 | — | `llm.retry` — permanent quota/billing/invalid-key errors fail fast (1 call); genuine 429/5xx retry up to `MAX_ATTEMPTS`. |
| `test_byok_base_url.py` | 4 | — | BYOK custom `base_url` SSRF gate (`BESSER_AGENT_ALLOW_CUSTOM_BASE_URL`) + `redacted()`. |
| `test_model_config.py` | 6 | — | Env-driven model routing table + defaults/overrides, cost-table consistency, `supports_custom_temperature` / `reasoning_effort_for`. |
| `test_token_tracker.py` | 50 | — | `TokenTracker` — record/accumulate, cost estimation, `summary()`, singleton, thread safety. |
| `test_ws_reply_outbox.py` | 9 | `importorskip("patches.websocket_platform")` | The "generate did nothing" reconnect fix — `_send`/`_buffer_reply`/`_flush_outbox` buffer on a dead conn and redeliver in order on reclaim. |
| `test_file_conversion.py` | 108 | — | `file_conversion_handler` — `detect_file_type` + PlantUML / RDF-KG / image / text → diagram spec across Class/StateMachine/Object/Agent/BPMN. |
| `test_pdf_conversion.py` | 36 | — | PDF uploads through pypdfium2: page text reaches the LLM, scanned pages reach the vision model as PNGs, an unreadable file becomes an error reply, and PDFium's calls hold `PDFIUM_LOCK` while the model calls do not. |
| `test_schemas.py` | 240 | — | Every Pydantic schema under `src/schemas/` — field defaults, `Literal`/enum constraints, min-length/`ge` validators, across class/state-machine/object/agent/GUI/quantum. |
| `test_byok_server_image_fallback.py` | 5 | — | An image call that a user's key cannot take runs on the server key, as the server's. |
| `test_byok_streaming.py` | 5 | — | A BYOK reply streams like a server-key reply, within the stream's token cap. |
| `test_classify_provider_errors.py` | 19 | — | Provider outages, timeouts, truncation and an over-long prompt get the right advice. |
| `test_llm_timeout_budget.py` | 7 | — | A provider that accepts the connection and never answers costs one wait. |
| `test_reply_language.py` | 1 | — | Reply translation: failures on one user's own key stay with that user. |
| `test_voice_transcription.py` | 2 | — | A voice message is transcribed in any language. |
| `test_ws_server.py` | 3 | `importorskip("patches.websocket_platform")` | The patched platform's real WebSocket server on a free port: the frame cap and serving on after an accept error. |
| `test_ws_set_variable.py` | 7 | `importorskip("patches.websocket_platform")` | What a client may write with `user_set_variable`, and what reaches the log. |
| `test_ws_voice_context.py` | 2 | `importorskip("patches.websocket_platform")` | A spoken turn belongs to the conversation of the tab that recorded it. |

### Other files

| File | Tests | What it verifies |
| --- | --- | --- |
| `test_abstract_on_leaf_guard.py` | 9 | ``isAbstract`` on a leaf class instead of on the base. |
| `test_agent_settings.py` | 618 | AgentSettings reads every variable exactly as the code it replaced did. |
| `test_agentic_bpmn.py` | 28 | Agentic BPMN: mode selection, prompt composition, the validated generation path, and project-scoped agentDiagramRef / reflectionReviewerLaneId. |
| `test_agentic_schemas.py` | 33 | Schema guarantees for agentic BPMN, Component and Deployment structured output. |
| `test_association_class_link_guard.py` | 19 | One bad token in the LLM's output (an association class naming a missing class, ...) drops only its member, not the whole model. |
| `test_association_end_guard.py` | 30 | Association-end uniqueness at CREATION time. |
| `test_auto_fix_reply.py` | 10 | An editor `[auto-fix]` repair request that changes nothing says the diagram is unchanged. |
| `test_auto_fix_route.py` | 3 | [auto-fix] protocol marker: the editor's validate-and-repair loop sends machine-generated repair requests. |
| `test_bpmn_batch_refs.py` | 2 | The BPMN reference guardrail keeps flows to a task added earlier in the same modification batch. |
| `test_byok_anthropic_caching.py` | 4 | Anthropic BYOK structured calls put the static prefix in a cached system block. |
| `test_byok_structured.py` | 19 | Structured generation must run on the user's own key when they saved one. |
| `test_byok_tier_routing.py` | 19 | BYOK routes each call by the model_config tier it requests. |
| `test_class_diagram_fidelity_rules.py` | 14 | Class-diagram fidelity rules from a hotel-booking generation (Qwen3-30B). |
| `test_class_identifier_sanitize.py` | 7 | Tests for the identifier-name sanitizer guard. |
| `test_class_modification_unchanged_attribute.py` | 7 | An attribute edit that changes nothing is not reported as applied. |
| `test_class_pipeline_idempotence.py` | 13 | The class-diagram guards settle in one pass: feeding a generated system back through changes nothing. |
| `test_class_refactor_operations.py` | 10 | extract_class / merge_classes / promote_attribute on the modify path (#35). |
| `test_class_reply_guard_changes.py` | 7 | The reply to a generated class diagram says what the guards changed. |
| `test_claude_sampling_params.py` | 23 | Claude models that reject sampling params never receive them. |
| `test_compact_spec.py` | 27 | Compact structured-output spec: string decoding + expansion + handler wiring. |
| `test_component_deployment_registration.py` | 14 | ComponentDiagram / DeploymentDiagram must be registered in every routing and capability point, not only in the handler factory (see CLAUDE.md checklist). |
| `test_component_deployment_routing.py` | 14 | Planning for Component / Deployment diagrams: architecture words add no ComponentDiagram, a component or deployment verdict plans that diagram, and the prompt does not map architecture words to it. |
| `test_component_diagram.py` | 9 | Tests for ComponentDiagramHandler. |
| `test_composition_direction.py` | 34 | The whole of a composition is its target end, as the editor and BESSER read it. |
| `test_container_config.py` | 5 | The container's config.yaml is the old Dockerfile heredoc's output without the NLP and Streamlit keys BAF never reads here, and its log copy redacts the key the way the old ``sed`` did. |
| `test_cost_accounting.py` | 14 | Token/cost accounting matches what the providers bill. |
| `test_delete_reconnects_orphans.py` | 5 | Deleting a class must not silently orphan the ones it connected. |
| `test_deployment_diagram.py` | 9 | Tests for DeploymentDiagramHandler. |
| `test_dialog_answer_click.py` | 5 | A quick-action click that answers the open question by its exact words is decided by that question, without a classifier call. |
| `test_duplicate_end_autofix.py` | 17 | Deterministic repair for "two association ends with the same name". |
| `test_editor_contract.py` | 17 | Shared contract between the agent's structured output and the editor. |
| `test_error_fallback_budget.py` | 6 | A provider error must not fan out into the per-class incremental fallback. |
| `test_foreign_key_attribute_guard.py` | 61 | An attribute restating an association as a foreign key (`Order.customerId`) is removed only when exactly matched. |
| `test_generate_button_guard.py` | 9 | The post-build "Generate the code" button must reach the Spec-Driven flow. |
| `test_github_import_route.py` | 23 | Continue-from-GitHub chat path: "continue from github.com/x/y" must emit a ``trigger_github_import`` action (the frontend calls the backend import endpoint, loads the project, and arms the modify machinery — the agent only detects the intent and extracts owner/repo/branch). |
| `test_github_save_route.py` | 1 | 'Save to GitHub' in the chat opens the editor's GitHub save (`trigger_github_save`), not Render. |
| `test_gui_actions.py` | 15 | 'Experimental AI design' GUIs must have working links and buttons. |
| `test_gui_agent_overhaul.py` | 20 | GUI agent overhaul: structured generation, custom themes, non-destructive failure, and the Studio-grade modification path (outline + batch + edit_section). |
| `test_gui_aggregation.py` | 22 | AI-designed charts and metric cards use BESSER's aggregation. |
| `test_gui_crud_forms.py` | 35 | AI-designed record buttons and forms act on the class's data. |
| `test_gui_from_mockup.py` | 17 | A screenshot or mockup attached in the chat becomes a GUI (#643). |
| `test_gui_modify_actions.py` | 23 | Modifying an AI-designed GUI must wire new content like generation does. |
| `test_gui_reasoning_context.py` | 2 | The design-reasoning pass must plan against the real class diagram. |
| `test_gui_screen_question.py` | 23 | The "Basic CRUD pages or Experimental AI design" question for new screens: when it is asked and what each answer builds. |
| `test_gui_static_copy.py` | 2 | Static copy of a designed screen must not pose as data. |
| `test_gui_widgets.py` | 24 | AI-designed data widgets must be specific and bound to the right class. |
| `test_handler_envelopes.py` | 110 | Every handler's reply envelope, byte for byte, under a fake LLM provider. |
| `test_healthcheck.py` | 7 | The Docker health check fails when the WebSocket server does not answer or the agent nears its open-file limit. |
| `test_hotel_model_contract.py` | 15 | The hotel prose end to end: agent spec -> editor JSON -> BUML -> model contract. |
| `test_inheritance_direction_guard.py` | 11 | An abstract base declared as the CHILD of its own subclasses. |
| `test_inherited_end_collision.py` | 6 | Association ends that collide through an inheritance hierarchy. |
| `test_intent_reconcile.py` | 4 | reconcile_intent: the unified classifier is the authoritative create-vs-modify router. |
| `test_json_params_temperature.py` | 17 | JSON-mode calls must not send a temperature the model rejects. |
| `test_json_repair.py` | 42 | Tolerant parsing of LLM JSON: a stray regex backslash must not discard a model. |
| `test_lost_prompt_at_replace.py` | 3 | A full app description survives the replace/keep question. |
| `test_mandatory_cycle_guard.py` | 21 | Mandatory creation cycles (neither instance can be created first) are broken before BESSER's model-contract check rejects them. |
| `test_member_name_lookup.py` | 18 | A method must be findable by its bare name. |
| `test_member_name_replies.py` | 22 | Modification replies name the member the change is about, never junk from `target.attributeName`. |
| `test_mixed_plan_generation_pause.py` | 32 | Mixed "design X and generate Y" plans pause before generating — for EVERY generator type, not just web_app. |
| `test_model_catalog.py` | 12 | The deployment's model catalog: gateway endpoints and rates, shared with BESSER. |
| `test_model_refusal.py` | 21 | A model that declines a request must be reported as a refusal, not a failure. |
| `test_modeling_scope.py` | 70 | The modeling assistant models; it does not push code generation in its replies or suggestions. |
| `test_modification_messages.py` | 14 | The reply of a modification names the member and its owner. |
| `test_modification_null_changes.py` | 7 | A `modify_*` operation with `"changes": null` is dropped; the rest of the batch is applied. |
| `test_multiplicity_guidance.py` | 10 | The prompt must tell the model to read cardinality out of the user's prose. |
| `test_new_llm_models.py` | 39 | GPT-6 and the current Claude models get valid request params and real prices. |
| `test_object_reference_ids.py` | 2 | Object-diagram classId / attributeId come from the reference class diagram. |
| `test_ocl_constraint_removal.py` | 10 | Removing an OCL constraint through the assistant removes that constraint, not its class. |
| `test_original_request_passthrough.py` | 162 | The run must receive the user's spec, not only a summary of it. |
| `test_original_request_waits_for_the_build.py` | 3 | A request is remembered as the app's original description only once its model is built. |
| `test_packaging.py` | 10 | Packaging: src/ is the one import root, and pyproject.toml declares all of it. |
| `test_parallel_association_merge.py` | 75 | Duplicate associations for one fact (two FKs, or an FK plus a join table) are merged; genuinely distinct ones are kept. |
| `test_parallel_plan_dialogs.py` | 7 | A parallel plan opens one dialog at a time; an op queued behind it still asks if that dialog never opens, and a queued destructive change is not recomputed. |
| `test_partial_fallback_reason.py` | 10 | The class diagram's per-class fallback says why its result is partial. |
| `test_per_instance_multiplicity.py` | 36 | Per-instance multiplicity encoding in the compact class-diagram spec. |
| `test_pilot_telemetry.py` | 14 | Opt-in study telemetry: context propagation + fire-and-forget posting. |
| `test_progress_wording.py` | 24 | Progress lines for a complete build name the diagram being built. |
| `test_protocol_actions.py` | 10 | protocol.actions: the wire action names and the envelope builders. |
| `test_recent_history.py` | 16 | A conversation the agent lost is rebuilt from the client's `recentHistory`. |
| `test_reference_guardrail.py` | 13 | The shared reference guardrail (BaseDiagramHandler._validate_mod_refs). |
| `test_reply_replay.py` | 7 | Reconnect recovery: buffer the last terminal reply and replay it on demand. |
| `test_reply_turn_replay.py` | 21 | Turn-scoped reply replay. |
| `test_repo_return.py` | 40 | Coming back to a project linked to GitHub, days after the last run: the app is known and its history answerable. |
| `test_requirements_extraction.py` | 41 | Requirements extracted from a complete-system request, and the elements of the final spec that realize them. |
| `test_run8_spec_normalization.py` | 12 | End-to-end normalization of a hotel spec as the LLM actually produced it. |
| `test_session_loop_descriptors.py` | 3 | Closed sessions give their file descriptors back (BAF's per-session loops). `importorskip("patches.websocket_platform")`. |
| `test_session_store.py` | 3 | The session store: the per-session stores that expire entries register their expiry, and the reaper's one ``expire`` runs them all. |
| `test_shadowed_attributes_guard.py` | 10 | Shadowed-attribute guard: a subclass must not redefine an attribute an ancestor already declares (BUML validates attribute shadowing). |
| `test_shared_client_retry_budget.py` | 1 | The shared client's transport retries must not nest under llm_retry. |
| `test_spec_fidelity_guidance.py` | 24 | The prompt must carry over what the user actually stated. |
| `test_structured_truncation.py` | 8 | Truncated structured output: retry once with the concise instruction. |
| `test_surrogate_id_guard.py` | 36 | No surrogate `id` attribute on generated classes. |
| `test_system_rule_reply.py` | 5 | The create reply counts only the rules the user stated. |
| `test_target_kind.py` | 47 | Any target, not only web apps: the classifier names it, it is remembered per project, and the planner, confirmation and replies honour it. |
| `test_type_alias_normalisation.py` | 23 | A Java-flavoured type name must not silently become a string. |
| `test_uml_rag_indexing.py` | 5 | The UML-spec RAG must load its PDF: nothing used to, so every container's vector store stayed empty and "according to the UML spec" answers had no context. |
| `test_undeclared_enumeration_guard.py` | 17 | A closed value set must survive the model forgetting to declare its enum. |
| `test_user_profile.py` | 18 | Tests for the User Profile (UserDiagram) handler, schemas, and routing. |
| `test_ux_pilot_fixes.py` | 109 | Focused tests for UX fixes: new-diagram-tab wording, the AI-Generated screen-creation suggestion, and the clickable API-key link. |
| `test_ws_byok_socket.py` | 8 | The user's API key stays with its socket and never reaches the session. |
| `test_ws_reply_slot.py` | 6 | Reply-slot ownership across browser tabs. |
| `test_ws_session_key.py` | 3 | Session keying on connect. |
| `test_class_diagram_binding.py` | 7 | Which class diagram grounds a GUI, object or state-machine step. |
| `test_docker_context.py` | 9 | What `docker build .` copies into the image (`COPY . .` minus .dockerignore). |
| `test_workspace_context_block.py` | 6 | The workspace block every modeling prompt carries. |
| `test_large_deletion_question.py` | 3 | The question before a change that deletes many elements names them. |
| `test_other_diagram_tabs.py` | 7 | The classifier, a question and an edit reach a diagram in a tab that is not open. |
| `test_recorded_conversations.py` | 10 | Whole recorded conversations (`tests/fixtures/conversations/`) played through the real agent by `conversation_replay.py`, with the raw model answers in place of the model. |

### Live harnesses (`tests/live/`, manual)

| File | What it does | Notes |
| --- | --- | --- |
| `test_nl_generation_scenarios.py` | NL→generator **routing matrix** — drives real phrasings ("generate a database", …) and asserts each lands on an acceptable generator and never a forbidden one (e.g. database requests must never hit `django`). | Hosts the shared `_send` / `_wait_meaningful` WebSocket helpers imported by both sweeps. pytest-collected live test (1 test, skipped unless `RUN_LIVE_AGENT_TESTS=1`). |
| `test_trace_routing_scenarios.py` | The **describe_model / trace-question tie-break**, with and without `context.traceDigest`: without one, a rationale question ("why does Book have an Author association?") gets a real describe answer and only an explicit trace question the fixed no-record reply; with one, rationale and provenance are answered from the trace (a `show_trace` follows) and "what classes do I have?" stays describe. | Reuses `_unwrap` from `test_nl_generation_scenarios.py`; 1 test, skipped unless `RUN_LIVE_AGENT_TESTS=1`. |
| `wme_100_sweep.py` | Comprehensive ~97-scenario sweep: `system / webapp / other / modify / generate / vague / edge / meta`, classified ok/FLAW/FAIL. | Consolidates the earlier sweeps (its `edge` category replaces the old standalone edge-case script). **Imports `_flaws_for_system` from `wme_release_sweep.py`.** |
| `wme_release_sweep.py` | 28-scenario fidelity sweep (`system / webapp / other`) checking the "useless model" flaws — isolated classes, dup names, dangling/enum endpoints, web-app auto-run. | **Hosts `_flaws_for_system`**, the fidelity checker reused by `wme_100_sweep.py`. |
