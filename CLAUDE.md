# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Overview

`modeling-agent` is the conversational AI backend for the **BESSER Web Modeling Editor**
(`editor.besser-pearl.org`): a standalone Python service built on the **BESSER Agentic Framework (BAF)** that
talks to the frontend over a WebSocket, interprets natural-language modeling requests and returns structured
actions (`inject_complete_system`, `modify_model`, `trigger_generator`,
`trigger_smart_generator`, …) that the frontend applies to the canvas or hands to a generator.

- **Caller**: the WME frontend's `packages/webapp/src/main/features/assistant/services/AssistantClient.ts`
  (see **Wire Protocol**).
- **Own repo, own release cadence**: not part of BESSER's version number and never included in a BESSER
  release PR. Ships as its own Docker image built from this repo's `Dockerfile`.
- **Branches**: `develop` is the integration branch, `main` is production (PR `develop` → `main`). Not the same
  names as BESSER's `development` / `master`.
- One long-lived process (`modeling_agent.py`) hosting BAF's `websocket_platform` on
  `config.yaml` → `platforms.websocket.port` (default 8765); reverse-proxied at `wss://<host>/agent`.
- **Boot takes seconds**: BAF trains no classifier (no state has an intent) and the UML index builds in the
  background. The Docker `HEALTHCHECK` uses `--start-period=60s`; a boot that hangs longer is a real fault.

Long-form docs in `docs/source/`: `intent_recognition.rst` (routing), `orchestration.rst` (the request planner),
`diagram_handlers.rst`, `websocket_protocol.rst`, `configuration.rst`, `deployment.rst`,
`contributing/` (setup, testing, how-to guides).

## Setup and Testing

Python 3.11+.
```bash
python -m venv venv
source venv/bin/activate                 # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt      # runtime pins (besser-agentic-framework == 4.5.3) + test/lint tools
pip install -e .                         # the agent itself; src/ is the import root
cp config_example.yaml config.yaml       # config.yaml is gitignored; never commit real keys (same for .env)
python modeling_agent.py                 # WebSocket on :8765

python -m pytest                                    # full suite
python -m pytest tests/test_unified_classifier.py   # routing verdicts
python -m pytest tests/test_diagram_handlers.py     # cross-handler contract tests
python -m pytest tests/test_bpmn.py                 # one diagram type
lint-imports                                        # import layers (contracts in pyproject.toml)
python scripts/typecheck.py                         # pyright ratchet: errors may only go down (BASELINE)
python scripts/check_file_size.py                   # src/*.py over 1000 lines only if allowlisted, and may only shrink
python scripts/lock_desktop.py                      # refresh requirements-desktop.lock after editing requirements.txt

# Routing scoreboard: labelled messages scored against the real classifier (tests/routing_eval/README.md)
PYTHONPATH=src python tests/routing_eval/run.py --dry-run          # every row loads, no LLM call
PYTHONPATH=src python tests/routing_eval/run.py --oracle           # each row answered with its own label: checks the code after the classifier, no LLM call
PYTHONPATH=src python tests/routing_eval/run.py --repeats 3 --out run.json   # the real classifier (paid calls)
PYTHONPATH=src python tests/routing_eval/run.py --rescore run.json # re-score saved verdicts after relabelling, no LLM call
```
CI (`.github/workflows/tests.yml`) runs this suite, `ruff check`, `ruff format --check` (src, scripts, the
entrypoint; 120 columns), `lint-imports`, the pyright and file-size ratchets and
the desktop-lock check (`lock_desktop.py --check`: the desktop bundle installs `requirements-desktop.lock`, no
TensorFlow, with `--require-hashes --no-deps`) on every PR and push; `security.yml` runs CodeQL. It does not run
the routing scoreboard: run it by hand before merging a routing change, and compare the totals with the previous
run. `pre-commit` (pinned in `requirements-dev.txt`) runs the fast checks locally. Issue/PR templates are the
org's (`BESSER-PEARL/.github`), Renovate uses its preset. Fixing pyright errors? Lower `BASELINE` in
`scripts/typecheck.py` in the same commit.

**Packaging**: `pyproject.toml` installs `src/` as the import root, so the agent's packages are top-level
names (`from protocol.types import ...`, `from conversation import session_helpers`) in the app, the tests and
the image alike. Never import through `src.` and never add `sys.path` inserts. Every module lives in a package
(only the entrypoint `modeling_agent.py` sits at the repo root); a new package goes into the import-linter
layers (`tests/test_packaging.py` checks). Its `version` is the agent's only version.

**Import layering** (each top-level package is one layer and imports only those below it): `app` → `ingestion` → `execution` → `codegen` / `orchestrator` → `conversation` → `routing` → `memory` / `diagram_handlers` → `prompts` → `llm` → `utilities` → `protocol` → `common` / `schemas`. Packages on one level (`/`) do not import each other. Inside a package: `app` is `state_bodies` / `agent_setup` → `confirmation`; `conversation` is `session_helpers` → `reply_language` → the rest; `routing` is `unified_classifier` → `classifier_postprocess` / `classifier_context` → `guards` / `classification` → `generation_signals` / `intents`; `codegen` is `generation_handler` → `generation_dialogs` → `smart_generation_handler` / `generator_config`; the GUI handler sits above `gui_page_actions` / `gui_salvage` → `gui_sections` → `gui_blocks` → `gui_forms_charts` → `gui_widgets_base` → `gui_design_system` / `gui_html_converter`; `llm` is `provider` → `byok` / `cli_engine` → `tracking` / `cli_output` → `byok_config` / `model_catalog` / `model_config` / `retry`, and only `llm` imports `openai` / `anthropic`; `class_diagram_handler` sits above `class_diagram_requirements`; `app.healthcheck` (the Docker health check, its own process) imports neither BAF nor any agent package but `common`. `lint-imports` enforces all of it (`[tool.importlinter]` in `pyproject.toml`), with the one known cycle (`codegen.generation_handler` → `execution`: a confirmed generation re-runs the planned operations) ignored.

- Handler tests instantiate handlers directly, e.g. `BPMNDiagramHandler(None)` (the LLM arg is only needed by
  methods that call the model), and test deterministic repair such as `_validate_and_refine` as a pure function
  on hand-built dicts. See `tests/test_bpmn.py`.
- `tests/conftest.py` provides `FakeSession`, `FakeLLM`, `make_v2_payload()`, `make_session()` and the
  `MINIMAL_CLASS_MODEL` / `EMPTY_CLASS_MODEL` fixtures.
- **Live probing**: unit tests catch structural regressions, not LLM generation-quality drift. The scripts in
  `tests/live/` (`probe_smoke.py`, `probe_full_agentic.py`, `wme_release_sweep.py`, …) run against a running
  agent (`AGENT_WS_URL` required) and speak the real double-encoded envelope. Run the same prompt N times and diff
  the specs — a single manual browser test often lands in the "looks fine" bucket even when the failure rate is
  high. `probe_smoke.py` is fast enough for a post-deploy gate. `tests/live/test_nl_generation_scenarios.py` and
  `test_trace_routing_scenarios.py` are skipped unless `RUN_LIVE_AGENT_TESTS=1`.

## Request Flow

Routing is **one LLM call, and its verdict is final**. Code after the classifier may complete a verdict from facts
(workspace content, protocol fields, the open dialog) but never re-reads the user's wording to send the message
somewhere else. Full detail: `docs/source/intent_recognition.rst`.

```
WebSocket message
  → protocol/adapters.py + protocol/types.py        parse wire payload → AssistantRequest
  → routing/unified_classifier.py                    THE ROUTER
      classify_message() → UnifiedClassification, cached per BAF event by get_or_classify().
      Returns the intent (which of the 11 states) AND every sub-routing field downstream code
      needs (generation_route, generator_type, target_diagram_type, also_diagram_types,
      then_generate, model_disposition, pending_flow_action, …), with no second prompt.
      Rules live in prompts/classifier.py. _post_validate() only fills in missing fields.
  → app/state_bodies.py                              state body; modeling bodies funnel through
                                                     execution/planning.py::execute_planned_operations
  → orchestrator/request_planner.py                  plan_assistant_operations(): the verdict's diagrams
      and then_generate become ordered model / generation steps. It adds only what follows from
      facts: class diagram first, prerequisite diagrams the workspace lacks, the web-app route.
      No regex, no LLM call. With no diagram named: workspace_orchestrator.default_diagram_type()
      (create: ClassDiagram; modify: the open diagram, then FALLBACK_PRIORITY over the snapshot)
  → diagram_handlers/registry/factory.py             DiagramHandlerFactory.get_handler(type)
  → handler.generate_complete_system / generate_modification / …
  → response envelope sent back over the WebSocket
```

- **`SYSTEM_PROMPT` in `prompts/classifier.py` is the routing rulebook**, in six short sections: the intent, the
  generation route, which diagrams, what kind of software, the pending question, small fields. The schema field
  descriptions in `routing/classification.py` (re-exported by `unified_classifier.py`) are one line each; the rules live only in the prompt.
- **To change routing**: add or fix the rule in the prompt, add rows to `tests/routing_eval/cases/`, and run the
  scoreboard (see Setup and Testing) against the previous totals. A deterministic rule is allowed only when it
  reads facts (workspace content, protocol fields, the open dialog, session records), never the user's wording.
  `_post_validate()` (`routing/classifier_postprocess.py`) is shape-only: it fills a missing `generation_route` or `refined_instructions` and drops
  malformed target and language values. The one rule after the call is `_generate_button_guard()`: the exact
  prompt of the post-build "Generate application" button goes to the smart route when this project's class
  diagram was built by the agent from the user's request.
- **Every deterministic routing rule outside the classifier lives in `routing/guards.py`**, as a pure function
  over the request or message (and the verdict where it depends on it): before the classifier,
  `skips_classification`, `frontend_event_verdict` and `auto_fix_verdict`; after routing, in the receiving state,
  `reconcile_intent`, `modeling_guard(message, intent_name)` (injection input, then a bare undo; first match
  wins), `quick_response_key` (a message with no verdict only), `trace_question_guard` and `generation_route`.
  Empty and contentless creates are the classifier's `needs_clarification`. They choose how the receiving state answers (a canned
  reply, a decline, an answer instead of a model); none moves the message to another intent. State bodies and
  the generation handler only map a guard's decision to a reply, with a row in `tests/test_routing_guards.py`.
  Answers to a pending question (replace/keep, GUI choice, generator confirmations) are parsed by the
  pending-flow handlers (`app/confirmation.py`, `codegen/generation_handler.py`), not by these guards.
- **A fallback verdict is answered, never modelled.** In the create and modify states, `fallback_intent` (the
  classifier failed or found no fit) gets a quick response or the fallback LLM reply. Building or editing a model
  on a guess is never right.
- **Continue from GitHub**: the classifier routes "continue from github.com/x/y" to `generation_intent` (route
  `other`); only for that verdict does the generation handler read owner, repo and branch with
  `_extract_github_reference()` (`routing/generation_signals.py`) and emit `trigger_github_import` before any
  sub-route dispatch. A URL in any other verdict (a save, a generate-and-push, a cited example) imports nothing.
- **BAF's own intent classifier is not used.** No state has an intent (no `when_intent_matched` anywhere), so BAF
  builds and trains no classifier at startup. Every message is routed by the unified classifier: a typed message
  (a JSON event) and a spoken one (BAF transcribes it to a plain-text event; `parse_assistant_request` rebuilds the
  request from the `_voice_context` the editor sent) both match `ReceiveMessageEvent`, which is what the transitions
  listen for. Never add `when_intent_matched` to a state: it would make BAF train a classifier for that state.
  If the unified call fails (`fallback_intent`), the message goes to the state's fallback.
- **Transition priority** (`state_bodies.add_unified_transitions`): 0 `_ensure_unified_classification` (side
  effect, always False) → 1 `json_intent_matches` (cached verdict) → 2 `route_to_generation` (`frontend_event` and
  pending generator flows only; `should_route_to_generation()` makes no LLM call and runs no text heuristics) →
  3 `json_no_intent_matched` (state fallback). All four listen for `ReceiveMessageEvent` (typed and spoken).
- **A pending flow suppresses intent matching by design**: while the assistant awaits an answer,
  `json_intent_matches()` returns False for every intent unless the classifier set
  `pending_flow_action="new_request"`. A message that looks "stuck" is usually this, not a routing bug.
- **Pending dialogs are one session variable** (`PENDING_DIALOGS`), read and written only through
  `common/pending_dialogs.py` (`get` / `put` / `clear`; a slot name is not a session key). Several can be
  open at once (the mismatch "Update model + generate" chain, a paused "design X and generate Y" plan), so
  `PRECEDENCE` fixes the order: `resume_pending()` in `_common_preamble` tries the open dialogs' handlers
  (`app/confirmation.RESUME_HANDLERS`) in it, and the classifier is shown the first open one. Generator
  menu and settings answers reach `handle_generation_request` through routing. A new dialog adds a slot, a
  kind in `PRECEDENCE`, a resume handler and a question in `_pending_flow_context`
  (`docs/source/orchestration.rst`, "Pending Dialogs"). A message from another editor conversation (a new
  payload `sessionId`: a project switch, a new chat) closes every open dialog (`follow_conversation`).
- **Wrong diagram type?** It is the verdict's `target_diagram_type` / `also_diagram_types` (the `[classify]` log
  line shows `target=`): fix the rule in the prompt's section 3. The planner never picks a type from the wording.

## Adding (or Auditing) a Diagram Type

Every type must be registered in **all** of these places — a missed one is easy to introduce and easy to miss
in manual testing. Walkthrough: `docs/source/contributing/howto_guides.rst`.

1. `src/schemas/<type>.py` — Pydantic schemas for structured output (complete system,
   modification actions with `Literal` names); re-export from `src/schemas/__init__.py`
2. `src/diagram_handlers/types/<type>_diagram_handler.py` — the handler (see below), with its prompt text in
   `src/prompts/<type>.py`; replies built with `protocol.actions`. Add its cases to
   `tests/test_handler_envelopes.py` and regenerate the fixture
3. `src/diagram_handlers/registry/factory.py` — add to `HANDLER_CLASSES` (keyed on the handler's own
   `get_diagram_type()`)
4. `src/routing/classification.py` (re-exported by `unified_classifier.py`): token in `_TARGET_DIAGRAM_TYPES` **and** vocabulary in section 3 of
   `SYSTEM_PROMPT` (`src/prompts/classifier.py`), plus a unit for it in `_RELEVANT_DIAGRAM_TYPES` (the WORKSPACE
   CONTEXT lines, `src/routing/classifier_context.py`). This is what makes the type reachable: the classifier is the only thing that picks a diagram
   from the user's words. Add rows for it to `tests/routing_eval/cases/` and run the scoreboard.
5. `src/orchestrator/workspace_orchestrator.py`: `FALLBACK_PRIORITY` (the order in which `default_diagram_type()`
   looks through the project snapshot when nothing names a diagram), and `_DIAGRAM_LABELS` in
   `src/orchestrator/request_planner.py` (the name a multi-diagram plan gives the step). There are no keyword
   tables to extend: `KEYWORD_TARGETS` and `_IMPLICIT_PATTERNS` are gone, the classifier names the diagram
6. `src/app/state_bodies.py` — `_QUICK_RESPONSES["what_can_you_do"]` and `["help"]` (bump the hardcoded type count),
   the fallback prompt in `src/prompts/fallback.py` (shared by `global_fallback_body` and `greetings_body`), optionally a
   `modeling_help_body` branch
7. `src/protocol/wire.py` — `DiagramType` (`SUPPORTED_DIAGRAM_TYPES` in `types.py` is derived from it; re-export
   the schema and bump `PROTOCOL_VERSION`); an `activeDiagramType` outside it is silently normalized
   to `ClassDiagram`. In `src/protocol/v4_to_v3.py`, map the type's v4 node / edge types whose v3 name differs in
   `_NODE_TYPE_V4_TO_V3` / `_EDGE_TYPE_V4_TO_V3`; an unmapped type keeps its v4 name and handlers miss it
8. `src/diagram_handlers/registry/metadata.py` — `DIAGRAM_TYPE_METADATA`
9. `src/conversation/suggestions.py` — a suggestion list + `_DIAGRAM_SUGGESTION_HANDLERS` entry
10. Tests — `tests/test_diagram_handlers.py` plus a dedicated `tests/test_<type>.py`
11. Docs — `README.md` "Supported Diagram Types" table, `docs/source/diagram_handlers.rst`,
    `websocket_protocol.rst`, `getting_started.rst`
12. Frontend (separate repo) — the type must exist in the WME's diagram-type union and be a valid
    `activeDiagramType`

Capability lists are duplicated with no single source of truth (`prompts/classifier.py`, `_QUICK_RESPONSES`,
`prompts/fallback.py`, `suggestions.py`, README): grep for an existing type's name (e.g. `"quantum"`) to find
every place. Two tokens break the `<Name>Diagram` convention: BPMN is `"BPMN"` (the editor's converter sets the
Apollon `model.type` to `"BPMNDiagram"` itself) and User Profile is `"UserDiagram"`.

**Test routing from outside the feature.** Opening the new type's tab and asking for changes never exercises the
classifier's diagram choice: `context.activeDiagramType` already gives the answer away. Test from a *different*
tab, with phrasing that doesn't literally name the type, and keep those messages as scoreboard rows
(`workspace.active` set to another type).

## Diagram Handlers

Handlers extend `BaseDiagramHandler` (`src/diagram_handlers/core/base_handler.py`) and implement four abstract
methods: `get_diagram_type()` (the WME storage-bucket token), `get_system_prompt()` (design rules),
`_build_system` (primary path) and `_build_modification` (edits), plus `generate_fallback_modification`. The public
`generate_complete_system` / `generate_modification` are **template methods** on the
base class: they run the `_prepare_*` hook (prompt building; a crash there propagates to `model_operations`' error
reply, and a `ReplyNow` answers without the LLM), then the `_build_*` hook, and turn an `LLMPredictionError` into
the handler's `_SYSTEM_FAILURE_MESSAGE` / `_MODIFY_FAILURE_MESSAGE` reply (with
`_LLM_FAILURE_CODE` / `_MODIFY_FAILURE_CODE`) and any other exception into a `generation_error` reply that
applies nothing; override the
`_*_failure_reply` / `_*_crash_reply` hooks only when a handler answers differently. Every hook gets the entry
point's arguments plus `prepared`; per-request values never go on the handler (a singleton shared by all sessions). Layout, retry, structured output and two-pass
generation are inherited. Details: `docs/source/diagram_handlers.rst`.

- **Two-pass generation** (`predict_two_pass_structured`): a free-text reasoning pass, then a structured pass into
  the Pydantic schema. Skipped below `_TWO_PASS_MIN_LENGTH = 250` characters of the **raw** user message (not the
  enriched prompt, or history and workspace context would push trivial requests onto the expensive path). The
  reasoning prompt is the highest-leverage place to fix systematic completeness gaps (see
  `prompts/bpmn.py`'s `reasoning_prompt`, which stops the model merging several decision points into one
  gateway).
- **Deterministic post-generation repair** (`_validate_and_refine` / `_connect_orphaned_nodes` in
  `bpmn_diagram_handler.py`): prefer fixing the root cause in the prompt; add a repair pass only for invariants the
  LLM statistically violates and where a cheap, evidence-grounded heuristic exists — never a blind guess.
- **LLMs never emit positions.** `core/layout_engine/` runs after every generation (Sugiyama layout for class
  diagrams, per-type grids otherwise).

## Prompts

All prompt text lives in `src/prompts/`, one module per diagram type or state (`classifier`, `class_diagram`,
`bpmn`, `gui`, …, `fragments` for rules several handlers share, `modeling_help`, `describe_model`, `traceability`,
`fallback`, `uml_rag`, `file_conversion`, `reply_language`, `spec_driven`, `model_operations`,
`conversation_memory`). A static prompt is a constant (`MODIFY_SYSTEM_PROMPT_CLASS`); a prompt built from the
request is a function of exactly those values (`reasoning_prompt(user_request)`). Call sites import the module
(`from prompts import bpmn as bpmn_prompts`) and look the prompt up by name.

- Edit wording in the prompt module, never at a call site.
- System prompts are composed at import time and must stay byte-identical across calls, or the prompt cache
  misses (`docs/source/configuration.rst`, "Static prefix first"): nothing per-request in a constant.
- `tests/test_prompt_snapshots.py` pins a hash of every prompt; a deliberate change updates its hash (the failure
  prints the new one) in the same commit.

## Wire Protocol

Full reference: `docs/source/websocket_protocol.rst`. The traps:

- **The contract is `src/protocol/wire.py`** (Pydantic models, camelCase on the wire). `python
  scripts/export_protocol_schema.py` writes `schemas/agent-protocol.schema.json`, from which the WME generates its
  TypeScript types; CI fails when the committed file is stale (`tests/test_protocol_schema.py` too). A wire change
  edits the model, re-exports, and bumps `PROTOCOL_VERSION` (minor for additive, major for breaking). The first
  frame of each turn (`replySeq` 1) carries `protocolVersion`; inbound payloads still say `"2.0"` and any 2.x is
  accepted.
- **Inbound is double-JSON-encoded.** BAF's `Payload.decode()` reads only `action`, `message`, `history`, so the
  frontend's v2 payload (`protocolVersion`, `clientMode`, `sessionId`, `context.activeDiagramType`, …) is
  JSON-stringified into the `message` field of a `user_message` envelope. `_unwrap_v2_envelope()` in
  `protocol/adapters.py` recovers it and merges it over the outer one.
- **Outbound streams are wrapped again**: each chunk is `{"action": "agent_reply_str", "message": "<JSON string>"}`
  whose inner JSON is `stream_start` / `stream_chunk` / `stream_done`. When probing the agent directly, replicate
  both layers and unwrap them in the order `AssistantClient.ts` does (`extractActionPayload`) — a single-level
  unwrap treats every response as unknown and hangs.
- **Inbound diagram models may be v4 (React Flow `{nodes, edges}`)**. `parse_v2_payload` converts every
  v4 model in `projectSnapshot` to the v3 `{elements, relationships}` shape via `protocol/v4_to_v3.py` (a
  legacy `activeModel` is ignored). If the active tab fails to convert, the request fails with
  `ModelConversionError`; a failed background tab gets `model: None`. This inverts the frontend's `versionConverter.ts`; the mapping lives in BESSER's
  `docs/source/migrations/uml-v4-shape.md`; BESSER's JSON Schema of the v4 format is vendored at
  `schemas/diagram-v4.schema.json` (source in `.SOURCE.txt`, never edit it), and `tests/test_diagram_v4_schema.py`
  validates the v4 fixtures and the converter's type tables against it. All downstream code reads v3 only; never
  add a v4 branch downstream.
  GUI, Quantum and Knowledge Graph models pass through.
- **Outbound specs must work in both editors**: the production v3 editor and the v4 (React Flow) editor apply
  them with their own modifiers, and the agent ships first. Changed specs (state-machine `remove_transition` by
  `transitionId` and `add_transition` endpoints in `changes`, BPMN `governanceDsl` generated from `governancePolicy`,
  …) are listed in `websocket_protocol.rst`; check a new spec shape against both editors' `modifiers/`.
- **Handshake hook** (`app/handshake.py`, passed as `process_request` by the BAF patch): `GET /health` answers
  readiness without an LLM; with `BESSER_LOCAL_TOKEN` set (desktop app), the handshake needs `?token=` (else 401)
  and backend calls send `X-BESSER-Local-Token` (`common/local_token.py`). Unset: unchanged.
- **`user_id` is a URL query param** (`wss://host/agent?user_id=…`), read by `_extract_parameter_from_request('user_id', ...)` in
  `patches/websocket_platform.py`. It keys the BAF session; conversation memory keys on the inner `sessionId`
  under that BAF session id (`memory.memory_session_key`: `<user_id>:<sessionId>`).
- Other inbound actions: `user_voice` (base64 audio → whisper-1), `user_set_variable` (arms BYOK via
  `user_api_key` / `user_api_provider` / `user_api_model` / `user_api_base`, passes `_voice_context`, carries the
  keep-alive heartbeat), `frontend_event` (generator result echo, routed deterministically, never classified),
  `replay_last_response` (after a reconnect: with `turnId` + `appliedSeqs`, re-send only that turn's unacknowledged terminal replies; without, the session's last terminal reply).
- Emitted actions — terminal: `inject_complete_system`, `modify_model`, `assistant_message`,
  `agent_error`, `create_diagram_tab`, `trigger_generator`, `trigger_smart_generator`, `trigger_github_import`,
  `trigger_export`, `trigger_deploy`, `trigger_github_save`, `auto_generate_gui`, `show_trace` (after a trace answer; its `artifactId`
  only ever from `context.traceDigest.focus`); non-terminal: `progress`, `stream_start`, `stream_chunk`,
  `stream_done`. `inject_element` is no longer sent (the single-element path is gone since protocol 2.4; the schema keeps it
  for older agents). There is **no `switch_diagram` action**. Terminal replies (`_TURN_REPLY_ACTIONS`) carry the turn's
  `llmUsage` once it made an LLM call, stamped in `_send_to_session`. An assistant-engine fault's `agent_error` adds
  `engineStatus` / `engine` (`user_key_reply`), so the editor offers the engine's fix, not a key.
- The editor's `context.projectName` / `projectMetadata` / `activeModel` are declared in `wire.py` and ignored
  (everything is read from `projectSnapshot`).
- **Every action name is `protocol.actions.Action`** (a `StrEnum`: equal to its string, serialized as it): never
  write an action literal (`tests/test_protocol_actions.py` fails on one outside `protocol/`). Build the repeated
  envelopes with its builders (`assistant_message`, `inject_complete_system`, `model_reply`,
  `show_trace`);
  they keep the key order, and `tests/test_handler_envelopes.py` pins every handler's JSON byte for byte.

## Where Things Live

```text
modeling_agent.py                 Entrypoint: BAF agent, 11 states, wiring
schemas/agent-protocol.schema.json  Generated from src/protocol/wire.py (scripts/export_protocol_schema.py)
scripts/                          Dev and CI scripts (not packaged)
pyproject.toml                    Package (src/ as import root, editable install), version, import-linter contracts
config_example.yaml               Template for the gitignored config.yaml
Dockerfile                        Image; its entrypoint is app.container_config (config.yaml from env)
patches/websocket_platform.py     Vendored over pip-installed BAF 4.5.3 (see below)
tests/routing_eval/               Routing scoreboard: labelled messages (cases/*.jsonl) and run.py
src/
  app/                            The top layer: agent_setup.py (LLM/RAG/STT/factory bootstrapping), state_bodies.py
                                  (state bodies, transitions, global fallback, quick responses), confirmation.py
                                  (resume_pending, replace/keep and GUI-mode choice flows), container_config.py (Docker
                                  entrypoint: config.yaml from AgentSettings), handshake.py (/health and the
                                  local token), desktop_key.py (the desktop app's LLM key), healthcheck.py
                                  (Docker HEALTHCHECK), session_loops.py (closes a session's event loop)
  ingestion/                      file_handling.py (the attachment step of a turn), file_conversion_handler.py
                                  (file → diagram spec)
  execution/                      planning.py (multi-op dispatch), model_operations.py, progress.py
  codegen/                        generation_handler.py (generator requests and pending generator flows; re-exports
                                  generation_dialogs.py: Spec-Driven confirmation/mismatch dialogs, and
                                  generator_config.py: generator settings), smart_generation_handler.py
                                  (Spec-Driven Agent trigger)
  orchestrator/                   request_planner.py (verdict → ordered operations), workspace_orchestrator.py
                                  (default diagram when none is named, diagram id of a tab),
                                  request_builders.py (re-targeted requests)
  conversation/                   session_helpers.py (reply/stream helpers), reply_language.py, reply_copy.py,
                                  suggestions.py ("What's next?"), telemetry.py, agent_context.py (runtime handles
                                  the entrypoint fills in)
  routing/                        unified_classifier.py (the router; its verdict model in classification.py,
                                  prompt context in classifier_context.py, shape checks in
                                  classifier_postprocess.py), guards.py (deterministic routing
                                  rules), generation_signals.py (generator prerequisites + signals), intents.py
  memory/                         Verbatim window + rolling LLM summary per session
  diagram_handlers/               core/ (base_handler, layout_engine/: one module per
                                  diagram type plus geometry and sugiyama), types/ (one handler per
                                  type + gui_design_system.py, gui_html_converter.py; the GUI handler's builders
                                  in gui_widgets_base / gui_forms_charts / gui_blocks / gui_sections /
                                  gui_page_actions / gui_salvage), registry/ (factory, metadata)
  prompts/                        Prompt text, one module per diagram type or state (see Prompts)
  schemas/<type>.py               Structured-output schemas
  llm/                            provider.py (the only SDK caller: text, JSON, structured, stream, vision), retry.py
                                  (shared-client retry), byok.py (per-request bring-your-own key), cli_engine.py +
                                  cli_output.py (the user's installed AI CLI as engine), byok_config.py
                                  (its contextvar), model_config.py (per-call-site model tiers, all
                                  BESSER_AGENT_MODEL_* overridable), model_catalog.py,
                                  tracking/ (token/cost tracking, turn_usage.py: the turn's llmUsage;
                                  prices: tracking/data/model_prices.json)
  utilities/                      Model summaries/resolution, JSON repair, model_utils.py, trace_digest.py
                                  (renders context.traceDigest for trace questions),
                                  user_metamodel.py (the bundled User Profile metamodel: data/)
  protocol/                       wire.py (the wire contract as Pydantic models, PROTOCOL_VERSION), actions.py
                                  (wire action names + envelope builders), types.py, adapters.py,
                                  message_limits.py, v4_to_v3.py (inbound v4 → v3 model normalizer)
  common/                         agent_config.py (tunable constants), settings.py (AgentSettings: every env var,
                                  read nowhere else), session_store.py (the per-session store expiries the
                                  reaper runs), session_keys.py (every session-state key: import, don't use
                                  literals), pending_dialogs.py (pending dialogs: slots, precedence), errors.py
```

**`patches/websocket_platform.py`** is copied over BAF's file at image build. Stock BAF evicts the `_connections`
slot unconditionally on close; with the stable `?user_id=`, a tab's two sockets (widget + drawer) share one
session key, so a closing socket would drop the live one's replies. The patch adds an ownership-guarded delete and
reply-route-to-sender, keeps the BYOK variables with their socket (never on the session), and sets/resets the
per-request BYOK contextvar, and passes the agent's handshake hook (`app/handshake.py`: `/health`, local token) as
`process_request`. It checks the chat caps on the server key when a message arrives and names the turn's cap
accounts in the context (`llm/tracking/usage_caps.py`); the turn checks them again when it starts. It also accepts
only the editor's actions and session variables (`_voice_context`,
stamped with the tab's `sessionId`), caps frames at 96 MiB when `max_size` is unset, and serves again after an
accept error. **Re-vendor it if the BAF pin changes, keeping all of this.**

## LLM Pitfalls

- **One door to the SDKs**: every LLM call goes through `llm.provider.LLMProvider` (`complete`, `parse`, `stream`,
  `vision`), which routes the request's BYOK key, records usage with the model actually called, applies
  the sampling rules and raises `ModelRefusal`. Only `llm/` may import `openai` / `anthropic` (import-linter);
  never post to a model API with `requests`/`httpx`.
- **Two shared LLM instances**: `gpt` is the structured/JSON path, `gpt_text` is free text (help, greetings, RAG,
  streaming); code gets one injected (handlers, `stream_llm_response`) and calls it through `LLMProvider(llm)`.
  Both default to the `MODEL_CLASSIFIER` tier; generation call sites pass `model=` from `model_config.py`. Passing
  the wrong one breaks silently or raises a JSON-parse error deep in `predict_structured`.
- **Reasoning models reject `temperature`** (gpt-5+/gpt-6, o-series, and recent Claude families).
  `model_config.sampling_params(model, temperature)` picks `temperature` or `reasoning_effort`; `LLMProvider`
  applies it, so call sites never pass either parameter themselves.
- **A new `MODEL_*` default needs a price**: the model catalog or `llm/tracking/data/model_prices.json` (a copy of
  BESSER's vendored price file; refresh both together, `tests/test_token_tracker.py` compares them) — an unknown model
  falls back to placeholder pricing and every reported cost silently becomes an estimate.
- The Docker entrypoint (`python -m app.container_config`) generates `config.yaml` from `AgentSettings`, redacts
  the `api_key` line from its own log output, and emits `platforms.websocket.origins` from `BESSER_AGENT_WS_ORIGIN` / `BESSER_AGENT_WS_ORIGIN_ALT`
  plus localhost dev origins.
