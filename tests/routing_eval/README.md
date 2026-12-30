# Routing scoreboard

Labelled user messages, scored against the real classifier. It answers one
question before a routing change is merged: did routing get better or worse
overall?

Unit tests stub the LLM, so they cannot see classifier drift. The live suites
in `tests/live/` need a running agent. This one calls `classify_message`
directly: no agent, no WebSocket, no session.

## Run

```bash
PYTHONPATH=src python tests/routing_eval/run.py --repeats 3
```

- `--dry-run` checks every row loads and builds a request, without an LLM call.
- `--oracle` answers each row with its own label, without an LLM call. A row that fails there is broken by the code after the classifier, not by the model.
- `--only <file-or-id-substring>` runs a subset.
- `--out <file.json>` writes every verdict. `--rescore <file.json>` scores them again after a label fix, without an LLM call.

The report gives two scores per row from one LLM call: `raw` (what the model
answered) and `final` (after `_post_validate`). A guard earns its place only if
`final` beats `raw` on the rows it touches without breaking others.

## A row

One JSON object per line in `cases/*.jsonl`:

```json
{"id": "deploy-ship-substring-01",
 "message": "how do I try the membership app?",
 "lang": "en",
 "workspace": {"active": "ClassDiagram", "classes": ["Member", "Plan"]},
 "expect": {"intent": ["generation_intent"], "generator_type": [null]},
 "forbid": {"generator_type": ["deploy"]},
 "source": "new: 'ship' inside 'membership' tripped the deploy word net",
 "seen_in_prompt": false}
```

| Field | Meaning |
|---|---|
| `id` | Unique, kebab-case, prefixed by the file's topic. |
| `message` | Exactly what the user typed. |
| `lang` | ISO 639-1 code of the message. |
| `workspace` | What the editor holds. All keys optional: `active` (diagram type of the open tab, default `ClassDiagram`), `classes` (class names; empty or absent = no class model), `gui_pages` (number of GUI pages with content), `diagrams` (`{"StateMachineDiagram": ["Idle", "Busy"]}` for other diagram types and their element names), `tabs` (`{"ClassDiagram": {"Shop": ["Order"], "Warehouse": ["Shelf"]}}` for a diagram type with several tabs: title and element names, the first one is open), `github_has_code` (linked repo holds a generated app), `trace` (a traceability record was sent), `change_target` (`"app"` or `"model"`: the editor's "changes go to" indicator, sent as `context.changeTarget` only while the project has a generated app; absent = an editor that does not send it). |
| `files` | Names of the files attached to the message. |
| `history` | Earlier turns, oldest first: `[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]`. |
| `recent_smart_gen` | `true` when a Spec-Driven run finished in this project minutes ago. |
| `remembered_target` | `{"kind": "other", "description": "native Android app", "architecture": null}` when the user stated a target earlier. |
| `built_from` | The user's request the assistant built this project's model from, when it did. Absent for a model the user drew. |
| `pending` | The open question, if any: `gui_choice`, `gui_choice_failed` (asked again after a failed AI design), `replace_confirm`, `replace_confirm_tab`, `destructive_confirm`, `smart_confirm`, `generator_menu`, `generator_config:<generator>`, `generate_confirm:<generator>`. |
| `expect` | Verdict fields to score. Each key lists every acceptable value (`null` allowed). Only listed keys are scored. |
| `forbid` | Values that fail the row outright, whatever else matched. |
| `expect.plan` | Optional: the ordered steps the agent should run, e.g. `["model:ClassDiagram", "model:GUINoCodeDiagram", "generation:web_app"]`. |
| `source` | Where the row comes from: a commit, a test file, or `new`. |
| `seen_in_prompt` | `true` when the message (or a near copy) is an example in `src/prompts/classifier.py`. Such rows prove nothing about generalisation and are reported separately. |

Scorable `expect` keys: `intent`, `generation_route`, `generator_type`,
`target_diagram_type`, `target_tab`, `model_disposition`,
`pending_flow_action`, `pending_flow_answer`, `target_kind`, `needs_clarification`, `start_over`,
`domain_mismatch`, `trace_view`, `about_last_run`, `undo_last_change`, `generator_options` (each accepted value is a list), `plan`.

## Labelling rules

- The label is what a user would want the product to do, not what the code
  does today.
- List every acceptable value. If two readings are both fine, list both.
- If reasonable people would disagree on the right behaviour, leave the row
  out. A wrong label is worse than a missing row.
- Score as few fields as the row is about. A row about deploy vs export scores
  `generator_type`, not `model_disposition`.
- Keep messages as people type them: short, lower case, typos, mixed
  languages.
