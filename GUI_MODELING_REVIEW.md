# GUI modeling review: how good is the agent at modeling GUIs?

Date: 2026-12-01. Branch `feature/gui-modeling-quality`, stacked on `feature/gui-copy-section` (#856).
No live or paid LLM call was made for this review.

## Verdict

- **Generating a new AI-designed GUI is decent, not "pretty bad".** In the four most recent saved runs (16-18 Nov) every page has one shared navigation bar, every nav link resolves, tables, charts and metric cards are bound to the class model, and forms that create a record are bound. The pages look designed (see `review-evidence/n2-recs-recommendations.png`, `n1-quiz-quiz-session.png`).
- **Editing an existing GUI was the weak part, and it was worst on Basic CRUD pages**, the editor's default screens. The agent read each such page as one opaque "section", so most edit requests could only hit the whole page or nothing. This is very likely what Jordi ran into: the menu of a Basic CRUD app sits inside a page shell, where neither the agent nor the editor's own Add Page looked.
- **On AI-designed pages, small edits were blind rewrites.** The prompt asked the model to rewrite a section "carrying over what should stay" without ever showing it the section.

Nine commits on this branch fix the parts that can be verified without a model. What still needs a real model run is listed at the end.

## Method and evidence

- Read the whole GUI path: `src/prompts/gui.py`, `gui_nocode_diagram_handler.py`, `gui_design_system.py`, `gui_html_converter.py`, `src/schemas/gui_diagram.py`, and the classifier rules for GUI requests.
- Surveyed real saved agent output (read only):
  - `live-builds/cases/a1`, `a2`, `n1-quiz`, `n2-recs` (`project.json`)
  - `besser-deck/tools/model-it-run2/project-final.json`
  - `evals/spec-driven-gen/cases/hotel-availability-gui/project.json`
  - `verification/cases/hotel/project.json` and `tests/fixtures/hotel_booking_reference_model.json` (Basic CRUD pages)
- Fed hand-written LLM-style specs through `generate_complete_system` and `generate_modification` with the model call stubbed, as the tests do.
- Rendered the GrapesJS JSON to static HTML and took screenshots with headless Chrome. Data widgets are drawn as labelled boxes, so the screenshots show layout and copy, not the real widget rendering.
- Scripts and screenshots are in `review-evidence/` (`survey.py`, `detail.py`, `render.py`, `roundtrip.py`).

One probe result was wrong and is not a finding: my first survey reported charts as unbound. Charts carry their class in the `series` attribute, not in `data-source`; they are bound.

## Findings, ranked by user impact

### 1. Basic CRUD pages were invisible to edits (fixed)

- **User asks:** "rename the Booking heading", "remove the intro line", "add a notes section to Booking", "copy the menu to all pages" on the default CRUD screens.
- **User got:** the outline sent to the model was `- Booking: section` for every page. `remove_section` could only delete the whole page content, `edit_section` replaced the whole page including the sidebar, and an appended section landed under the full-height shell.
- **Evidence:** a CRUD page is `wrapper > div > [nav, main > [h1, p, table, buttons]]`, and its headings keep their text in text nodes, not in `content` (`tests/fixtures/hotel_booking_reference_model.json`). Old outline: `- Guest: section`. New: `- Guest: nav | Guest | Manage Guest data | Guest List`.
- **Fix:** commit `e19224a`.

### 2. The sidebar menu of a CRUD app did not reach new or other pages (fixed)

- **User asks:** "add a Reports page", "clone the menu on all the pages" (BESSER #856).
- **User got:** a blank page with no sidebar (`review-evidence/crudbefore-reports.png`). `copy_section` with `nav` found nothing, because the nav is not a top-level band. A nav entry cloned for a new page shared its id with the original, which the editor resolves by dropping the clone's styles.
- **Evidence:** after the fix the new page has the sidebar, is listed, and is the active entry (`review-evidence/crud-reports.png`). The active look lives in `#id` style rules, so it has to move with the id.
- **Fix:** commit `89c49d3`.

### 3. `edit_section` was a blind rewrite (fixed in code; effect on a real model unmeasured)

- **User asks:** "reword the intro", "drop the second button", "change the hero title".
- **User got:** the only tool is a full-section rewrite, and the model saw headings only. Prompt rule 3 said "carry over what should stay" about content it was never shown. Any live table or wired button in the section was rebuilt from a guess or lost.
- **Evidence:** old `modification_request` in `src/prompts/gui.py` carried only the outline. The markup of a whole app is small: 4.8k to 20k characters on the seven saved apps.
- **Fix:** commit `03159ae`. The user message now carries each section's markup; live widgets and wired buttons are `<!--WIDGET:keep-N-->` markers that put the same node back. A section rebuilt from its own source is the same component tree on 156 sections of seven saved apps (`review-evidence/roundtrip.py`); the only difference without class metadata is a form's class binding, which the real flow restores through `data-class`.

### 4. A removed method button came back (fixed)

- **User asks:** "remove the Reserve button".
- **User got:** the button returned at once, and again after any later edit, because every pass re-added "missing" method buttons under each bound table.
- **Fix:** commit `b314881`. Side effect: a method added to the class diagram later no longer appears under existing tables on the next GUI edit.

### 5. KPI figures stacked as full-width sections, with large gaps (fixed)

- **User asks:** a dashboard with a few key figures.
- **User got:** one full-width card per figure down the page, 8 to 12rem apart (`review-evidence/a2-dashboard.png`, `before-dashboard.png`).
- **Cause:** a section holds one widget, so a row of bound metric cards cannot be authored. The prompt's own `kpi_row` exemplar (`gui_design_system.py:900`) shows hard-coded figures, which `STATIC_COPY_RULES` forbids on an app with a class model. Every `ds-section` also carries band spacing above and below.
- **Fix:** commits `b3630ef` (KPI row) and `50f4a0f` (column spacing). Result: `review-evidence/after-dashboard.png`.

### 6. A custom colour kept the preset's gradient (fixed)

- **User asks:** a teal app.
- **User got:** on the `startup` preset, violet-to-pink primary buttons, a violet hero and a violet shadow in a teal app. The earlier `GUI_FIDELITY_REVIEW.md` reported the same.
- **Fix:** commit `59ea42c`.

### 7. Recolour claimed success on id-styled sections (fixed)

- **User asks:** "make the sidebar teal".
- **User got:** "Changed the nav section color", while the gradient in the element's `#id` rule still showed.
- **Fix:** commit `9c2a8c5`.

### 8. The look of an existing GUI cannot be changed (not fixed)

- **User asks:** "make it dark", "use our brand green", "change the font".
- **User gets:** only `recolor_page`, which sets the page background on every page whatever `pageName` says. Cards, nav, buttons and text keep their colours.
- **Evidence:** no theme operation in `GUIModificationSpec`. A token-based restyle would not help on AI-designed apps: in 3 of 4 recent runs the model's own CSS uses literal colours and never `var(--ds-*)` (0 of 20, 0 of 31, 0 of 33 colour values).
- **Recommendation:** a `restyle` operation where the model rewrites the app `css` plus the theme tokens, and a generation-prompt line asking for `var(--ds-*)` in its CSS. Both need live runs to judge.

### 9. Dead controls and unfiltered metrics in real output (not fixed)

- `a2` Dashboard: a "Refresh dashboard" button with no action; a metric titled "On-track Resolutions" that counts all records (no filter).
- `n2-recs` Recommendations: three search/filter inputs above a bound table that do nothing (`review-evidence/n2-recs-recommendations.png`). The prompt already forbids these.
- `n1-quiz` Quiz Session: three tables with add/edit/delete on a page for taking a quiz. A table is editable unless the model says otherwise (`gui_nocode_diagram_handler.py:1483`).
- **Recommendation:** these are model behaviour against existing prompt rules. Measure how often they occur before changing anything (live run 1 below). A deterministic repair would have to guess.

### 10. Smaller issues (not fixed)

- Method buttons use a fixed blue gradient whatever the theme (`gui_nocode_diagram_handler.py:2095`).
- The schema calls `css` optional with an `app-` prefix (`gui_diagram.py:364`); the prompt says author it for every app with your own class names (`gui.py:212`).
- A menu copied to a page that the menu does not list keeps the source page highlighted.
- The editor's own Add Page copies only top-level nav and footer bands (`setupPageSystem.ts`, `bandKind`), so on a Basic CRUD app it also creates a page with no sidebar. This is a frontend fix.
- `a2` (16 Nov) shows model paths and an invented timestamp as text ("Dashboard.title · Last refreshed: …"). `STATIC_COPY_RULES` was added the next day (2212e45); not re-checked on a new run.

### Where the agent is fine

- Shared navigation at generation: one nav per page, all links resolve, in all recent runs.
- Data binding: tables, charts, metric cards and create forms are bound to the class model; method buttons target the page's table.
- Routing: Jordi's request reached the GUI modify handler. I found no routing defect and changed no classifier rule. Three rows for menu-copy requests were added on the #856 branch and are still unscored against the real classifier.

## What each commit fixed

| Commit | Change | Test file | Fail before / pass after |
|---|---|---|---|
| `e19224a` | Edits reach the parts of a Basic CRUD page | `tests/test_gui_crud_pages.py` | 4 failed / 4 passed |
| `89c49d3` | Sidebar menu reaches new and other pages | `tests/test_gui_crud_pages.py` | 2 failed, 4 passed / 6 passed |
| `59ea42c` | Custom primary colour reaches buttons, hero, shadow | `tests/test_gui_design_system.py` | 1 failed, 48 passed / 49 passed |
| `b3630ef` | Consecutive metric cards form one KPI row | `tests/test_gui_layout.py` | 2 failed / 2 passed |
| `50f4a0f` | Sections in the page column sit closer | `tests/test_gui_layout.py` | 1 failed, 2 passed / 3 passed |
| `03159ae` | `edit_section` starts from the section's markup | `tests/test_gui_edit_source.py` | 6 failed / 6 passed |
| `b314881` | A removed method button is not added back | `tests/test_gui_edit_source.py` | 1 failed, 6 passed / 7 passed |
| `9c2a8c5` | Recolour wins over a background in the `#id` rule | `tests/test_gui_crud_pages.py` | 1 failed, 6 passed / 7 passed |

"Fail before" was measured by reverse-applying only that commit's `src/` change and running the same test file.

Prompt changes: only `gui.modification_prompt` and `gui.modification_request` (commit `03159ae`), with their snapshot hashes re-pinned. Their effect on a real model is not measured. `tests/fixtures/handler_envelopes.json` was regenerated for the one stylesheet rule added in `50f4a0f`.

## Proposed live runs (not done; need approval)

Models are the configured defaults: edits on `gpt-6-luna` (`MODEL_GENERATION_SMALL`), generation on `gpt-6-sol` with the reasoning pass on `gpt-5-mini`. Costs are my estimates from token counts, not from the price file.

1. **Edit prompt, before and after `03159ae`** (the one that matters most). 10 requests x 3 repeats x 2 prompt versions = 60 edit calls on a saved app (`live-builds/cases/n2-recs` and the hotel CRUD fixture). About 6-10k input and under 2k output tokens per call, roughly 0.5M input tokens in total; I expect a few dollars at most. Requests:
   - "change the intro text on the Recommendations page to 'Everything you saved'"
   - "remove the search fields above the table"
   - "remove the Delete Recommendation button"
   - "add the note column to the table"
   - "rename the Browse your list section to Library"
   - "add the menu to all pages" / "copy the navigation bar to the other pages" / "put the same header on every page"
   - "add a Reports page"
   - "make the sidebar teal" (CRUD fixture)
   Score: did the right operation come out, did the live table and buttons survive, did anything else change.
2. **Routing rows for menu-copy requests.** `tests/routing_eval/run.py --only rule-gui-copy-nav --repeats 3`: 9 classifier calls, cents.
3. **Generation quality sample.** 3 app requests x 2 repeats = 6 full generations (two calls each). Count per run: dead buttons, inputs outside forms, metrics that need a filter and have none, tables editable where they should not be, model paths as text. Roughly 20k tokens per generation; I expect well under ten dollars. This tells whether finding 9 is common enough to act on.
4. **Only if 8 is wanted:** prototype the `restyle` operation and run "make it dark" and "use a green brand colour" on two saved apps, 3 repeats each.

## Not verified

- Nothing was loaded in the real editor. The screenshots come from my own static renderer.
- The generated React app was not built from any of these models.
- The full test suite was not run, only the GUI files and the contract, schema, snapshot, envelope and routing-oracle files.
