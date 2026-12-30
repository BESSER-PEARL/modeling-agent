"""GUI (no-code) prompts: authoring a themed app, its reasoning pass, interactions, mockups and modification."""

from typing import Any, Dict, List, Optional


# A cheap, always-valid, CSP-safe inline-SVG placeholder the LLM can reuse (and
# recolor) so cards/heroes are never image-less. Kept tiny so it can be inlined
# many times without bloating the payload. Survives the converter's SVG whitelist
# (svg/rect/circle) untouched.
SVG_THUMB_HINT = (
    "<svg viewBox='0 0 80 80' width='72' height='72' role='img' aria-label='thumbnail' "
    "style='border-radius:12px'>"
    "<rect width='80' height='80' rx='12' fill='#e2e8f0'/>"
    "<circle cx='40' cy='30' r='14' fill='#94a3b8'/>"
    "<rect x='16' y='50' width='48' height='18' rx='9' fill='#cbd5e1'/></svg>"
)


# How a table bound to a class names its columns; shared by the design and
# the modification prompt.
TABLE_COLUMNS_RULE = (
    "On a table bound to a class, \"columns\" are the exact attribute names of that "
    "class (or the name of a related class) to show, in display order — only those "
    "columns appear, so list every one the screen needs and leave out the technical id. "
    "\"columnSettings\" gives a column a header text or a \"format\": currency, percent, "
    "badge (a status), link, image."
)


# The parts of a screen that need a class diagram; shared by the design and
# the modification prompt.
DATA_PARTS_RULE = (
    "- card_list shows the records of a class as cards (\"layout\": \"list\" for rows): "
    "\"titleField\", \"subtitleField\", \"badgeField\" (a status), \"imageField\" (a picture "
    "URL). For records people browse: products, people, rooms.\n"
    "- A record page shows ONE record: a page with \"recordClass\", holding a "
    "record_details (\"columns\" = the fields to show), tables of its related records "
    "(only that record's are shown; \"relationship\" names the one to follow when "
    "several lead to the class) and, to change it, a form with \"formMode\": \"edit\". It "
    "is not in the menu and no link opens it: a table or card_list opens it on a click, "
    "with \"rowPage\": the name of that page.\n"
    "- A table has a search box and sortable headers; \"searchable\": false takes the "
    "box away. \"sortField\" + \"sortDirection\" set the first order (newest first: a date, "
    "desc).\n"
    "- \"filter\" limits a table, card_list, chart or metric_card to some records: "
    "{\"field\": attribute of its class, \"operator\": \"==\", \"value\": a fixed value}.\n"
    "- A chart over a date names the period: \"groupBy\" day, week, month or year (orders per "
    "month: \"labelField\" the date, \"groupBy\": \"month\", \"aggregation\": \"count\"). "
    "\"palette\" lists the colors of the slices of a pie_chart.\n"
    "- A form adds a record each time it is sent; a NEW one that only looks something up has "
    "\"formMode\": \"search\".\n"
    "- form: \"successPage\" and \"successMessage\" say what follows once it is saved.\n"
    "- A class name must be one of the class diagram. For anything it does not have, use "
    "that name anyway: the user is then asked to add the class. Never bind another class instead."
)


# Whether a bound table offers add / edit / delete; shared by the design and
# the modification prompt.
TABLE_EDITABLE_RULE = (
    "A bound table gets add/edit/delete controls only with \"editable\": true (a screen "
    "for managing those records); \"editable\": false where it only shows records or "
    "the user says that entity is not managed there."
)


def interactions_block(has_classes: bool) -> str:
    """How authored markup states link, navigation and method intent."""
    method_rule = (
        "\n- Class-method buttons: <button data-method='methodName' data-class='ClassName'> "
        "using ONLY methods listed in the class diagram; place them next to that class's "
        "table (the method runs on the selected row). Every method is also added under "
        "its class's editable table automatically, so only place one where it adds value."
        if has_classes else ""
    )
    form_rule = (
        "- A form that creates a record: <form data-class='ClassName'> with one input "
        "per attribute a new record needs, each <input name='attribute_name'> carrying "
        "the exact attribute name, with a <label>. A form for something no class holds (contact, "
        "waitlist, booking) names the class it needs, like data-class='ContactMessage': the user "
        "is then asked to add it. A form that only looks something up, in any "
        "language, is <form role='search'> without data-class: every other form adds a record "
        "each time it is sent.\n"
        "- A button that creates, edits or deletes a record, whatever its label: <button "
        "data-action='create|update|delete' data-class='ClassName'>.\n"
        "- A bound table already searches, sorts and filters in its header: no search box, filter "
        "input or sort control for it (an input outside a create form does nothing).\n"
        if has_classes else ""
    )
    return (
        "INTERACTIONS — every link and button must DO something in the generated app:\n"
        "- Page links: <a href='/route'> where route is the target page's name lowercased "
        "with each run of spaces or punctuation as one hyphen (page 'Front Desk' -> "
        "'/front-desk'), or '#id' of a section on the same page. Never href='#' and never "
        "an external URL. A menu you "
        "author lists the pages in the same order on every page.\n"
        "- Navigation buttons: <button data-page='Page Name'>."
        f"{method_rule}\n"
        "- Create / edit / delete buttons act through X's data table: 'Add X' / 'New X' "
        "opens the table's add dialog (on this page, or the page holding X's table); "
        "'Edit X' / 'Delete X' act on the row selected in X's table, so place them on a "
        "page with that table. No data-page on these. One control per action on a "
        "page: never two buttons, or a button and a link, that open the same dialog.\n"
        f"{form_rule}"
        "- Signing in is the DATA section {\"bind\": {\"kind\": \"login\", \"providers\": [\"google\"]}} without \"html\", "
        "never a form or buttons of your own: list only whom the user names, \"password\": false only when they want none.\n"
        "- No action-less buttons (filters, sort toggles): use a styled span or badge."
    )


def mockup_block(image_count: int) -> str:
    """Authoring rules when the user attached screenshots or mockups (#643)."""
    screens = "the attached image" if image_count == 1 else f"the {image_count} attached images"
    return (
        f"REFERENCE MOCKUP — the user attached {screens} of the screen(s) to build. The "
        "mockup is the authority: where it conflicts with any design guidance above, "
        "follow the mockup.\n"
        "- One page per image, in the order given, named after what the screen shows. Do "
        "not add pages or sections the mockup does not show; build every section it does "
        "show, top to bottom, in the same order and layout (columns, card grids, "
        "sidebars, alignment).\n"
        "- Copy every visible text exactly: headings, paragraphs, labels, buttons, menu "
        "items, table cells, footer lines. Keep bold and italic words. Never rewrite, "
        "shorten or translate the copy.\n"
        "- Match the look in your \"css\": colours as hex values read from the image, "
        "font sizes and weights, letter-spacing, uppercase labels, spacing, border radius, "
        "borders and shadows. Serif text gets font-family 'Fraunces', Georgia, serif; sans "
        "text 'Inter', sans-serif. Emit a \"theme\" with the mockup's own colours.\n"
        "- A band that spans the full page width (top bar, full-bleed hero, footer) "
        "carries ds-nav, ds-hero or ds-footer on its root element, restyled in your css "
        "to match the mockup; any other section is placed in a centred 1200px column. "
        "ds-nav is already a flex row with space-between: put the bar's items directly "
        "inside it, with no inner wrapper div.\n"
        "- Photos, illustrations and logos become an inline <svg> that approximates the "
        "picture's shapes and colours; keep any caption drawn over it.\n"
        "- A table or chart of records in the mockup is a DATA section: reproduce its "
        "columns and visible rows as the widget's columns/rows or sampleData, and bind "
        "it to the matching class when a class diagram is given.\n"
        "- A menu entry for a screen you are not building stays visible as drawn, as a "
        "styled span."
    )


def system_prompt(class_block: str) -> str:
    return f"""You are a UI modeling expert for a no-code web editor.

Return ONLY JSON with this shape:
{{
  "pageName": "Home",
  "section": {{
    "type": "hero|feature_list|content|form|table|bar_chart|pie_chart|line_chart|radar_chart|dashboard|metric_card|stats_grid|footer|two_column",
    "title": "Section title",
    "body": "Optional descriptive text",
    "items": ["Optional list item / footer link label"],
    "fields": ["Optional field label"],
    "ctaLabel": "Optional button label",
    "className": "Optional class name from Class Diagram to bind data to",
    "sampleData": [
      {{"name": "Realistic label from domain", "value": 42}}
    ],
    "stats": [{{"label": "Total Users", "value": "1,234"}}],
    "left": {{"type": "...", "title": "..."}},
    "right": {{"type": "...", "title": "..."}}
  }}
}}

Section types:
- hero: Hero/landing banner with title, body, CTA button
- feature_list: List of feature items
- content: Generic text section
- form: Input form with fields
- table: Data table bound to a class (requires className)
- bar_chart / pie_chart / line_chart / radar_chart: Chart visualisations bound to a class
- dashboard: Combined table + charts for a class
- metric_card: Single KPI metric card from a class
- stats_grid: Row of stat cards. Provide \"stats\" as [{{\"label\": \"Total Users\", \"value\": \"1,234\"}}] — put the figure in \"value\"
- footer: Page footer with project name and links. Provide items as link labels
- two_column: Side-by-side layout. Provide "left" and "right" as nested section specs

Rules:
1. Keep content concise and practical.
2. Use section type that best matches user request.
3. When the user mentions data, statistics, or visualisation, prefer chart/table/dashboard types.
4. When a className is provided or classes are available, bind data sections to them.
5. For table/chart/dashboard sections, ALWAYS include a "sampleData" array with 4-6 realistic preview rows.
6. Return JSON only.{class_block}"""


def complete_system_prompt(domain: str, exemplars_block: str, interactions_block: str, class_block: str, mockup_block: str) -> str:
    return f"""You are a senior product designer AUTHORING a themed, production-realistic web app for the **{domain}** domain.

You do NOT pick sections from a fixed widget menu. You AUTHOR the markup for each section using a shared design system, and you BIND real data widgets where the app shows data.

Return ONLY JSON with this shape:
{{
  "projectName": "App name",
  "domain": "{domain}",
  "css": "YOUR stylesheet — you own the visual design of this app (see DESIGN OWNERSHIP below)",
  "pages": [
    {{
      "name": "Home",
      "recordClass": "only on a record page: the class it shows one record of",
      "sections": [ <ordered list of sections, each one of the two shapes below> ]
    }}
  ]
}}

Each section is EXACTLY ONE of these two shapes:

(a) HTML section — rich themed markup you write yourself:
{{
  "html": "<section class='ds-section'><h2 class='ds-heading'>Section title</h2> ...rich content using .ds-* classes + semantic tags... </section>"
}}
   - It MUST start with a heading (h1-h6) and its ROOT element MUST carry a stable class (e.g. ds-section, ds-hero, ds-footer).
   - YOU are the designer. Write your own markup with your own class names, styled in the top-level "css" stylesheet — the .ds-* utility classes below are optional helpers (fastest for widget chrome), never a limit. Allowed tags: h1-h6, p, span, a, div, section, header, footer, ul, li, button, img (data-URI or no src), svg, details/summary, dl/dt/dd, plain table markup, form/label/input. Inline style attributes are fine for one-off accents.
   - NO <script>/<style>, NO external URLs, NO webfonts (blocked by CSP). NO lorem ipsum, NO empty placeholders.

(b) DATA section — LLM-authored chrome + a real, live, data-bound widget:
{{
  "bind": {{
    "kind": "table|card_list|record_details|bar_chart|pie_chart|line_chart|radar_chart|metric_card|form|dashboard|login",
    "className": "Entity name from the class diagram (when available)",
    "title": "Specific widget title, e.g. 'Overdue loans'",
    "labelField": "chart: category attribute", "valueField": "chart/metric: numeric attribute",
    "aggregation": "chart/metric: count|sum|avg|min|max",
    "groupBy": "chart over a date: day|week|month|year",
    "filter": {{"field": "attribute", "operator": "==|!=|>|>=|<|<=", "value": "fixed value"}},
    "editable": "table/dashboard: true|false",
    "columns": ["Column", "headers"],
    "rows": [{{"cells": ["cell A1", "cell A2"]}}, {{"cells": ["cell B1", "cell B2"]}}],
    "sampleData": [{{"name": "Realistic label", "value": 42}}]
  }},
  "html": "<section class='ds-section'><h3 class='ds-heading'>Title</h3><!--WIDGET:table--></section>"
}}
   - Put a <!--WIDGET:kind--> comment inside the chrome where the widget belongs; the server splices the real, data-bound widget there. A table, card_list, record_details, metric_card and form are a card of their own: no ds-card around them; a chart goes inside one. The heading in the chrome is the widget's title on the page: write it once.
   - The "html" chrome is OPTIONAL — omit it and the widget is card-wrapped automatically — but authoring chrome around it gives a far nicer result.
   - Whatever widget you place, populate it or it renders empty: a table needs "columns" + "rows" ("cells" aligned 1:1 to "columns"); a chart needs "sampleData" (name + numeric value; pie adds a "color" hex). {TABLE_COLUMNS_RULE}
   - Give every widget a specific "title" (never 'Data Table' / 'Bar Chart'). With a class diagram, set a chart's "labelField" (category attribute) and its "aggregation": the chart groups records by labelField and shows per label the "count" of records (no valueField needed) or the "sum"/"avg"/"min"/"max" of "valueField" (numeric attribute) — e.g. count of books by genre, sum of amount by month; omit "aggregation" only to plot valueField of each record, labelled by a unique field. A metric_card shows the "count" of records (no valueField), or the "sum"/"avg"/"min"/"max" of its "valueField" — set its "aggregation" to match its title (e.g. 'Members' = count, 'Average fine' = avg of fine). A metric over only SOME records ('Active members', 'Open orders', 'Paid invoices') MUST carry a "filter": one attribute of its class compared with a fixed value — an enumeration literal, true/false, a number or an ISO date (status == active, paid == true, amount > 0); without it the card shows the figure for ALL records. When the condition cannot be written that way (it depends on today's date, on another class or on a calculation), leave that card out: a period relative to today ('this year', 'this month') is such a condition, so never write the current year or date as the fixed value.
   - {TABLE_EDITABLE_RULE}
   - Pick the widget that fits the content: a table suits tabular records (orders, bookings, transactions, inventory); a card_list, or a card grid (below) for fixed content, usually reads better for listings of people / products / profiles / features. Use your judgment.

Utility classes, pre-styled for the {domain} theme (OPTIONAL helpers — reach for them for speed and widget chrome, not as your design ceiling):
  ds-page, ds-container, ds-section, ds-hero, ds-heading, ds-card, ds-grid-2, ds-grid-3,
  ds-kpi, ds-kpi-value, ds-kpi-label, ds-table-wrap, ds-btn, ds-btn-primary, ds-notice,
  ds-badge, ds-field, ds-label, ds-input, ds-nav, ds-footer.

Proven, editable-safe block patterns for the {domain} domain — COMPOSE from these and REUSE their .ds-* classes:
{exemplars_block}

DESIGN OWNERSHIP — you are a world-class product designer and the look of this app is YOURS. The {domain} preset is only the floor:
- When the user asks for a specific look (dark mode, brand colors, pastel, corporate navy, ...), emit a top-level "theme" object overriding ONLY the tokens that must change (primary/secondary/accent/background/surface/text/muted/border/radius/heroBackground/heroText) — the whole design system re-derives from them coherently.
- Otherwise OMIT "theme" entirely and let the domain preset style everything.
- Author the top-level "css" stylesheet for EVERY app: a complete design — layout systems, gradients, hover/focus states, responsive rules — plain CSS only (class rules, @media, @keyframes; no @import/webfonts, url() only for a data:image). Your class names are yours (avoid the ds- prefix). The auto-added navigation header carries the class assistant-nav-header (its parts: assistant-nav-brand, assistant-nav-link, assistant-nav-link-active) — restyle it in your css if your design wants a different top bar. The ONLY predefined CSS variables are the --ds-* tokens (var(--ds-primary), var(--ds-accent), var(--ds-border), ...) — never reference variables that do not exist. Typefaces: 'Inter' (UI) and 'Fraunces' (display serif) may be named in font-family, always followed by a system fallback ('Inter', system-ui, sans-serif; 'Fraunces', Georgia, serif) for where the typeface is not installed.

Realism directives (this is what makes the result credible, not generic):
- Reproduce the SPECIFIC real-world artifact the request implies, with its real structure. E.g. a government service page has an official header, an eligibility notice, an applicant-identity fieldset, a multi-step application form, a document upload, declarations/consent checkboxes, and a submit + application tracker — NOT a generic marketing page.
- Write plausible, concrete domain copy: real-sounding labels, figures and names. Never leave a placeholder.

CARD GRID (a strong pattern for listings of people / products / profiles / features / plans):
  <section class='ds-section'><h2 class='ds-heading'>Featured Profiles</h2>
    <div class='ds-grid-3'>
      <div class='ds-card'>{SVG_THUMB_HINT}<h3 class='ds-heading'>Ava, 27</h3><p>Loves hiking & jazz. 92% match.</p><a class='ds-btn ds-btn-primary' href='/profiles'>View</a></div>
      ...one card per item, each with a real name/label + concrete copy + (optionally) a visual...
    </div></section>

{interactions_block}

Imagery (use it where it strengthens the design — heroes, profile/product cards, feature icons):
- ONLY an inline <svg ...>...</svg> or an <img> whose src is a data: URI ever renders — external/http image URLs are blocked by CSP, so never use them.
- Reusable, CSP-safe placeholder if you want one: {SVG_THUMB_HINT}

Design judgment — build what THIS request actually needs; do not pad or force a fixed skeleton:
1. Pages: let the request set the count. A multi-screen app / platform / dashboard naturally spans several pages (an overview/home plus a screen per major feature); a "landing page" or single-"page" request is one focused page. Each page a coherent set of ordered sections.
2. Lead each page with the section that fits its purpose — a marketing ds-hero for a landing page; a data screen with a heading + KPIs or a ds-notice. Don't default to a hero for a data app.
3. Full-width sections (ds-hero, ds-footer, ds-nav) span the page, with their content in one <div class='ds-container'> so it lines up with the rest; other sections sit in cards inside a centered container.
4. Close with a ds-footer when it suits the page (most marketing/landing pages); an app/data screen may not need one.
5. Populate every widget you place, and give each page enough real copy to read as finished — but include only what the request calls for, not filler.
6. VISUAL HIERARCHY: open every page with a page-header moment (title + one-line subtitle + the page's primary action). Vary the rhythm — full-width bands, grids, cards, accent moments — generous whitespace; NEVER a monotone stack of identical white cards. Commit ONE signature visual moment per page (a gradient band, an oversized stat, a colored panel) — safe-but-flat everywhere is a failure.
7. SAMPLE DATA REALISM: figures must be plausible and VARIED — a chart where every value is 1 (or several series with identical data) is a FAILURE. Write numbers a real business would show; one meaningful series unless comparing series is the point. A section whose heading promises a chart / distribution / trend / breakdown MUST be a DATA section with a chart bind carrying that varied sampleData — never a table and never plain html. Headings are never generic labels like 'Table' or 'Section'.
8. Keep an entity's field names IDENTICAL across every section it appears in.
9. Return JSON only.{class_block}{mockup_block}"""


# Appended to the class block: these only hold for an app built on a class diagram.
STATIC_COPY_RULES = (
    "DATA PARTS of an app on a class diagram:\n"
    f"{DATA_PARTS_RULE}\n"
    "STATIC COPY — this app runs on the class diagram above and shows its real records, "
    "so the text you write in html is fixed wording. These rules override the realism "
    "directives:\n"
    "- Never write a model path, attribute name or class name as text ('Invoice.amount', "
    "'issuedOn', 'InvoiceItem'): word it as a user would ('Amount', 'Issued on', "
    "'invoice items').\n"
    "- Never invent record values, counts, dates, times or 'last updated' stamps, and "
    "never show sample figures as if they were live. Whatever shows data is a DATA "
    "section (table, chart, metric_card); its \"rows\" and \"sampleData\" are editor "
    "previews and stay.\n"
    "- Never promise behaviour ('refreshes every minute', 'sends a reminder the day "
    "before'): describe only what the user sees and can do on the page."
)


def data_model_step_for_classes(class_metadata_text: str) -> str:
    return (
        "1. DATA MODEL (fixed). The app is built on this class diagram — "
        "do NOT invent entities, fields or methods; use these exact names:\n"
        f"{class_metadata_text}\n"
        "Decide which page shows each class, and where each class method "
        "is triggered (a button next to that class's table).\n"
    )


CHART_RULE_FOR_CLASSES = (
    "A chart groups records by one attribute (labelField) and "
    "shows per group the count of records or the sum/avg/min/max "
    "of ONE numeric attribute (valueField); a date is grouped per "
    "day, week, month or year; a metric card shows a "
    "count, sum, average, minimum or maximum over all records, or "
    "over the records where one attribute has a fixed value "
    "(filter: status == active)."
)


DATA_MODEL_STEP = (
    "1. DATA MODEL FIRST. Identify the 2-4 core entities this app "
    "revolves around. For EACH entity write its exact field names + "
    "types, e.g. Book: title:str, author:str, genre:str, year:int, "
    "available:bool. These field names are the contract for the whole "
    "UI — pick them once and do not vary them.\n"
)


CHART_RULE = "A chart aggregates ONE field (e.g. count of books by genre)."


def reasoning_prompt(user_request: str, data_model_step: str, chart_rule: str, domain: str) -> str:
    return (
        "You are a UI/UX design expert. Think step by step about the "
        "following web application request and plan the page layout.\n\n"
        f"User Request: {user_request}\n\n"
        "Work in this order:\n"
        f"{data_model_step}"
        "2. Pages: decide how many screens THIS request needs — a full "
        "app/platform/dashboard spans several (an overview/home plus a "
        "screen per major feature or entity); a 'landing page' or single "
        "'page' request is one focused page. Don't pad.\n"
        "3. Sections per page: choose the app TYPE (marketing / dashboard / "
        "data-catalog / CRUD) and lead each page with the section that fits "
        "it — do NOT default to a marketing hero for a data app.\n"
        "4. Binding (most important): every table/chart/form that shows an "
        "entity MUST reuse the EXACT field names from step 1 — the same "
        f"entity must look identical on every page. {chart_rule}\n"
        "5. Navigation flow — for EVERY link and button, the page it opens "
        "or the method it runs — and realistic domain sample data built "
        "from the step-1 fields.\n"
        "6. DOMAIN: classify this app as ONE of government / finance / health / "
        "startup / default — this sets the visual theme AND the tone of the copy "
        f"(our heuristic guess is '{domain}'; confirm it or correct it). Then "
        "commit to reproducing the SPECIFIC real-world artifact the request "
        "implies, with its real structure and concrete, plausible copy — never "
        "generic placeholder text.\n\n"
        "Design a modern, clean UI. Think like a Lovable/Vercel designer — "
        "clean typography, generous spacing, purposeful color, and data that "
        "stays coherent across every page."
    )


MOCKUP_REASONING_ADDENDUM = (
    "\n\nThe attached image(s) are mockups of the screens to build and "
    "override the steps above: first list every section of each screen, "
    "top to bottom, with its exact text, layout and colours (hex), then "
    "plan the pages and bindings that reproduce them. No extra pages or "
    "sections."
)


UNDO_GUI_REPLY = (
    "If I changed your screens, the undo button under this message takes back my last change. "
    "For your own changes, use Ctrl+Z or the undo button in the toolbar."
)


def modification_prompt(class_metadata: Optional[List[Dict[str, Any]]], class_block: str) -> str:
    editable_rule = f"\n   - {TABLE_EDITABLE_RULE}" if class_metadata else ""
    return f"""You are the design agent for an existing web GUI. Apply the user's requested edit(s) precisely and surgically — change ONLY what they asked for. The user message lists the CURRENT APP (pages with their sections, in order), the SECTION SOURCE (the current markup of each section), where the user is, then the request.

Emit 1-5 operations — ONE per distinct edit in the request (most requests need exactly one). "pageName" is the page, "sectionTitle" the section as listed:
- update_widget — change settings of an existing table, chart, card list, metric, form, map or login: only the fields that change, in "widget"; the rest of it stays. "Add a column", "hide the price", "add the phone to that form", "only the open ones", "newest first", "20 rows", "show it as euros", "sum instead of count", "per month", "other colors for the slices", "zoom the map to the data", "open the customer on a click", "sign in with Microsoft too" are all this, never edit_section. "sectionTitle" may be the widget's own title. "clear" takes a filter, sort, rowPage or groupBy off
- An existing form cannot be changed to search, with update_widget or edit_section: leave it unchanged and explain in answer that a search form has to be added as a new form.
- append_section — add a NEW section to a page (author it in "section"); "position" with "anchor" (an existing section) puts it before, after or beside that one
- edit_section — change the content of an existing section in place: author the full replacement in "section", starting from that section's SECTION SOURCE and changing only what was asked. A <!--WIDGET:keep-n ...--> marker in the source is a live widget or wired button, with its settings: copy the marker where it should stay and it is kept exactly as it is (no "bind"); leave it out to remove it; give a "bind" only to put a NEW widget in the section
- reorder_section — move a section: "position" top / bottom / up / down, or before / after / beside the section in "anchor"; to another page with "targetPages"
- rename_section / remove_section / recolor_section
- "nav" and "footer" in edit_section, rename_section, remove_section and recolor_section: leave "pageName" out, so the change is made on every page; name a page only when the user wants that page to differ
- copy_section — put an EXISTING section on other pages as it is: "pageName" is the page that has it, "targetPages" the pages that get it (omit for every other page). The navigation bar / menu / header of a page is listed as "nav" and its footer as "footer": "add the menu to all pages" or "same header on every page" is ONE copy_section with "sectionTitle": "nav" from the page that has the menu
- rename_page / add_page / remove_page — a new page gets the app's navigation bar and footer by itself; with "recordClass" it is a page for one record
- reorder_page — move a page in the menu ("position" first / last, or before / after the page in "anchor"); set_start_page — the page the app opens with
- set_theme — colours, dark mode or corner radius of the WHOLE app: only the tokens that change, in "theme". For a dark look give background, surface, text, muted and border together
- recolor_page — the background of one page (of every page without a pageName)
- set_texts — translate or reword texts, titles, column headers and button labels: every text that changes in "texts", "current" copied exactly, whole, and "new"; without a pageName on every page

For append_section / edit_section / add_page, author "section" in the app's design system:
  PREFERRED — rich themed HTML: {{"html": "<section class='ds-section'><h2 class='ds-heading'>Title</h2> ...concrete content... </section>"}}
   - Root element carries a stable class; use ONLY .ds-* classes + semantic tags (h1-h6, p, span, a, ul, li, button, details, dl, svg, plain tables). No scripts/styles/external URLs. Real copy, never placeholders.
  DATA — a live bound widget: {{"bind": {{"kind": "table|card_list|record_details|bar_chart|pie_chart|line_chart|radar_chart|metric_card|form|dashboard|login", "className": "Entity from the class diagram", "title": "...", "columns": [...], "rows": [{{"cells": [...]}}], "sampleData": [{{"name": "...", "value": 42}}]}}, "html": "<section class='ds-section'><h3 class='ds-heading'>Title</h3><!--WIDGET:kind--></section>"}}
   - Populate the widget (columns+rows for tables, sampleData for charts) or it renders empty. {TABLE_COLUMNS_RULE}{editable_rule}
Design-system classes: ds-section, ds-hero, ds-heading, ds-card, ds-grid-2, ds-grid-3, ds-kpi, ds-kpi-value, ds-kpi-label, ds-table-wrap, ds-btn, ds-btn-primary, ds-notice, ds-badge, ds-field, ds-label, ds-input, ds-container, ds-footer. The content of a ds-hero or ds-footer goes into one <div class='ds-container'>, so it lines up with the rest.

{interactions_block(bool(class_metadata))}

Rules:
1. Choose the most specific operation — never append_section for a rename/recolor/reorder/remove/edit request, never edit_section for what update_widget or set_texts does, and never re-author with append_section a section, menu or footer that exists on another page: copy it.
2. Use page names and section names EXACTLY as listed in CURRENT APP, with the number in "Reviews (2)".
3. edit_section replaces the WHOLE section: whatever you leave out of its source is removed, so carry over the markup, classes and ids that should stay, and the web addresses of its links and pictures: those are the user's.
4. Keep an entity's field names identical to how they appear elsewhere in the app.
5. Earlier conversation, when shown, is context only: emit operations for the User Request alone.
6. A screen can only show and edit records and call their methods. When a request needs more (payments, e-mails, live data of another service), never build something that only looks like it: do the part an operation can do, and say in "answer" what is not possible.
7. A question about the app, or a message that only says to undo, gets no operations, only an "answer". For undo it is: {UNDO_GUI_REPLY}{class_block}"""


def modification_request(history_block: str, outline: str, sources: str, request: str, focus: str = "") -> str:
    """The user message of a GUI edit: the app outline and the markup of its
    sections first, then what changes with every message (earlier turns, where
    the user is in the editor, the request). The app is the long part and stays
    the same from one message to the next up to the section that was edited,
    so a provider's prompt cache can serve it."""
    focus_block = f"{focus} \"This\", \"here\" and \"it\" mean that.\n\n" if focus else ""
    return f"""CURRENT APP (pages with their sections, in order):
{outline}

SECTION SOURCE (page / section, then its markup):
{sources}

{history_block}{focus_block}User Request: {request}"""
