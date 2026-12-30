"""Pydantic schemas for GUI NoCode Diagram structured outputs."""

from __future__ import annotations

import re
from typing import Any, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


class GUISampleDataPoint(BaseModel):
    name: str = Field(
        description="Label for the data point (e.g. category name, x-axis label)",
    )
    # NOTE: This must be a CONCRETE type. ``Any`` renders a typeless JSON-schema
    # property which OpenAI strict structured-output mode rejects with a 400
    # BadRequestError, failing every GUI modification call
    # (GUIModificationSpec embeds GUISectionSpec embeds this model). A concrete
    # Union of str/int/float renders as a clean ``anyOf`` that strict mode
    # accepts while still allowing both numeric and label values.
    value: Optional[Union[str, int, float]] = Field(
        default=0,
        description="Numeric or string value for the data point (e.g. 42).",
    )
    color: Optional[str] = Field(
        default=None,
        description="Optional CSS color for this data point.",
    )


class GUIStatItem(BaseModel):
    """A single stat card (label + displayed value) for a ``stats_grid``.

    Concrete-typed so it survives OpenAI strict structured output — see the
    module note above about why ``Any``/open-dict fields are forbidden here.
    """
    label: str = Field(
        default="",
        description="Stat card label, e.g. 'Total Users'.",
    )
    value: str = Field(
        default="",
        description="Displayed stat value as a string, e.g. '1,234' or '87%'.",
    )


class GUITableRow(BaseModel):
    """One sample row for a data table.

    ``cells`` is a flat list of display strings aligned positionally to the
    table's ``columns`` (cell *i* belongs under column *i*). Kept as a concrete
    ``List[str]`` — never an open dict — so OpenAI strict structured output
    still validates (see the ``GUISampleDataPoint`` note above).
    """
    cells: List[str] = Field(
        default_factory=list,
        description="Cell values for this row as strings, one per column, in column order.",
    )


# A filter written as one line of text: ``status == active``.
_FILTER_TEXT_RE = re.compile(r"^\s*([\w.]+)\s*(==|=|!=|<>|>=|<=|>|<)\s*(.+?)\s*$")


# Concrete-typed for OpenAI strict structured output (see ``GUISampleDataPoint``)
# and loose about spelling: the handler decides whether a condition can be
# used, so one it cannot read costs its own card, never the whole design.
class GUIBindFilter(BaseModel):
    """One condition on an attribute of the bound class."""
    field: str = Field(
        default="",
        description="Attribute of className the condition tests.",
    )
    operator: str = Field(
        default="==",
        description=(
            "Comparison: ==, !=, >, >=, < or <=. Enumeration, boolean and text "
            "attributes take only == and !=; numbers and dates take all six."
        ),
    )
    value: Optional[Union[str, int, float, bool]] = Field(
        default=None,
        description=(
            "Fixed value to compare with: an enumeration literal of the "
            "attribute, true / false, a number, or an ISO date (2026-01-31)."
        ),
    )

    @field_validator("field", "operator", mode="before")
    @classmethod
    def _as_text(cls, value: Any) -> str:
        return "" if value is None else str(value)

    @field_validator("value", mode="before")
    @classmethod
    def _as_scalar(cls, value: Any) -> Any:
        return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


class GUIColumnSetting(BaseModel):
    """How one column of a table looks."""
    column: str = Field(description="The column: its attribute, relationship or current label.")
    label: Optional[str] = Field(default=None, description="Header text shown to the user.")
    format: Optional[Literal["auto", "number", "currency", "percent", "badge", "link", "image"]] = Field(
        default=None,
        description=(
            "How the values are shown: 'currency' for money, 'percent' for a rate, "
            "'badge' for a status, 'link' for a URL or e-mail, 'image' for a picture URL."
        ),
    )


class GUIWidgetOptions(BaseModel):
    """The settings a data widget has when it is built and when it is changed.
    Every one is optional: omitted means the default, or unchanged."""
    title: Optional[str] = Field(
        default=None,
        description=(
            "Specific title shown on the widget itself, e.g. 'Active loans' or "
            "'Revenue by month'. Never a generic label like 'Data Table'."
        ),
    )
    labelField: Optional[str] = Field(
        default=None,
        description="Chart only: attribute of className used for the category / x-axis labels.",
    )
    valueField: Optional[str] = Field(
        default=None,
        description=(
            "Chart / metric_card: NUMERIC attribute of className plotted on the "
            "y-axis or shown as the metric value."
        ),
    )
    aggregation: Optional[Literal["count", "sum", "avg", "min", "max"]] = Field(
        default=None,
        description=(
            "Chart / metric_card: how records are reduced. A chart groups them "
            "by labelField: 'count' = records per label (no valueField needed), "
            "'sum'/'avg'/'min'/'max' = of valueField per label. A metric_card "
            "shows the count of records, or sum/avg/min/max of valueField. Omit "
            "on a chart only to plot valueField of each record."
        ),
    )
    groupBy: Optional[Literal["day", "week", "month", "year"]] = Field(
        default=None,
        description=(
            "Chart whose labelField is a date: put the records of one day, week, month or "
            "year together ('orders per month' = month with count)."
        ),
    )
    palette: Optional[List[str]] = Field(
        default=None,
        description="pie_chart only: the colors of the slices, in order, as hex values.",
    )
    filter: Optional[GUIBindFilter] = Field(
        default=None,
        description=(
            "table / card_list / chart / metric_card: use only the records that match "
            "this condition ('Active loans' = count with status == active). "
            "Omit for all records."
        ),
    )
    editable: Optional[bool] = Field(
        default=None,
        description=(
            "table / dashboard only: true when users add, edit and delete records "
            "of className in this table; false when it only shows them."
        ),
    )
    columnSettings: Optional[List[GUIColumnSetting]] = Field(
        default=None,
        description="table only: the columns whose header text or format is not the default.",
    )
    searchable: Optional[bool] = Field(
        default=None, description="table only: false hides the search box, which is shown by default.",
    )
    sortField: Optional[str] = Field(
        default=None, description="table / card_list: attribute the records are sorted by at first.",
    )
    sortDirection: Optional[Literal["asc", "desc"]] = Field(
        default=None, description="Direction of sortField; 'desc' for newest or largest first.",
    )
    rowsPerPage: Optional[int] = Field(default=None, description="table only: rows per page (1 to 100).")
    rowPage: Optional[str] = Field(
        default=None,
        description=(
            "table / card_list: name of the record page (a page with recordClass = className) "
            "that opens when the user clicks a record."
        ),
    )
    relationship: Optional[str] = Field(
        default=None,
        description=(
            "table / card_list on a record page: the relationship of the page's class whose "
            "records to show, needed only when several lead to className. 'all' shows every record."
        ),
    )
    layout: Optional[Literal["cards", "list"]] = Field(default=None, description="card_list only.")
    titleField: Optional[str] = Field(default=None, description="card_list: attribute shown as the title of a card.")
    subtitleField: Optional[str] = Field(default=None, description="card_list: attribute shown under the title.")
    badgeField: Optional[str] = Field(default=None, description="card_list: attribute shown as a badge, e.g. a status.")
    imageField: Optional[str] = Field(default=None, description="card_list: attribute holding a picture URL.")
    formMode: Optional[Literal["create", "edit", "search"]] = Field(
        default=None,
        description=(
            "form only: 'edit' changes the open record of a record page; 'search' only looks something up and "
            "saves nothing; default 'create' adds a record each time the form is sent."
        ),
    )
    successPage: Optional[str] = Field(
        default=None, description="form only: name of the page that opens after saving.",
    )
    successMessage: Optional[str] = Field(
        default=None, description="form only: short message shown after saving.",
    )
    password: Optional[bool] = Field(
        default=None, description="login only: false when nobody signs in with a user name and password.",
    )

    @field_validator("filter", mode="before")
    @classmethod
    def _filter_as_condition(cls, value: Any) -> Any:
        """Read a filter written as text; keep any other shape as a condition
        the handler will find unusable."""
        if value is None or isinstance(value, (dict, GUIBindFilter)):
            return value
        match = _FILTER_TEXT_RE.match(value) if isinstance(value, str) else None
        if match:
            return {"field": match.group(1), "operator": match.group(2), "value": match.group(3)}
        return {"value": str(value)}


class GUIBindSpec(GUIWidgetOptions):
    """Data-binding spec for a DATA section (Phase 3).

    A DATA section pairs LLM-authored HTML *chrome* (carrying a
    ``<!--WIDGET:slot-->`` placeholder) with a structured binding the server
    turns into a real, recognizer-compatible widget node via the typed
    builders. Every field is CONCRETE-typed so the model still survives OpenAI
    strict structured output — see the ``GUISampleDataPoint`` note above about
    why ``Any``/open-dict fields are forbidden (a single one 400s EVERY GUI
    generate/modification call).
    """
    kind: Literal[
        "table", "bar_chart", "pie_chart", "line_chart", "radar_chart",
        "metric_card", "form", "dashboard", "card_list", "record_details", "login",
    ] = Field(
        description="Which typed data widget to bind (e.g. table, bar_chart, form).",
    )
    className: Optional[str] = Field(
        default=None,
        description="Reference class name from the ClassDiagram for data binding.",
    )
    columns: List[str] = Field(
        default_factory=list,
        description="Column / field names for table, form and record_details widgets.",
    )
    sampleData: List[GUISampleDataPoint] = Field(
        default_factory=list,
        description="Sample data points for the bound widget preview.",
    )
    rows: List[GUITableRow] = Field(
        default_factory=list,
        description=(
            "Sample rows for a 'table' binding — 4-6 realistic rows, each a list "
            "of cell strings aligned to 'columns'. REQUIRED for tables so the "
            "table renders with real data instead of an empty grid."
        ),
    )
    providers: Optional[List[str]] = Field(
        default=None, description="login only: whom the user names to sign in with, e.g. 'google', 'microsoft'.",
    )


class GUIWidgetUpdate(GUIWidgetOptions):
    """What to change on an existing widget ('update_widget'); the rest stays."""
    formMode: Optional[Literal["create", "edit"]] = Field(
        default=None, description="form only: create adds a record; edit changes the open record; a search form must be added as a new form.",
    )

    @field_validator("formMode", mode="wrap")
    @classmethod
    def _accept_unsupported_search(cls, value, handler):
        # Accept an old caller's value so the handler can explain without changing the form.
        return value if value == "search" else handler(value)

    columns: Optional[List[str]] = Field(
        default=None,
        description="table or record details: ALL columns to show, in order — only to reorder or replace them.",
    )
    addColumns: Optional[List[str]] = Field(default=None, description="table or record details: columns to add at the end.")
    removeColumns: Optional[List[str]] = Field(default=None, description="table or record details: columns to take away.")
    fields: Optional[List[str]] = Field(
        default=None, description="form: ALL fields to ask for, in order — only to reorder or replace them.",
    )
    addFields: Optional[List[str]] = Field(default=None, description="form: attributes to add as fields.")
    removeFields: Optional[List[str]] = Field(default=None, description="form: fields to take away.")
    addProviders: Optional[List[str]] = Field(default=None, description="login: whom to sign in with besides the current ones.")
    removeProviders: Optional[List[str]] = Field(default=None, description="login: whom to take away.")
    color: Optional[str] = Field(default=None, description="Main colour of the widget (hex value or CSS colour name).")
    stripedRows: Optional[bool] = Field(default=None, description="table: shade every second row.")
    fitToData: Optional[bool] = Field(
        default=None,
        description="map: true zooms to the records it shows, false keeps the center and zoom that were set.",
    )
    clear: Optional[List[Literal["filter", "sort", "rowPage", "groupBy"]]] = Field(
        default=None, description="Settings to take off the widget.",
    )


class GUISectionSpec(BaseModel):
    # ``type`` is OPTIONAL — a section may instead be authored as
    # rich HTML (``html``) or bound to a typed widget (``bind``). Kept as a
    # concrete Optional[Literal] (never Any) so strict structured output still
    # validates. When absent, the legacy typed builder defaults to "content".
    type: Optional[Literal[
        "hero", "feature_list", "content", "form", "table",
        "bar_chart", "pie_chart", "line_chart", "radar_chart",
        "dashboard", "metric_card", "stats_grid", "footer",
        "two_column",
    ]] = Field(
        default=None,
        description="Legacy section layout type (hero, content, form, table, ...). Optional; prefer 'html' or 'bind'.",
    )
    html: Optional[str] = Field(
        default=None,
        description=(
            "LLM-authored rich themed HTML for this section using the .ds-* "
            "component classes and semantic tags. MUST start with a heading and "
            "carry a stable class on its root element. For a DATA section, embed "
            "a <!--WIDGET:slot--> comment where the bound widget should splice in."
        ),
    )
    bind: Optional["GUIBindSpec"] = Field(
        default=None,
        description="Structured data binding for a DATA section (paired with optional 'html' chrome).",
    )
    title: str = Field(
        default="",
        description="Heading text displayed at the top of the section",
    )
    body: Optional[str] = Field(
        default=None,
        description="Body/paragraph text content for the section",
    )
    items: List[str] = Field(
        default_factory=list,
        description="Display strings for list-oriented sections (e.g. feature_list, dashboard).",
    )
    fields: List[str] = Field(
        default_factory=list,
        description="Field or column names for form and table sections.",
    )
    ctaLabel: Optional[str] = Field(
        default=None,
        description="Call-to-action button label (e.g. 'Sign Up', 'Learn More')",
    )
    className: Optional[str] = Field(
        default=None,
        description="Reference class name from the ClassDiagram for data binding",
    )
    sampleData: List[GUISampleDataPoint] = Field(
        default_factory=list,
        description="Sample data points for chart, stats, and table sections.",
    )
    stats: List[GUIStatItem] = Field(
        default_factory=list,
        description=(
            "Stat cards for a 'stats_grid' section, each a {label, value} pair "
            "(e.g. [{\"label\": \"Total Users\", \"value\": \"1,234\"}]). Prefer "
            "this over 'items' for stats_grid so the displayed figures survive."
        ),
    )
    # Recursive sub-sections for a "two_column" layout. Concrete self-typed
    # (not Any/dict) so OpenAI strict structured output still validates — a
    # typeless field here would 400 EVERY GUI generate/modification call.
    left: Optional["GUISectionSpec"] = Field(
        default=None,
        description="Nested section rendered in the LEFT column of a 'two_column' layout.",
    )
    right: Optional["GUISectionSpec"] = Field(
        default=None,
        description="Nested section rendered in the RIGHT column of a 'two_column' layout.",
    )


# -- Complete-system wire schema (authored sections) --

class AuthoredGUISectionSpec(BaseModel):
    """One authored section of a generated page — the structured mirror of the
    authoring prompt's two shapes: rich themed HTML, or a data binding with
    optional HTML chrome. Both fields optional so OpenAI strict structured
    output validates; the handler drops a section carrying neither.
    """
    html: Optional[str] = Field(
        default=None,
        description=(
            "Rich themed HTML for this section using ONLY the .ds-* design-"
            "system classes and semantic tags (h1-h6, p, span, a, ul, li, "
            "button, img with data: URI or no src, svg, plain table markup). "
            "MUST start with a heading and carry a stable class on its root "
            "element. No <script>/<style>, no external URLs, no lorem ipsum. "
            "For a DATA section, embed a <!--WIDGET:kind--> comment where the "
            "bound widget splices in."
        ),
    )
    bind: Optional[GUIBindSpec] = Field(
        default=None,
        description=(
            "Structured data binding for a DATA section (a live table/chart/"
            "form/metric widget). Populate it — columns+rows for tables, "
            "sampleData for charts — or the widget renders empty."
        ),
    )


class AuthoredGUIPageSpec(BaseModel):
    name: str = Field(
        min_length=1,
        description="Unique display name for this page (e.g. 'Home', 'Bookings').",
    )
    sections: List[AuthoredGUISectionSpec] = Field(
        default_factory=list,
        description="Ordered sections that make up this page.",
    )
    recordClass: Optional[str] = Field(
        default=None,
        description=(
            "Only for a record page, which shows ONE record of this class: its "
            "record_details, an edit form, tables of its related records. It opens "
            "from a table or card_list whose rowPage names it."
        ),
    )


class GUIThemeSpec(BaseModel):
    """Custom design-token overrides — the escape hatch from the preset themes.

    When the user asks for a specific look ('dark mode', 'our brand green',
    'pastel and playful'), fill only the tokens that should change; the full
    .ds-* stylesheet is regenerated from the merged tokens, so the result
    stays coherent. Omit entirely to use the domain preset.
    """
    primary: Optional[str] = Field(default=None, description="Primary brand color (hex value, like every color here).")
    secondary: Optional[str] = Field(default=None, description="Secondary color.")
    accent: Optional[str] = Field(default=None, description="Accent color.")
    background: Optional[str] = Field(default=None, description="Page background color.")
    surface: Optional[str] = Field(default=None, description="Card/surface color.")
    text: Optional[str] = Field(default=None, description="Main text color.")
    muted: Optional[str] = Field(default=None, description="Muted/secondary text color.")
    border: Optional[str] = Field(default=None, description="Border color.")
    radius: Optional[str] = Field(default=None, description="Corner radius (e.g. '0px', '12px').")
    heroBackground: Optional[str] = Field(
        default=None,
        description="Hero band background (color or CSS gradient).",
    )
    heroText: Optional[str] = Field(default=None, description="Hero band text color.")


class AuthoredSystemGUISpec(BaseModel):
    """Wire schema for complete-GUI generation (structured output).

    Replaces the former free-text JSON contract 1:1 (same keys), so the
    downstream page assembly is untouched — but the output is now schema-
    enforced: no truncated JSON, no parse-and-salvage, no malformed specs.
    """
    projectName: str = Field(default="App", description="Application name.")
    domain: Optional[Literal[
        "government", "finance", "health", "startup", "default",
    ]] = Field(
        default=None,
        description="Design domain driving the visual theme.",
    )
    theme: Optional[GUIThemeSpec] = Field(
        default=None,
        description=(
            "Custom design-token overrides for a user-requested look. Fill "
            "ONLY when the request implies a specific style the domain preset "
            "doesn't deliver; omit otherwise."
        ),
    )
    css: Optional[str] = Field(
        default=None,
        description=(
            "OPTIONAL app-level stylesheet for your own custom classes "
            "(prefix them app-) used in section html — plain CSS with class "
            "rules, @media and @keyframes blocks only. No @import, no "
            "webfonts, no scripts, url() only for a data:image. Use it for gradients, feature layouts, "
            "hover states — real visual identity beyond the ds-* kit."
        ),
    )
    pages: List[AuthoredGUIPageSpec] = Field(
        min_length=1,
        description="Pages of the app (at least one).",
    )


# -- Modification schema --

class GUITextChange(BaseModel):
    """One text of the app and what it becomes."""
    current: str = Field(description="The text exactly as it is now, whole.")
    new: str = Field(description="The text to show instead.")


class GUIModificationSpec(BaseModel):
    """Schema for GUI diagram modification operations.

    Covers the common edit requests: adding/removing pages and sections,
    renaming them, changing the settings of a widget, recoloring a section, a
    page or the whole app, moving sections and pages, and rewording texts.
    """
    operation: Literal[
        "append_section",
        "edit_section",
        "remove_section",
        "rename_page",
        "add_page",
        "remove_page",
        "rename_section",
        "recolor_section",
        "recolor_page",
        "reorder_section",
        "copy_section",
        "update_widget",
        "set_texts",
        "set_theme",
        "reorder_page",
        "set_start_page",
    ] = Field(
        default="append_section",
        description=(
            "Operation to perform. Use rename_page to rename a page, "
            "rename_section to rename/retitle a section, recolor_section or "
            "recolor_page to change colors, reorder_section to move a section, "
            "append_section/remove_section to add or delete a section, "
            "update_widget to change settings of an existing table, chart, card "
            "list, metric or form ('widget'), "
            "edit_section to REWRITE an existing section's content in place "
            "(target via sectionTitle, replacement in 'section'), "
            "add_page/remove_page to add or delete a page, copy_section to "
            "copy an EXISTING section, navigation bar or footer from pageName "
            "to other pages (target via sectionTitle and targetPages), "
            "set_texts to translate or reword texts ('texts'), set_theme to "
            "restyle the whole app ('theme'), reorder_page to move a page in the "
            "menu and set_start_page to choose the page the app opens with."
        ),
    )
    pageName: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Name of the target page to modify (or the page to act on). Omit it only "
            "for a change to every page: recolor_section, edit_section, rename_section or "
            "remove_section of 'nav' or 'footer', recolor_page, set_texts, set_theme."
        ),
    )
    newPageName: Optional[str] = Field(
        default=None,
        max_length=80,
        description="New page name (used with 'rename_page' and 'add_page').",
    )
    recordClass: Optional[str] = Field(
        default=None,
        description="'add_page' only: makes it a record page, which shows ONE record of this class.",
    )
    sectionTitle: Optional[str] = Field(
        default=None,
        description=(
            "Current title/heading or type of the target section to find "
            "(used with rename_section, recolor_section, remove_section, "
            "reorder_section, copy_section, update_widget). May be a heading like 'Recent "
            "edits' or a type like 'hero'/'table'; 'nav' is the page's "
            "navigation bar / menu and 'footer' its footer."
        ),
    )
    targetPages: Optional[List[str]] = Field(
        default=None,
        description=(
            "Pages to copy the section to (used with 'copy_section'). "
            "Omit it to copy to every other page. With 'reorder_section': the "
            "one page to move the section to."
        ),
    )
    newSectionTitle: Optional[str] = Field(
        default=None,
        description="New title/heading for the section (used with 'rename_section').",
    )
    color: Optional[str] = Field(
        default=None,
        description=(
            "Target color as a hex value (e.g. '#006400') or a CSS color name "
            "for recolor_section / recolor_page operations."
        ),
    )
    position: Optional[Literal[
        "top", "bottom", "up", "down", "before", "after", "beside", "first", "last",
    ]] = Field(
        default=None,
        description=(
            "Where the section goes ('append_section', 'reorder_section'): top, bottom, up, "
            "down, or before / after / beside the section named in 'anchor'. For "
            "'reorder_page': first, last, or before / after the page named in 'anchor'."
        ),
    )
    anchor: Optional[str] = Field(
        default=None,
        description="The section (or, for 'reorder_page', the page) that position before / after / beside refers to.",
    )
    widget: Optional[GUIWidgetUpdate] = Field(
        default=None, description="What to change ('update_widget'); sectionTitle names the widget.",
    )
    texts: Optional[List[GUITextChange]] = Field(
        default=None, description="The texts to replace ('set_texts').",
    )
    theme: Optional[GUIThemeSpec] = Field(
        default=None, description="The theme tokens to change ('set_theme').",
    )
    section: Optional[GUISectionSpec] = Field(
        default=None,
        description=(
            "Section payload (used with 'append_section' / 'edit_section' / "
            "'add_page'). Prefer the authored shapes: 'html' (rich themed "
            ".ds-* markup) or 'bind' (a populated data widget, optionally "
            "with 'html' chrome around a <!--WIDGET:kind--> slot)."
        ),
    )


class GUIModificationBatchSpec(BaseModel):
    """A user request may bundle several edits ('rename Home to Overview and
    make the hero red') — the batch applies them in order, each one a
    :class:`GUIModificationSpec`.
    """
    operations: List[GUIModificationSpec] = Field(
        max_length=5,
        description=(
            "The edit operations to apply, in order — ONE per distinct edit "
            "the user asked for. Most requests need exactly one. Empty when "
            "the request is no edit, or nothing here can do it."
        ),
    )
    answer: Optional[str] = Field(
        default=None,
        description=(
            "Only for what the operations do not cover: the answer to a question, or what "
            "cannot be done and what can be done instead. One or two plain sentences for the "
            "user, in their language. Omit it when the operations do all that was asked."
        ),
    )


# ``GUISectionSpec`` references itself (left/right) and ``GUIBindSpec`` via
# forward refs — resolve them now that every referenced model is defined.
GUIBindSpec.model_rebuild()
GUIModificationSpec.model_rebuild()
GUISectionSpec.model_rebuild()
