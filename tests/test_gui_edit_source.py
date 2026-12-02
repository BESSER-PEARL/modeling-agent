"""edit_section starts from the section's current markup.

The modify prompt listed section headings only and asked the model to rewrite
a whole section while "carrying over what should stay": it could not, having
never seen the section. Every small edit ('reword the intro', 'drop the
second button') was a blind rewrite that lost the live table next to the
text. The prompt now carries each section's markup, with live widgets as
keep markers that put the very same node back.
"""

import copy

from diagram_handlers.types import gui_nocode_diagram_handler as handler_module
from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler
from prompts import gui as gui_prompts
from schemas.gui_diagram import GUIModificationBatchSpec

from tests.test_gui_aggregation import META, _generate

CATALOG = {"name": "Catalog", "sections": [
    {"bind": {"kind": "table", "className": "Book", "title": "Books", "columns": ["title", "genre"]},
     "html": "<section class='ds-section app-books'><h2 class='ds-heading'>Our catalogue</h2>"
             "<p class='app-intro'>Every title we hold.</p><div class='ds-card'><!--WIDGET:table--></div>"
             "<button data-page='Join'>Become a member</button></section>"},
]}
JOIN = {"name": "Join", "sections": [
    {"html": "<section class='ds-section'><h2 class='ds-heading'>Join us</h2>"
             "<form data-class='Member'><label for='m-name'>Name</label><input id='m-name' name='name'>"
             "<label for='m-email'>Email</label><input id='m-email' name='email'>"
             "<button type='submit'>Sign up</button></form></section>"},
]}


def _handler():
    return GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)


def _source(model, heading):
    """The markup the prompt shows for the section under *heading*."""
    prompt = _handler()._prepare_modification("x", copy.deepcopy(model), class_metadata=META)[2]
    assert "SECTION SOURCE" in prompt
    block = prompt.split(f"/ {heading}\n", 1)[1]
    return block.split("\n\n", 1)[0]


def _edit(model, page, heading, html):
    handler = _handler()
    handler.predict_structured = lambda *a, **k: GUIModificationBatchSpec(operations=[
        {"operation": "edit_section", "pageName": page, "sectionTitle": heading, "section": {"html": html}},
    ])
    return handler.generate_modification(
        "edit", copy.deepcopy(model), raw_request="edit", class_metadata=META,
    )["model"]


def _nodes(model, page):
    out = []

    def walk(node):
        if isinstance(node, dict):
            out.append(node)
            for child in node.get("components") or []:
                walk(child)

    walk(next(p for p in model["pages"] if p["name"] == page)["frames"][0]["component"])
    return out


def _of_type(model, page, kind):
    return [n for n in _nodes(model, page) if n.get("type") == kind]


def test_prompt_shows_the_markup_with_widgets_as_keep_markers():
    source = _source(_generate([CATALOG, JOIN]), "Our catalogue")
    assert "<p class='app-intro'>Every title we hold.</p>" in source
    assert '<!--WIDGET:keep-0 table "Books"-->' in source
    assert "action-button" in source  # the wired buttons are kept nodes too
    assert "data-source" not in source and "columns=" not in source


def test_a_text_edit_keeps_the_table_and_its_buttons():
    model = _generate([CATALOG, JOIN])
    source = _source(model, "Our catalogue")
    edited = _edit(model, "Catalog", "Our catalogue", source.replace("Every title we hold.", "All 4,000 titles."))
    assert any(n.get("content") == "All 4,000 titles." for n in _nodes(edited, "Catalog"))
    assert _of_type(edited, "Catalog", "table") == _of_type(model, "Catalog", "table")
    assert _of_type(edited, "Catalog", "action-button") == _of_type(model, "Catalog", "action-button")


def test_a_marker_left_out_removes_that_widget_only():
    model = _generate([CATALOG, JOIN])
    source = _source(model, "Our catalogue")
    end = source.index('action-button "Become a member"-->') + len('action-button "Become a member"-->')
    without_button = source[:source.rindex("<!--WIDGET:keep-", 0, end)] + source[end:]
    edited = _edit(model, "Catalog", "Our catalogue", without_button)
    assert _of_type(edited, "Catalog", "table") == _of_type(model, "Catalog", "table")
    labels = [n["attributes"]["data-button-label"] for n in _of_type(edited, "Catalog", "action-button")]
    assert "Become a member" not in labels and len(labels) == len(_of_type(model, "Catalog", "action-button")) - 1


def test_an_edited_form_stays_bound_to_its_class():
    model = _generate([CATALOG, JOIN])
    source = _source(model, "Join us")
    assert "data-class='Member'" in source
    edited = _edit(model, "Join", "Join us", source.replace("Sign up", "Join the library"))
    form = next(n for n in _nodes(edited, "Join") if n.get("tagName") == "form")
    assert form["attributes"]["data-source"] == "cls-member"


def test_source_stops_at_the_budget(monkeypatch):
    monkeypatch.setattr(handler_module, "_SECTION_SOURCE_BUDGET", 400)
    sources = _handler()._section_sources(_generate([CATALOG, JOIN]), META)
    assert sources.endswith("(the source of the remaining sections is not shown)")
    assert "## Join / Join us" not in sources


def test_prompt_tells_how_to_edit_from_the_source():
    prompt = gui_prompts.modification_prompt(META, "")
    assert "SECTION SOURCE" in prompt and "<!--WIDGET:keep-n" in prompt


def test_a_removed_method_button_stays_removed():
    """Every pass over the model added the missing method buttons under each
    table again, so 'remove the Reserve button' was undone at once, and again
    by any later edit."""
    model = _generate([CATALOG, JOIN])
    source = _source(model, "Our catalogue")
    end = source.index('action-button "Reserve"-->') + len('action-button "Reserve"-->')
    edited = _edit(model, "Catalog", "Our catalogue", source[:source.rindex("<!--WIDGET:keep-", 0, end)] + source[end:])
    labels = [n["attributes"]["data-button-label"] for n in _of_type(edited, "Catalog", "action-button")]
    assert labels == ["Become a member"]
    # A later, unrelated edit does not bring it back either.
    later = _edit(edited, "Join", "Join us", _source(edited, "Join us").replace("Sign up", "Join"))
    assert [n["attributes"]["data-button-label"] for n in _of_type(later, "Catalog", "action-button")] == labels


def test_a_marker_only_metric_section_keeps_its_section_wrapper():
    """Generation, no edit: a bound section whose html is only the widget
    marker came out as a bare metric card, so a KPI row mixed it with cards
    in their ds-card frame."""
    section = handler_module._build_section_component(
        {"bind": {"kind": "metric_card", "className": "Book", "title": "Books"}, "html": "<!--WIDGET:metric-->"},
        META,
    )
    assert section.get("tagName") == "section"
    assert "ds-section" in section["attributes"]["class"]


def test_a_generated_section_with_an_id_still_gets_the_section_class():
    """Generation, no edit: a section the model gave an id but no class lost
    the ds-section class (and its padding)."""
    section = handler_module._build_section_component(
        {"html": "<section id='pricing'><h2>Pricing</h2><p>x</p></section>"}, META,
    )
    assert section["attributes"] == {"id": "pricing", "class": "ds-section"}


FOOTER = "<footer class='ds-footer'><p>Library, 12 Main St. Open 9-5.</p></footer>"


def test_a_band_repeated_on_every_page_is_shown_once():
    """Every GUI edit carries the section source, and the nav / footer of each
    page, the same markup on every page, was 40-73% of it."""
    model = _generate([
        {"name": name, "sections": [{"html": f"<section class='ds-section'><h2 class='ds-heading'>{name}</h2></section>"},
                                    {"html": FOOTER}]}
        for name in ("Catalog", "Members", "Loans")
    ])
    sources = _handler()._section_sources(model, META)
    assert sources.count("Library, 12 Main St.") == 1
    assert "## Members / footer\n(the same markup as Catalog / footer)" in sources
    assert "## Loans / footer\n(the same markup as Catalog / footer)" in sources


def test_a_section_that_cannot_be_shown_does_not_fail_the_edit(monkeypatch):
    """The outline is guarded; the section source was not, so one section the
    converter choked on turned every GUI edit into a generation error."""
    def broken(node, kept, class_names=None):
        raise ValueError("unexpected node")

    monkeypatch.setattr(handler_module, "components_to_html", broken)
    prompt = _handler()._prepare_modification("x", _generate([CATALOG, JOIN]), class_metadata=META)[2]
    assert "- Catalog: nav | Our catalogue" in prompt and "SECTION SOURCE" in prompt


def _edit_with(model, meta, page, heading, html):
    handler = _handler()
    handler.predict_structured = lambda *a, **k: GUIModificationBatchSpec(operations=[
        {"operation": "edit_section", "pageName": page, "sectionTitle": heading, "section": {"html": html}},
    ])
    return handler.generate_modification("edit", copy.deepcopy(model), raw_request="edit", class_metadata=meta)["model"]


def test_a_method_added_after_the_build_gets_its_button():
    """Buttons were added only under a table built in that pass, so a method
    added to the class after the GUI was built never got one. The table now
    records the methods it gave a button: only a method outside that record
    gets one, and a button the user removed stays removed."""
    model = _generate([CATALOG, JOIN])
    source = _source(model, "Our catalogue")
    end = source.index('action-button "Reserve"-->') + len('action-button "Reserve"-->')
    model = _edit(model, "Catalog", "Our catalogue", source[:source.rindex("<!--WIDGET:keep-", 0, end)] + source[end:])
    meta = copy.deepcopy(META)
    meta[0]["methods"].append({"id": "m-refund", "name": "refund", "isInstanceMethod": True, "params": []})
    later = _edit_with(model, meta, "Join", "Join us", _source(model, "Join us").replace("Sign up", "Join"))
    methods = [n["attributes"].get("data-method") for n in _of_type(later, "Catalog", "action-button")]
    assert "m-refund" in methods and "m-reserve" not in methods
    # Once given, the new button is recorded too: a further edit adds nothing.
    again = _edit_with(later, meta, "Join", "Join us", _source(later, "Join us"))
    assert _of_type(again, "Catalog", "action-button") == _of_type(later, "Catalog", "action-button")
