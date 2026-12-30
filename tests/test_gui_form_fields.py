"""Changing the fields of a form: it goes on editing (or creating), with its message and the page after saving."""

import copy

import pytest

from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler, _walk_nodes, _widget_state
from schemas import AuthoredSystemGUISpec

from tests.test_gui_edit_in_place import _attr, _edit, _generate, _nodes


def _attribute(name, type_="str", optional=False, **more):
    return {**_attr("book", name, type_), "isOptional": optional, **more}


def _end(role, target, many, required=False):
    return {"id": role, "name": role, "role": role, "targetClassId": f"c-{target}", "targetClassName": target,
            "isMany": many, "isRequired": required, "relationshipId": role}


BOOK = {
    "id": "c-book", "name": "Book", "methods": [], "inheritsFrom": [],
    "attributes": [
        _attribute("title"), _attribute("isbn"), _attribute("notes", optional=True), _attribute("pages", "int", True),
        _attribute("genre", "Genre", True, enumLiterals=["CRIME", "POETRY"]), _attribute("inStock", "bool", True),
        _attribute("createdAt", "datetime"),
    ],
    "associationEnds": [_end("author", "Author", False, required=True), _end("tags", "Tag", True)],
}
CLASSES = [BOOK] + [
    {"id": f"c-{name}", "name": name, "methods": [], "inheritsFrom": [], "attributes": [_attr(name, "name")], "associationEnds": []}
    for name in ("Author", "Tag")]


def _app(mode="edit", columns=("title", "isbn", "notes"), stored=True, table=False):
    """A page with a bound form; *stored*: with the types the editor gives a form it has opened."""
    form = {"kind": "form", "className": "Book", "title": "The book", "columns": list(columns),
            "formMode": mode, "successMessage": "Saved!", "successPage": "Books"}
    binds = [form] + ([{"kind": "table", "className": "Book", "title": "The book", "columns": ["title"]}] if table else [])
    model = _generate([{"name": name, "sections": [{"html": "<section class='ds-section'><h2>All</h2></section>"}]}
                       for name in ("Books", "Book")])["model"]
    model = _edit(model, *[{"operation": "append_section", "pageName": "Book", "section": {"title": "The book", "bind": bind}}
                           for bind in binds], classes=CLASSES)["model"]
    for node in _nodes(model) if stored else []:
        if node.get("tagName") == "form":
            node["type"] = "gui-form"
            node["attributes"]["data-gui-type"] = "Form"
        elif node.get("tagName") in ("input", "select"):
            node["type"] = node["tagName"]
    return model


def _form(model):
    form, = [n for n in _nodes(model, "Book") if n.get("tagName") == "form"]
    return form


def _asks_for(form):
    drawn = {id(n) for box in _walk_nodes(form) if str(box.get("type")).startswith("gui-input-")
             for n in _walk_nodes(box) if n is not box}
    names = [n["attributes"].get("data-field-name") or n["attributes"].get("name") for n in _walk_nodes(form)
             if id(n) not in drawn and (n.get("tagName") in ("input", "select") or str(n.get("type")).startswith("gui-input-"))]
    return list(dict.fromkeys(names))


def _settings(form):
    return {k: v for k, v in form["attributes"].items() if k in ("data-source", "data-mode", "data-success-message", "data-success-screen")}


def _with_parts(*parts, mode="edit"):
    model = _app(mode)
    _form(model)["components"] = [*parts, {"tagName": "button", "attributes": {"type": "submit"}, "content": "Save"}]
    return model


def _change(model, **widget):
    return _edit(model, {"operation": "update_widget", "pageName": "Book", "sectionTitle": "The book", "widget": widget},
                 classes=CLASSES)


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("widget, fields, said", [
    ({"addFields": ["pages"]}, ["title", "isbn", "notes", "pages"], "with Pages"),
    ({"addColumns": ["pages"]}, ["title", "isbn", "notes", "pages"], "with Pages"),
    ({"removeFields": ["notes"]}, ["title", "isbn"], "without Notes"),
    ({"removeFields": ["isbn"]}, ["title", "notes"], "without Isbn"),  # an edit form need not ask for all
    ({"addFields": ["genre", "inStock"], "removeFields": ["Notes"]}, ["title", "isbn", "genre", "inStock"], "without Notes; with Genre, In stock"),
    ({"fields": ["isbn", "pages", "title"]}, ["isbn", "pages", "title"], "fields Isbn, Pages, Title"),
])
def test_an_edit_form_changes_its_fields_and_nothing_else(stored, widget, fields, said):
    model = _app(stored=stored)
    before = _settings(_form(model))
    assert before == {"data-source": "c-book", "data-mode": "edit", "data-success-message": "Saved!",
                      "data-success-screen": before["data-success-screen"]} and before["data-success-screen"]

    reply = _change(model, **widget)

    form = _form(reply["model"])
    assert _asks_for(form) == fields
    assert _settings(form) == before
    assert reply["message"].startswith(f"Changed **The book**: {said}.")
    assert [n["content"] for n in _walk_nodes(form) if n.get("tagName") == "button"] == ["Save changes"]
    # Every label still belongs to a field
    ids = [n["attributes"]["id"] for n in _walk_nodes(form) if n.get("tagName") in ("input", "select")]
    assert [n["attributes"]["for"] for n in _walk_nodes(form) if n.get("tagName") == "label"] == ids
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("widget, said", [
    ({"addFields": ["price"]}, "Book has no **price** to fill in."),
    ({"addFields": ["title"]}, "This form already asks for **Title**."),
    ({"addFields": ["createdAt"]}, "The app fills in **Created at** by itself."),
    ({"removeFields": ["pages"]}, "The form has no field **pages**."),
])
def test_what_cannot_be_done_is_said_and_changes_nothing(widget, said):
    reply = _change(_app(), **widget)
    assert "model" not in reply
    assert reply["message"].startswith(said)


def test_a_create_form_keeps_what_a_new_record_needs():
    reply = _change(_app("create"), removeFields=["isbn", "notes"])
    assert _asks_for(_form(reply["model"])) == ["title", "isbn"]
    assert "without Notes. I kept **Isbn**: a new Book needs it." in reply["message"]


def test_the_last_field_stays():
    model = _change(_app(), removeFields=["isbn", "notes"])["model"]
    reply = _change(model, removeFields=["title"])
    assert "model" not in reply and "**Title** is the last field, so I kept it." in reply["message"]


def test_a_form_that_starts_to_create_asks_for_what_a_new_record_needs():
    model = _change(_app(), removeFields=["isbn"])["model"]
    reply = _change(model, formMode="create")
    assert _asks_for(_form(reply["model"])) == ["title", "notes", "isbn"]
    assert "with Isbn (a new Book needs it)" in reply["message"]


def test_a_new_field_looks_like_the_others():
    """The editor moves the look of an element to a rule for its id."""
    model = _with_parts(
        {"tagName": "label", "attributes": {"for": "i1"}, "components": [{"type": "textnode", "content": "Title"}]},
        {"tagName": "input", "type": "input", "attributes": {"id": "i1", "name": "title", "type": "text"}, "classes": ["ds-input"]})
    model["styles"].append({"selectors": ["#i1"], "style": {"border": "3px solid red"}})
    made = _change(model, addFields=["pages"])["model"]
    label, control = _form(made)["components"][2:4]
    assert control["attributes"] == {"type": "number", "name": "pages", "id": "i1-2"} and "ds-input" in str(control["classes"])
    assert label["attributes"]["for"] == "i1-2" and label["components"] == [{"type": "textnode", "content": "Pages"}]
    assert [r["style"] for r in made["styles"] if "#i1-2" in str(r["selectors"])] == [{"border": "3px solid red"}]
    # Its rule goes with it
    again = _change(made, removeFields=["pages"])["model"]
    assert not [r for r in again["styles"] if "#i1-2" in str(r["selectors"])]


def _editor_field(kind, name):
    return {"type": f"gui-input-{kind}", "field-name": name, "attributes": {"data-field-name": name, "data-gui-type": kind},
            "components": [{"tagName": "label", "content": name}, {"tagName": "input", "attributes": {"type": kind}}]}


def test_fields_put_in_with_the_editor_change_too():
    model = _with_parts(_editor_field("text", "title"), _editor_field("textarea", "notes"))
    reply = _change(model, addFields=["pages", "author", "tags", "genre", "inStock"], removeFields=["notes"])
    parts = _form(reply["model"])["components"]
    assert [(p.get("type"), (p.get("attributes") or {}).get("data-field-name")) for p in parts[:-1]] == [
        ("gui-input-text", "title"), ("gui-input-number", "pages"), ("gui-input-dropdown", "author"),
        ("gui-input-multi-select", "tags"), ("gui-input-dropdown", "genre"), ("gui-input-checkbox", "inStock")]
    assert [p["attributes"]["data-required"] for p in parts[1:-1]] == ["false", "true", "false", "false", "false"]


def test_the_records_a_form_links_to_are_a_field():
    reply = _change(_app(), addFields=["Author"])
    assert _asks_for(_form(reply["model"])) == ["title", "isbn", "notes", "author"]
    model = _with_parts(_editor_field("text", "title"), _editor_field("dropdown", "author"), mode="create")
    assert "I kept **Author**: a new Book needs it." in _change(model, removeFields=["author"])["message"]


def test_a_group_of_radio_buttons_is_one_field():
    def radio(value):
        return {"tagName": "label", "components": [
            {"tagName": "input", "attributes": {"type": "radio", "name": "genre", "value": value}}, {"type": "textnode", "content": value}]}
    model = _with_parts(_editor_field("text", "title"),
                        {"tagName": "div", "components": [{"tagName": "span", "content": "Genre"}, radio("CRIME"), radio("POETRY")]})
    form = _form(_change(model, removeFields=["genre"])["model"])
    assert [c.get("type") or c.get("tagName") for c in form["components"]] == ["gui-input-text", "button"]


def test_a_column_is_added_to_the_table_beside_the_form():
    reply = _change(_app(table=True), addColumns=["pages"])
    assert _asks_for(_form(reply["model"])) == ["title", "isbn", "notes"]
    assert reply["message"].startswith("Changed **The book**: with Pages.")
    reply = _change(_app(table=True), addFields=["pages"])
    assert _asks_for(_form(reply["model"])) == ["title", "isbn", "notes", "pages"]


def test_the_edit_prompt_says_what_a_form_does():
    assert _widget_state(_form(_app()), CLASSES) == (
        "Book; fields: Title, Isbn, Notes; formMode: edit; successMessage: Saved!")


# -- a section written again ---------------------------------------------------

def _rewrite(model, **section):
    return _edit(model, {"operation": "edit_section", "pageName": "Book", "sectionTitle": "The book",
                         "section": {"title": "The book", **section}}, classes=CLASSES)


@pytest.mark.parametrize("columns, fields, said", [
    (["title", "isbn", "notes", "pages"], ["title", "isbn", "notes", "pages"], "The form now asks for Title, Isbn, Notes, Pages."),
    (["title", "notes"], ["title", "notes"], "The form now asks for Title, Notes."),
    ([], ["title", "isbn", "notes"], ""),
])
def test_a_form_built_again_goes_on_editing(columns, fields, said):
    """It became a form that adds a second record on every save, without its message and the page after it."""
    model = _app()
    reply = _rewrite(model, bind={"kind": "form", "className": "Book", "columns": columns}, ctaLabel="Save it")
    form = _form(reply["model"])
    assert _asks_for(form) == fields and _settings(form) == _settings(_form(model))
    assert said in reply["message"]
    assert "Save it" in str(form["components"][-1])


def test_a_form_built_again_can_change_what_it_does():
    form = _form(_rewrite(_app(), bind={"kind": "form", "className": "Book", "successMessage": "Done."})["model"])
    assert (form["attributes"]["data-success-message"], form["attributes"]["data-mode"]) == ("Done.", "edit")


@pytest.mark.parametrize("named", ["data-class='Book'", ""])
def test_a_form_written_again_goes_on_editing(named):
    model = _app()
    reply = _rewrite(model, html=(
        f"<section class='ds-section'><h2>The book</h2><form {named}><label for='t'>Title</label><input id='t' name='title'>"
        "<label for='p'>Pages</label><input id='p' name='pages'><button>Save</button></form></section>"))
    form = _form(reply["model"])
    assert _asks_for(form) == ["title", "pages"] and _settings(form) == _settings(_form(model))
    assert "saves nothing" not in reply["message"]


def test_another_form_takes_nothing_from_the_one_it_replaces():
    model = _app()
    form = _form(_rewrite(model, bind={"kind": "form", "className": "Author", "columns": ["name"]})["model"])
    assert _settings(form) == {"data-source": "c-Author"}


def _section(form):
    return {"html": f"<section class='ds-section'><h2>The book</h2>{form}</section>"}


@pytest.mark.parametrize("stated", ["", "data-class='Book'"])
def test_a_form_that_saves_goes_on_saving_with_a_button_that_finds_something(stated):
    """"Find a room" on a booking form; the reply says what sending the form does."""
    reply = _edit(_app("create", columns=("title", "isbn")), {
        "operation": "edit_section", "pageName": "Book", "sectionTitle": "The book", "section": _section(
            f"<form {stated}><input name='title'><input name='isbn'><button>Find a room</button></form>")}, classes=CLASSES)
    assert _form(reply["model"])["attributes"]["data-source"] == "c-book"
    assert "**Find a room** on **Book** adds a record of **Book** each time it is sent" in reply["message"]


@pytest.mark.parametrize("mode", ["create", "edit"])
@pytest.mark.parametrize("section", [
    _section("<form role='search'><input name='title'><button>Search</button></form>"),
    _section("<form role='search' data-class='Book'><input name='title'><input name='isbn'><button>Search</button></form>"),
    _section("<form class='search-form'><input name='title'><input name='isbn'><button>Search</button></form>"),
    {"bind": {"kind": "form", "className": "Book", "columns": ["title"], "formMode": "search"}},
])
def test_a_form_that_saves_is_not_rewritten_as_a_search(section, mode):
    model = _app(mode, columns=("title", "isbn"))
    before = copy.deepcopy(model)
    reply = _rewrite(model, **section)
    assert model == before and "model" not in reply
    assert "A search form has to be added as a new form." in reply["message"]


def test_one_of_two_forms_that_save_is_not_rewritten_as_a_search():
    author = "<form data-class='Author'><input name='name'><button>Add</button></form>"
    book = "<form {}><input name='title'><input name='isbn'><button>Add</button></form>"
    search = "<form role='search'><input name='q'><button>Go</button></form>"
    model = _rewrite(_app("create"), **_section(book.format("data-class='Book'") + author))["model"]
    assert "added as a new form" in _rewrite(model, **_section(book.format("role='search'") + author))["message"]
    beside = _rewrite(model, **_section(book.format("data-class='Book'") + author + search))["model"]
    gone = _rewrite(beside, **_section(author + search))["model"]
    assert [n["attributes"].get("data-source") for n in _nodes(gone, "Book") if n.get("tagName") == "form"] == ["c-Author", None]


def _add(model, markup, page="Books"):
    return _edit(model, {"operation": "append_section", "pageName": page, "section": _section(markup)}, classes=CLASSES)


def test_a_form_that_saves_is_said_once():
    form = "<form><input name='title'><input name='isbn'><button>Buch suchen</button></form>"
    first = _add(_app(), form)
    assert ("**Buch suchen** on **Books** adds a record of **Book** each time it is sent: "
            "if it should only search, ask me to add a new search form.") in first["message"]
    later = _edit(first["model"], {"operation": "add_page", "newPageName": "About"}, classes=CLASSES)
    assert "Buch suchen" not in later["message"]
    again = _add(later["model"], form, "About")
    assert again["message"].count("adds a record") == 1 and "**Buch suchen** on **About**" in again["message"]


def test_one_sentence_names_every_form_that_saves():
    book = "<form><input name='title'><input name='isbn'><button>Reserva ara</button></form>"
    searches = "<form role='search'><input name='title'><input name='isbn'><button>Boeken zoeken</button></form>"
    handler = GUINoCodeDiagramHandler(None)
    handler.predict_two_pass_structured = lambda **kw: AuthoredSystemGUISpec(projectName="Shop", pages=[{"name": name, "sections": [_section(form)]} for name, form in (
        ("Books", book), ("Find", searches), ("Authors", "<form data-class='Author'><input name='name'><button>OK</button></form>"))])
    reply = handler.generate_complete_system("a shop", class_metadata=CLASSES)
    assert ("These forms add a record each time they are sent: **Reserva ara** on **Books** (Book), **OK** on **Authors** (Author). "
            "If one should only search, ask me to add a new search form.") in reply["message"]
    assert "Boeken zoeken" not in reply["message"]


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("extra", [{}, {"successMessage": "Changed", "addFields": ["pages"], "title": "Changed"}])
def test_a_search_update_changes_nothing_and_books_can_still_be_edited(stored, extra):
    model = _app("edit", columns=("title", "isbn"), stored=stored)
    before = copy.deepcopy(model)
    reply = _change(model, formMode="search", **extra)
    assert model == before and "model" not in reply
    assert "A search form has to be added as a new form." in reply["message"]
    changed = _change(model, formMode="create", successMessage="Book saved", addFields=["pages"])
    form = _form(changed["model"])
    assert _settings(form)["data-source"] == "c-book"
    assert _settings(form)["data-mode"] == "create"
    assert _settings(form)["data-success-message"] == "Book saved"
    assert "pages" in _asks_for(form)


def test_the_update_schema_does_not_offer_search_but_a_new_form_does():
    from schemas.gui_diagram import GUIBindSpec, GUIWidgetUpdate

    def modes(schema):
        return schema.model_json_schema()["properties"]["formMode"]["anyOf"][0]["enum"]

    assert modes(GUIWidgetUpdate) == ["create", "edit"]
    assert modes(GUIBindSpec) == ["create", "edit", "search"]


def test_a_search_that_names_a_class_says_that_it_saves_nothing():
    reply = _add(_app(), "<form role='search' data-class='Book'><input name='title'><input name='isbn'><button>Reserva</button></form>")
    assert ("**Reserva** on **Books** only searches, so it saves nothing: "
            "if it should add a record of **Book**, ask me to connect it.") in reply["message"]
