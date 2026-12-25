"""After a page edit the assistant offers a page for a class the app does not show yet."""

from diagram_handlers.types.gui_nocode_diagram_handler import _unshown_class_offers

CLASSES = [
    {"id": "c1", "name": "Book", "attributes": [], "methods": []},
    {"id": "c2", "name": "Author", "attributes": [], "methods": []},
    {"id": "c3", "name": "Loan", "attributes": [], "methods": []},
]


def _page(name, *sources):
    return {"name": name, "frames": [{"component": {"type": "wrapper", "components": [
        {"type": "section", "components": [{"type": "table", "attributes": {"data-source": source}}]}
        for source in sources
    ]}}]}


def test_a_class_no_page_shows_is_offered_a_page_in_the_order_of_the_diagram():
    model = {"pages": [_page("Books", "c1")]}
    offers = _unshown_class_offers(model, CLASSES)
    assert [o["label"] for o in offers] == ["Add a page for Author", "Add a page for Loan"]
    assert offers[0]["prompt"] == "Add a page that lists and edits Author"


def test_a_class_shown_by_id_or_by_name_is_not_offered():
    model = {"pages": [_page("Books", "c1"), _page("People", "Author", "c3")]}
    assert _unshown_class_offers(model, CLASSES) == []


def test_a_chart_that_names_its_class_on_a_series_counts():
    chart = {"type": "bar-chart", "attributes": {"series": [{"name": "Loans", "data-source": "c3"}]}}
    model = {"pages": [_page("Books", "c1", "c2")]}
    model["pages"][0]["frames"][0]["component"]["components"].append(chart)
    assert _unshown_class_offers(model, CLASSES) == []


def test_without_a_class_diagram_nothing_is_offered():
    assert _unshown_class_offers({"pages": [_page("Home")]}, None) == []


def test_an_abstract_class_and_the_class_of_a_record_page_are_not_offered():
    classes = CLASSES + [{"id": "c4", "name": "Person", "isAbstract": True, "attributes": [], "methods": []}]
    model = {"pages": [_page("Books", "c1", "c2"), {**_page("Loan"), "record_class": "c3"}]}
    assert _unshown_class_offers(model, classes) == []
