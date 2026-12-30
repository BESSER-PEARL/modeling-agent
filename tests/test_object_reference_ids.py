"""Object-diagram classId / attributeId come from the reference class diagram.

The LLM is shown the reference ids and asked to copy them, but it can omit
or mis-copy them. A class or attribute matched by name in the reference
diagram must win over whatever id the LLM returned.
"""

import pytest

from diagram_handlers.types.object_diagram_handler import ObjectDiagramHandler
from schemas.object_diagram import ObjectModificationResponse

REFERENCE = {
    "type": "ClassDiagram",
    "elements": {
        "cls-book": {"id": "cls-book", "type": "Class", "name": "Book", "attributes": ["att-title", "att-pages"], "methods": []},
        "att-title": {"id": "att-title", "type": "ClassAttribute", "name": "+ title: str", "attributeType": "str", "owner": "cls-book"},
        "att-pages": {"id": "att-pages", "type": "ClassAttribute", "name": "pages", "attributeType": "int", "owner": "cls-book"},
        "cls-author": {"id": "cls-author", "type": "Class", "name": "Author", "attributes": ["att-name"], "methods": []},
        "att-name": {"id": "att-name", "type": "ClassAttribute", "name": "name", "attributeType": "str", "owner": "cls-author"},
    },
    "relationships": {},
}


def _book_attributes():
    return [
        # Mis-copied: another class's attribute id, and a truncated id.
        {"name": "title", "value": "Dune", "attributeId": "att-name"},
        {"name": "pages", "value": "412", "attributeId": "att-pag"},
    ]


def test_add_object_takes_catalog_ids_over_mis_copied_ones(monkeypatch):
    response = ObjectModificationResponse.model_validate({
        "modifications": [{
            "action": "add_object",
            "target": {"objectName": "dune"},
            "changes": {"className": "book", "classId": "cls-author", "attributes": _book_attributes()},
        }],
    })
    monkeypatch.setattr(ObjectDiagramHandler, "predict_structured", lambda self, *a, **k: response)

    result = ObjectDiagramHandler(None).generate_modification(
        "add a book dune", current_model=None, reference_diagram=REFERENCE,
    )

    mods = result.get("modifications") or [result["modification"]]
    changes = mods[0]["changes"]
    assert changes["className"] == "Book"
    assert changes["classId"] == "cls-book"
    assert {a["name"]: a["attributeId"] for a in changes["attributes"]} == {
        "title": "att-title",
        "pages": "att-pages",
    }


def test_objects_of_unknown_classes_fall_back_to_one_object_per_reference_class(monkeypatch):
    """The LLM named its objects after classes not in the class diagram (synonyms,
    plurals); the user got a single 'instance1 : Entity' instead of real objects."""
    from schemas.object_diagram import SystemObjectSpec

    spec = SystemObjectSpec.model_validate({
        "systemName": "Library",
        "objects": [{"objectName": "n1", "className": "Novel", "attributes": []}],
        "links": [],
    })
    monkeypatch.setattr(ObjectDiagramHandler, "predict_structured", lambda self, *a, **k: spec)

    result = ObjectDiagramHandler(None).generate_complete_system(
        "create a library scenario", existing_model=None, reference_diagram=REFERENCE,
    )

    objects = result["systemSpec"]["objects"]
    assert sorted(o["className"] for o in objects) == ["Author", "Book"]


@pytest.mark.parametrize("objects, links, names, joined", [
    pytest.param([("книга1", "Book"), ("книга2", "Book"), ("автор1", "Author")], [("книга2", "автор1")],
                 ["книга1", "книга2", "автор1"], [("книга2", "автор1")], id="cyrillic"),
    pytest.param([("किताब1", "Book"), ("कीताब1", "Book"), ("लेखक", "Author")], [("कीताब1", "लेखक")],
                 ["किताब1", "कीताब1", "लेखक"], [("कीताब1", "लेखक")], id="signs-on-letters"),
    pytest.param([("Élan", "Book"), ("E\u0301mile", "Author")], [("élan", "Émile")],
                 ["élan", "émile"], [("élan", "émile")], id="accents"),
    pytest.param([("book one", "Book"), ("book-two", "Book"), ("herbert", "Author")], [("book-two", "herbert")],
                 ["bookone", "booktwo", "herbert"], [("booktwo", "herbert")], id="signs-that-go"),
    pytest.param([("book-1", "Book"), ("book1", "Book"), ("ann", "Author")], [("book1", "ann")],
                 ["book1", "book12", "ann"], [("book12", "ann")], id="equal-once-cleaned"),
    pytest.param([("dune", "Book"), ("dune", "Author"), ("dune2", "Book")], [("dune", "dune")],
                 ["dune", "dune3", "dune2"], [("dune", "dune3")], id="one-name-twice"),
    pytest.param([("Book", "Book"), ("ann", "Author")], [("Book", "ann")],
                 ["book1", "ann"], [("book1", "ann")], id="called-like-its-class"),
])
def test_objects_keep_different_names_and_links_join_the_ones_they_name(monkeypatch, objects, links, names, joined):
    """Every letter but a-z was cut: two books became ``obj1``, and the links, still in the
    names the model gave, were dropped for one made up between the first objects."""
    from schemas.object_diagram import SystemObjectSpec

    spec = SystemObjectSpec.model_validate({
        "objects": [{"objectName": name, "className": cls} for name, cls in objects],
        "links": [{"source": source, "target": target} for source, target in links],
    })
    monkeypatch.setattr(ObjectDiagramHandler, "predict_structured", lambda self, *a, **k: spec)
    reference = {**REFERENCE, "relationships": {"r": {
        "type": "ClassBidirectional", "name": "writtenBy",
        "source": {"element": "cls-book"}, "target": {"element": "cls-author"}}}}

    made = ObjectDiagramHandler(None).generate_complete_system("a library", reference_diagram=reference)["systemSpec"]

    assert [obj["objectName"] for obj in made["objects"]] == names
    assert [(link["source"], link["target"]) for link in made["links"]] == joined
