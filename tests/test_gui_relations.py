"""A table shows a related record whichever class the association was drawn from.

Live finding: a Library / Book association drawn from Library gave Book no
relation at all, so "show the library of each book" could not be done and the
column was dropped without a word.
"""

import json

import pytest

from diagram_handlers.types.gui_nocode_diagram_handler import _table_component
from protocol.v4_to_v3 import convert_v4_model_to_v3
from utilities.class_metadata import extract_class_metadata, format_class_metadata_for_prompt


def _class(cid, *attributes, kind="class"):
    return {
        "id": cid, "type": kind, "position": {"x": 0, "y": 0},
        "data": {"name": cid.title(), "attributes": [
            {"id": f"{cid}-{name}", "name": name, "attributeType": type_} for name, type_ in attributes
        ], "methods": []},
    }


def _metadata(*edges, extra=()):
    model = {
        "version": "4.0.0", "type": "ClassDiagram", "id": "m", "title": "m",
        "nodes": [
            _class("library", ("name", "str")), _class("book", ("title", "str"), ("pages", "int")),
            _class("employee", ("name", "str")), *extra,
        ],
        "edges": [{"id": f"e{i}", **edge} for i, edge in enumerate(edges)],
    }
    classes = extract_class_metadata(convert_v4_model_to_v3(model))
    return classes, {c["name"]: c for c in classes}


def _edge(source, target, kind="ClassBidirectional", **data):
    return {"source": source, "target": target, "type": kind, "data": data}


def _ends(cls):
    return [(e["role"], e["targetClassName"], e["isMany"]) for e in cls["associationEnds"]]


def _columns(classes, class_name, names=()):
    table = _table_component({"title": "T", "className": class_name, "fields": list(names)}, classes)
    return json.loads(table["attributes"]["columns"])


def test_both_classes_of_an_association_know_each_other():
    _, by_name = _metadata(_edge("library", "book", sourceRole="owner", targetRole="books",
                                 sourceMultiplicity="1", targetMultiplicity="0..*"))
    assert _ends(by_name["Library"]) == [("books", "Book", True)]
    assert _ends(by_name["Book"]) == [("owner", "Library", False)]


@pytest.mark.parametrize("edge, library, book", [
    (_edge("library", "book", "ClassUnidirectional"), 1, 0),
    (_edge("library", "book", targetNavigable=False), 0, 1),
    (_edge("library", "book", "ClassComposition", sourceNavigable=False), 1, 1),
    (_edge("library", "book", "ClassRealization"), 0, 0),
    (_edge("library", "book", "ClassOCLLink"), 0, 0),
])
def test_only_navigable_association_ends_count(edge, library, book):
    _, by_name = _metadata(edge)
    assert (len(_ends(by_name["Library"])), len(_ends(by_name["Book"]))) == (library, book)


def test_a_class_linked_to_itself_has_an_end_per_role():
    _, by_name = _metadata(_edge("employee", "employee", sourceRole="manager", targetRole="reports",
                                 targetMultiplicity="*"))
    assert _ends(by_name["Employee"]) == [("reports", "Employee", True), ("manager", "Employee", False)]
    _, by_name = _metadata(_edge("employee", "employee"))
    assert _ends(by_name["Employee"]) == [("Employee", "Employee", False)]


@pytest.mark.parametrize("name", ["owner", "Library", "libraries"])
def test_a_column_names_the_related_record_by_role_or_class(name):
    classes, _ = _metadata(_edge("library", "book", sourceRole="owner", targetMultiplicity="*"))
    title, owner = _columns(classes, "Book", ["title", name])
    assert (title["field"], title["fieldId"]) == ("title", "book-title")
    assert {k: owner[k] for k in ("columnType", "field", "lookupEntity", "lookupField", "lookupFieldId")} == {
        "columnType": "lookup", "field": "owner", "lookupEntity": "library",
        "lookupField": "name", "lookupFieldId": "library-name",
    }


@pytest.mark.parametrize("name", ["owner.name", "Library name"])
def test_a_column_can_name_one_attribute_of_the_related_record(name):
    classes, _ = _metadata(_edge("library", "book", sourceRole="owner"))
    column = _columns(classes, "Book", [name])[0]
    assert (column["field"], column["lookupField"], column["label"]) == ("owner", "name", "Owner name")


def test_showing_everything_leaves_out_lists_of_records():
    classes, _ = _metadata(_edge("library", "book", sourceRole="owner", targetRole="books", targetMultiplicity="*"))
    assert [c["field"] for c in _columns(classes, "Book")] == ["title", "pages", "owner"]
    assert [c["field"] for c in _columns(classes, "Library")] == ["name"]


def test_an_inherited_relation_is_a_column_too():
    classes, _ = _metadata(
        _edge("library", "book", sourceRole="owner"), _edge("novel", "book", "ClassInheritance"),
        extra=[_class("novel", ("genre", "str"))],
    )
    assert [c["field"] for c in _columns(classes, "Novel")] == ["genre", "title", "pages", "owner"]


def test_the_prompt_names_roles_and_lists():
    classes, _ = _metadata(_edge("library", "book", sourceRole="owner", targetMultiplicity="*"))
    text = format_class_metadata_for_prompt(classes)
    assert "Relationships → Book (many Book)" in text
    assert "Relationships → owner (Library)" in text
