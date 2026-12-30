"""Editing a GUI by chat: one named section or widget changes, the rest stays, and the reply is true.

Live findings: "delete the Customers table" removed a section that only
contained the word, adding a column rebuilt the table without its filter and
its buttons, a request the class diagram cannot serve got a made-up page, and a
reply that changed nothing still carried a model that undid the user's work.
"""

import copy
import json
import re

import pytest

from diagram_handlers.types import gui_nocode_diagram_handler as H
from diagram_handlers.types.gui_nocode_diagram_handler import GUINoCodeDiagramHandler, _classes_of
from schemas import AuthoredSystemGUISpec
from schemas.gui_diagram import GUIModificationBatchSpec


def _attr(cid, name, type_="str"):
    return {"id": f"{cid}-{name}", "name": name, "type": type_, "isNumeric": type_ in ("int", "float"),
            "isString": type_ == "str"}


def _end(role, target, many):
    return {"id": f"{role}-{target}", "name": role, "role": role, "targetClassName": target, "isMany": many}


SHOP = [
    {"id": "c-cust", "name": "Customer", "methods": [], "inheritsFrom": [],
     "attributes": [_attr("cust", "name"), _attr("cust", "email"), _attr("cust", "photo")],
     "associationEnds": [_end("orders", "Order", True)]},
    {"id": "c-order", "name": "Order", "inheritsFrom": [],
     "methods": [{"id": "m-ship", "name": "ship", "parameters": []}],
     "attributes": [_attr("order", "number"), _attr("order", "status"), _attr("order", "total", "float"),
                    _attr("order", "placed", "date")],
     "associationEnds": [_end("customer", "Customer", False)]},
]


def _bound(kind, class_name, title, **bind):
    return {"bind": {"kind": kind, "className": class_name, "title": title, **bind}}


PAGES = [
    {"name": "Home", "sections": [
        {"html": "<section class='ds-hero'><h1>Customers first</h1><p>We care.</p>"
                 "<a class='ds-btn' href='/orders'>See orders</a></section>"},
        _bound("bar_chart", "Order", "Revenue", labelField="status", valueField="total", aggregation="sum"),
    ]},
    {"name": "Orders", "sections": [
        {"bind": {"kind": "table", "className": "Order", "title": "All orders",
                  "columns": ["number", "status", "customer"], "editable": True,
                  "filter": {"field": "status", "operator": "==", "value": "open"}},
         "html": "<section class='ds-section'><h2>All orders</h2><!--WIDGET:table--></section>"},
        {"html": "<section class='ds-section'><h2>Reviews</h2><p>Good shop.</p></section>"},
        {"html": "<section class='ds-section'><h2>Reviews</h2><p>Fast.</p></section>"},
    ]},
    {"name": "Customers", "sections": [
        _bound("table", "Customer", "Customers", editable=True),
        _bound("metric_card", "Order", "Open orders", aggregation="count"),
        _bound("metric_card", "Customer", "All customers", aggregation="count"),
    ]},
]


@pytest.fixture()
def model():
    return _generate(PAGES)["model"]


def _generate(pages, **spec):
    handler = GUINoCodeDiagramHandler(None)
    handler.predict_two_pass_structured = lambda **kw: AuthoredSystemGUISpec(projectName="Shop", pages=pages, **spec)
    return handler.generate_complete_system("a shop", class_metadata=SHOP)


def _edit(model, *operations, classes=SHOP, **kwargs):
    handler = GUINoCodeDiagramHandler(None)
    handler.predict_structured = lambda *a, **k: GUIModificationBatchSpec(operations=list(operations))
    return handler.generate_modification(
        "edit", copy.deepcopy(model), raw_request="edit", class_metadata=classes, **kwargs)


def _page(model, name):
    return next(p for p in model["pages"] if p["name"] == name)


def _nodes(model, page=None):
    out = []

    def walk(node):
        out.append(node)
        for child in node.get("components") or []:
            walk(child)

    for p in [_page(model, page)] if page else model["pages"]:
        walk(p["frames"][0]["component"])
    return out


def _widget(model, page, kind, title=None):
    return next(n for n in _nodes(model, page) if n.get("type") == kind and (
        title is None or title in (n["attributes"].get("chart-title"), n["attributes"].get("metric-title"))))


def _labels(model, page):
    return [c["label"] for c in json.loads(_widget(model, page, "table")["attributes"]["columns"])]


def _texts(model, page=None):
    return [n["content"] for n in _nodes(model, page) if n.get("content")]


# -- the one section that is named ------------------------------------------

def test_a_table_is_found_by_its_title_and_not_a_heading_that_contains_it(model):
    result = _edit(model, {"operation": "remove_section", "sectionTitle": "Customers"})
    assert "Customers first" in _texts(result["model"], "Home")
    assert not [n for n in _nodes(result["model"], "Customers") if n.get("type") == "table"]
    assert result["changedPages"] == [_page(model, "Customers")["id"]]


def test_a_longer_request_does_not_match_a_heading_it_contains(model):
    result = _edit(model, {"operation": "remove_section", "pageName": "Orders", "sectionTitle": "Reviews by region"})
    assert "model" not in result
    assert "All orders" in result["message"] and "Reviews (2)" in result["message"]


@pytest.mark.parametrize("operation", ["remove_section", "edit_section", "rename_section", "reorder_section"])
def test_two_sections_of_one_name_are_a_question(model, operation):
    result = _edit(model, {"operation": operation, "pageName": "Orders", "sectionTitle": "Reviews",
                           "newSectionTitle": "Opinions", "section": {"html": "<section><h2>x</h2></section>"}})
    assert "model" not in result
    assert "**Reviews (1)**" in result["message"] and "**Reviews (2)**" in result["message"]


def test_the_number_names_one_of_them(model):
    result = _edit(model, {"operation": "remove_section", "pageName": "Orders", "sectionTitle": "Reviews (2)"})
    texts = _texts(result["model"], "Orders")
    assert "Good shop." in texts and "Fast." not in texts


def test_one_card_of_a_row_can_go(model):
    result = _edit(model, {"operation": "remove_section", "pageName": "Customers", "sectionTitle": "Open orders"})
    left = [n["attributes"]["metric-title"] for n in _nodes(result["model"], "Customers") if n.get("type") == "metric-card"]
    assert left == ["All customers"]


# -- settings of a widget ----------------------------------------------------

def test_adding_a_column_keeps_everything_else(model):
    before = _widget(model, "Orders", "table")
    result = _edit(model, {"operation": "update_widget", "pageName": "Orders", "sectionTitle": "All orders",
                           "widget": {"addColumns": ["total"], "rowsPerPage": 20,
                                      "columnSettings": [{"column": "total", "format": "currency"}]}})
    after = _widget(result["model"], "Orders", "table")
    assert _labels(result["model"], "Orders") == ["Number", "Status", "Customer", "Total"]
    assert json.loads(after["attributes"]["columns"])[-1]["format"] == "currency"
    assert after["attributes"]["rows-per-page"] in (20, "20")
    same = {k: v for k, v in before["attributes"].items() if k not in ("columns", "rows-per-page")}
    assert {k: after["attributes"][k] for k in same} == same


def test_a_widget_saved_by_the_editor_is_changed_in_both_places(model):
    table = _widget(model, "Orders", "table")
    table["columns"] = json.loads(table["attributes"]["columns"])
    table["rows-per-page"] = 5
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "All orders",
                           "widget": {"removeColumns": ["status"], "rowsPerPage": 10}})
    table = _widget(result["model"], "Orders", "table")
    assert [c["label"] for c in table["columns"]] == _labels(result["model"], "Orders") == ["Number", "Customer"]
    assert int(table["rows-per-page"]) == int(table["attributes"]["rows-per-page"]) == 10


def test_a_rebuilt_table_keeps_the_settings_the_edit_does_not_name(model):
    before = _widget(model, "Orders", "table")["attributes"]
    result = _edit(model, {"operation": "edit_section", "pageName": "Orders", "sectionTitle": "All orders",
                           "section": {"bind": {"kind": "table", "className": "Order", "title": "All orders",
                                                "columns": ["number", "status", "customer", "placed"]},
                                       "html": "<section class='ds-section'><h2>All orders</h2><!--WIDGET:table--></section>"}})
    after = _widget(result["model"], "Orders", "table")["attributes"]
    assert _labels(result["model"], "Orders") == ["Number", "Status", "Customer", "Placed"]
    assert (after["id"], after["filter"]) == (before["id"], before["filter"])
    ship = [n for n in _nodes(result["model"], "Orders") if n.get("method") == "m-ship"]
    assert [b["attributes"]["data-instance-source"] for b in ship] == [after["id"]]


def test_a_button_whose_table_is_gone_acts_on_the_one_there_now(model):
    ship = next(n for n in _nodes(model, "Orders") if n.get("method") == "m-ship")
    ship["instance-source"] = ship["attributes"]["data-instance-source"] = "table-from-before"
    result = _edit(model, {"operation": "rename_page", "pageName": "Home", "newPageName": "Start"})
    ship = next(n for n in _nodes(result["model"], "Orders") if n.get("method") == "m-ship")
    table = _widget(result["model"], "Orders", "table")["attributes"]["id"]
    assert ship["instance-source"] == ship["attributes"]["data-instance-source"] == table


@pytest.mark.parametrize("page, title, kind", [("Home", "Revenue", "bar-chart"), ("Customers", "Customers", "table")])
def test_a_filter_on_a_chart_or_a_table(model, page, title, kind):
    field = "status" if kind == "bar-chart" else "email"
    result = _edit(model, {"operation": "update_widget", "pageName": page, "sectionTitle": title,
                           "widget": {"filter": {"field": field, "operator": "==", "value": "x"}}})
    attrs = _widget(result["model"], page, kind)["attributes"]
    where = json.loads(attrs["series"])[0] if kind == "bar-chart" else attrs
    assert field in where["filter"]
    cleared = _edit(result["model"], {"operation": "update_widget", "pageName": page, "sectionTitle": title,
                                      "widget": {"clear": ["filter"]}})
    attrs = _widget(cleared["model"], page, kind)["attributes"]
    assert "filter" not in (json.loads(attrs["series"])[0] if kind == "bar-chart" else attrs)


def test_a_setting_that_cannot_be_is_said(model):
    result = _edit(model, {"operation": "update_widget", "pageName": "Orders", "sectionTitle": "All orders",
                           "widget": {"addColumns": ["total", "weight"], "layout": "cards"}})
    assert _labels(result["model"], "Orders")[-1] == "Total"
    assert "**weight**" in result["message"] and "no layout" in result["message"]


def _customer_page(**bind):
    return _generate(PAGES + [{"name": "Customer", "sections": [
        {"bind": {"kind": "record_details", "className": "Customer", **bind}}]}])["model"]


def _fields(model):
    stated = _widget(model, "Customer", "record-details")["attributes"].get("fields")
    return [f["field"] for f in json.loads(stated)] if stated else None


def _change_record(model, **widget):
    return _edit(model, {"operation": "update_widget", "pageName": "Customer", "widget": widget})


@pytest.mark.parametrize("change, shown", [
    ({"removeColumns": ["photo"]}, ["email"]),  # the name is the heading of the page
    ({"columns": ["email", "name"]}, ["email", "name"]),
])
def test_the_fields_of_one_record_can_be_changed_when_it_shows_all(change, shown):
    model = _customer_page()
    assert _fields(model) is None
    assert _fields(_change_record(model, **change)["model"]) == shown


def test_a_field_is_added_to_the_chosen_ones():
    result = _change_record(_customer_page(columns=["name"]), addColumns=["email"])
    assert _fields(result["model"]) == ["name", "email"]


def test_a_widget_without_a_title_is_named_by_what_it_shows(model):
    """The reply read "Changed **section**" for the table of a list page, whose heading is another section."""
    table = _widget(model, "Orders", "table")
    table["attributes"].pop("chart-title")
    assert H._widget_label(table, table, SHOP) == "table of Order"


def test_a_field_that_is_there_already_is_said():
    """After "add stockLevel to Product", "show it on the product page": the page shows every attribute already."""
    result = _change_record(_customer_page(), addColumns=["email"])
    assert "model" not in result
    assert "already shows **Email**" in result["message"]


def test_a_chart_changes_what_it_computes(model):
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"aggregation": "count"}})
    attrs = _widget(result["model"], "Home", "bar-chart")["attributes"]
    assert attrs["aggregation"] == "count"
    assert json.loads(attrs["series"])[0]["label-field"] == "order-status"


# -- colours -------------------------------------------------------------------

def test_a_gradient_does_not_cover_the_new_colour_and_its_text_is_readable(model):
    result = _edit(model, {"operation": "recolor_section", "pageName": "Home", "sectionTitle": "Customers first",
                           "color": "#fef9c3"})
    hero = next(n for n in _nodes(result["model"], "Home") if "ds-hero" in _classes_of(n))
    assert hero["style"]["background-color"] == "#fef9c3" and hero["style"]["background-image"] == "none"
    heading = next(n for n in hero["components"] if n.get("tagName") == "h1")
    assert heading["style"]["color"] == hero["style"]["color"] == "#0f172a"
    button = next(n for n in hero["components"] if n.get("tagName") == "a")
    assert "color" not in button.get("style", {})  # it has a ground of its own


def test_the_menu_changes_on_every_page_unless_one_is_named(model):
    everywhere = _edit(model, {"operation": "recolor_section", "sectionTitle": "nav", "color": "#111111"})
    assert len(everywhere["changedPages"]) == 3 and everywhere["message"] == "Changed the color of the menu on every page."
    one = _edit(model, {"operation": "recolor_section", "pageName": "Orders", "sectionTitle": "nav", "color": "#111111"})
    assert one["changedPages"] == [_page(model, "Orders")["id"]]


def test_the_theme_changes_for_the_whole_app(model):
    result = _edit(model, {"operation": "set_theme", "theme": {"primary": "#7c2d12"}})
    root = next(r for r in result["model"]["styles"] if r.get("selectorsAdd") == ":root")
    assert root["style"]["--ds-primary"] == "#7c2d12"
    assert result["changedPages"] == []  # only the style sheet


# -- order, place, wording -------------------------------------------------------

def test_a_section_goes_next_to_another_one(model):
    result = _edit(model, {"operation": "reorder_section", "pageName": "Orders", "sectionTitle": "Reviews (2)",
                           "position": "beside", "anchor": "All orders"})
    row = next(n for n in _nodes(result["model"], "Orders") if "ds-grid-2" in _classes_of(n))
    assert len(row["components"]) == 2
    # Both stay sections of their own, and a row of one is no row
    again = _edit(result["model"], {"operation": "remove_section", "pageName": "Orders", "sectionTitle": "Reviews (1)"})
    assert not [n for n in _nodes(again["model"], "Orders") if "ds-grid-2" in _classes_of(n)]
    assert _widget(again["model"], "Orders", "table")


def test_a_new_section_goes_where_it_was_asked(model):
    result = _edit(model, {"operation": "append_section", "pageName": "Orders", "position": "before",
                           "anchor": "All orders", "section": {"html": "<section><h2>Note</h2></section>"}})
    texts = _texts(result["model"], "Orders")
    assert texts.index("Note") < texts.index("Good shop.")
    assert "before **All orders**" in result["message"]


def test_texts_are_translated_wherever_they_are(model):
    result = _edit(model, {"operation": "set_texts", "texts": [
        {"current": "All orders", "new": "Toutes les commandes"}, {"current": "Number", "new": "Numéro"},
        {"current": "Ship", "new": "Expédier"}, {"current": "See orders", "new": "Voir"}, {"current": "Nope", "new": "x"},
    ]})
    after = result["model"]
    assert _widget(after, "Orders", "table")["attributes"]["chart-title"] == "Toutes les commandes"
    assert _labels(after, "Orders")[0] == "Numéro"
    ship = next(n for n in _nodes(after, "Orders") if n.get("method") == "m-ship")
    assert ship["button-label"] == ship["attributes"]["data-button-label"] == "Expédier"
    assert "Voir" in _texts(after, "Home")
    assert "**Nope**" in result["message"]


def test_a_table_is_renamed_by_its_own_title(model):
    result = _edit(model, {"operation": "rename_section", "pageName": "Customers", "sectionTitle": "Customers",
                           "newSectionTitle": "Clients"})
    assert _widget(result["model"], "Customers", "table")["attributes"]["chart-title"] == "Clients"


def _menu(model, page):
    nav = next(n for n in _nodes(model, page) if n.get("tagName") == "nav")
    return [link["attributes"]["href"] for link in _links(nav)]


def _links(node):
    out = [node] if node.get("type") == "link" or node.get("tagName") == "a" else []
    for child in node.get("components") or []:
        out += _links(child)
    return out


def test_a_page_moves_in_every_menu(model):
    result = _edit(model, {"operation": "reorder_page", "pageName": "Customers", "position": "before", "anchor": "Orders"})
    after = result["model"]
    assert [p["name"] for p in after["pages"]] == ["Home", "Customers", "Orders"]
    assert {tuple(_menu(after, p)) for p in ("Home", "Orders", "Customers")} == {("/home", "/customers", "/orders")}
    assert {p["route_path"] for p in after["pages"]} == {p["route_path"] for p in model["pages"]}


def test_the_start_page_is_one_page(model):
    _page(model, "Home")["is_main_page"] = True
    after = _edit(model, {"operation": "set_start_page", "pageName": "Orders"})["model"]
    assert [p["name"] for p in after["pages"] if p.get("is_main_page")] == ["Orders"]


def test_moving_the_first_page_back_keeps_the_start_page(model):
    after = _edit(model, {"operation": "reorder_page", "pageName": "Home", "position": "last"})["model"]
    assert [p["name"] for p in after["pages"] if p.get("is_main_page")] == ["Home"]


# -- a record page ------------------------------------------------------------------

def test_a_page_for_one_record_is_opened_from_the_table(model):
    result = _edit(model, {"operation": "add_page", "newPageName": "Customer details", "recordClass": "Customer"},
                   {"operation": "append_section", "pageName": "Customer details",
                    "section": _bound("table", "Order", "Their orders")})
    page = _page(result["model"], "Customer details")
    assert page["record_class"] == "c-cust"
    assert [n["type"] for n in _nodes(result["model"], page["name"]) if n.get("type") in ("record-details", "table")] == [
        "record-details", "table"]
    table = _widget(result["model"], "Customers", "table")
    assert table["attributes"]["row-screen"] == f"page:{page['id']}"
    assert _widget(result["model"], page["name"], "table")["attributes"]["context-end"] == "orders"
    assert "/customer-details" not in _menu(result["model"], "Home")
    assert "opens it on **Customer details**" in result["message"]


# -- what cannot be done ----------------------------------------------------------------

@pytest.mark.parametrize("operation", [
    {"operation": "add_page", "newPageName": "Invoices", "section": _bound("table", "Invoice", "Invoices")},
    {"operation": "append_section", "pageName": "Home", "section": _bound("bar_chart", "Invoice", "Invoices")},
])
def test_a_class_that_is_not_there_is_offered(model, operation):
    result = _edit(model, operation)
    assert result["action"] == "assistant_message" and "**Invoice**" in result["message"]
    assert [a["label"] for a in result["suggestedActions"]] == ["Add an Invoice class"]
    assert "model" in _edit(model, operation, classes=None)  # a GUI on its own keeps its written table


def test_a_reply_without_a_change_carries_no_model(model):
    result = _edit(model, {"operation": "rename_page", "pageName": "Nowhere", "newPageName": "X"})
    assert result["action"] == "assistant_message" and "unchanged" in result["message"]


def test_only_the_changed_pages_are_named(model):
    result = _edit(model, {"operation": "rename_section", "pageName": "Home", "sectionTitle": "Customers first",
                           "newSectionTitle": "Welcome"},
                   {"operation": "rename_section", "pageName": "Home", "sectionTitle": "Nope", "newSectionTitle": "X"})
    assert result["changedPages"] == [_page(model, "Home")["id"]] and result["removedPages"] == []
    assert "unchanged" not in result["message"]
    gone = _edit(model, {"operation": "remove_page", "pageName": "Orders"})
    assert gone["removedPages"] == [_page(model, "Orders")["id"]]


def test_the_buttons_of_a_removed_table_go_with_it(model):
    result = _edit(model, {"operation": "remove_section", "pageName": "Orders", "sectionTitle": "All orders"})
    assert not [n for n in _nodes(result["model"], "Orders") if n.get("type") == "action-button"]


def test_the_edit_sees_the_settings_and_where_the_user_is(model):
    handler, seen = GUINoCodeDiagramHandler(None), {}

    def predict(prompt, *args, **kwargs):
        seen["prompt"] = prompt
        return GUIModificationBatchSpec(operations=[{"operation": "rename_page", "pageName": "Orders", "newPageName": "O"}])

    handler.predict_structured = predict
    main = next(i for i, n in enumerate(_page(model, "Orders")["frames"][0]["component"]["components"])
                if n.get("tagName") == "main" or "assistant-main" in _classes_of(n))
    handler.generate_modification("make this blue", model, raw_request="make this blue", class_metadata=SHOP,
                                  gui_focus={"pageName": "Orders", "path": [main, 1, 1]})
    assert 'The user has the page "Orders" open and selected the p "Good shop." in its section "Reviews (1)".' in seen["prompt"]
    assert "columns: Number, Status, Customer; " in seen["prompt"]
    assert seen["prompt"].index("## Orders /") < seen["prompt"].index("## Home /")


# -- a menu that no longer says the page names ------------------------------

def _menu_routes(model, page):
    nav = next(n for n in _nodes(model, page) if n.get("tagName") == "nav")
    return [n["attributes"]["href"] for n in _nodes_of(nav) if n.get("type") == "link" or n.get("tagName") == "a"]


def _nodes_of(node):
    return [node] + [n for child in node.get("components") or [] for n in _nodes_of(child)]


TRANSLATE_MENU = {"operation": "set_texts", "texts": [
    {"current": "Home", "new": "Accueil"}, {"current": "Orders", "new": "Commandes"},
    {"current": "Customers", "new": "Clients"}]}


@pytest.fixture(params=["the assistant's menu", "a menu of the design", "the default screens"])
def translated(request, model):
    """The shop with a translated menu: the class names of the menu are the assistant's, none, or the editor's."""
    model = _edit(model, TRANSLATE_MENU)["model"]
    names = {"the assistant's menu": None, "a menu of the design": "menu", "the default screens": "screen-links"}
    name = names[request.param]
    for node in _nodes(model) if name else []:
        if "assistant-nav-links" in _classes_of(node):
            node["classes"] = [name]
    return model


def test_a_translated_menu_gets_the_new_page(translated):
    result = _edit(translated, {"operation": "add_page", "newPageName": "Reports",
                                "section": {"html": "<section><h2>Reports</h2></section>"}})["model"]
    for page in ("Home", "Reports"):
        assert _menu_routes(result, page) == ["/home", "/orders", "/customers", "/reports"]


def test_a_translated_menu_loses_the_removed_page(translated):
    result = _edit(translated, {"operation": "remove_page", "pageName": "Orders"})["model"]
    assert _menu_routes(result, "Home") == ["/home", "/customers"]


def test_a_translated_menu_follows_the_page_order(translated):
    result = _edit(translated, {"operation": "reorder_page", "pageName": "Customers", "position": "first"})["model"]
    assert _menu_routes(result, "Home") == ["/customers", "/home", "/orders"]


def test_a_menu_link_set_in_the_editor_is_known_by_its_page(model):
    """The editor names the page of a link by its id, whatever the address says."""
    links = [n for n in _nodes(model) if n.get("type") == "link" and "data-navigate-to" in n["attributes"]]
    for link in links:
        page = next(p for p in model["pages"] if p["route_path"] == link["attributes"]["href"])
        link["attributes"].update({"data-navigate-to": f"page:{page['id']}", "href": "/old"})
    result = _edit(model, {"operation": "add_page", "newPageName": "Reports",
                           "section": {"html": "<section><h2>Reports</h2></section>"}})["model"]
    added = [n for n in _nodes(result, "Home") if n.get("type") == "link" and n["attributes"]["href"] == "/reports"]
    assert [n["attributes"]["data-navigate-to"] for n in added] == [f"page:{_page(result, 'Reports')['id']}"]
    gone = _edit(model, {"operation": "remove_page", "pageName": "Orders"})["model"]
    assert not [n for n in _nodes(gone, "Home") if n.get("content") == "Orders"]


# -- links -------------------------------------------------------------------

def test_a_link_that_opens_nothing_stays_that_way_and_is_named(model):
    """A new link without a page got the address of its own page, which no longer looks like an open end."""
    result = _edit(model, {"operation": "append_section", "pageName": "Home", "section": {
        "html": "<section><h2>More</h2><a href='#'>Read on</a><a href='/nowhere'>Our story</a></section>"}})
    addresses = {n["content"]: n["attributes"]["href"] for n in _nodes(result["model"], "Home")
                 if n.get("content") in ("Read on", "Our story")}
    assert addresses == {"Read on": "#", "Our story": "#"}
    assert "**Read on**, **Our story** do nothing yet" in result["message"]


def test_a_link_that_opened_nothing_before_the_edit_is_left_alone(model):
    """Its text named a page, so an edit elsewhere pointed it at that page without a word."""
    link = next(n for n in _nodes(model, "Home") if n.get("content") == "See orders")
    link["attributes"]["href"] = "#"
    result = _edit(model, {"operation": "rename_section", "pageName": "Customers", "sectionTitle": "Customers",
                           "newSectionTitle": "People"})
    link = next(n for n in _nodes(result["model"], "Home") if n.get("content") == "See orders")
    assert link["attributes"]["href"] == "#"
    assert result["changedPages"] == [_page(model, "Customers")["id"]]


def test_a_page_chosen_for_a_link_in_the_editor_survives_an_edit(model):
    link = next(n for n in _nodes(model, "Home") if n.get("content") == "See orders")
    link["attributes"].update({"href": "/old", "data-navigate-to": f"page:{_page(model, 'Customers')['id']}"})
    result = _edit(model, {"operation": "rename_section", "pageName": "Orders", "sectionTitle": "All orders",
                           "newSectionTitle": "Orders today"})["model"]
    link = next(n for n in _nodes(result, "Home") if n.get("content") == "See orders")
    assert link["attributes"]["href"] == "/customers"


def test_a_link_to_a_removed_page_opens_nothing(model):
    link = next(n for n in _nodes(model, "Home") if n.get("content") == "See orders")
    link["attributes"]["data-navigate-to"] = f"page:{_page(model, 'Orders')['id']}"
    result = _edit(model, {"operation": "remove_page", "pageName": "Orders"})
    link = next(n for n in _nodes(result["model"], "Home") if n.get("content") == "See orders")
    assert link["attributes"]["href"] == "#" and "data-navigate-to" not in link["attributes"]
    assert "**See orders** does nothing yet" in result["message"]


def test_an_address_typed_in_the_editor_survives_an_edit(model):
    link = next(n for n in _nodes(model, "Home") if n.get("content") == "See orders")
    link["attributes"]["href"] = "/files/terms.pdf"
    result = _edit(model, {"operation": "rename_page", "pageName": "Orders", "newPageName": "Sales"})["model"]
    link = next(n for n in _nodes(result, "Home") if n.get("content") == "See orders")
    assert link["attributes"]["href"] == "/files/terms.pdf"


def test_an_edit_of_a_section_keeps_the_addresses_the_user_set_and_no_new_one(model):
    """Changing one line of a section removed its links to other sites, its pictures and its background."""
    section = _nodes(model, "Home")[0]["components"]
    section = next(n for n in H._walk_nodes({"components": section}) if "ds-hero" in _classes_of(n))
    section["style"] = {"background-image": "url(https://example.org/bg.png)"}
    section["components"] += [
        {"type": "link", "attributes": {"href": "https://example.org/shop"}, "components": [{"type": "textnode", "content": "Shop"}]},
        {"type": "image", "attributes": {"src": "https://example.org/a.png", "alt": "A"}}]
    source = H.components_to_html(section, []).replace("We care.", "We really care.")
    source = source.replace("</section>", "<img alt='B' src='https://made-up.example/b.png'></section>")
    result = _edit(model, {"operation": "edit_section", "pageName": "Home", "sectionTitle": "Customers first",
                           "section": {"html": source}})["model"]
    hero = next(n for n in _nodes(result, "Home") if "ds-hero" in _classes_of(n))
    assert hero["style"] == section["style"] and "We really care." in H._node_text(hero)
    assert [n["attributes"]["href"] for n in H._walk_nodes(hero) if H._is_link(n)] == ["/orders", "https://example.org/shop"]
    assert [n["attributes"].get("src") for n in H._walk_nodes(hero) if n.get("tagName") == "img"] == [
        "https://example.org/a.png", None]


@pytest.mark.parametrize("operation", [
    {"operation": "append_section", "pageName": "Home", "section": {"type": "hero", "title": "Use <title>", "body": "&lt;b&gt;"}},
    {"operation": "rename_section", "pageName": "Home", "sectionTitle": "Customers first", "newSectionTitle": "Use <title>"},
    {"operation": "set_texts", "texts": [{"current": "Customers first", "new": "Use <title>"}]},
    {"operation": "rename_page", "pageName": "Orders", "newPageName": "Use <title>"},
])
def test_a_text_with_markup_in_it_is_shown_as_it_is(model, operation):
    """``content`` is HTML to the editor and to BESSER: the words between < and > were lost."""
    _nodes(model, "Home")[0]["components"].append({"tagName": "a", "attributes": {"href": "/orders"}, "content": "Orders"})
    result = _edit(model, operation)["model"]
    assert "Use <title>" in [n["content"] for n in _nodes(result) if n.get("type") == "textnode"]
    assert not [n for n in _nodes(result) if n.get("type") != "textnode" and re.search("<|&lt;", n.get("content") or "")]


# -- texts of one page ---------------------------------------------------------

def test_a_text_is_changed_where_it_is_shown(model):
    """The editor shows the children of an element that has both, and leaves its old content beside them."""
    old = {"tagName": "p", "content": "Fast.", "components": [{"type": "textnode", "content": "Good "}, {"tagName": "b", "content": "shop"}]}
    next(n for n in _nodes(model, "Orders") if n.get("content") == "Fast.").update(old)
    result = _edit(model, {"operation": "set_texts", "texts": [
        {"current": "Fast.", "new": "<Slow>"}, {"current": "shop", "new": "store"}]})
    assert "I couldn't find **Fast.**" in result["message"]
    assert "Good store" in [H._node_text({**n, "content": None}) for n in _nodes(result["model"], "Orders")]


def test_a_title_changed_on_one_page_leaves_the_menu_alone(model):
    title = {"tagName": "h2", "content": "Orders"}
    next(n for n in _nodes(model, "Orders") if n.get("content") == "Good shop.").update(title)
    result = _edit(model, {"operation": "set_texts", "pageName": "Orders",
                           "texts": [{"current": "Orders", "new": "Sales"}]})
    assert "Sales" in _texts(result["model"], "Orders")
    nav = next(n for n in _nodes(result["model"], "Orders") if n.get("tagName") == "nav")
    assert "Orders" in [n.get("content") for n in _nodes_of(nav)]
    assert result["changedPages"] == [_page(model, "Orders")["id"]]
    assert "menu" not in result["message"]


def test_a_text_only_the_menu_has_changes_on_every_page(model):
    result = _edit(model, {"operation": "set_texts", "pageName": "Orders",
                           "texts": [{"current": "Customers", "new": "Clients"}]})
    for page in ("Home", "Orders", "Customers"):
        nav = next(n for n in _nodes(result["model"], page) if n.get("tagName") == "nav")
        assert "Clients" in [n.get("content") for n in _nodes_of(nav)]
    assert "every page" in result["message"]


# -- colours -----------------------------------------------------------------

RECOLOR_MENU = {"operation": "recolor_section", "sectionTitle": "nav"}


def test_a_colour_of_two_words_is_a_colour(model):
    """"dark green" is no CSS value: the browser dropped it, and the white menu text stood on white."""
    menu = next(n for n in _nodes(_edit(model, {**RECOLOR_MENU, "color": "dark green"})["model"]) if n.get("tagName") == "nav")
    assert menu["style"]["background-color"] == "#006400" and menu["style"]["color"] == "#ffffff"
    themed = _edit(model, {"operation": "set_theme", "theme": {"primary": "dark green"}})["model"]
    assert '"--ds-primary": "#006400"' in json.dumps(themed["styles"])
    chart = {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"color": "dark green"}}
    assert _widget(_edit(model, chart)["model"], "Home", "bar-chart")["attributes"]["chart-color"] == "#006400"


def test_a_colour_of_a_chart_is_marked_as_chosen(model):
    """#3498db is what a new chart gets: without the mark the app draws the colour of the theme."""
    chart = {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"color": "#3498db"}}
    (series,) = json.loads(_widget(_edit(model, chart)["model"], "Home", "bar-chart")["attributes"]["series"])
    assert (series["color"], series["color-chosen"]) == ("#3498db", True)


@pytest.mark.parametrize("kind", ["bar-chart", "pie-chart", "radial-bar-chart"])
@pytest.mark.parametrize("palette", [None, ["#aa0000", "#00aa00"]])
def test_a_colour_of_a_chart_with_two_series_goes_to_the_first_and_the_reply_names_it(model, kind, palette):
    """The reply said "a new color", and the app drew the old ones: each series has a colour of its own."""
    chart = _widget(model, "Home", "bar-chart", "Revenue")
    chart["type"] = kind
    total = json.loads(chart["attributes"]["series"])[0]
    if palette:
        total["palette"] = palette
    second = {**total, "name": "Second", "color": "#111111"}
    chart["attributes"]["series"] = json.dumps([total, second])
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"color": "#3498db"}})
    first, other = json.loads(_widget(result["model"], "Home", kind)["attributes"]["series"])
    assert (first["color"], first["color-chosen"]) == ("#3498db", True)
    if palette and kind != "bar-chart":
        assert first["palette"] == ["#3498db", *palette]
    assert other == second
    assert "a new color for **Total**, the first of its 2 series" in result["message"]


@pytest.mark.parametrize("operation", [
    {**RECOLOR_MENU, "color": "greenish"},
    {"operation": "recolor_page", "pageName": "Home", "color": "greenish"},
    {"operation": "set_theme", "theme": {"primary": "greenish", "radius": "round"}},
    {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"color": "greenish"}},
])
def test_a_colour_css_does_not_know_changes_nothing(model, operation):
    result = _edit(model, operation)
    assert "model" not in result and "color" in result["message"]


def test_the_theme_changes_what_it_can_and_names_the_rest(model):
    message = _edit(model, {"operation": "set_theme", "theme": {"primary": "navy", "radius": "round"}})["message"]
    assert "main color" in message and "**round** for the corners" in message


def test_a_new_design_ignores_a_theme_value_css_cannot_use():
    styles = json.dumps(_generate(PAGES, theme={"primary": "dark green", "radius": "round"})["model"]["styles"])
    assert '"--ds-primary": "#006400"' in styles and "round" not in styles.replace("background", "")


# -- forms and charts without a class ------------------------------------------

INVOICE_FORM = ("<section><h2>New invoice</h2><form data-class='Invoice'><label>Number</label><input name='number'>"
                "<button>Save invoice</button></form></section>")
CONTACT_FORM = ("<section><h2>Contact</h2><form><label>Email</label><input name='email'>"
                "<label>Message</label><textarea name='message'></textarea><button>Send</button></form></section>")
INVOICE = {"id": "c-inv", "name": "Invoice", "methods": [], "associationEnds": [], "inheritsFrom": [],
           "attributes": [_attr("inv", "number")]}


def _forms(model, page):
    return [n for n in _nodes(model, page) if n.get("tagName") == "form"]


def test_a_new_form_for_a_missing_class_says_so_and_offers_it(model):
    result = _edit(model, {"operation": "add_page", "newPageName": "Invoices", "section": {"html": INVOICE_FORM}})
    assert "**Save invoice** on **Invoices** saves nothing yet: the class diagram has no **Invoice** class" in result["message"]
    assert [a["label"] for a in result["suggestedActions"]] == ["Add an Invoice class"]


def test_the_form_is_connected_once_its_class_is_there(model):
    added = _edit(model, {"operation": "add_page", "newPageName": "Invoices", "section": {"html": INVOICE_FORM}})["model"]
    result = _edit(added, {"operation": "rename_page", "pageName": "Invoices", "newPageName": "Invoices"},
                   classes=SHOP + [INVOICE])
    form = _forms(result["model"], "Invoices")[0]["attributes"]
    assert form["data-source"] == "c-inv" and "data-class" not in form
    assert "**Save invoice** on **Invoices** now saves records of **Invoice**" in result["message"]


def test_a_contact_form_offers_a_class_for_what_people_enter(model):
    result = _edit(model, {"operation": "append_section", "pageName": "Home", "section": {"html": CONTACT_FORM}})
    assert "**Send** on **Home** saves nothing yet: no class keeps what people enter" in result["message"]
    offer, = result["suggestedActions"]
    assert offer["label"] == "Add a class for this form" and "Email, Message" in offer["prompt"]
    again = _edit(result["model"], {"operation": "rename_page", "pageName": "Orders", "newPageName": "Sales"})
    assert "Send" not in again["message"] and "suggestedActions" not in again  # said once


@pytest.mark.parametrize("form", [
    "<form><input type='search' name='q'><button>Go</button></form>",
    "<form><input name='title'><button>Find</button></form>",
    "<form><input name='email'><input type='password' name='password'><button>Sign in</button></form>",
])
def test_search_and_login_forms_need_no_class(model, form):
    result = _edit(model, {"operation": "append_section", "pageName": "Home", "section": {"html": f"<section><h2>x</h2>{form}</section>"}})
    assert "saves nothing" not in result["message"] and "suggestedActions" not in result


def test_a_form_that_leaves_out_what_a_record_needs_names_it(model):
    classes = copy.deepcopy(SHOP)
    classes[1]["attributes"][0]["isId"] = True
    result = _edit(model, {"operation": "append_section", "pageName": "Home", "section": {
        "html": "<section><h2>x</h2><form data-class='Order'><input name='status'><button>Save</button></form></section>"}},
        classes=classes)
    assert "**Save** on **Home** saves nothing yet: a new Order also needs" in result["message"]
    assert "**number**" in result["message"] and "suggestedActions" not in result


def test_a_new_design_names_what_has_no_class():
    result = _generate([{"name": "Home", "sections": [
        {"html": INVOICE_FORM}, {"html": CONTACT_FORM}, _bound("table", "Supplier", "Suppliers"),
        {"bind": {"kind": "bar_chart", "title": "Visits", "sampleData": [{"name": "Mon", "value": 3}]}}]}])
    message = result["message"]
    assert "**Save invoice** on **Home** saves nothing yet" in message and "**Send** on **Home** saves nothing yet" in message
    assert "**Visits** shows sample numbers here and none in the app" in message
    assert [a["label"] for a in result["suggestedActions"]] == [
        "Add a Supplier class", "Add a class for Visits", "Add an Invoice class"]


def test_the_offer_also_comes_with_an_edit_that_worked(model):
    result = _edit(model, {"operation": "rename_page", "pageName": "Orders", "newPageName": "Sales"},
                   {"operation": "append_section", "pageName": "Home", "section": _bound("table", "Invoice", "Invoices")})
    assert "model" in result and "I can add the class first" in result["message"]
    assert [a["label"] for a in result["suggestedActions"]] == ["Add an Invoice class"]


# -- the page a record opens on --------------------------------------------------

@pytest.mark.parametrize("page, why", [
    ("Home", "**Home** does not show one Customer"), ("Nowhere", "There is no page named **Nowhere**"),
])
def test_a_page_that_shows_no_record_is_not_set_for_a_click(model, page, why):
    result = _edit(model, {"operation": "update_widget", "pageName": "Customers", "sectionTitle": "Customers",
                           "widget": {"rowPage": page}})
    assert "model" not in result and why in result["message"]
    assert "add a page for one customer" in result["message"]


def test_a_record_page_of_the_same_request_can_be_named_first(model):
    result = _edit(model, {"operation": "update_widget", "pageName": "Customers", "sectionTitle": "Customers",
                           "widget": {"rowPage": "Customer details"}},
                   {"operation": "add_page", "newPageName": "Customer details", "recordClass": "Customer"})
    page = _page(result["model"], "Customer details")
    assert _widget(result["model"], "Customers", "table")["attributes"]["row-screen"] == f"page:{page['id']}"
    assert "a click on a record opens **Customer details**" in result["message"]


def test_a_form_does_not_promise_a_page_that_is_not_there(model):
    added = _edit(model, {"operation": "append_section", "pageName": "Home", "section": _bound("form", "Customer", "Join")})["model"]
    result = _edit(added, {"operation": "update_widget", "pageName": "Home", "sectionTitle": "Join",
                           "widget": {"successPage": "Thanks"}})
    assert "model" not in result and "There is no page named **Thanks**" in result["message"]


def test_a_new_design_says_when_a_click_opens_nothing():
    message = _generate([{"name": "Home", "sections": [_bound("table", "Order", "Orders", rowPage="About")]},
                         {"name": "About", "sections": [{"html": "<section><h2>About</h2></section>"}]}])["message"]
    assert "**About** does not show one Order" in message


# -- charts per period, palettes, maps ---------------------------------------------

def _series(model, title):
    chart = next(n for n in _nodes(model) if (n.get("attributes") or {}).get("chart-title") == title)
    return json.loads(chart["attributes"]["series"])[0]


def test_a_new_chart_puts_dates_together_per_period():
    result = _generate([{"name": "Home", "sections": [
        _bound("line_chart", "Order", "Orders per month", labelField="placed", groupBy="month", aggregation="count"),
        _bound("line_chart", "Order", "Sales per week", groupBy="week", valueField="total", aggregation="sum"),
        _bound("pie_chart", "Order", "By status", labelField="status", groupBy="month", aggregation="count",
               palette=["dark green", "#f59e0b", "greenish"])]}])
    model = result["model"]
    monthly, weekly, pie = (_series(model, t) for t in ("Orders per month", "Sales per week", "By status"))
    assert (monthly["label-field"], monthly["group-by"]) == ("order-placed", "month")
    assert (weekly["label-field"], weekly["group-by"]) == ("order-placed", "week")  # the only date there is
    assert "group-by" not in pie and pie["palette"] == ["#006400", "#f59e0b"] and pie["color"] == "#006400"
    assert "**By status** cannot be grouped by month: status is no date." in result["message"]


def test_an_edit_groups_a_chart_by_month_and_takes_it_off(model):
    change = {"operation": "update_widget", "sectionTitle": "Revenue"}
    refused = _edit(model, {**change, "widget": {"groupBy": "month"}})
    assert "model" not in refused and "Status is no date" in refused["message"]
    result = _edit(model, {**change, "widget": {"labelField": "placed", "groupBy": "month"}})
    assert _series(result["model"], "Revenue")["group-by"] == "month" and "one point per month" in result["message"]
    exact = _edit(result["model"], {**change, "widget": {"clear": ["groupBy"]}})["model"]
    assert "group-by" not in _series(exact, "Revenue")
    by_status = _edit(result["model"], {**change, "widget": {"labelField": "status"}})["model"]
    assert "group-by" not in _series(by_status, "Revenue")


def test_the_colours_of_a_pie_change(model):
    model = _edit(model, {"operation": "append_section", "pageName": "Home",
                          "section": _bound("pie_chart", "Order", "By status", labelField="status", aggregation="count")})["model"]
    change = {"operation": "update_widget", "sectionTitle": "By status"}
    result = _edit(model, {**change, "widget": {"palette": ["navy", "greenish", "#fff"]}})
    assert _series(result["model"], "By status")["palette"] == ["#1e3a5f", "#fff"] and "**greenish**" in result["message"]
    green = _series(_edit(result["model"], {**change, "widget": {"color": "dark green"}})["model"], "By status")
    assert green["palette"][0] == green["color"] == "#006400" and len(green["palette"]) > 1
    # Without chosen slices only the one colour is stored: the app adds the others, and a list would look complete
    only = _series(_edit(model, {**change, "widget": {"color": "dark green"}})["model"], "By status")
    assert only["color"] == "#006400" and "palette" not in only
    bars = _edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"palette": ["navy"]}})
    assert "model" not in bars and "no colors of the slices" in bars["message"]


def test_a_palette_shorter_than_the_values_is_said_to_be_short(model):
    """It was stored without a word. The app gives the other slices colours of their own."""
    classes = [{**c, "attributes": [
        {**a, "enumLiterals": ["OPEN", "PAID", "SENT"]} if a["name"] == "status" else a for a in c["attributes"]
    ]} for c in SHOP]
    section = _bound("pie_chart", "Order", "By status", labelField="status", aggregation="count", palette=["navy", "greenish"])
    added = _edit(model, {"operation": "append_section", "pageName": "Home", "section": section}, classes=classes)
    assert _series(added["model"], "By status")["palette"] == ["#1e3a5f"]
    assert "**greenish** as a color" in added["message"]
    assert "**By status** has 3 possible values and 1 color from you" in added["message"]
    change = {"operation": "update_widget", "sectionTitle": "By status"}
    two = _edit(added["model"], {**change, "widget": {"palette": ["navy", "red"]}}, classes=classes)
    assert "3 possible values and 2 colors from you" in two["message"]
    all_three = _edit(added["model"], {**change, "widget": {"palette": ["navy", "red", "gold"]}}, classes=classes)
    assert "possible values" not in all_three["message"]


def test_a_map_zooms_to_its_data(model):
    _page(model, "Home")["frames"][0]["component"]["components"].append(
        {"type": "map", "attributes": {"map-title": "Shops", "map-zoom": 12, "map-layers": "[]"}})
    change = {"operation": "update_widget", "sectionTitle": "Shops"}
    result = _edit(model, {**change, "widget": {"fitToData": True, "title": "Our shops"}})
    shops = next(n for n in _nodes(result["model"], "Home") if n.get("type") == "map")["attributes"]
    assert shops["fit-to-data"] is True and shops["map-title"] == "Our shops"
    assert "zoomed to its data" in result["message"]


def test_the_edit_prompt_shows_the_period_and_the_map(model):
    from diagram_handlers.types.gui_nocode_diagram_handler import _widget_state

    chart = _widget(_edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {
        "labelField": "placed", "groupBy": "year"}})["model"], "Home", "bar-chart")
    assert "group-by: year" in _widget_state(chart, SHOP)
    assert _widget_state({"type": "map", "attributes": {"fit-to-data": False}}, SHOP) == "fit-to-data: False"


# -- a request that is no edit --------------------------------------------------------

def _answered(model, answer, *operations):
    handler = GUINoCodeDiagramHandler(None)
    handler.predict_structured = lambda *a, **k: GUIModificationBatchSpec(operations=list(operations), answer=answer)
    return handler.generate_modification("ask", copy.deepcopy(model), raw_request="ask", class_metadata=SHOP)


def test_a_question_or_an_impossible_request_changes_nothing_and_is_answered(model):
    """The batch needed at least one operation, so the model had to change something."""
    result = _answered(model, "Your app has three pages.")
    assert result["action"] == "assistant_message" and result["message"] == "Your app has three pages."
    assert "model" not in result


def test_the_part_that_cannot_be_done_is_said_after_the_part_that_was(model):
    result = _answered(model, "Card payments are not possible here.", {
        "operation": "rename_page", "pageName": "Orders", "newPageName": "Sales"})
    assert result["message"] == "Renamed the **Orders** page to **Sales**.\n\nCard payments are not possible here."
    assert any(p["name"] == "Sales" for p in result["model"]["pages"])


# -- the menu, one thing with a copy on every page ------------------------------------

def _entries(model, page):
    """The texts in the menu of *page*, the marked entry with a star."""
    nav = next(n for n in _nodes(model, page) if n.get("tagName") == "nav")
    return [H._node_text(n) + "*" * H._is_marked(n) for n in H._walk_nodes(nav) if H._is_link(n)]


def _old_menus(model):
    """*model* with the menu of an older assistant: each entry has its look by its id, the list has no class."""
    for node in _nodes(model):
        if "assistant-nav-links" in _classes_of(node):
            node.pop("classes")
    for i, link in enumerate(n for n in _nodes(model) if "assistant-nav-link" in _classes_of(n)):
        opened = H._is_marked(link)
        link.pop("classes")
        link["attributes"].pop("aria-current", None)
        link["attributes"]["id"] = f"link{i}"
        model["styles"].append({"selectors": [f"#link{i}"], "style": {
            "color": "#2563eb" if opened else "#64748b", "font-weight": "600" if opened else "500"}})
    return model


@pytest.mark.parametrize("older", [False, True])
def test_a_page_added_to_an_app_with_one_page_is_the_only_one_marked_in_its_entries(model, older):
    """The new entry was a copy of the only one, the marked one: both pages had two marked entries."""
    def marked(result, page):
        if not older:
            return [text[:-1] for text in _entries(result, page) if text.endswith("*")]
        bold = {r["selectors"][0][1:] for r in result["styles"] if r.get("selectors") and isinstance(r["selectors"][0], str)
                and r["style"].get("font-weight") == "600"}
        return [H._node_text(n) for n in _nodes(result, page) if (n.get("attributes") or {}).get("id") in bold]

    one = _edit(_old_menus(model) if older else model, *(
        {"operation": "remove_page", "pageName": name} for name in ("Orders", "Customers")))["model"]
    assert marked(one, "Home") == ["Home"]
    two = _edit(one, {"operation": "add_page", "newPageName": "Reports", "section": {"html": "<h1>Reports</h1>"}})["model"]
    assert [marked(two, "Home"), marked(two, "Reports")] == [["Home"], ["Reports"]]
    # Both are in the one list, not in a copy of it
    nav = next(n for n in _nodes(two, "Reports") if n.get("tagName") == "nav")
    assert [len(part.get("components") or []) for part in nav["components"]] == [1, 2]


@pytest.mark.parametrize("open_in_source", ["home", "orders"])
def test_an_edit_of_the_menu_reaches_every_page(model, open_in_source):
    """One page got the new menu, the others kept the old one, and the reply did not say so."""
    links = "".join(
        f"<a class='assistant-nav-link{' assistant-nav-link-active' if open_in_source == route else ''}' href='/{route}'>{text}</a>"
        for route, text in (("home", "Start"), ("orders", "Orders"), ("customers", "People")))
    section = {"html": f"<nav class='assistant-nav-header'><div class='assistant-nav-links'>{links}</div></nav>"}
    result = _edit(model, {"operation": "edit_section", "sectionTitle": "nav", "section": section})
    assert result["message"] == "Updated the menu on every page."
    assert _entries(result["model"], "Home") == ["Start*", "Orders", "People"]
    assert _entries(result["model"], "Customers") == ["Start", "Orders", "People*"]
    result = _edit(model, {"operation": "edit_section", "pageName": "Home", "sectionTitle": "nav", "section": section})
    assert result["message"] == "Updated the menu on **Home** only." and _entries(result["model"], "Orders")[0] == "Home"


@pytest.mark.parametrize("heading", [False, True])
def test_the_name_in_the_menu_changes_on_every_page(model, heading):
    """The menu of the assistant has no heading: "call it Corner shop" was refused."""
    if heading:
        nav = next(n for n in _nodes(model, "Home") if n.get("tagName") == "nav")
        nav["components"][0] = {"tagName": "h2", "components": [{"type": "textnode", "content": "Shop"}]}
        model = _edit(model, {"operation": "copy_section", "pageName": "Home", "sectionTitle": "nav"})["model"]
    result = _edit(model, {"operation": "rename_section", "sectionTitle": "nav", "newSectionTitle": "Corner shop"})
    assert result["message"] == "Changed the title in the menu to **Corner shop** on every page."
    assert _entries(result["model"], "Orders") == ["Home", "Orders*", "Customers"]
    names = [H._node_text(n["components"][0]) for n in _nodes(result["model"]) if n.get("tagName") == "nav"]
    assert names == ["Corner shop"] * 3


def test_a_table_that_has_a_search_box_is_not_said_to_get_one(model):
    search = {"operation": "update_widget", "pageName": "Orders", "sectionTitle": "All orders", "widget": {"searchable": True}}
    result = _edit(model, search)
    assert "model" not in result and "This table already has a search box above its rows." in result["message"]
    without = _edit(model, {**search, "widget": {"searchable": False}})["model"]
    assert "a search box above its rows" in _edit(without, search)["message"]


def test_a_related_record_is_shown_by_a_name_it_inherits():
    """A trainer's free text was shown where the person's name was meant."""
    text = {"type": "str", "isString": True, "isNumeric": False}
    classes = [
        {"id": "p", "name": "Person", "attributes": [{"id": "p-name", "name": "name", **text}]},
        {"id": "t", "name": "Trainer", "inheritsFrom": ["Person"], "attributes": [{"id": "t-bio", "name": "bio", **text}]},
    ]
    column = H._lookup_column({"role": "coach", "targetClassId": "t"}, classes)
    assert (column["lookupField"], column["lookupFieldId"]) == ("name", "p-name")


def test_a_renamed_page_changes_its_heading_and_its_card_too(model):
    """The menu said "Clients" and the page itself still "Customers"."""
    model = _edit(model, {"operation": "append_section", "pageName": "Customers", "position": "top",
                          "section": {"html": "<h1>Customers</h1>"}})["model"]
    home = _page(model, "Home")["frames"][0]["component"]
    home["components"].append({"tagName": "a", "attributes": {"href": "/customers"}, "components": [
        {"type": "metric-card", "attributes": {"metric-title": "Customers", "data-source": "c-cust"}}]})
    result = _edit(model, {"operation": "rename_page", "pageName": "Customers", "newPageName": "Clients"})["model"]
    assert [H._node_text(n) for n in _nodes(result, "Clients") if n.get("tagName") == "h1"] == ["Clients"]
    assert _entries(result, "Orders") == ["Home", "Orders*", "Clients"]
    card = next(n for n in _nodes(result, "Home") if n.get("type") == "metric-card")
    assert card["attributes"]["metric-title"] == "Clients"


def test_the_menu_copied_to_a_page_for_one_record_does_not_list_it(model):
    """A page for one record needs a record to open, so it is in no menu."""
    model = _edit(model, {"operation": "add_page", "newPageName": "Customer", "recordClass": "Customer"})["model"]
    result = _edit(model, {"operation": "recolor_section", "pageName": "Home", "sectionTitle": "nav", "color": "navy"},
                   {"operation": "copy_section", "pageName": "Home", "sectionTitle": "nav"})["model"]
    assert _entries(result, "Customer") == ["Home", "Orders", "Customers"]
    assert _entries(result, "Orders") == ["Home", "Orders*", "Customers"]


def test_a_link_to_a_removed_list_does_not_open_the_page_of_one_record(model):
    """The links to /orders opened /order, a page that needs a record to show."""
    model = _edit(model, {"operation": "add_page", "newPageName": "Order", "recordClass": "Order"})["model"]
    _nodes(model, "Home")[0]["components"].append({"tagName": "a", "attributes": {"href": "/orders"}, "content": "See them all"})
    result = _edit(model, {"operation": "remove_page", "pageName": "Orders"})["model"]
    links = {H._node_text(n): n["attributes"]["href"] for n in _nodes(result, "Home") if H._is_link(n)}
    assert links == {"Home": "/home", "Customers": "/customers", "See orders": "#", "See them all": "#"}


@pytest.mark.parametrize("reference", ["Order", "order", "/order"])
def test_a_page_of_one_record_is_still_found_by_its_own_name(reference):
    page = {"name": "Order", "id": "p", "route": "/sale", "record_class": "Order"}
    assert H._find_page(reference, [page], {}) is page
    assert H._find_page(f"{reference}s", [page], {"Order": page}) is None


@pytest.mark.parametrize("first", [False, True])
def test_a_page_added_beside_a_page_of_one_record_is_not_marked_there(model, first):
    """That page marks its list in the menu. The new entry copied the mark when the list was the last one."""
    model = _edit(model, {"operation": "add_page", "newPageName": "Customer", "recordClass": "Customer"})["model"]
    record, listed = (next(n for n in _nodes(model, page) if n.get("tagName") == "nav") for page in ("Customer", "Customers"))
    record["components"] = copy.deepcopy(listed["components"])
    if first:
        model["pages"].insert(0, model["pages"].pop())
    result = _edit(model, {"operation": "add_page", "newPageName": "Reports", "section": {"html": "<h1>Reports</h1>"}})["model"]
    assert _entries(result, "Customer") == ["Home", "Orders", "Customers*", "Reports"]
    assert _entries(result, "Reports") == ["Home", "Orders", "Customers", "Reports*"]
    assert _entries(result, "Home") == ["Home*", "Orders", "Customers", "Reports"]


# -- charts and metric cards of a class that inherits its fields ------------

STAFF = [
    {"id": "c-person", "name": "Person", "methods": [], "inheritsFrom": [], "associationEnds": [],
     "attributes": [_attr("person", "name"), _attr("person", "salary", "float"), _attr("person", "born", "date")]},
    {"id": "c-emp", "name": "Employee", "methods": [], "inheritsFrom": ["Person"], "associationEnds": [],
     "attributes": [_attr("emp", "active", "bool")]},
]


def _staff(*sections):
    handler = GUINoCodeDiagramHandler(None)
    handler.predict_two_pass_structured = lambda **kw: AuthoredSystemGUISpec(
        projectName="Staff", pages=[{"name": "Home", "sections": list(sections)}])
    return handler.generate_complete_system("staff", class_metadata=STAFF)


def _lines(model, page, title):
    return json.loads(_widget(model, page, "bar-chart", title)["attributes"]["series"])


@pytest.mark.parametrize("fields", [{"labelField": "name", "valueField": "salary"}, {}])
def test_a_new_chart_reads_inherited_fields(fields):
    result = _staff(_bound("bar_chart", "Employee", "Pay", aggregation="avg", **fields),
                    _bound("pie_chart", "Employee", "Share", aggregation="sum", **fields))
    for kind in ("bar-chart", "pie-chart"):
        series = json.loads(_widget(result["model"], "Home", kind)["attributes"]["series"])
        assert [(s["label-field"], s["data-field"]) for s in series] == [("person-name", "person-salary")]


def test_a_new_metric_card_reads_an_inherited_number():
    card = _widget(_staff(_bound("metric_card", "Employee", "Pay", valueField="salary", aggregation="avg"))["model"],
                   "Home", "metric-card")["attributes"]
    assert (card["data-field"], card["aggregation"]) == ("person-salary", "avg")


def test_a_chart_is_changed_to_inherited_fields():
    model = _staff(_bound("bar_chart", "Employee", "Pay", aggregation="count"))["model"]
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "Pay",
                           "widget": {"labelField": "born", "valueField": "salary", "aggregation": "sum", "groupBy": "year"}},
                   classes=STAFF)
    assert "has no" not in result["message"]
    assert [(s["label-field"], s["data-field"], s["group-by"]) for s in _lines(result["model"], "Home", "Pay")] == [
        ("person-born", "person-salary", "year")]


@pytest.mark.parametrize("value, said", [
    ("bonus", "Employee has no **bonus** for the value field of **Pay**."),
    ("name", "**name** of Employee is not a number, so **Pay** cannot calculate with it."),
])
def test_a_value_field_a_new_chart_cannot_show_is_said(value, said):
    assert said in _staff(_bound("bar_chart", "Employee", "Pay", valueField=value, aggregation="sum"))["message"]


# -- a chart of several classes ---------------------------------------------

@pytest.fixture()
def mixed(model):
    """The Revenue chart with a series of Customer beside the one of Order, as the editor allows."""
    chart = _widget(model, "Home", "bar-chart", "Revenue")
    order = json.loads(chart["attributes"]["series"])
    chart["attributes"]["series"] = json.dumps(order + [
        {"name": "Customers", "color": "#111111", "data-source": "c-cust", "label-field": "cust-name",
         "data-field": "cust-email", "filter": "email != ''"}])
    return model


@pytest.mark.parametrize("widget", [
    {"valueField": "number"}, {"labelField": "number"}, {"aggregation": "count"}, {"valueField": "total"},
    {"filter": {"field": "status", "operator": "==", "value": "open"}}, {"clear": ["filter"]},
    {"labelField": "placed", "groupBy": "month"},
])
def test_changing_a_chart_leaves_the_series_of_other_classes_alone(mixed, widget):
    before = _lines(mixed, "Home", "Revenue")[1]
    result = _edit(mixed, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": widget})
    after = _lines(result.get("model", mixed), "Home", "Revenue")
    assert after[1:] == [before]
    if "model" in result:
        assert "**Customers** shows Customer, so I left it as it was." in result["message"]


def test_a_chart_of_two_classes_is_changed_where_the_field_is(mixed):
    result = _edit(mixed, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"labelField": "email"}})
    order, customer = _lines(result["model"], "Home", "Revenue")
    assert (order["label-field"], customer["label-field"]) == ("order-status", "cust-email")
    assert "**Total** shows Order, so I left it as it was." in result["message"]


def test_series_with_filters_of_their_own_stay_apart(model):
    chart = _widget(model, "Home", "bar-chart", "Revenue")
    one = json.loads(chart["attributes"]["series"])[0]
    chart["attributes"]["series"] = json.dumps(
        [{**one, "name": "Open", "filter": "status == 'open'"}, {**one, "name": "Paid", "filter": "status == 'paid'"}])
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"aggregation": "count"}})
    assert [(s["name"], s["filter"]) for s in _lines(result["model"], "Home", "Revenue")] == [
        ("Open", "status == 'open'"), ("Paid", "status == 'paid'")]


def test_a_calculation_set_on_a_series_is_changed_too(model):
    """The editor stores the calculation on the series once a chart has more than one."""
    chart = _widget(model, "Home", "bar-chart", "Revenue")
    chart["attributes"]["series"] = json.dumps([{**json.loads(chart["attributes"]["series"])[0], "aggregation": "avg"}])
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"aggregation": "max"}})
    attrs = _widget(result["model"], "Home", "bar-chart", "Revenue")["attributes"]
    assert (json.loads(attrs["series"])[0].get("aggregation") or attrs["aggregation"]) == "max"


def test_a_chart_that_counts_is_not_named_after_the_number_it_showed(model):
    assert [s["name"] for s in _lines(model, "Home", "Revenue")] == ["Total"]
    result = _edit(model, {"operation": "update_widget", "sectionTitle": "Revenue", "widget": {"aggregation": "count"}})
    assert [(s["name"], "data-field" in s) for s in _lines(result["model"], "Home", "Revenue")] == [("Order", False)]


# -- pages with a long name, and the address of a page ----------------------

LONG = "Orders that are waiting for a payment of the customer"  # longer than the 40 characters a new page gets


@pytest.fixture()
def long_name(model):
    _page(model, "Orders")["name"] = LONG
    return model


@pytest.mark.parametrize("asked", [LONG, LONG.lower(), "orders-that-are waiting for a payment of the customers"])
@pytest.mark.parametrize("operation", [
    {"operation": "append_section", "section": {"html": "<section><h2>New</h2><p>Text</p></section>"}},
    {"operation": "rename_page", "newPageName": "Waiting"},
    {"operation": "remove_page"},
    {"operation": "rename_section", "sectionTitle": "All orders", "newSectionTitle": "Waiting orders"},
    {"operation": "recolor_page", "color": "#112233"},
    {"operation": "set_texts", "texts": [{"current": "Good shop.", "new": "Great shop."}]},
    {"operation": "set_start_page"},
])
def test_a_page_with_a_long_name_is_reached(long_name, operation, asked):
    result = _edit(long_name, {**operation, "pageName": asked})
    names = [p["name"] for p in result["model"]["pages"]]
    assert len(names) == (2 if operation["operation"] == "remove_page" else 3), result["message"]
    if operation["operation"] == "rename_page":
        assert "Waiting" in names and LONG not in names


def test_a_new_page_has_a_short_name_and_is_found_by_the_long_one(model):
    first = _edit(model, {"operation": "add_page", "newPageName": LONG})["model"]
    assert first["pages"][-1]["name"] == LONG[:40]
    again = _edit(first, {"operation": "append_section", "pageName": LONG, "section": {"html": "<section><h2>New</h2></section>"}})
    assert len(again["model"]["pages"]) == 4


def test_no_second_page_of_a_long_name(long_name):
    for operation in ({"operation": "add_page"}, {"operation": "rename_page", "pageName": "Home"}):
        result = _edit(long_name, {**operation, "newPageName": LONG})
        assert "model" not in result and f"There is already a page named **{LONG}**" in result["message"]


def test_a_new_section_finds_a_page_named_almost_like_that(model):
    result = _edit(model, {"operation": "append_section", "pageName": "Order", "section": {"html": "<section><h2>New</h2></section>"}})
    assert [p["name"] for p in result["model"]["pages"]] == ["Home", "Orders", "Customers"]
    assert "**Orders** page" in result["message"]


@pytest.mark.parametrize("stored", ["/bestellungen", None])
def test_renaming_a_page_keeps_its_address(model, stored):
    page = _page(model, "Orders")
    page.pop("route_path", None)
    if stored:
        page["route_path"] = stored
        for node in _nodes(model):
            if (node.get("attributes") or {}).get("href") == "/orders":
                node["attributes"]["href"] = stored
    renamed = _edit(model, {"operation": "rename_page", "pageName": "Orders", "newPageName": "Sales"})["model"]
    address = stored or "/orders"
    assert _page(renamed, "Sales")["route_path"] == address
    links = [n for n in _nodes(renamed) if (n.get("attributes") or {}).get("href") == address]
    assert links and "Orders" not in [H._node_text(n) for n in links]


def test_a_new_page_gets_the_address_besser_gives_its_name(model):
    result = _edit(model, {"operation": "add_page", "newPageName": "Über uns"})
    assert _page(result["model"], "Über uns")["route_path"] == "/über-uns"


def test_a_new_page_does_not_take_the_address_a_renamed_page_kept(model):
    renamed = _edit(model, {"operation": "rename_page", "pageName": "Orders", "newPageName": "Sales"})["model"]
    result = _edit(renamed, {"operation": "add_page", "newPageName": "Orders"})["model"]
    assert [H._route_table(result)[i][1] for i in (1, 3)] == ["/orders", "/orders-2"]


# -- links to an address outside the app ------------------------------------

@pytest.mark.parametrize("request_text, said", [
    ("add a button to https://example.com/plans", True), ("add a button to our plans", False)])
def test_a_link_to_an_outside_address_says_where_to_set_it(model, request_text, said):
    """The user named the address and was asked what the link should do."""
    handler = GUINoCodeDiagramHandler(None)
    handler.predict_structured = lambda *a, **k: GUIModificationBatchSpec(operations=[{
        "operation": "append_section", "pageName": "Home",
        "section": {"html": "<section><h2>More</h2><a class='ds-btn' href='https://example.com/plans'>Our plans</a></section>"}}])
    message = handler.generate_modification(request_text, model, raw_request=request_text, class_metadata=SHOP)["message"]
    assert "**Our plans** does nothing yet" in message
    assert ("select the link and enter it under **Goes to**" in message) is said
    assert ("tell me what should happen" in message) is not said


@pytest.mark.parametrize("name, asked", [
    ("Заказы 2026", "Отчёт 2026"), ("注文 1", "顧客 1"), ("की 1", "का 1"), ("📦 2026", "📊 2026"), ("Größe", "Gre"),
])
@pytest.mark.parametrize("operation", [{"operation": "remove_page"}, {"operation": "rename_page", "newPageName": "Waiting"}])
def test_no_page_is_changed_that_shares_only_a_number_with_the_name(model, operation, name, asked):
    _page(model, "Orders")["name"] = name
    result = _edit(model, {**operation, "pageName": asked})
    assert "model" not in result and f"**{asked}**" in result["message"]


@pytest.mark.parametrize("name, asked", [
    ("Заказы 2026", "заказы-2026"), ("Übersicht", "ÜBERSICHT!"), ("Pedidos de España", "pedidos_de_españa"), ("📦️ Orders", "order"), ("📦 2026", "📦2026"),
    ("İstanbul", "istanbul"),
])
def test_a_page_is_found_by_almost_its_name_in_any_script(model, name, asked):
    _page(model, "Orders")["name"] = name
    result = _edit(model, {"operation": "remove_page", "pageName": asked})
    assert [p["name"] for p in result["model"]["pages"]] == ["Home", "Customers"]


def test_a_link_opens_the_page_it_names_in_any_script():
    pages = [{"name": name, "id": f"p{n}", "route": f"/{n}"} for n, name in enumerate(("Home", "Заказы 2026", "Отчёт 2026"))]
    assert H._find_page("отчёт-2026", pages, {}) is pages[2]
    assert H._page_from_label("Открыть отчёт 2026", pages, {}, pages[0]) is pages[2]


def test_a_filter_takes_no_other_value_in_another_script():
    states = {"name": "state", "type": "State", "enumLiterals": ["OPEN", "Новый"]}
    assert H._filter_value(states, "Закрыт", True) is None
    assert H._filter_value(states, "новый", True) == "Новый"


# ---- What a new menu entry copies from the others ----

def _page_menu(current, *grouped, base=("screen-link",), mark="screen-link-current", group="screen-link-below", saved=True):
    """The menu of the default screens on the page *current*; the pages in *grouped* are set in under another."""
    def entry(name):
        names = [*base, *([group] if name in grouped else []), *([mark] if name == current else [])]
        look = {"classes": [{"name": n} for n in names]} if saved else {"attributes": {"class": " ".join(names)}}
        return {"tagName": "a", "type": "link", "components": [{"type": "textnode", "content": name}],
                "classes": [], **look, "attributes": {"href": f"/{name.lower()}", **look.get("attributes", {})}}
    links = [entry(n) for n in ("Overview", "Branches", "Shelves", "Rows")]
    return {"tagName": "nav", "components": [{"tagName": "div", "classes": ["screen-links"], "components": links}]}


MENU_ROUTES = {f"/{n.lower()}": {"id": n, "name": n, "route": f"/{n.lower()}"}
               for n in ("Overview", "Branches", "Shelves", "Rows", "Report")}


def _menu_classes(nav):
    return {e["components"][0]["content"]: _classes_of(e) for e in nav["components"][0]["components"]}


@pytest.mark.parametrize("current", ["Overview", "Rows"])
@pytest.mark.parametrize("saved", [True, False])
def test_a_new_entry_is_not_set_in_under_the_page_above_it(current, saved):
    nav = _page_menu(current, "Shelves", "Rows", saved=saved)
    H._list_pages(nav, MENU_ROUTES, f"/{current.lower()}", [MENU_ROUTES["/report"]])
    assert _menu_classes(nav)["Report"] == ["screen-link"]


@pytest.mark.parametrize("names", [{}, {"base": ("item",), "mark": "active", "group": "sub"}])
@pytest.mark.parametrize("current, to", [("Overview", "Rows"), ("Rows", "Overview"), ("Shelves", "Rows")])
def test_only_the_mark_of_the_open_page_moves_with_a_menu(names, current, to):
    twin = H._band_copy(_page_menu(current, "Shelves", "Rows", **names), MENU_ROUTES, f"/{current.lower()}", f"/{to.lower()}")
    assert _menu_classes(twin) == _menu_classes(_page_menu(to, "Shelves", "Rows", **names))


def test_a_look_made_of_many_classes_still_moves_whole():
    nav = _page_menu("Overview", base=())
    for entry in nav["components"][0]["components"]:
        entry["classes"] = ["px-2", "text-white", "bg-blue"] if entry["classes"] else ["px-2", "text-gray"]
    twin = _menu_classes(H._band_copy(nav, MENU_ROUTES, "/overview", "/rows"))
    assert twin["Rows"] == ["px-2", "text-white", "bg-blue"] and twin["Overview"] == ["px-2", "text-gray"]


# ---- Passwords are shown only when they are asked for ----

ACCOUNT = [{"id": "c-acc", "name": "Account", "methods": [], "inheritsFrom": [], "associationEnds": [], "attributes": [
    _attr("acc", "username"), _attr("acc", "passwordHash"), _attr("acc", "passcode", "int"), _attr("acc", "bio")]}]


@pytest.mark.parametrize("change, shown", [
    ({"removeColumns": ["bio"]}, ["username", "passcode"]),
    ({"removeColumns": ["bio"], "addColumns": ["passwordHash"]}, ["username", "passcode", "passwordHash"]),
    ({"columns": ["username", "passwordHash"]}, ["username", "passwordHash"]),
])
def test_hiding_a_field_does_not_show_the_password(change, shown):
    node = {"type": "record-details", "attributes": {}}
    H._update_columns(node, change, ACCOUNT[0], ACCOUNT)
    assert [f["field"] for f in json.loads(node["attributes"]["fields"])] == shown


_OWN_HERO = [{"name": "Home", "sections": [{
    "html": "<section class='ds-hero app-hero'><h1 class='app-title'>Hi</h1><p>We care.</p>"
            "<a class='ds-btn' href='/home'>Go</a></section>"}]}]


@pytest.mark.parametrize("css, first", [
    (".app-hero{background:#111827;color:#fff} .app-title{color:#fff}", []),
    (".app-hero{background:#111827} .app-hero h1{color:#fff}", []),
    ("", [{"operation": "recolor_section", "sectionTitle": "Hi", "color": "#111827"}]),
])
def test_the_theme_reaches_a_hero_with_colours_of_its_own(css, first):
    """The hero's own class or an earlier recolouring hid the new colour, and the reply said it was changed."""
    model = _generate(_OWN_HERO, css=css)["model"]
    for operation in first:
        model = _edit(model, operation)["model"]
    for theme, prop in (("#1e3a8a", "background-color"), ("#14532d", "background-color"),
                        ("#fde68a", "color"), ("#fef9c3", "color")):
        key = "heroText" if prop == "color" else "heroBackground"
        model = _edit(model, {"operation": "set_theme", "theme": {key: theme}})["model"]
        hero = next(n for n in _nodes(model) if "ds-hero" in _classes_of(n))
        title, text, button = hero["components"]
        assert hero["style"][prop] == theme
        if prop == "color":
            assert title["style"]["color"] == text["style"]["color"] == theme
            assert "color" not in (button.get("style") or {})


def test_a_hero_colour_for_an_app_without_a_hero_is_not_reported_as_done():
    model = _generate(PAGES[1:])["model"]
    reply = _edit(model, {"operation": "set_theme", "theme": {"heroBackground": "#14532d"}})
    assert "model" not in reply and "No page has a banner" in reply["message"]
