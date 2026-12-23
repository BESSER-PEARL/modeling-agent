"""What the model designed reaches the editor: its stylesheet, its drawings, its classes; and what does not is said.

Live findings: one data image in the stylesheet threw the whole design away,
every element with an id lost its classes in the editor, FAQs and gradients
were flattened, and dropped columns were a line in the server log.
"""

import json

import pytest

from diagram_handlers.types.gui_html_converter import components_to_html, html_to_components
from diagram_handlers.types.gui_nocode_diagram_handler import _classes_of, _parse_llm_css

from tests.test_gui_edit_in_place import _bound, _generate, _menu, _nodes, _page, _widget


def _selectors(css):
    return [r["selectorsAdd"] for r in _parse_llm_css(css)]


# -- stylesheet ------------------------------------------------------------------

@pytest.mark.parametrize("unsafe", [
    "background: url(https://x.example/a.png)", "background: url('//x.example/a')", "width: expression(alert(1))",
    "background: url(javascript:alert(1))", "content: '</style><script>'", "background: u\\72l(https://x.example)",
    "background-image: image-set('https://x.example/a.png' 1x)",
])
def test_one_unsafe_declaration_costs_only_itself(unsafe):
    rules = _parse_llm_css(f".a {{ color: red; {unsafe}; margin: 0 }} .b {{ color: blue }}")
    assert [r["style"] for r in rules] == [{"color": "red", "margin": "0"}, {"color": "blue"}]


def test_an_import_does_not_take_the_next_rule_with_it():
    css = "@charset 'utf-8'; @import url('https://x.example/a.css'); .a { color: red }"
    assert _selectors(css) == [".a"]


def test_a_data_image_with_braces_and_semicolons_stays_whole():
    image = "url(\"data:image/svg+xml;utf8,<svg xmlns='x'><style>a{b:c;}</style2>\")"
    rules = _parse_llm_css(f".a {{ background-image: {image}; color: red }} .b {{ color: blue }}".replace("</style2>", ""))
    assert rules[0]["style"] == {"background-image": image.replace("</style2>", ""), "color": "red"}
    assert rules[1]["style"] == {"color": "blue"}


def test_an_animation_is_kept_as_one():
    rules = _parse_llm_css("@keyframes up { from { opacity: 0 } 50%, 60% { opacity: .5 } to { opacity: 1 } bad { x: y } } "
                           "from { color: red } .a { animation: up 1s }")
    assert [(r["selectorsAdd"], r.get("atRuleType"), r.get("mediaText")) for r in rules] == [
        ("from", "keyframes", "up"), ("50%, 60%", "keyframes", "up"), ("to", "keyframes", "up"),
        ("from", None, None), (".a", None, None),
    ]


def test_an_animation_is_never_cut_in_half():
    rules = _parse_llm_css("".join(f".a{i} {{ color: red }}" for i in range(159))
                           + "@keyframes up { from { opacity: 0 } to { opacity: 1 } } .late { color: red }")
    assert [r["selectorsAdd"] for r in rules][-2:] == ["from", "to"]


def test_variables_and_the_reset_are_kept():
    rules = _parse_llm_css(":root { --app-1: #fff } *, *::before { margin: 0 } :hover { color: red }")
    assert [(r["selectorsAdd"], r["style"]) for r in rules] == [
        (":root", {"--app-1": "#fff"}), ("*, *::before", {"margin": "0"})]


def test_theme_values_in_the_authored_sheet_go_to_the_theme():
    model = _generate([{"name": "Home", "sections": [{"html": "<section class='a'><h2>Hi</h2></section>"}]}],
                      css=":root { --ds-primary: #7c2d12; --app-x: 1px }")["model"]
    roots = [r["style"] for r in model["styles"] if r.get("selectorsAdd") == ":root"]
    assert roots[0]["--ds-primary"] == "#7c2d12" and roots[1] == {"--app-x": "1px"}


# -- markup ------------------------------------------------------------------------

def test_a_faq_and_a_definition_list_keep_their_structure():
    html = ("<section><h2>FAQ</h2><details><summary>When?</summary><p>Daily.</p></details>"
            "<dl><dt>Mon</dt><dd>9-17</dd></dl><cite>Ana</cite></section>")
    assert components_to_html(html_to_components(html)[0], []) == html


def test_a_drawing_keeps_its_gradient_and_its_own_ids():
    svg = ("<svg viewBox='0 0 9 9'><defs><linearGradient id='g' gradientUnits='userSpaceOnUse'><stop offset='0' "
           "stop-color='{}'/></linearGradient></defs><ellipse cx='4' cy='4' rx='3' ry='2' fill='url(#g)'/></svg>")
    one, two = html_to_components(svg.format("red") + svg.format("blue"))
    ids = []
    for node in (one, two):
        gradient, ellipse = node["components"][0]["components"][0], node["components"][1]
        assert gradient["tagName"] == "linearGradient" and gradient["attributes"]["gradientUnits"] == "userSpaceOnUse"
        assert gradient["components"][0]["tagName"] == "stop" and ellipse["tagName"] == "ellipse"
        assert ellipse["attributes"]["fill"] == f"url(#{gradient['attributes']['id']})"
        ids.append(gradient["attributes"]["id"])
    assert ids[0] != ids[1]
    assert html_to_components(components_to_html(one, [])) == [one]  # an edit does not rename them again


@pytest.mark.parametrize("html", ["<svg><use href='#a'/><image href='#a'/><animate/><set/></svg>", "<title>x</title>"])
def test_drawing_tags_that_load_or_run_stay_out(html):
    assert not {"use", "image", "animate", "set", "title"} & {n.get("tagName") for n in html_to_components(html)}
    assert "components" not in html_to_components(html)[0]


def test_a_space_between_neighbours_on_a_line_is_kept():
    quote, = html_to_components("<div><button>A</button>\n <button>B</button> <p>x</p> </div>")
    assert [n.get("tagName") or n["content"] for n in quote["components"]] == ["button", " ", "button", "p"]
    items, = html_to_components("<ul> <li>a</li> <li>b</li> </ul>")
    assert [n["tagName"] for n in items["components"]] == ["li", "li"]


# -- what the editor gets ----------------------------------------------------------------

def test_classes_are_written_where_the_editor_reads_them():
    model = _generate([{"name": "Home", "sections": [
        {"html": "<section class='ds-section waitlist' id='waitlist'><h2>Join</h2></section>"}]}])["model"]
    assert not [n for n in _nodes(model) if "class" in (n.get("attributes") or {})]
    section = next(n for n in _nodes(model) if (n.get("attributes") or {}).get("id") == "waitlist")
    assert section["classes"] == ["ds-section", "waitlist"]


def test_the_menu_bar_takes_its_look_from_the_stylesheet():
    model = _generate([{"name": n, "sections": [{"html": "<section><h2>x</h2></section>"}]} for n in ("Home", "Menu")],
                      css=".assistant-nav-header { background: #1c1917 }")["model"]
    nav = next(n for n in _nodes(model, "Home") if n.get("tagName") == "nav")
    assert "style" not in nav and not [n for n in nav["components"] if "style" in n]
    selectors = [r.get("selectorsAdd") or r["selectors"][0]["name"] for r in model["styles"]]
    assert selectors.index("assistant-nav-header") < selectors.index(".assistant-nav-header")


def test_four_figures_make_two_rows_of_two():
    model = _generate([{"name": "Home", "sections": [
        _bound("metric_card", "Order", f"Figure {i}", aggregation="count") for i in range(4)]}])["model"]
    assert [n for n in _nodes(model) if _classes_of(n) == ["ds-grid-2"]]


@pytest.mark.parametrize("kind", ["table", "metric_card", "form"])
def test_a_widget_with_a_card_of_its_own_gets_no_second_one(kind):
    model = _generate([{"name": "Home", "sections": [
        {"bind": {"kind": kind, "className": "Order", "title": "Orders"},
         "html": f"<section class='ds-section'><h2>Orders</h2><div class='ds-card'><!--WIDGET:{kind}--></div></section>"},
        _bound(kind, "Customer", "Customers")]}])["model"]
    assert not [n for n in _nodes(model) if "ds-card" in _classes_of(n)]


@pytest.mark.parametrize("beside, framed", [
    ("<h3>Orders</h3>", False), ("<p><button data-method='ship'>Ship it</button></p>", False),
    ("<p>Every order of this year.</p>", True),
])
def test_a_heading_or_buttons_beside_a_table_need_no_second_card(beside, framed):
    model = _generate([{"name": "Home", "sections": [{
        **_bound("table", "Order", "Orders"),
        "html": f"<section><h2>Sales</h2><div class='ds-card'>{beside}<!--WIDGET:table--></div></section>"}]}])["model"]
    assert bool([n for n in _nodes(model) if "ds-card" in _classes_of(n)]) is framed


def test_a_form_shows_its_title_once():
    model = _generate([{"name": "Home", "sections": [_bound("form", "Order", "New order"), {
        "bind": {"kind": "form", "className": "Customer", "title": "New customer"},
        "html": "<section class='ds-section'><h2>Join us</h2><!--WIDGET:form--></section>"}]}])["model"]
    headings = [n.get("content") for n in _nodes(model) if n.get("tagName") in ("h1", "h2", "h3")]
    assert headings == ["New order", "Join us"]


def test_a_read_only_table_gets_no_method_buttons():
    pages = [{"name": "Home", "sections": [_bound("table", "Order", "Latest", editable=False),
                                           _bound("table", "Order", "Manage", editable=True)]}]
    model = _generate(pages)["model"]
    ship, = [n for n in _nodes(model) if n.get("method") == "m-ship"]
    assert ship["instance-source"] == _widget(model, "Home", "table", "Manage")["attributes"]["id"]
    del pages[0]["sections"][1]
    assert not [n for n in _nodes(_generate(pages)["model"]) if n.get("method")]


# -- wiring --------------------------------------------------------------------------------

def test_a_button_says_what_it_does_whatever_its_label():
    model = _generate([{"name": "Orders", "sections": [_bound("table", "Order", "Orders", editable=True), {
        "html": "<section><h2>x</h2><button data-action='create' data-class='Order'>Get started</button>"
                "<button data-action='delete' data-class='Order'>Cancel it</button></section>"}]}])["model"]
    kinds = {n["button-label"]: n["action-type"] for n in _nodes(model) if n.get("type") == "action-button" and "method" not in n}
    assert kinds == {"Get started": "create", "Cancel it": "delete"}


def test_a_control_that_does_nothing_is_named():
    result = _generate([{"name": "Home", "sections": [{
        "html": "<section><h2>x</h2><button>Sparkle</button><a href='/nowhere'>Read on</a><a href='#faq'>FAQ</a>"
                "<form><input name='q'><button>Send</button></form></section>"}]}])
    assert "**Sparkle**, **Read on** do nothing yet" in result["message"]
    assert "FAQ" not in result["message"] and "Send" not in result["message"]


def test_a_button_of_a_one_page_site_jumps_to_its_section():
    result = _generate([{"name": "Home", "sections": [
        {"html": "<section><h1>x</h1><button data-page='waitlist'>Choose Ridge</button></section>"},
        {"html": "<section id='waitlist'><h2>Waitlist</h2></section>"}]}])
    jump = next(n for n in _nodes(result["model"]) if n.get("content") == "Choose Ridge")
    assert jump["tagName"] == "a" and jump["attributes"]["href"] == "#waitlist"
    assert "do nothing" not in result["message"]


# -- the new parts ------------------------------------------------------------------------------

def test_a_catalogue_opens_a_page_for_one_record():
    result = _generate([
        {"name": "Customers", "sections": [
            _bound("card_list", "Customer", "People", titleField="name", imageField="photo", rowPage="Customer"),
            _bound("table", "Customer", "All", sortField="name", sortDirection="desc", searchable=False, rowsPerPage=20,
                   columns=["name", "email"], columnSettings=[{"column": "email", "label": "Mail", "format": "link"}])]},
        {"name": "Customer", "recordClass": "Customer", "sections": [
            _bound("record_details", "Customer", "Details", columns=["name", "email"]),
            _bound("form", "Customer", "Change", formMode="edit", successPage="Customers", successMessage="Saved."),
            # The only relation between the two, named by the role at the wrong end.
            _bound("table", "Order", "Orders", relationship="customer")]},
        {"name": "About", "sections": [{"html": "<section><h2>About</h2></section>"}]},
    ])
    model = result["model"]
    page = _page(model, "Customer")
    cards = next(n for n in _nodes(model, "Customers") if n.get("type") == "card-list")
    assert page["record_class"] == "c-cust" and page["route_path"] == "/customer"
    assert cards["attributes"] == {"data-source": "c-cust", "layout": "cards", "title-field": "cust-name",
                                   "image-field": "cust-photo", "row-screen": f"page:{page['id']}"}
    table = _widget(model, "Customers", "table")["attributes"]
    assert (table["sort-field"], table["sort-direction"], table["searchable"], int(table["rows-per-page"])) == (
        "cust-name", "desc", "false", 20)
    mail = json.loads(table["columns"])[1]
    assert (mail["label"], mail["format"], mail["fieldId"]) == ("Mail", "link", "cust-email")
    details = next(n for n in _nodes(model, "Customer") if n.get("type") == "record-details")["attributes"]
    assert [f["fieldId"] for f in json.loads(details["fields"])] == ["cust-name", "cust-email"]
    form = next(n for n in _nodes(model, "Customer") if n.get("tagName") == "form")["attributes"]
    home = _page(model, "Customers")["id"]
    assert (form["data-mode"], form["data-success-screen"], form["data-success-message"]) == ("edit", f"page:{home}", "Saved.")
    assert _widget(model, "Customer", "table")["attributes"]["context-end"] == "orders"
    assert "several ways" not in result["message"]
    assert _menu(model, "About") == ["/customers", "/about"]
    assert not [n for n in _nodes(model) if any(k.startswith("data-new-") for k in n.get("attributes") or {})]


def test_what_the_class_diagram_does_not_have_is_in_the_reply():
    message = _generate([{"name": "Home", "sections": [
        _bound("table", "Order", "Orders", columns=["number", "weight"]),
        _bound("bar_chart", "Invoice", "Invoices", labelField="x")]}])["message"]
    assert "Order has no **weight**, left out of **Orders**." in message
    assert "There is no **Invoice** class" in message


def test_a_design_that_got_everything_has_no_notes():
    message = _generate([{"name": "Home", "sections": [_bound("table", "Order", "Orders", columns=["number", "customer"])]}])["message"]
    assert message == "I built **1** screen(s) for your app: **Home**. Want me to add more screens or change the layout?"
