"""copy_section and the nav/footer a new page inherits (BESSER #856).

"Clone the menu on all the pages" had no operation: append_section made the
LLM write a new section, which landed at the end of the page and was no longer
a navigation bar. And a page the agent added only inherited the auto-injected
``assistant-nav-header``, never an authored ``ds-nav`` or the footer.
"""

import copy

import pytest

from diagram_handlers.types.gui_nocode_diagram_handler import (
    GUINoCodeDiagramHandler,
    _band_kind,
    _ensure_page_wrapper,
    _iter_section_components,
    _parse_llm_css,
    _section_label,
    _walk_nodes,
)
from prompts import gui as gui_prompts
from schemas.gui_diagram import GUIModificationSpec

ACTIVE = {"color": "#0f766e", "font-weight": "700"}
IDLE = {"color": "#64748b"}
PAGES = ["Home", "About", "Contact"]


def _link(name, active=False, link_id=None):
    attrs = {"href": f"/{name.lower()}"}
    if link_id:
        attrs["id"] = link_id
    return {
        "type": "link", "attributes": attrs, "style": dict(ACTIVE if active else IDLE),
        "components": [{"type": "textnode", "content": name}],
    }


def _nav(active, brand="Acme", ids=False):
    return {
        "tagName": "nav", "attributes": {"class": "ds-nav", **({"id": "inav"} if ids else {})},
        "components": [
            {"tagName": "span", "content": brand},
            {"tagName": "ul", "components": [
                {"tagName": "li", "components": [_link(n, n == active, f"i{n.lower()}" if ids else None)]}
                for n in PAGES
            ]},
        ],
    }


def _section(title):
    return {
        "tagName": "section", "attributes": {"class": "ds-section"},
        "components": [{"tagName": "h2", "content": title}, {"tagName": "p", "content": "copy"}],
    }


def _footer(text="(c) Acme"):
    return {"tagName": "footer", "attributes": {"class": "ds-footer"},
            "components": [{"tagName": "p", "content": text}]}


def _main(*sections):
    return {"tagName": "main", "attributes": {"class": "assistant-main"}, "components": list(sections)}


def _page(name, *components):
    return {
        "id": f"page-{name.lower()}", "name": name, "route_path": f"/{name.lower()}",
        "frames": [{"component": {"type": "wrapper", "components": list(components)}}],
    }


@pytest.fixture
def handler():
    return GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)


@pytest.fixture
def model():
    """Home has the menu and the footer; About has neither; Contact has an old menu."""
    return {
        "pages": [
            _page("Home", _nav("Home"), _main(_section("Welcome"), _section("Pricing")), _footer()),
            _page("About", _main(_section("About us"))),
            _page("Contact", _nav("Contact", brand="Old brand"), _main(_section("Write to us")), _footer("old")),
        ],
        "styles": [], "assets": [], "symbols": [], "version": "0.21.13",
    }


def _top(model, name):
    page = next(p for p in model["pages"] if p["name"] == name)
    return _ensure_page_wrapper(page)["components"]


def _labels(model, name):
    page = next(p for p in model["pages"] if p["name"] == name)
    return [_section_label(c) for _p, _i, c in _iter_section_components(_ensure_page_wrapper(page))]


def _navs_of(model, name):
    return [n for c in _top(model, name) for n in _walk_nodes(c) if n.get("tagName") == "nav"]


def _styles_by_href(nav):
    return {n["attributes"]["href"]: n["style"] for n in _walk_nodes(nav) if n.get("type") == "link"}


def _apply(handler, model, **spec):
    names = [p["name"] for p in model["pages"]]
    return handler._apply_modification_spec(model, {"operation": "copy_section", **spec}, names, None)


def _batch(*operations):
    class _Parsed:
        def model_dump(self):
            return {"operations": list(operations)}

    return lambda *a, **k: _Parsed()


# -- copy the menu ------------------------------------------------------------

def test_nav_is_copied_to_every_other_page_at_the_top(handler, model):
    home_before = copy.deepcopy(_top(model, "Home"))
    model, message = _apply(handler, model, pageName="Home", sectionTitle="nav")
    for name in ("About", "Contact"):
        top = _top(model, name)
        assert top[0]["tagName"] == "nav" and _band_kind(top[0]) == "nav"
        assert len(_navs_of(model, name)) == 1
        assert top[0]["components"][0]["content"] == "Acme"
    assert _top(model, "Home") == home_before
    assert "**About**" in message and "**Contact**" in message


def test_copied_nav_keeps_its_links_and_highlights_its_own_page(handler, model):
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav")
    styles = _styles_by_href(_top(model, "About")[0])
    assert list(styles) == ["/home", "/about", "/contact"]
    assert styles == {"/home": IDLE, "/about": ACTIVE, "/contact": IDLE}


def test_nav_is_copied_to_the_named_pages_only(handler, model):
    contact_before = copy.deepcopy(_top(model, "Contact"))
    model, message = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["about"])
    assert _top(model, "About")[0]["tagName"] == "nav"
    assert _top(model, "Contact") == contact_before
    assert "**Contact**" not in message


def test_copying_again_changes_nothing(handler, model):
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav")
    once = copy.deepcopy(model)
    model, message = _apply(handler, model, pageName="Home", sectionTitle="nav")
    assert model == once
    assert "unchanged" in message.lower()


def test_the_page_that_has_the_menu_is_found_when_another_is_named(handler, model):
    model, message = _apply(handler, model, pageName="About", sectionTitle="nav", targetPages=["About"])
    assert _top(model, "About")[0]["components"][0]["content"] == "Acme"
    assert "from **Home**" in message


def test_footer_is_copied_to_the_bottom(handler, model):
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="footer")
    for name in ("About", "Contact"):
        top = _top(model, name)
        assert _band_kind(top[-1]) == "footer"
        assert sum(_band_kind(c) == "footer" for c in top) == 1
        assert top[-1]["components"][0]["content"] == "(c) Acme"


def test_a_section_is_copied_by_its_heading_without_doubling(handler, model):
    for _ in range(2):
        model, _message = _apply(handler, model, pageName="Home", sectionTitle="Pricing", targetPages=["Contact"])
    # In <main>, above the footer.
    assert _labels(model, "Contact") == ["ds nav", "Write to us", "Pricing", "ds footer"]
    assert _labels(model, "About") == ["About us"]


def test_unknown_section_copies_nothing(handler, model):
    before = copy.deepcopy(model)
    model, message = _apply(handler, model, pageName="Home", sectionTitle="FAQ")
    assert model == before
    assert "unchanged" in message.lower()


def test_copy_gets_new_ids_and_their_style_rules(handler, model):
    """The editor keeps one component per id: a copy that kept its ids lost
    the ``#id`` styles of the original."""
    model["pages"][0]["frames"][0]["component"]["components"][0] = _nav("Home", ids=True)
    model["styles"] = [
        {"selectors": ["#inav"], "style": {"background": "teal"}},
        {"selectors": ["#ihome"], "style": {"color": "white"}},
        {"selectors": [], "selectorsAdd": ".ds-nav a", "style": {"padding": "8px"}},
    ]
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav")
    ids = [
        n["attributes"]["id"] for p in model["pages"]
        for n in _walk_nodes(_ensure_page_wrapper(p)) if "id" in (n.get("attributes") or {})
    ]
    assert len(ids) == 12 and len(set(ids)) == 12
    about_nav = _top(model, "About")[0]
    rule = {"selectors": [f"#{about_nav['attributes']['id']}"], "style": {"background": "teal"}}
    assert rule in model["styles"]
    once = copy.deepcopy(model)
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav")
    assert model == once


def test_copy_through_the_batch_keeps_nav_links_resolving(handler, model):
    handler.predict_structured = _batch({"operation": "copy_section", "pageName": "Home", "sectionTitle": "nav"})
    result = handler.generate_modification(
        "add the menu to all pages", model, raw_request="add the menu to all pages", class_metadata=None,
    )
    for name in PAGES:
        nav = _top(result["model"], name)[0]
        assert list(_styles_by_href(nav)) == ["/home", "/about", "/contact"]
    assert "navigation bar" in result["message"]


# -- a new page ---------------------------------------------------------------

def test_added_page_carries_the_authored_nav_and_footer(handler, model):
    handler.predict_structured = _batch(
        {"operation": "add_page", "pageName": "Reports", "newPageName": "Reports",
         "section": {"html": "<section class='ds-section'><h2 class='ds-heading'>Reports</h2></section>"}},
    )
    result = handler.generate_modification(
        "add a reports page", model, raw_request="add a reports page", class_metadata=None,
    )
    top = _top(result["model"], "Reports")
    assert [_band_kind(c) for c in top] == ["nav", None, "footer"]
    assert top[0]["components"][0]["content"] == "Acme"
    styles = _styles_by_href(top[0])
    assert list(styles) == ["/home", "/about", "/contact", "/reports"]
    assert styles["/reports"] == ACTIVE and styles["/home"] == IDLE


# -- the LLM can target it ----------------------------------------------------

def test_outline_lists_the_nav_and_footer(handler, model):
    assert handler._page_outline(model).splitlines() == [
        "- Home: nav | Welcome | Pricing | footer",
        "- About: About us",
        "- Contact: nav | Write to us | footer",
    ]


def test_schema_and_prompt_offer_copy_section():
    spec = GUIModificationSpec(
        operation="copy_section", pageName="Home", sectionTitle="nav", targetPages=["About"],
    )
    assert spec.targetPages == ["About"]
    prompt = gui_prompts.modification_prompt(None, "")
    assert "copy_section" in prompt and '"sectionTitle": "nav"' in prompt


# -- an authored nav ----------------------------------------------------------

def test_appended_nav_goes_to_the_top_of_the_page(handler, model):
    """A nav the LLM authored with append_section landed under the content,
    just above the footer."""
    model["pages"][1]["frames"][0]["component"]["components"].append(_footer())
    spec = {"operation": "append_section", "pageName": "About", "section": {
        "html": "<nav class='ds-nav'><a href='/home'>Home</a><a href='/about'>About</a></nav>"}}
    model, _ = handler._apply_modification_spec(model, spec, PAGES, None)
    assert [_band_kind(c) or c["tagName"] for c in _top(model, "About")] == ["nav", "main", "footer"]


# -- one page per name --------------------------------------------------------

def _names(model):
    return [p["name"] for p in model["pages"]]


def test_adding_a_page_that_exists_makes_no_second_page(handler, model):
    """A second 'About' page was added: later edits reached only the first."""
    before = copy.deepcopy(model)
    spec = {"operation": "add_page", "pageName": "About", "newPageName": "about"}
    model, message = handler._apply_modification_spec(model, spec, PAGES, None)
    assert model == before
    assert "already" in message and "unchanged" in message.lower()


def test_adding_a_page_that_exists_keeps_its_new_section(handler, model):
    spec = {"operation": "add_page", "pageName": "About", "newPageName": "About", "section": {
        "html": "<section class='ds-section'><h2 class='ds-heading'>Team</h2></section>"}}
    model, message = handler._apply_modification_spec(model, spec, PAGES, None)
    assert _names(model) == PAGES
    assert _labels(model, "About") == ["About us", "Team"]
    assert "Added a new page" not in message


def test_renaming_a_page_to_a_taken_name_changes_nothing(handler, model):
    before = copy.deepcopy(model)
    spec = {"operation": "rename_page", "pageName": "About", "newPageName": "Home"}
    model, message = handler._apply_modification_spec(model, spec, PAGES, None)
    assert model == before
    assert "unchanged" in message.lower()


def test_renaming_a_page_can_change_its_case(handler, model):
    spec = {"operation": "rename_page", "pageName": "About", "newPageName": "ABOUT"}
    model, _ = handler._apply_modification_spec(model, spec, PAGES, None)
    assert _names(model) == ["Home", "ABOUT", "Contact"]


# -- a page added in the same batch -------------------------------------------

def test_nav_copied_to_a_page_of_the_same_batch_highlights_that_page(handler, model):
    """The copy kept the source page highlighted: the new page had no entry
    in the nav for the active look to move to."""
    handler.predict_structured = _batch(
        {"operation": "add_page", "pageName": "Reports", "newPageName": "Reports"},
        {"operation": "copy_section", "pageName": "Home", "sectionTitle": "nav", "targetPages": ["Reports"]},
    )
    result = handler.generate_modification(
        "add a reports page with the menu", model, raw_request="add a reports page with the menu",
        class_metadata=None,
    )
    reports = _styles_by_href(_top(result["model"], "Reports")[0])
    assert reports == {"/home": IDLE, "/about": IDLE, "/contact": IDLE, "/reports": ACTIVE}
    home = _styles_by_href(_top(result["model"], "Home")[0])
    assert home == {"/home": ACTIVE, "/about": IDLE, "/contact": IDLE, "/reports": IDLE}
    assert len(_navs_of(result["model"], "Reports")) == 1


# -- the page's menu is its top-level nav ---------------------------------------

def _breadcrumb():
    return {"tagName": "nav", "attributes": {"class": "breadcrumbs"}, "components": [
        _link("Home"), {"tagName": "span", "content": "Welcome"}]}


def test_an_appended_breadcrumb_stays_below_the_menu(handler, model):
    """A breadcrumb went above the menu, and from then on copy_section 'nav'
    copied the breadcrumb instead of the menu."""
    spec = {"operation": "append_section", "pageName": "Home", "section": {
        "html": "<nav class='breadcrumbs'><a href='/home'>Home</a> / <span>Welcome</span></nav>"}}
    model, _ = handler._apply_modification_spec(model, spec, PAGES, None)
    assert "ds-nav" in _top(model, "Home")[0]["attributes"]["class"]
    assert handler._page_outline(model).splitlines()[0] == "- Home: nav | Welcome | Pricing | breadcrumbs | footer"
    model, message = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["Contact"])
    contact = _navs_of(model, "Contact")
    assert len(contact) == 1 and contact[0]["components"][0]["content"] == "Acme"
    assert "navigation bar" in message


def test_a_nav_inside_main_is_not_the_menu(handler, model):
    """The target's breadcrumb inside <main> was taken for its menu: copied,
    or overwritten by the menu."""
    model["pages"][1]["frames"][0]["component"]["components"] = [_main(_breadcrumb(), _section("About us"))]
    model, message = _apply(handler, model, pageName="About", sectionTitle="nav", targetPages=["About"])
    assert "from **Home**" in message
    top = _top(model, "About")
    assert top[0]["components"][0]["content"] == "Acme"
    assert top[1]["components"][0]["attributes"]["class"] == "breadcrumbs"


def _hero_with_menu():
    return {"tagName": "header", "attributes": {"class": "ds-hero"}, "components": [
        _nav("Home"), {"tagName": "h1", "content": "Welcome to Acme"}, {"tagName": "p", "content": "pitch"}]}


def test_a_hero_header_around_the_menu_is_not_copied_whole(handler, model):
    """A hero <header> holding the menu was listed as 'nav', hiding its
    heading, and copy_section 'nav' put the whole hero on the other pages."""
    model["pages"][0]["frames"][0]["component"]["components"][0] = _hero_with_menu()
    assert handler._page_outline(model).splitlines()[0] == "- Home: Welcome to Acme | Welcome | Pricing | footer"
    model, message = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["Contact"])
    assert "from **Home**" in message
    top = _top(model, "Contact")
    assert top[0]["tagName"] == "nav" and top[0]["components"][0]["content"] == "Acme"
    assert "Welcome to Acme" not in _labels(model, "Contact")
    assert _styles_by_href(top[0]) == {"/home": IDLE, "/about": IDLE, "/contact": ACTIVE}


def test_a_new_page_gets_the_menu_of_a_hero_header_not_the_hero(handler, model):
    model["pages"][0]["frames"][0]["component"]["components"][0] = _hero_with_menu()
    handler.predict_structured = _batch({"operation": "add_page", "pageName": "Reports", "newPageName": "Reports"})
    result = handler.generate_modification(
        "add a reports page", model, raw_request="add a reports page", class_metadata=None,
    )
    top = _top(result["model"], "Reports")
    assert top[0]["tagName"] == "nav" and top[0]["components"][0]["content"] == "Acme"
    assert "Welcome to Acme" not in _labels(result["model"], "Reports")


# -- #id rules in every form ----------------------------------------------------

def _nav_ids(model, name):
    return _top(model, name)[0]["attributes"]["id"]


@pytest.mark.parametrize("rule", [
    _parse_llm_css("#inav { background: teal }")[0],  # the agent's own stylesheet
    {"selectors": [{"name": "inav", "type": 2}], "style": {"background": "teal"}},  # a selector object
], ids=["selectorsAdd", "selector-object"])
def test_id_rules_of_every_form_are_copied(handler, model, rule):
    """Only ``selectors: ["#id"]`` was cloned: a copy styled by an
    ``selectorsAdd`` or editor-saved id rule lost its style."""
    model["pages"][0]["frames"][0]["component"]["components"][0] = _nav("Home", ids=True)
    model["styles"] = [rule]
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["About"])
    new_id = _nav_ids(model, "About")
    assert new_id != "inav"
    clone = copy.deepcopy(rule)
    if clone["selectors"]:
        clone["selectors"][0]["name"] = new_id
    else:
        clone["selectorsAdd"] = f"#{new_id}"
    assert model["styles"] == [rule, clone]
    once = copy.deepcopy(model)
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["About"])
    assert model == once


def test_a_replaced_nav_keeps_the_id_rule_another_page_uses(handler, model):
    """Home and Contact shared the id 'inav' (an older copy): replacing
    Contact's nav dropped the '#inav' rule that still styles Home's."""
    model["pages"][0]["frames"][0]["component"]["components"][0] = _nav("Home", ids=True)
    model["pages"][2]["frames"][0]["component"]["components"][0] = {
        **_nav("Contact", brand="Old brand"), "attributes": {"class": "ds-nav", "id": "inav"}}
    rule = {"selectors": ["#inav"], "style": {"background": "teal"}}
    model["styles"] = [rule]
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["Contact"])
    assert _nav_ids(model, "Home") == "inav"
    assert rule in model["styles"]
    assert {"selectors": [f"#{_nav_ids(model, 'Contact')}"], "style": {"background": "teal"}} in model["styles"]


# -- what the reply says, and no doubles --------------------------------------

def test_a_replaced_section_is_reported_as_replaced(handler, model):
    """Contact's own 'Pricing' section (with its form) was swapped out, and the
    reply said only 'Copied'."""
    pricing = _section("Pricing")
    pricing["components"].append({"tagName": "form", "components": []})
    model["pages"][2]["frames"][0]["component"]["components"][1]["components"].append(pricing)
    model, message = _apply(handler, model, pageName="Home", sectionTitle="Pricing")
    assert "**About**" in message
    assert "replaced" in message and "**Contact**" in message.split("replaced", 1)[1]
    assert "replaced" not in _apply(handler, model, pageName="Home", sectionTitle="Pricing",
                                    targetPages=["About", "Contact"])[1]


def test_a_section_without_a_heading_is_not_doubled(handler, model):
    table = {"tagName": "section", "attributes": {"class": "ds-section ds-table"},
             "components": [{"tagName": "table", "components": []}]}
    model["pages"][0]["frames"][0]["component"]["components"][1]["components"].append(table)
    for _ in range(2):
        model, message = _apply(handler, model, pageName="Home", sectionTitle="ds table", targetPages=["About"])
    assert _labels(model, "About") == ["About us", "ds section ds table"]
    assert "unchanged" in message.lower()


def test_nav_copied_to_a_page_it_does_not_list_highlights_that_page(handler, model):
    """An existing 'Blog' page the menu does not list kept Home highlighted."""
    model["pages"].append(_page("Blog", _main(_section("Posts"))))
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["Blog"])
    blog = _styles_by_href(_top(model, "Blog")[0])
    assert blog == {"/home": IDLE, "/about": IDLE, "/contact": IDLE, "/blog": ACTIVE}
    once = copy.deepcopy(model)
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="nav", targetPages=["Blog"])
    assert model == once


def test_a_copied_hero_keeps_its_place_above_the_content(handler, model):
    """A hero copied to Contact landed under <main>, just above the footer."""
    hero = {"tagName": "section", "attributes": {"class": "ds-hero"},
            "components": [{"tagName": "h1", "content": "Big hero"}]}
    model["pages"][0]["frames"][0]["component"]["components"].insert(1, hero)
    model, _ = _apply(handler, model, pageName="Home", sectionTitle="Big hero", targetPages=["Contact"])
    assert [_band_kind(c) or _section_label(c) for c in _top(model, "Contact")] == [
        "nav", "Big hero", "Write to us", "footer"]


def test_an_unknown_target_page_is_named_in_the_reply(handler, model):
    before = copy.deepcopy(model)
    model, message = _apply(handler, model, pageName="Home", sectionTitle="Pricing", targetPages=["Ghost"])
    assert model == before
    assert "**Ghost**" in message and "unchanged" in message.lower()
    model, message = _apply(handler, model, pageName="Home", sectionTitle="Pricing", targetPages=["About", "Ghost"])
    assert _labels(model, "About") == ["About us", "Pricing"]
    assert "**About**" in message and "no page named **Ghost**" in message
