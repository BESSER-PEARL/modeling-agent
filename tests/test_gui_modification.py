"""Tests for GUI (GUINoCodeDiagram) modification operations.

Covers the bug where modifying an existing GUI always failed with
"I couldn't process that GUI modification". The root cause was a typeless
``Any`` field in ``GUISampleDataPoint`` that OpenAI strict structured outputs
rejected, breaking every ``generate_modification`` call.

These tests exercise:
- simple edits (rename page/section, recolor, reorder) applied from the
  LLM's batch, never from the user's wording,
- LLM-spec application via ``_apply_modification_spec``,
- the safety guarantee that a failed modification never empties the model.
"""

import copy
import pytest

from diagram_handlers.types.gui_nocode_diagram_handler import (
    GUINoCodeDiagramHandler,
    _ensure_page_wrapper,
    _iter_section_components,
    _section_label,
)
from diagram_handlers.core.base_handler import LLMPredictionError
from schemas.gui_diagram import GUISampleDataPoint, GUIModificationSpec


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def handler() -> GUINoCodeDiagramHandler:
    # Construct without __init__ so we never touch the LLM client.
    return GUINoCodeDiagramHandler.__new__(GUINoCodeDiagramHandler)


@pytest.fixture
def model(handler) -> dict:
    """A realistic two-page GUI model built via the handler's page parser."""
    page_mgmt = handler._parse_page_spec(
        {
            "name": "Page Management",
            "sections": [
                {"type": "hero", "title": "Welcome", "body": "Hi", "ctaLabel": "Go"},
                {"type": "content", "title": "Other card", "body": "x"},
                {"type": "content", "title": "Recent edits", "body": "stuff"},
                {"type": "footer", "title": "Proj"},
            ],
        },
        None,
        all_page_names=["Page Management", "Home"],
        project_name="App",
    )
    home = handler._parse_page_spec(
        {
            "name": "Home",
            "sections": [
                {"type": "hero", "title": "Home Hero", "body": "h", "ctaLabel": "S"},
                {"type": "content", "title": "Cards", "body": "a"},
            ],
        },
        None,
        all_page_names=["Page Management", "Home"],
        project_name="App",
    )
    return {
        "pages": [page_mgmt, home],
        "styles": [],
        "assets": [],
        "symbols": [],
        "version": "0.21.13",
    }


def _page_names(m):
    return [p["name"] for p in m["pages"]]


def _section_labels(m, page_name):
    for page in m["pages"]:
        if page["name"] == page_name:
            wrapper = _ensure_page_wrapper(page)
            return [_section_label(c) for _pl, _i, c in _iter_section_components(wrapper)]
    return None


def _page_bg(m, idx=0):
    return m["pages"][idx]["frames"][0]["component"]["style"].get("background-color")


# ---------------------------------------------------------------------------
# Schema regression: the field that broke everything must stay concrete
# ---------------------------------------------------------------------------


class TestSchemaStrictSafe:
    def test_sample_data_accepts_int_and_string(self):
        assert GUISampleDataPoint(name="Q1", value=100).value == 100
        assert GUISampleDataPoint(name="Q1", value="100").value == "100"

    def test_modification_schema_has_no_typeless_property(self):
        """Every leaf property must carry a concrete type / anyOf / enum.

        A typeless property (the old ``value: Any``) is what OpenAI strict
        structured outputs reject with a 400, breaking every modify call.
        """
        schema = GUIModificationSpec.model_json_schema()

        def walk(node):
            offenders = []
            if isinstance(node, dict):
                props = node.get("properties")
                if isinstance(props, dict):
                    for key, val in props.items():
                        if isinstance(val, dict) and not any(
                            k in val for k in ("type", "anyOf", "$ref", "enum", "allOf")
                        ):
                            offenders.append(key)
                for val in node.values():
                    offenders += walk(val)
            elif isinstance(node, list):
                for val in node:
                    offenders += walk(val)
            return offenders

        assert walk(schema) == []


# ---------------------------------------------------------------------------
# Simple edits go through the batch spec, never through the user's wording
# ---------------------------------------------------------------------------


def _batch(*operations):
    class _Parsed:
        def model_dump(self):
            return {"operations": list(operations)}

    return lambda *a, **k: _Parsed()


class TestEditsGoThroughTheBatch:
    def test_compound_rename_applies_every_edit(self, handler, model):
        """'rename Home to Overview and make the hero red' once renamed the page
        to 'Overview and make the hero red' and never recolored the hero."""
        request = "rename Home to Overview and make the hero red"
        handler.predict_structured = _batch(
            {"operation": "rename_page", "pageName": "Home", "newPageName": "Overview"},
            {"operation": "recolor_section", "pageName": "Overview",
             "sectionTitle": "Home Hero", "color": "red"},
        )
        result = handler.generate_modification(
            request, copy.deepcopy(model), raw_request=request, class_metadata=None,
        )
        assert _page_names(result["model"]) == ["Page Management", "Overview"]
        wrapper = _ensure_page_wrapper(result["model"]["pages"][1])
        hero = next(c for _pl, _i, c in _iter_section_components(wrapper)
                    if _section_label(c) == "Home Hero")
        assert hero["style"]["background-color"] == "#e74c3c"

    def test_negated_rename_is_not_applied_from_the_wording(self, handler, model):
        """"Please don't rename Home to Start" once renamed the page."""
        request = "Please don't rename Home to Start"
        handler.predict_structured = _batch(
            {"operation": "recolor_page", "pageName": "Home", "color": None},
        )
        result = handler.generate_modification(
            request, copy.deepcopy(model), raw_request=request, class_metadata=None,
        )
        assert _page_names(result["model"]) == ["Page Management", "Home"]


class TestSimpleEditSpecs:
    def test_rename_page_multiword(self, handler, model):
        spec = {"operation": "rename_page", "pageName": "Page Management",
                "newPageName": "Page Management Test"}
        applied, message = handler._apply_modification_spec(model, spec, _page_names(model), None)
        assert _page_names(applied) == ["Page Management Test", "Home"]
        assert "renamed" in message.lower()

    def test_recolor_page(self, handler, model):
        spec = {"operation": "recolor_page", "pageName": "Home", "color": "red"}
        applied, _ = handler._apply_modification_spec(model, spec, _page_names(model), None)
        assert _page_bg(applied) == "#e74c3c"

    def test_recolor_specific_section(self, handler, model):
        spec = {"operation": "recolor_section", "pageName": "Page Management",
                "sectionTitle": "Welcome", "color": "blue"}
        applied, _ = handler._apply_modification_spec(model, spec, _page_names(model), None)
        wrapper = _ensure_page_wrapper(applied["pages"][0])
        hero = next(
            c
            for _pl, _i, c in _iter_section_components(wrapper)
            if "assistant-hero" in c.get("attributes", {}).get("class", "")
        )
        # Solid background-color, gradient removed.
        assert hero["style"].get("background-color") == "#2563eb"
        assert "background" not in hero["style"]

    def test_reorder_section_to_top(self, handler, model):
        before = _section_labels(model, "Page Management")
        assert before.index("Other card") < before.index("Recent edits")
        spec = {"operation": "reorder_section", "pageName": "Page Management",
                "sectionTitle": "Recent edits", "position": "top"}
        applied, _ = handler._apply_modification_spec(model, spec, _page_names(model), None)
        after = _section_labels(applied, "Page Management")
        assert after.index("Recent edits") < after.index("Other card")

    def test_rename_section(self, handler, model):
        spec = {"operation": "rename_section", "pageName": "Page Management",
                "sectionTitle": "Recent edits", "newSectionTitle": "Latest changes"}
        applied, _ = handler._apply_modification_spec(model, spec, _page_names(model), None)
        labels = _section_labels(applied, "Page Management")
        assert "Latest changes" in labels
        assert "Recent edits" not in labels


# ---------------------------------------------------------------------------
# LLM-spec application
# ---------------------------------------------------------------------------


class TestApplySpec:
    def test_remove_section(self, handler, model):
        spec = {"operation": "remove_section", "pageName": "Page Management",
                "sectionTitle": "Recent edits"}
        applied, message = handler._apply_modification_spec(
            model, spec, _page_names(model), None
        )
        assert "Recent edits" not in _section_labels(applied, "Page Management")
        assert "removed" in message.lower()

    def test_add_page(self, handler, model):
        spec = {"operation": "add_page", "pageName": "Page Management",
                "newPageName": "Settings"}
        applied, _ = handler._apply_modification_spec(
            model, spec, _page_names(model), None
        )
        assert "Settings" in _page_names(applied)

    def test_remove_last_page_is_refused(self, handler):
        single = handler._parse_page_spec(
            {"name": "Home", "sections": [{"type": "hero", "title": "T"}]},
            None, all_page_names=["Home"], project_name="App",
        )
        m = {"pages": [single], "styles": [], "assets": [], "symbols": [],
             "version": "0.21.13"}
        spec = {"operation": "remove_page", "pageName": "Home"}
        applied, message = handler._apply_modification_spec(m, spec, ["Home"], None)
        # SAFETY: the last page is never removed.
        assert _page_names(applied) == ["Home"]
        assert "unchanged" in message.lower()


# ---------------------------------------------------------------------------
# Safety: a failed modification never empties / destroys the model
# ---------------------------------------------------------------------------


class TestModificationSafety:
    def test_llm_failure_preserves_model(self, handler, model):
        def boom(*args, **kwargs):
            raise LLMPredictionError("simulated 400 BadRequest")

        handler.predict_structured = boom
        original_labels = _section_labels(model, "Page Management")

        result = handler.generate_modification(
            "please make the dashboard fancier somehow",
            copy.deepcopy(model),
            raw_request="please make the dashboard fancier somehow",
            class_metadata=None,
        )

        assert result["action"] == "modify_model"
        # Model is intact — same pages and sections, nothing emptied.
        assert len(result["model"]["pages"]) == len(model["pages"])
        assert _section_labels(result["model"], "Page Management") == original_labels
        # Message is informative, not the old generic "rephrase".
        assert "unchanged" in result["message"].lower()

    def test_an_outage_does_not_ask_to_rephrase(self, handler, model):
        """During an LLM outage the reply asked for the example wording
        ('rename the Page Management page to Overview') that had just failed."""
        def down(*args, **kwargs):
            raise LLMPredictionError("timeout after retries")

        handler.predict_structured = down
        request = "rename the Page Management page to Overview"
        result = handler.generate_modification(
            request, copy.deepcopy(model), raw_request=request, class_metadata=None,
        )

        assert result["action"] == "modify_model"
        assert "unchanged" in result["message"].lower()
        assert "try again" in result["message"].lower()
        assert "specific" not in result["message"]
        assert "Overview" not in result["message"]

    def test_llm_spec_path_applies_change(self, handler, model):
        class _Parsed:
            def model_dump(self):
                # The modify path now consumes a BATCH of operations.
                return {
                    "operations": [{
                        "operation": "rename_section",
                        "pageName": "Page Management",
                        "sectionTitle": "Recent edits",
                        "newSectionTitle": "Latest",
                    }],
                }

        handler.predict_structured = lambda *a, **k: _Parsed()
        result = handler.generate_modification(
            "do that tricky thing",
            copy.deepcopy(model),
            raw_request="do that tricky thing",
            class_metadata=None,
        )
        assert result["action"] == "modify_model"
        labels = _section_labels(result["model"], "Page Management")
        assert "Latest" in labels
        assert "Recent edits" not in labels


# ---------------------------------------------------------------------------
# A GUI saved by the editor: GrapesJS moves ``attributes.class`` to ``classes``
# ---------------------------------------------------------------------------


def _as_editor_saved(node, as_objects=False):
    """Move every ``attributes.class`` into ``classes``, as GrapesJS ``toJSON`` does."""
    if isinstance(node, dict):
        attrs = node.get("attributes")
        if isinstance(attrs, dict) and "class" in attrs:
            names = str(attrs.pop("class")).split()
            node["classes"] = [{"name": n, "active": False} for n in names] if as_objects else names
            as_objects = not as_objects
        for value in node.values():
            _as_editor_saved(value, as_objects)
    elif isinstance(node, list):
        for value in node:
            _as_editor_saved(value, as_objects)
    return node


class TestEditorSavedModel:
    def test_outline_matches_the_agent_shape(self, handler, model):
        """The editor-saved outline treated the whole <main> as one section
        labelled by its first heading."""
        saved = _as_editor_saved(copy.deepcopy(model))
        assert _section_labels(saved, "Page Management") == _section_labels(model, "Page Management")

    def test_remove_section_removes_only_that_section(self, handler, model):
        """remove_section once removed the whole <main>, taking every card with it."""
        saved = _as_editor_saved(copy.deepcopy(model))
        spec = {"operation": "remove_section", "pageName": "Page Management",
                "sectionTitle": "Recent edits"}
        applied, _ = handler._apply_modification_spec(saved, spec, _page_names(saved), None)
        labels = _section_labels(model, "Page Management")
        labels.remove("Recent edits")
        assert _section_labels(applied, "Page Management") == labels

    def test_unknown_section_removes_nothing(self, handler, model):
        """'remove the FAQ section' (no such section) once deleted the nav header,
        whose fallback label 'section' is contained in the query."""
        saved = _as_editor_saved(copy.deepcopy(model))
        spec = {"operation": "remove_section", "pageName": "Page Management",
                "sectionTitle": "the FAQ section"}
        applied, message = handler._apply_modification_spec(
            copy.deepcopy(saved), spec, _page_names(saved), None,
        )
        assert applied == saved
        assert "unchanged" in message.lower()

    def test_added_page_gets_the_sibling_nav_header(self, handler, model):
        """A page added to an editor-saved GUI got no nav header: the sibling
        header was looked up by ``attributes.class`` only."""
        saved = _as_editor_saved(copy.deepcopy(model))
        handler.predict_structured = _batch(
            {"operation": "add_page", "pageName": "Reports", "newPageName": "Reports"},
        )
        result = handler.generate_modification(
            "add a reports page", saved, raw_request="add a reports page", class_metadata=None,
        )
        reports = _ensure_page_wrapper(result["model"]["pages"][-1])
        assert reports["components"] and reports["components"][0].get("tagName") == "nav"


# ---------------------------------------------------------------------------
# Section edits stay on the named page and prefer the exact heading
# ---------------------------------------------------------------------------


@pytest.fixture
def orders_model(handler) -> dict:
    names = ["Home", "Users"]

    def page(name, sections):
        return handler._parse_page_spec(
            {"name": name, "sections": sections}, None, all_page_names=names, project_name="App",
        )

    return {
        "pages": [
            page("Home", [
                {"type": "hero", "title": "Home hero", "body": "h", "ctaLabel": "Go"},
                {"type": "content", "title": "Recent orders", "body": "a"},
                {"type": "content", "title": "Orders", "body": "b"},
            ]),
            page("Users", [
                {"type": "hero", "title": "Users hero", "body": "u", "ctaLabel": "Go"},
                {"type": "content", "title": "Profile", "body": "p"},
                {"type": "content", "title": "Settings", "body": "s"},
                {"type": "content", "title": "Recent orders", "body": "c"},
            ]),
        ],
        "styles": [], "assets": [], "symbols": [], "version": "0.21.13",
    }


def _hero_bg(m, page_name):
    page = next(p for p in m["pages"] if p["name"] == page_name)
    wrapper = _ensure_page_wrapper(page)
    hero = next(c for _pl, _i, c in _iter_section_components(wrapper) if _section_label(c).endswith("hero"))
    return (hero.get("style") or {}).get("background-color")


class TestSectionOpsOnTheNamedPage:
    def test_remove_section_stays_on_the_named_page(self, handler, orders_model):
        """Removing 'Recent orders' from Users once deleted Home's 'Orders' card
        and left the Users section in place."""
        spec = {"operation": "remove_section", "pageName": "Users", "sectionTitle": "Recent orders"}
        applied, _ = handler._apply_modification_spec(orders_model, spec, ["Home", "Users"], None)
        assert "Recent orders" not in _section_labels(applied, "Users")
        assert "Orders" in _section_labels(applied, "Home")
        assert "Recent orders" in _section_labels(applied, "Home")

    def test_exact_heading_wins_over_a_substring(self, handler, orders_model):
        """'Orders' matched 'Recent orders' first, because the query is contained in it."""
        spec = {"operation": "remove_section", "pageName": "Home", "sectionTitle": "Orders"}
        applied, _ = handler._apply_modification_spec(orders_model, spec, ["Home", "Users"], None)
        assert _section_labels(applied, "Home")[-2:] == ["Home hero", "Recent orders"]

    def test_recolor_section_stays_on_the_named_page(self, handler, orders_model):
        """'Make the hero on Users red' recolored every page's hero."""
        spec = {"operation": "recolor_section", "pageName": "Users", "sectionTitle": "hero", "color": "red"}
        applied, _ = handler._apply_modification_spec(orders_model, spec, ["Home", "Users"], None)
        assert _hero_bg(applied, "Users") == "#e74c3c"
        assert _hero_bg(applied, "Home") is None

    def test_reorder_up_moves_one_step(self, handler, orders_model):
        """'Move Recent orders up' sent the section to the very top."""
        spec = {"operation": "reorder_section", "pageName": "Users", "sectionTitle": "Recent orders",
                "position": "up"}
        applied, _ = handler._apply_modification_spec(orders_model, spec, ["Home", "Users"], None)
        assert _section_labels(applied, "Users")[-3:] == ["Profile", "Recent orders", "Settings"]

    def test_unknown_page_name_searches_every_page(self, handler, orders_model):
        spec = {"operation": "rename_section", "pageName": "Nowhere", "sectionTitle": "Profile",
                "newSectionTitle": "Account"}
        applied, _ = handler._apply_modification_spec(orders_model, spec, ["Home", "Users"], None)
        assert "Account" in _section_labels(applied, "Users")


# ---------------------------------------------------------------------------
# Appended sections land in the page's centred <main>, new pages wear the theme
# ---------------------------------------------------------------------------


def _top_level(m, page_name):
    page = next(p for p in m["pages"] if p["name"] == page_name)
    return _ensure_page_wrapper(page)["components"]


class TestAppendPlacement:
    def test_append_section_lands_inside_main(self, handler, model):
        """'Add an FAQ section' once put the FAQ below the footer, at full width."""
        spec = {"operation": "append_section", "pageName": "Page Management",
                "section": {"html": "<section class='ds-section'><h2>FAQ</h2><p>Q</p></section>"}}
        footer = _top_level(model, "Page Management")[-1]
        applied, _ = handler._apply_modification_spec(model, spec, _page_names(model), None)
        top = _top_level(applied, "Page Management")
        assert top[-1] is footer
        main = [c for c in top if c.get("tagName") == "main"][-1]
        assert _section_label(main["components"][-1]) == "FAQ"

    def test_append_on_an_editor_saved_page_lands_inside_main(self, handler, model):
        saved = _as_editor_saved(copy.deepcopy(model))
        spec = {"operation": "append_section", "pageName": "Page Management",
                "section": {"html": "<section class='ds-section'><h2>FAQ</h2><p>Q</p></section>"}}
        applied, _ = handler._apply_modification_spec(saved, spec, _page_names(saved), None)
        main = [c for c in _top_level(applied, "Page Management") if c.get("tagName") == "main"][-1]
        assert _section_label(main["components"][-1]) == "FAQ"

    def test_added_page_wears_the_app_theme(self, handler):
        """'Add a Reports page' once built a page on the default #f8fafc/Inter canvas
        and left its section outside any <main>."""
        tokens = {"palette": {"background": "#101820", "text": "#f2f2f2"}, "font": "'Lora', serif"}
        home = handler._parse_page_spec(
            {"name": "Home", "sections": [{"type": "content", "title": "Hi", "body": "x"}]},
            None, all_page_names=["Home"], project_name="App", tokens=tokens,
        )
        m = {"pages": [home], "styles": [], "assets": [], "symbols": [], "version": "0.21.13"}
        spec = {"operation": "add_page", "pageName": "Reports", "newPageName": "Reports",
                "section": {"html": "<section class='ds-section'><h2>Report</h2><p>r</p></section>"}}
        applied, _ = handler._apply_modification_spec(m, spec, ["Home"], None)
        reports = next(p for p in applied["pages"] if p["name"] == "Reports")
        wrapper = _ensure_page_wrapper(reports)
        assert wrapper["style"]["background-color"] == "#101820"
        assert wrapper["style"]["font-family"] == "'Lora', serif"
        assert [c.get("tagName") for c in wrapper["components"]] == ["main"]


# ---------------------------------------------------------------------------
# The edit call sees the conversation, and its system prompt is static
# ---------------------------------------------------------------------------


class TestModificationCall:
    def _capture(self, handler, model, **kwargs):
        seen = {}

        def predict(user_prompt, schema, system_prompt=None, **kw):
            seen["user"], seen["system"] = user_prompt, system_prompt
            return _batch({"operation": "recolor_page", "pageName": "Home", "color": "red"})()

        handler.predict_structured = predict
        handler.generate_modification("ignored", copy.deepcopy(model), class_metadata=None, **kwargs)
        return seen

    def test_edit_sees_the_earlier_turns(self, handler, model):
        """'add the same chart to the Reports page too' reached the edit LLM
        without the turn that added the chart."""
        context = ("Recent conversation context:\nRecent messages (oldest first):\n"
                   "  user: add a revenue chart to Home\n\n")
        seen = self._capture(handler, model, raw_request="add the same chart to Reports too",
                             conversation_context=context)
        assert "add a revenue chart to Home" in seen["user"]
        assert "add the same chart to Reports too" in seen["user"]

    def test_system_prompt_does_not_carry_the_outline(self, handler, model):
        """The per-request page outline led the system prompt, so its static rules
        could never be served from the prompt cache."""
        first = self._capture(handler, model, raw_request="make it red")
        other = copy.deepcopy(model)
        other["pages"][0]["name"] = "Dashboard"
        second = self._capture(handler, other, raw_request="make it red")
        assert first["system"] == second["system"]
        assert "Dashboard" in second["user"]


def _dark_text_nav_model():
    """An AI-designed page: a light nav whose brand and links carry their own
    dark text colours, and a button on its own surface."""
    nav = {
        "tagName": "nav", "attributes": {"class": "assistant-nav-header", "id": "inav"},
        "style": {"background-color": "#ffffff"},
        "components": [
            {"type": "text", "style": {"color": "#0f172a"}, "content": "Recommendations Tracker"},
            {"type": "link", "attributes": {"href": "/home", "id": "ihome"}, "style": {"color": "#64748b"},
             "components": [{"type": "textnode", "content": "Home"}]},
            {"type": "link", "attributes": {"href": "/recs", "class": "nav-link"},
             "components": [{"type": "textnode", "content": "Recommendations"}]},
            {"tagName": "button", "style": {"background-color": "#ffffff", "color": "#2563eb"}, "content": "Sign in"},
        ],
    }
    return {
        "pages": [{"name": "Home", "frames": [{"component": {
            "type": "wrapper", "style": {"color": "#0f172a"}, "components": [nav],
        }}]}],
        "styles": [
            {"selectors": ["#ihome"], "style": {"color": "#334155"}},
            {"selectors": [{"name": "nav-link"}], "style": {"color": "#475569"}},
        ],
    }


def test_dark_recolor_keeps_the_nav_text_readable(handler):
    """Live run on experimental, 2 Dec 2026: 'make the navigation bar dark blue
    on every page' set #0b1f3a behind the brand (#0f172a) and the links
    (#64748b), which then could hardly be read."""
    model = _dark_text_nav_model()
    spec = {"operation": "recolor_section", "pageName": "Home", "sectionTitle": "nav", "color": "#0b1f3a"}
    applied, _ = handler._apply_modification_spec(model, spec, ["Home"], None)
    nav = _ensure_page_wrapper(applied["pages"][0])["components"][0]
    brand, home, recs, button = nav["components"]
    assert nav["style"]["background-color"] == "#0b1f3a"
    assert "color" not in nav["style"]
    assert brand["style"]["color"] == "#ffffff"
    assert home["style"]["color"] == "#ffffff"
    assert next(r for r in applied["styles"] if r["selectors"] == ["#ihome"])["style"]["color"] == "#ffffff"
    assert recs["style"]["color"] == "#ffffff"  # its class rule colours it dark
    assert button["style"] == {"background-color": "#ffffff", "color": "#2563eb"}  # its own surface


def test_light_recolor_leaves_readable_text_alone(handler):
    model = _dark_text_nav_model()
    before = copy.deepcopy(model)
    spec = {"operation": "recolor_section", "pageName": "Home", "sectionTitle": "nav", "color": "#e0f2fe"}
    applied, _ = handler._apply_modification_spec(model, spec, ["Home"], None)
    nav = _ensure_page_wrapper(applied["pages"][0])["components"][0]
    old = _ensure_page_wrapper(before["pages"][0])["components"][0]
    assert nav["components"] == old["components"]
    assert applied["styles"] == before["styles"]
    assert "color" not in nav["style"]


def test_dark_recolor_reaches_links_on_a_transparent_or_tinted_background(handler):
    """The live nav's links had ``background-color: transparent`` and the
    active one a 10% tint: neither is a surface of its own."""
    model = _dark_text_nav_model()
    nav = _ensure_page_wrapper(model["pages"][0])["components"][0]
    nav["components"][1]["style"]["background-color"] = "transparent"
    nav["components"][2]["style"] = {"color": "#2563eb", "background-color": "rgba(37, 99, 235, 0.1)"}
    spec = {"operation": "recolor_section", "pageName": "Home", "sectionTitle": "nav", "color": "#0b1f3a"}
    applied, _ = handler._apply_modification_spec(model, spec, ["Home"], None)
    _brand, home, recs, _button = _ensure_page_wrapper(applied["pages"][0])["components"][0]["components"]
    assert home["style"]["color"] == "#ffffff"
    assert recs["style"]["color"] == "#ffffff"


def _card_section_model(string_selectors):
    """A ds-section > ds-card built the way a prompt writes it, on the
    default theme; *string_selectors* saves the theme rules as the editor does."""
    from diagram_handlers.types.gui_design_system import stylesheet_rules
    from diagram_handlers.types.gui_nocode_diagram_handler import _build_section_component

    html = ("<section class='ds-section'><h2 class='ds-heading'>Features</h2><div class='ds-grid-3'>"
            "<div class='ds-card'><h3 class='ds-heading'>Fast</h3><p>Loves hiking.</p></div></div></section>")
    section = _build_section_component({"title": "Features", "html": html}, None, [])
    rules = copy.deepcopy(stylesheet_rules("default"))
    if string_selectors:
        rules = [{**r, "selectors": [s["name"] if isinstance(s, dict) else s for s in r.get("selectors") or []]}
                 for r in rules]
    return {"pages": [{"name": "Home", "frames": [{"component": {"type": "wrapper", "components": [section]}}]}],
            "styles": rules}


@pytest.mark.parametrize("string_selectors", [False, True])
def test_dark_recolor_leaves_the_text_on_a_card_dark(handler, string_selectors):
    """The theme's .ds-card is white: white text set on the section reached the
    card's <p> by inheritance and its heading inline, white on white."""
    model = _card_section_model(string_selectors)
    spec = {"operation": "recolor_section", "pageName": "Home", "sectionTitle": "Features", "color": "#0b1f3a"}
    applied, _ = handler._apply_modification_spec(model, spec, ["Home"], None)
    section = _ensure_page_wrapper(applied["pages"][0])["components"][0]
    heading, grid = section["components"]
    card = grid["components"][0]
    assert "color" not in section["style"]
    assert heading["style"]["color"] == "#ffffff"
    for node in card["components"]:
        assert (node.get("style") or {}).get("color") != "#ffffff"


def _section_model(html, extra=(), theme="default"):
    """One prompt-written section on *theme*, plus *extra* components."""
    from diagram_handlers.types.gui_design_system import stylesheet_rules
    from diagram_handlers.types.gui_nocode_diagram_handler import _build_section_component

    section = _build_section_component({"title": "Probe", "html": html}, None, [])
    section["components"].extend(copy.deepcopy(list(extra)))
    return {"pages": [{"name": "Home", "frames": [{"component": {"type": "wrapper", "components": [section]}}]}],
            "styles": copy.deepcopy(stylesheet_rules(theme))}


def _recolored_section(handler, model, color="#0b1f3a", query="Probe"):
    spec = {"operation": "recolor_section", "pageName": "Home", "sectionTitle": query, "color": color}
    applied, message = handler._apply_modification_spec(model, spec, ["Home"], None)
    assert "Changed" in message
    return applied, _ensure_page_wrapper(applied["pages"][0])["components"][0]


def test_dark_recolor_leaves_form_control_text_alone(handler):
    """A button, select or option paints the browser's own light surface even
    with no background set: the dark recolour turned their text white on light grey."""
    html = ("<section class='ds-section'><h2 class='ds-heading'>Probe</h2><p>Pick a room.</p>"
            "<button data-page='Rooms'>Book now</button><form data-class='Guest'>"
            "<label class='ds-label'>Name</label><select name='x'><option>A</option></select>"
            "<textarea name='note'>Hi</textarea></form></section>")
    action = {"type": "action-button", "content": "Run report", "style": {}}
    _, section = _recolored_section(handler, _section_model(html, [action]))
    nodes = {n.get("tagName") or n.get("type"): n for n in _walk(section)}
    assert nodes["p"]["style"]["color"] == "#ffffff"
    assert nodes["label"]["style"]["color"] == "#ffffff"  # on the section itself
    for tag in ("button", "select", "option", "textarea", "action-button"):
        assert (nodes[tag].get("style") or {}).get("color") != "#ffffff", tag


def test_dark_recolor_reaches_a_button_with_a_transparent_background(handler):
    """A ghost button shows the section through it, so its text is the section's."""
    html = ("<section class='ds-section'><h2 class='ds-heading'>Probe</h2>"
            "<button style='background-color:transparent;color:#334155'>More</button></section>")
    _, section = _recolored_section(handler, _section_model(html))
    button = next(n for n in _walk(section) if n.get("tagName") == "button")
    assert button["style"]["color"] == "#ffffff"


@pytest.mark.parametrize("css, button", [
    (".app-ghost { background: transparent; border: 1px solid #cbd5e1; color: #334155 }",
     "<button class='app-ghost'>Learn more</button>"),
    (".app-shell button { background: none; border: 0; color: #334155 }", "<button>Menu</button>"),
])
def test_dark_recolor_reaches_a_button_the_ai_stylesheet_makes_transparent(handler, css, button):
    """A button whose background a rule of the AI's own stylesheet clears shows
    the section: it was taken for the browser's light button and stayed dark
    on dark (1.6:1)."""
    from diagram_handlers.types.gui_nocode_diagram_handler import _parse_llm_css

    model = _section_model(f"<section class='ds-section'><h2 class='ds-heading'>Probe</h2>{button}</section>")
    rules = _parse_llm_css(css)
    assert rules[0]["selectors"] == [] and rules[0]["selectorsAdd"]
    model["styles"] += rules
    _, section = _recolored_section(handler, model)
    node = next(n for n in _walk(section) if n.get("tagName") == "button")
    assert node["style"]["color"] == "#ffffff"


@pytest.mark.parametrize("html, color, query", [
    ("<footer class='ds-footer'><p>&copy; 2026 Acme</p><a href='/privacy'>Privacy</a></footer>", "#ffffff", "footer"),
    ("<section class='ds-section'><h2 class='ds-heading'>Probe</h2><a href='/x'>Read <b>more</b></a></section>",
     "#0b1f3a", "Probe"),
])
def test_recolor_leaves_a_link_without_a_colour_alone(handler, html, color, query):
    """A link no rule colours shows the browser's link blue, not the section's
    text colour: the footer's 'Privacy' was turned near-black on white."""
    _, section = _recolored_section(handler, _section_model(html), color, query)
    assert section["components"][0]["style"]["color"] in ("#ffffff", "#0f172a")  # the text beside it changes
    link = next(n for n in _walk(section) if n.get("tagName") == "a")
    for node in _walk(link):
        assert "color" not in (node.get("style") or {})


@pytest.mark.parametrize("theme, color, text", [("health", "#0b1f3a", "#ffffff"), ("startup", "#fef3c7", "#0f172a")])
def test_recolor_hides_the_gradient_of_the_hero_class_rule(handler, theme, color, text):
    """The theme's .ds-hero paints a gradient: the new colour went under it, and
    the text was recoloured for a background that did not show (white on light
    mint in the health theme, 1.1:1)."""
    html = "<section class='ds-hero'><h1 class='ds-heading'>Probe</h1><p>Rooms by the sea.</p></section>"
    model = _section_model(html, theme=theme)
    hero_rule = next(r for r in model["styles"] if r.get("selectors") == [{"name": "ds-hero"}])
    assert "gradient" in hero_rule["style"]["background"]
    _, section = _recolored_section(handler, model, color)
    assert section["style"]["background-color"] == color
    assert section["style"]["background-image"] == "none"  # inline, over the class rule's gradient
    assert [n["style"]["color"] for n in section["components"]] == [text, text]


def _walk(node):
    yield node
    for child in node.get("components") or []:
        if isinstance(child, dict):
            yield from _walk(child)


@pytest.mark.parametrize("classes", ["ds-badge ds-label", "ds-label ds-badge"])
def test_dark_recolor_reads_the_later_class_rule(handler, classes):
    """Two class rules set a colour: CSS shows the one later in the stylesheet
    (.ds-label's dark text, after .ds-badge's light blue), whatever the order
    of the classes on the element."""
    html = f"<section class='ds-section'><h2 class='ds-heading'>Probe</h2><span class='{classes}'>New</span></section>"
    model = _section_model(html)
    names = [r["selectors"][0]["name"] for r in model["styles"] if len(r.get("selectors") or []) == 1]
    assert names.index("ds-badge") < names.index("ds-label")
    _, section = _recolored_section(handler, model)
    badge = next(n for n in _walk(section) if n.get("tagName") == "span")
    assert badge["style"]["color"] == "#ffffff"
