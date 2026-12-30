"""``set_theme`` restyles an existing app: a new design, one saved by the editor, and old default screens."""

import pytest

from diagram_handlers.types.gui_design_system import stylesheet_rules, stylesheet_rules_from_tokens, theme_tokens
from diagram_handlers.types.gui_theme_edit import (
    change_theme,
    readable_text,
    reads_on,
    resolve_color,
    resolve_theme,
    rule_key,
)


def _model(domain="default", styles=None):
    return {"styles": styles if styles is not None else stylesheet_rules(domain), "pages": []}


def _rule(model, key):
    return next(r["style"] for r in model["styles"] if rule_key(r) == (key, ""))


def _resolved(model, key, prop):
    value, root = _rule(model, key)[prop], _rule(model, ":root")
    for name, held in root.items():
        value = value.replace(f"var({name})", held)
    return value


def test_every_rule_of_the_kit_follows_the_new_colour():
    model = _model()
    old = theme_tokens("default")["palette"]["primary"]
    assert change_theme(model, {"primary": "#7c2d12"}) == ["primary"]
    assert _rule(model, ":root")["--ds-primary"] == "#7c2d12"
    assert old not in str(model["styles"])


def test_a_stylesheet_saved_by_the_editor_follows_too():
    # The editor writes rgb() and longhands, and names the class as text
    styles = [{"selectors": [], "selectorsAdd": ":root", "style": dict(_rule(_model(), ":root"))},
              {"selectors": ["ds-badge"], "style": {"border-top-left-radius": "4px"}},
              {"selectors": ["ds-card"], "style": {"background-color": "rgb(255, 255, 255)"}},
              {"selectors": ["mine"], "style": {"background-color": "rgb(255, 255, 255)"}}]
    model = _model(styles=styles)
    change_theme(model, {"surface": "#fef9c3"})
    assert _resolved(model, ".ds-card", "background-color") == "#fef9c3"
    assert _rule(model, ".mine") == {"background-color": "rgb(255, 255, 255)"}


def test_a_value_the_user_gave_a_rule_stays():
    model = _model()
    _rule(model, ".ds-card")["background-color"] = "#123456"
    change_theme(model, {"surface": "#fef9c3"})
    assert _rule(model, ".ds-card")["background-color"] == "#123456"


def test_the_footer_of_a_bright_preset_follows_the_brand():
    model = _model("startup")
    change_theme(model, {"primary": "#14532d"})
    assert _resolved(model, ".ds-footer", "background-color") == "#14532d"
    model = _model()
    change_theme(model, {"secondary": "#facc15"})
    assert _resolved(model, ".ds-footer", "color") == "#0f172a"


def test_a_dark_background_brings_readable_colours():
    model = _model()
    change_theme(model, {"background": "#0b1220"})
    root = _rule(model, ":root")
    assert reads_on(root["--ds-text"], "#0b1220") and reads_on(root["--ds-text"], root["--ds-surface"])
    assert reads_on(root["--ds-muted"], "#0b1220")


def test_old_default_screens_take_the_theme():
    model = _model(styles=[
        {"selectors": ["screen-nav"], "style": {"background-image": "linear-gradient(135deg, #4b3c82, #5a3d91)", "color": "white"}},
        {"selectors": ["screen-content"], "style": {"background-color": "#f5f5f5"}},
    ])
    change_theme(model, {"primary": "#7c2d12"})
    nav = _rule(model, ".screen-nav")
    assert nav["background-color"] == "var(--ds-primary)" and nav["color"] == "var(--ds-on-primary)"
    assert _rule(model, ".screen-content") == {"background-color": "#f5f5f5"}  # not asked


def test_the_oldest_default_screens_take_the_theme():
    """The Library template held its look by element: a new colour reached its buttons, not its menu."""
    gradient = "linear-gradient(90deg, #2563eb 0%, #1e40af 100%)"
    link = {"type": "link", "attributes": {"id": "books"}}
    page = {"classes": [{"name": "auto-page"}], "attributes": {"id": "page"}, "components": [
        {"classes": ["auto-page-nav"], "attributes": {"id": "menu"}, "components": [{"components": [link]}]},
        {"classes": ["auto-page-main"], "attributes": {"id": "main"}, "components": [
            {"tagName": "h1", "attributes": {"id": "title"}}, {"tagName": "p", "attributes": {"id": "intro"}}]},
    ]}
    model = _model(styles=[
        {"selectors": ["#menu"], "style": {"background": "linear-gradient(135deg, #4b3c82 0%, #5a3d91 100%)", "color": "white"}},
        {"selectors": ["#books"], "style": {"color": "white", "background": "transparent"}},
        {"selectors": ["#main"], "style": {"background": "#f5f5f5"}},
        {"selectors": ["#title"], "style": {"color": "#333"}},
        {"selectors": ["#intro"], "style": {"color": "#006400"}},  # chosen by the user
        {"selectors": ["#run"], "style": {"background": gradient, "color": "#fff"}},
        {"selectors": ["#other"], "style": {"background": "#2563eb"}},
    ])
    model["pages"] = [{"frames": [{"component": {"type": "wrapper", "components": [page]}}]}]

    change_theme(model, {"primary": "#9f1239", "background": "#fff7ed", "text": "#111827", "muted": "#4b5563"})

    on_primary = {"background-color": "var(--ds-primary)", "color": "var(--ds-on-primary)"}
    assert _rule(model, "#menu") == _rule(model, "#run") == on_primary
    assert _rule(model, "#books") == {"color": "var(--ds-on-primary)", "background": "transparent"}
    assert _rule(model, "#main") == {"background-color": "var(--ds-background)"}
    assert _rule(model, "#title") == {"color": "var(--ds-text)"}
    assert _rule(model, "#intro") == {"color": "#006400"} and _rule(model, "#other") == {"background": "#2563eb"}


@pytest.mark.parametrize("value", ["", None, "red; } body { display: none", "url(https://x.example)"])
def test_a_value_css_cannot_use_changes_nothing(value):
    model = _model()
    before = stylesheet_rules("default")
    assert change_theme(model, {"primary": value}) == []
    assert model["styles"] == before


def test_text_that_reads_on_a_colour():
    assert readable_text("#111827") == "#ffffff" and readable_text("#f5f5dc") == "#0f172a"
    assert readable_text("hsl(1, 2%, 3%)") == ""
    assert not reads_on("#ffffff", "#fef9c3")


def test_a_second_change_starts_from_the_first():
    model = _model("finance", stylesheet_rules_from_tokens(theme_tokens("finance")))
    change_theme(model, {"primary": "#7c2d12"})
    change_theme(model, {"radius": "0px"})
    root = _rule(model, ":root")
    assert root["--ds-primary"] == "#7c2d12" and root["--ds-radius"] == "0px"
    assert root["--ds-background"] == theme_tokens("finance")["palette"]["background"]


@pytest.mark.parametrize("asked, css", [
    ("dark green", "#006400"), ("Dark Green", "#006400"), ("green", "#2ecc71"), ("mint", "#98ff98"),
    ("#0A0", "#0A0"), ("rgb(1, 2, 3)", "#010203"), ("hsl(120 100% 25%)", "#008000"),
    ("rgba(1,2,3,.5)", "rgba(1,2,3,.5)"), ("var(--ds-primary)", "#2563eb"),
    ("greenish", None), ("dad", None), ("red; } body {", None), ("url(x)", None), ("", None), (None, None),
])
def test_a_colour_is_one_css_knows_or_none(asked, css):
    assert resolve_color(asked, _model()) == css


@pytest.mark.parametrize("key, asked, css", [
    ("radius", "0", "0"), ("radius", "12px", "12px"), ("radius", "1.5rem", "1.5rem"), ("radius", "12", "12px"),
    ("radius", "round", None), ("radius", "red", None), ("primary", "dark green", "#006400"), ("primary", "12px", None),
    ("heroBackground", "dark blue", "#00008b"), ("heroBackground", "linear-gradient(90deg, red 0%, dark blue)", None),
    ("heroBackground", "linear-gradient(135deg, #111 0%, rgb(1, 2, 3) 100%)",
     "linear-gradient(135deg, #111 0%, rgb(1, 2, 3) 100%)"),
    ("heroBackground", "radial-gradient(circle at top, var(--ds-primary), navy)",
     "radial-gradient(circle at top, var(--ds-primary), navy)"),
])
def test_a_theme_value_is_one_css_can_use_or_is_left_out(key, asked, css):
    assert resolve_theme({key: asked}, _model()) == (({key: css}, []) if css else ({}, [key]))


def test_the_buttons_of_a_hero_follow_its_new_colour():
    # On a blue hero they are white or outlined in white, which cannot be seen on a cream one.
    model = _model()
    change_theme(model, {"heroBackground": "#fef9c3", "heroText": "#0f172a"})
    assert _rule(model, ".ds-hero")["background"] == "#fef9c3"
    assert _rule(model, ".ds-hero .ds-btn")["color"] == "var(--ds-text)"
    assert _rule(model, ".ds-hero .ds-btn-primary")["color"] == "var(--ds-on-primary)"


@pytest.mark.parametrize("own", [{}, {"heroBackground": "#111827", "heroText": "#f9fafb"}])
def test_a_hero_colour_can_be_changed_again(own):
    # The theme's :root rule holds no hero colour, so the second change was measured against the preset's
    from diagram_handlers.types.gui_design_system import merge_theme_overrides

    model = _model(styles=stylesheet_rules_from_tokens(merge_theme_overrides("default", own)))
    for key, prop, color in (
        ("heroBackground", "background", "#14532d"), ("heroBackground", "background", "#1e3a8a"),
        ("heroText", "color", "#fde68a"), ("heroText", "color", "#ffffff"),
    ):
        assert change_theme(model, {key: color}) == [key]
        assert _rule(model, ".ds-hero")[prop] == color
    assert _rule(model, ".ds-hero .ds-heading")["color"] == "#ffffff"
    change_theme(model, {"primary": "#7c2d12"})
    assert _rule(model, ".ds-hero")["background"] == "#1e3a8a"


def test_a_hero_gradient_saved_by_the_editor_gives_way_to_a_colour():
    model = _model()
    _rule(model, ".ds-hero").update({"background-image": _rule(model, ".ds-hero").pop("background")})
    change_theme(model, {"heroBackground": "#14532d"})
    assert _rule(model, ".ds-hero")["background"] == "#14532d"
    assert "background-image" not in _rule(model, ".ds-hero")


def test_the_text_of_a_hero_stays_readable_on_its_new_colour():
    model = _model()
    assert change_theme(model, {"heroBackground": "#14532d"}) == ["heroBackground"]
    assert change_theme(model, {"heroBackground": "#fef9c3"}) == ["heroBackground", "heroText"]
    assert reads_on(_rule(model, ".ds-hero")["color"], "#fef9c3")
