"""Tests for the per-domain GUI design system.

The design system turns the always-empty GrapesJS ``styles[]`` array into a
real, per-domain visual identity. These tests pin down the three public
contracts the rest of the rebuild depends on:

1. Every domain resolves to a theme carrying the full set of design tokens.
2. ``stylesheet_rules(domain)`` emits GrapesJS rule objects in exactly the
   project-data ``styles[]`` shape ``loadProjectData`` consumes.
3. ``block_exemplars(domain)`` yields ``.ds-*``-based HTML with widget
   placeholders in the data blocks, and ``pick_domain`` routes sample requests
   to the right domain.

Pure functions — no LLM client is touched.
"""

import pytest

from diagram_handlers.types import gui_nocode_diagram_handler as handler
from diagram_handlers.types.gui_design_system import (
    DOMAINS,
    THEMES,
    _rgb,
    merge_theme_overrides,
    stylesheet_rules,
    stylesheet_rules_from_tokens,
    block_exemplars,
    pick_domain,
    theme_tokens,
)


# ---------------------------------------------------------------------------
# Themes / tokens
# ---------------------------------------------------------------------------

_PALETTE_KEYS = {
    "primary", "secondary", "accent", "surface",
    "background", "text", "muted", "border",
}
_TYPE_KEYS = {"h1", "h2", "h3", "body", "small"}


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_domain_has_a_theme_with_token_fields(domain):
    tokens = theme_tokens(domain)

    # Palette — all eight colour roles present and non-empty strings.
    palette = tokens["palette"]
    assert _PALETTE_KEYS.issubset(palette.keys())
    assert all(isinstance(v, str) and v for v in palette.values())

    # Type scale — h1..h3 + body + small, each with a size and a weight.
    type_scale = tokens["type_scale"]
    assert _TYPE_KEYS.issubset(type_scale.keys())
    for step in _TYPE_KEYS:
        assert "size" in type_scale[step]
        assert "weight" in type_scale[step]

    # Spacing scale, radius, shadow and a font stack all present.
    assert {"xs", "sm", "md", "lg", "xl"}.issubset(tokens["spacing"].keys())
    assert isinstance(tokens["radius"], str) and tokens["radius"]
    assert isinstance(tokens["shadow"], str) and tokens["shadow"]
    assert isinstance(tokens["font"], str) and tokens["font"]


def test_theme_tokens_returns_a_copy():
    """Callers must not be able to mutate the shared THEMES table."""
    tokens = theme_tokens("finance")
    tokens["palette"]["primary"] = "#000000"
    assert THEMES["finance"]["palette"]["primary"] != "#000000"


def test_theme_tokens_unknown_domain_falls_back_to_default():
    assert theme_tokens("nonsense")["name"] == "default"


def test_fonts_are_system_only_no_external_webfonts():
    """CSP blocks webfonts — no Google Fonts / @import / url() references."""
    for domain in DOMAINS:
        tokens = theme_tokens(domain)
        for key in ("font", "font_heading", "font_mono"):
            stack = tokens[key].lower()
            assert "http" not in stack
            assert "url(" not in stack
            assert "@import" not in stack


# ---------------------------------------------------------------------------
# stylesheet_rules — GrapesJS project-data shape
# ---------------------------------------------------------------------------

def _is_class_rule(rule):
    sel = rule.get("selectors")
    return (
        isinstance(sel, list)
        and len(sel) == 1
        and isinstance(sel[0], dict)
        and isinstance(sel[0].get("name"), str)
        and sel[0]["name"]
    )


def _is_selectors_add_rule(rule):
    return isinstance(rule.get("selectorsAdd"), str) and rule["selectorsAdd"]


def _style_is_flat_str_dict(style):
    return (
        isinstance(style, dict)
        and bool(style)
        and all(isinstance(k, str) for k in style)
        and all(isinstance(v, str) for v in style.values())
    )


@pytest.mark.parametrize("domain", DOMAINS)
def test_stylesheet_rules_returns_nonempty_valid_rule_objects(domain):
    rules = stylesheet_rules(domain)
    assert isinstance(rules, list) and rules

    for rule in rules:
        # Each rule is either a class rule or a selectorsAdd (base/compound) rule.
        assert _is_class_rule(rule) or _is_selectors_add_rule(rule), rule
        # ``style`` is always a flat dict[str, str].
        assert _style_is_flat_str_dict(rule["style"]), rule


@pytest.mark.parametrize("domain", DOMAINS)
def test_stylesheet_rules_include_ds_card_and_ds_hero(domain):
    class_names = {
        rule["selectors"][0]["name"]
        for rule in stylesheet_rules(domain)
        if _is_class_rule(rule)
    }
    assert "ds-card" in class_names
    assert "ds-hero" in class_names


@pytest.mark.parametrize("domain", DOMAINS)
def test_stylesheet_rules_cover_the_core_component_classes(domain):
    class_names = {
        rule["selectors"][0]["name"]
        for rule in stylesheet_rules(domain)
        if _is_class_rule(rule)
    }
    expected = {
        "ds-page", "ds-container", "ds-section", "ds-hero", "ds-heading",
        "ds-card", "ds-grid-2", "ds-grid-3", "ds-kpi", "ds-kpi-value",
        "ds-kpi-label", "ds-table-wrap", "ds-footer", "ds-btn",
        "ds-btn-primary", "ds-nav", "ds-notice", "ds-badge", "ds-field",
        "ds-label", "ds-input",
    }
    assert expected.issubset(class_names)


def test_stylesheet_rules_include_a_base_reset_rule():
    rules = stylesheet_rules("default")
    base = [r for r in rules if _is_selectors_add_rule(r)]
    assert base, "expected at least one selectorsAdd base/token rule"
    assert any(r["selectorsAdd"] == "*" for r in base)


def test_stylesheet_rules_differ_between_domains():
    """The whole point: two domains must not share one skin."""
    def root(domain):
        return next(r["style"] for r in stylesheet_rules(domain) if r.get("selectorsAdd") == ":root")

    assert root("government")["--ds-primary"] != root("startup")["--ds-primary"]
    assert root("government")["--ds-background"] != root("startup")["--ds-background"]


# ---------------------------------------------------------------------------
# block_exemplars
# ---------------------------------------------------------------------------

_BLOCK_KEYS = {"hero", "kpi_row", "table_card", "chart_card", "footer", "form", "notice"}


@pytest.mark.parametrize("domain", DOMAINS)
def test_block_exemplars_are_nonempty_html_referencing_ds_classes(domain):
    blocks = block_exemplars(domain)
    assert _BLOCK_KEYS.issubset(blocks.keys())
    for key, html in blocks.items():
        assert isinstance(html, str) and html.strip(), key
        assert "ds-" in html, key
        # No external images or webfonts (CSP-blocked).
        assert "<img" not in html.lower(), key
        assert "@import" not in html.lower(), key


@pytest.mark.parametrize("domain", DOMAINS)
def test_data_blocks_contain_widget_placeholder(domain):
    blocks = block_exemplars(domain)
    assert "<!--WIDGET:" in blocks["table_card"]
    assert "<!--WIDGET:" in blocks["chart_card"]


@pytest.mark.parametrize("domain", DOMAINS)
def test_form_exemplar_uses_form_control_classes(domain):
    form = block_exemplars(domain)["form"]
    assert "ds-field" in form
    assert "ds-label" in form
    assert "ds-input" in form


# ---------------------------------------------------------------------------
# pick_domain
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("government residency certificate", "government"),
        ("trading dashboard", "finance"),
        ("patient portal", "health"),
        ("SaaS landing", "startup"),
        ("a simple app to track my books", "default"),
    ],
)
def test_pick_domain_maps_sample_requests(text, expected):
    assert pick_domain(text) == expected


def test_pick_domain_handles_empty_and_invalid_input():
    assert pick_domain("") == "default"
    assert pick_domain("   ") == "default"
    assert pick_domain(None) == "default"  # type: ignore[arg-type]


def test_pick_domain_result_is_always_a_known_domain():
    for text in ("hospital appointment booking", "invoice ledger", "random words", ""):
        assert pick_domain(text) in DOMAINS


def test_primary_button_keeps_its_background_on_hover():
    # A transparent hover background left the white label on the page colour:
    # the button text vanished under the pointer when the theme had no gradient.
    from diagram_handlers.types.gui_design_system import (
        merge_theme_overrides, stylesheet_rules_from_tokens,
    )

    for tokens in (theme_tokens("default"), merge_theme_overrides("default", {"primary": "#4f46e5"})):
        rules = {r.get("selectorsAdd"): r["style"] for r in stylesheet_rules_from_tokens(tokens)}
        base = next(r["style"] for r in stylesheet_rules_from_tokens(tokens)
                    if r.get("selectors") == [{"name": "ds-btn-primary"}] and not r.get("selectorsAdd"))
        hover = rules[".ds-btn-primary:hover"]
        assert hover.get("background-color") != "transparent"
        assert hover["background"] == base["background"]
        assert hover["border-color"] == base["border-color"]


def test_overridden_colours_reach_the_gradient_hero_and_shadow():
    # A teal look on the startup preset kept violet-to-pink primary buttons, a
    # violet hero and a violet shadow: only the palette keys were replaced.
    import json

    from diagram_handlers.types.gui_design_system import (
        merge_theme_overrides, stylesheet_rules_from_tokens,
    )

    tokens = merge_theme_overrides("startup", {"primary": "#0f766e", "accent": "#14b8a6"})
    sheet = json.dumps(stylesheet_rules_from_tokens(tokens))
    for preset_colour in ("#6d28d9", "#ec4899", "109, 40, 217"):
        assert preset_colour not in sheet
    assert tokens["hero_bg"] == "linear-gradient(135deg, #0f766e 0%, #14b8a6 100%)"
    assert tokens["hero_text"] == "#ffffff"
    # An explicit hero wins, and a look that keeps the brand colours keeps the preset.
    kept = merge_theme_overrides("startup", {"primary": "#0f766e", "heroBackground": "#111827"})
    assert kept["hero_bg"] == "#111827"
    dark = merge_theme_overrides("startup", {"background": "#0b1020", "text": "#f8fafc"})
    assert dark["gradient"] == theme_tokens("startup")["gradient"]
    # A pale primary gets dark hero text.
    assert merge_theme_overrides("default", {"primary": "#fde68a"})["hero_text"] == "#0f172a"


def test_a_hero_not_drawn_in_the_brand_colours_keeps_its_look():
    # A primary override turned government's solid navy hero and health's light
    # pastel hero into a primary-to-accent gradient, and finance's gradient to
    # near-black into one to its accent: only a hero drawn in the preset's
    # primary / accent follows the new colours, and keeps its shape.
    from diagram_handlers.types.gui_design_system import merge_theme_overrides

    government = merge_theme_overrides("government", {"primary": "#0f766e"})
    assert government["hero_bg"] == "#0f766e"
    health = merge_theme_overrides("health", {"primary": "#0f766e"})
    assert (health["hero_bg"], health["hero_text"]) == (
        theme_tokens("health")["hero_bg"], theme_tokens("health")["hero_text"])
    finance = merge_theme_overrides("finance", {"primary": "#0f766e"})
    assert finance["hero_bg"] == "linear-gradient(135deg, #0f766e 0%, #1f2933 100%)"


@pytest.mark.parametrize("domain", DOMAINS)
def test_only_the_root_rule_holds_the_theme(domain):
    # :root declared --ds-primary while .ds-btn-primary repeated #2563eb: changing the variable changed nothing.
    theme = theme_tokens(domain)
    values = {*theme["palette"].values(), theme["radius"], theme["font"], theme["font_heading"]} - {"#ffffff"}
    for rule in stylesheet_rules(domain):
        if rule.get("selectorsAdd") == ":root":
            continue
        for prop, value in rule["style"].items():
            # A hero with a look of its own (health's pale wash) keeps its literal colours.
            if "hero" in str(rule) and "var(" not in value:
                continue
            literals = [v for v in values if v == value or (v.startswith("#") and v in value)]
            assert not literals, (rule, prop)


def test_label_on_a_pale_primary_colour_is_dark():
    from diagram_handlers.types.gui_design_system import merge_theme_overrides, stylesheet_rules_from_tokens

    rules = stylesheet_rules_from_tokens(merge_theme_overrides("default", {"primary": "#fde68a"}))
    root = next(r["style"] for r in rules if r.get("selectorsAdd") == ":root")
    button = next(r["style"] for r in rules if r.get("selectors") == [{"name": "ds-btn-primary"}])
    assert root["--ds-on-primary"] == "#0f172a"
    assert button["color"] == "var(--ds-on-primary)"


def test_stylesheet_css_is_the_rules_as_text():
    from diagram_handlers.types.gui_design_system import stylesheet_css

    css = stylesheet_css()
    assert ":root { --ds-primary: #2563eb;" in css
    assert "@media (max-width: 768px) { .ds-grid-2 { grid-template-columns: 1fr; } }" in css
    assert len(css.splitlines()) == len(stylesheet_rules("default"))


def _contrast_of_the_footer(rules):
    styles = {r.get("selectorsAdd") or r["selectors"][0]["name"]: r["style"] for r in rules}
    background, text = (
        styles[":root"][styles["ds-footer"][prop].removeprefix("var(").rstrip(")")] for prop in ("background-color", "color"))

    def luminance(color):
        channels = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in (c / 255 for c in _rgb(color))]
        return sum(share * v for share, v in zip((0.2126, 0.7152, 0.0722), channels))

    dark, light = sorted((luminance(background), luminance(text)))
    return background, (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("overrides", [
    {}, {"primary": "#14532d", "accent": "#f59e0b"}, {"primary": "#fde047"}, {"primary": "#14532d", "secondary": "#facc15"},
])
def test_the_footer_can_be_read_and_has_a_colour_of_the_brand(domain, overrides):
    """A green brand on the startup preset ended with a bright blue footer, its white text at a contrast of 2.8."""
    background, contrast = _contrast_of_the_footer(stylesheet_rules_from_tokens(merge_theme_overrides(domain, overrides)))
    assert contrast >= 3.5
    if "secondary" in overrides:
        assert background == overrides["secondary"]
    elif domain in ("startup", "health"):
        assert background == overrides.get("primary", THEMES[domain]["palette"]["primary"])
    else:
        assert background == THEMES[domain]["palette"]["secondary"]


def test_the_menu_shows_the_open_page_and_the_footer_its_links():
    rules = {r.get("selectorsAdd"): r["style"] for r in stylesheet_rules("default")}
    assert rules['.ds-nav a:not(.ds-btn)[aria-current="page"]'] == {"color": "var(--ds-primary)", "font-weight": "600"}
    assert rules[".ds-nav a:not([class])"] == rules[".ds-footer a:not([class])"] == {"color": "inherit"}
    # On its own light bar: in a hero it would take the hero's white
    nav = next(r["style"] for r in stylesheet_rules("default") if r.get("selectors") == [{"name": "ds-nav"}])
    assert (nav["color"], nav["background-color"]) == ("var(--ds-text)", "var(--ds-surface)")


@pytest.mark.parametrize("component", [
    handler._hero_component("Welcome", "Text", "Start"),
    handler._feature_list_component("Why", ["Fast"]),
    handler._content_component("About", "Text"),
    handler._dashboard_component({"title": "Numbers"}, None),
    handler._card_wrap("Books", {"tagName": "div"}),
    handler._stats_grid_component({"title": "Numbers"}, None),
    handler._two_column_component({"title": "Both"}, None),
], ids=lambda c: c["attributes"]["class"])
def test_a_built_section_takes_its_colours_from_the_theme(component):
    """On a dark theme these sections stayed white boxes with dark titles."""
    styles = []

    def collect(node):
        styles.extend(v for k, v in (node.get("style") or {}).items() if k != "box-shadow")
        for child in node.get("components") or []:
            collect(child)

    collect(component)
    assert any("var(--ds-" in str(v) for v in styles)
    assert [v for v in styles if "#" in str(v) and "var(--ds-" not in str(v)] == []


def test_the_buttons_of_a_hero_stand_out_from_it():
    """Blue on a blue hero, "Get started" had no visible edge."""
    rules = {r.get("selectorsAdd"): r["style"] for r in stylesheet_rules("default")}
    assert rules[".ds-hero .ds-btn-primary"] == {
        "background": "var(--ds-on-primary)", "border-color": "var(--ds-on-primary)", "color": "var(--ds-primary)",
    }
    assert rules[".ds-hero .ds-btn"]["background-color"] == "transparent"
    # A light hero keeps the buttons as they are
    light = {r.get("selectorsAdd"): r["style"] for r in stylesheet_rules("health")}
    assert light[".ds-hero .ds-btn-primary"]["color"] == "var(--ds-on-primary)"
    assert light[".ds-hero .ds-btn"]["background-color"] == "var(--ds-surface)"


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_content_of_a_hero_starts_where_the_page_content_starts(domain):
    tokens = THEMES[domain]
    main = handler._main_container([])["style"]
    rules = {r.get("selectorsAdd") or r["selectors"][0]["name"]: r["style"]
             for r in stylesheet_rules(domain) + handler._nav_rules(tokens)}
    inner = rules[".ds-hero > .ds-container, .ds-footer > .ds-container"]
    assert rules["ds-hero"]["padding-left"] == rules["ds-section"]["padding-left"]
    assert inner["padding-left"] == main["padding"].split()[1]
    assert inner["max-width"] == f"calc({main['max-width']} - 2 * {rules['ds-section']['padding-left']})"
