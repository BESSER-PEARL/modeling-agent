"""GUI No-Code builders: model scaffolding, CSS intake, colors and the basic sections (hero, features, content)."""

from __future__ import annotations

import copy
import logging
import re
from typing import Any

# The log name of the module this code came from, so log lines stay as they were.
logger = logging.getLogger("diagram_handlers.types.gui_nocode_diagram_handler")


DEFAULT_GUI_VERSION = "0.21.13"

# Complete-system JSON is the one generation path that produces very large
# multi-page output. The shared free-text budget (LLM_MAX_TOKENS_LARGE = 8192)
# truncates ambitious requests mid-stream — exactly the requests users care
# about — collapsing the whole app to a one-line "Welcome" stub. Give this
# path a much larger cap. Scoped here (this handler's _structured_max_tokens)
# so no other handler's budget changes.
GUI_COMPLETE_SYSTEM_MAX_TOKENS = 16384


# Chart colour palette (deterministic cycling)
_CHART_COLORS = [
    "#3498db",
    "#e74c3c",
    "#2ecc71",
    "#f39c12",
    "#9b59b6",
    "#1abc9c",
    "#e67e22",
    "#34495e",
    "#16a085",
    "#d35400",
]

# Pie / radial-bar palette — matches the drag-and-drop editor defaults
_PIE_COLORS = ["#00C49F", "#0088FE", "#FFBB28", "#FF8042", "#A569BD"]


def _clean_text(value: Any, fallback: str = "") -> str:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else fallback
    return fallback


def _human_label(name: Any) -> str:
    """A reader's label for a model name: ``dueDate`` / ``due_date`` -> ``Due date``."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", str(name or ""))
    words = re.sub(r"[_\-\s]+", " ", spaced).split()
    text = " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)
    return text[:1].upper() + text[1:]


def _coerce_numeric(value: Any) -> Any:
    """Best-effort convert a chart ``value`` to a number.

    ``GUISampleDataPoint.value`` is typed as ``str`` (so OpenAI strict
    structured outputs accept it), but charts expect numbers. Convert
    numeric-looking strings to int/float; leave non-numeric values as-is.
    """
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return value
        try:
            if "." in text or "e" in text.lower():
                return float(text)
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return value
    return value


def _sanitize_page_name(value: Any, fallback: str = "Page") -> str:
    label = _clean_text(value, fallback=fallback)
    if not label:
        return fallback
    label = re.sub(r"\s+", " ", label)
    return label[:40]


def _main_container(children: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap a list of section components inside a centered <main> container."""
    return {
        "tagName": "main",
        "attributes": {"class": "assistant-main"},
        "style": {
            "max-width": "1200px",
            "margin": "0 auto",
            "padding": "24px 16px",
        },
        "components": children,
    }


_FULL_WIDTH_CLASSES = {
    "assistant-hero",
    "assistant-footer",
    "assistant-nav-header",
    "ds-hero",
    "ds-footer",
    "ds-nav",
}


def _is_full_width(comp: dict[str, Any]) -> bool:
    """Hero, nav and footer bands span the page; other sections sit in <main>."""
    return bool(set(_classes_of(comp)) & _FULL_WIDTH_CLASSES) or comp.get("tagName") in ("nav", "footer")


def _is_main(comp: Any) -> bool:
    return isinstance(comp, dict) and (comp.get("tagName") == "main" or "assistant-main" in _classes_of(comp))


def _is_footer(comp: Any) -> bool:
    return isinstance(comp, dict) and (
        comp.get("tagName") == "footer" or bool({"assistant-footer", "ds-footer"} & set(_classes_of(comp)))
    )


def _band_kind(comp: Any) -> str | None:
    """``nav`` or ``footer`` for a page band, as the editor's Add Page reads it; else None."""
    if not isinstance(comp, dict):
        return None
    tag = comp.get("tagName")
    if (
        tag == "nav"
        or {"ds-nav", "assistant-nav-header"} & set(_classes_of(comp))
        # A header with a heading is a hero that holds the menu, not the menu.
        or (tag == "header" and _navs(comp) and not _section_has_heading(comp))
    ):
        return "nav"
    return "footer" if _is_footer(comp) else None


def _page_band(wrapper: dict[str, Any], kind: str) -> tuple[list[Any], dict[str, Any]] | None:
    """``(parent_list, band)`` for the page's first nav or footer band, else None.

    Only a top-level band counts: a nav inside <main> (breadcrumbs, tabs) is
    content. The menu inside a top-level hero <header> is the nav band, and
    so is the nav beside <main> in a Basic CRUD app shell."""
    top = wrapper.get("components")
    if not isinstance(top, list):
        return None
    shell = _page_shell(wrapper)
    band = next(
        (
            (parent, comp)
            for parent in [top] + ([shell["components"]] if shell else [])
            for comp in parent
            if comp is not shell and _band_kind(comp) == kind
        ),
        None,
    )
    if band or kind != "nav":
        return band
    for comp in top:
        if isinstance(comp, dict) and comp.get("tagName") == "header" and _navs(comp):
            menu = _navs(comp)[0]
            return next(
                (node["components"], menu)
                for node in _walk_nodes(comp)
                if any(child is menu for child in node.get("components") or [])
            )
    return None


def _new_page_wrapper(model: dict[str, Any]) -> dict[str, Any]:
    """An empty page canvas with the style of the model's first page, so a new
    page wears the app's theme."""
    wrapper = _default_wrapper_component()
    for page in model.get("pages") or []:
        frames = page.get("frames") if isinstance(page, dict) else None
        component = (
            frames[0].get("component") if isinstance(frames, list) and frames and isinstance(frames[0], dict) else None
        )
        if isinstance(component, dict) and isinstance(component.get("style"), dict):
            wrapper["style"] = copy.deepcopy(component["style"])
            break
    return wrapper


# Characters of section markup the modify prompt may carry (about 10k tokens).
_SECTION_SOURCE_BUDGET = 40_000


_CSS_BLOCK_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
# One top-level block: a single-level @media block, or a plain rule.
_CSS_TOP_LEVEL_RE = re.compile(
    r"@media(?P<media>[^{]+)\{(?P<rules>(?:[^{}]*\{[^{}]*\})*)\s*\}"
    r"|(?P<selector>[^{}]+)\{(?P<body>[^{}]*)\}",
    re.DOTALL,
)
_SAFE_SELECTOR_RE = re.compile(r"^[.#a-zA-Z][-\w\s.,:#>()\[\]='\"*+~^$|]*$")
_MAX_LLM_CSS_RULES = 160


def _parse_llm_css(css: Any) -> list[dict[str, Any]]:
    """Parse an LLM-authored stylesheet into GrapesJS style-rule dicts.

    Supports plain rules and single-level @media blocks. The stylesheet is the
    LLM's creative escape hatch beyond the ds-* kit; safety comes first — one
    forbidden token (@import / url() / expression / javascript:) voids the
    WHOLE sheet (the ds baseline still styles the page), and malformed pieces
    are silently dropped, never raised.
    """
    rules: list[dict[str, Any]] = []
    over_cap = 0
    if not isinstance(css, str) or not css.strip():
        return rules
    text = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    if re.search(r"@import|url\s*\(|expression\s*\(|javascript:|</", text, re.IGNORECASE):
        logger.warning("[GUINoCode] LLM stylesheet rejected (forbidden token)")
        return rules

    def parse_decls(body: str) -> dict[str, str]:
        style: dict[str, str] = {}
        for decl in body.split(";"):
            if ":" not in decl:
                continue
            prop, _, value = decl.partition(":")
            prop, value = prop.strip(), value.strip()
            if prop and value and re.match(r"^[-a-zA-Z]+$", prop):
                style[prop] = value
        return style

    def add_rule(selector: str, body: str, media: str | None = None) -> None:
        selector = selector.strip()
        if not selector or not _SAFE_SELECTOR_RE.match(selector):
            return
        style = parse_decls(body)
        if not style:
            return
        if len(rules) >= _MAX_LLM_CSS_RULES:
            nonlocal over_cap
            over_cap += 1
            return
        rule: dict[str, Any] = {"selectors": [], "selectorsAdd": selector, "style": style}
        if media:
            rule["atRuleType"] = "media"
            rule["mediaText"] = media
        rules.append(rule)

    # Source order is kept: a media rule only wins over the base rule it
    # refines (equal specificity) when it comes after it.
    for match in _CSS_TOP_LEVEL_RE.finditer(text):
        if match.group("media") is not None:
            media_text = match.group("media").strip()
            for sel, body in _CSS_BLOCK_RE.findall(match.group("rules")):
                add_rule(sel, body, media=media_text)
        elif not match.group("selector").strip().startswith("@"):
            add_rule(match.group("selector"), match.group("body"))
    if over_cap:
        logger.warning(
            "[GUINoCode] LLM stylesheet cut at %d rules: the last %d rule(s) are not applied",
            _MAX_LLM_CSS_RULES,
            over_cap,
        )
    return rules


_REPEAT_COLUMNS_RE = re.compile(r"^repeat\(\s*(\d+)\s*,")


def _grid_column_count(value: Any) -> int:
    """The columns a ``grid-template-columns`` value lays out: ``repeat(N, …)``
    or one per track. 0 when the count depends on the width (auto-fill,
    auto-fit) or there is no explicit grid."""
    text = _clean_text(value)
    match = _REPEAT_COLUMNS_RE.match(text)
    if match:
        return int(match.group(1))
    if not text or "repeat(" in text or text == "none":
        return 0
    text = re.sub(r"\[[^\]]*\]", " ", text)
    while "(" in text:
        stripped = re.sub(r"\([^()]*\)", "", text)
        if stripped == text:
            return 0
        text = stripped
    return len(text.split())


def _rule_class_names(rule: dict[str, Any]) -> list[str]:
    """The classes a rule targets on their own: its class selectors, or the
    ``.name`` parts of its raw selector list. A compound selector
    (``.a .b``, ``.a.b``) names none."""
    names = [s.get("name") if isinstance(s, dict) else s for s in rule.get("selectors") or []]
    if not names:
        parts = [p.strip() for p in str(rule.get("selectorsAdd") or "").split(",")]
        names = [p[1:] for p in parts if re.fullmatch(r"\.[\w-]+", p)]
    elif len(names) > 1:
        return []
    return [n for n in names if isinstance(n, str)]


def _grid_columns_by_class(styles: list[dict[str, Any]]) -> dict[str, int]:
    """Columns of each class a plain (non-media) rule makes a grid, in source
    order: a later rule overrides an earlier one."""
    display: dict[str, str] = {}
    columns: dict[str, int] = {}
    for rule in styles:
        if not isinstance(rule, dict) or rule.get("atRuleType") or rule.get("mediaText"):
            continue
        style = rule.get("style") if isinstance(rule.get("style"), dict) else {}
        for name in _rule_class_names(rule):
            if "display" in style:
                display[name] = str(style["display"]).strip()
            if "grid-template-columns" in style:
                columns[name] = _grid_column_count(style["grid-template-columns"])
    return {name: count for name, count in columns.items() if count and display.get(name) in ("grid", "inline-grid")}


def _fit_rules(source: str, name: str, count: int, styles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rules of class *name*: *count* columns, then a copy of every media rule
    that sets the columns of class *source*, in source order and capped at
    *count*, so the narrow-screen layout of *source* still applies."""
    fit = f"repeat({count}, minmax(0, 1fr))"
    rules: list[dict[str, Any]] = [{"selectors": [{"name": name}], "style": {"grid-template-columns": fit}}]
    for rule in styles:
        style = rule.get("style") if isinstance(rule, dict) else None
        if (
            not isinstance(style, dict)
            or not rule.get("mediaText")
            or "grid-template-columns" not in style
            or source not in _rule_class_names(rule)
        ):
            continue
        value = style["grid-template-columns"]
        rules.append(
            {
                "selectors": [{"name": name}],
                "atRuleType": rule.get("atRuleType") or "media",
                "mediaText": rule["mediaText"],
                "style": {"grid-template-columns": fit if _grid_column_count(value) > count else value},
            }
        )
    return rules


def _add_class(node: dict[str, Any], name: str) -> None:
    attrs = node.get("attributes")
    if isinstance(attrs, dict) and isinstance(attrs.get("class"), str):
        attrs["class"] = f"{attrs['class']} {name}".strip()
    elif isinstance(node.get("classes"), list):
        node["classes"].append(name)
    else:
        node["attributes"] = {**(attrs if isinstance(attrs, dict) else {}), "class": name}


def _fit_nested_grids(pages: list[dict[str, Any]], styles: list[dict[str, Any]]) -> int:
    """Give a multi-column grid placed in a cell of another multi-column grid
    no more columns than it has children.

    An N-column grid holding one card inside each column of another grid
    squeezes the card to 1/N of a column (a 3-in-3 nesting leaves ~50 px, with
    the text wrapping per word). A grid whose columns come from a class gets a
    class ``<class>--fit-<k>`` with k columns, appended to *styles* with a copy
    of that class's media rules, so it still falls back to the class's narrow
    layout on a phone. A grid whose columns are its own inline style gets k
    inline columns: nothing responsive applied to it before either.

    Limits: columns set by a compound selector (``.a .b``) are not counted, so
    such a grid is left alone, and a compound rule that sets them outranks the
    fit class. Media rules of the grid's other classes are not copied.
    Returns the number of grids changed."""
    by_class = _grid_columns_by_class(styles)
    added: set[str] = set()
    fitted = 0

    def columns(node: dict[str, Any]) -> tuple[int, str | None]:
        """(columns, the class they come from or None for the inline style)."""
        style = node.get("style") if isinstance(node.get("style"), dict) else {}
        source = max(_classes_of(node), key=lambda c: by_class.get(c, 0), default=None)
        from_class = by_class.get(source, 0) if source else 0
        display = str(style.get("display", "")).strip()
        if display and display not in ("grid", "inline-grid"):
            return 0, None
        if style.get("grid-template-columns"):
            return (_grid_column_count(style["grid-template-columns"]) if display or from_class else 0), None
        return from_class, source

    def walk(node: Any, parent_columns: int) -> None:
        nonlocal fitted
        if not isinstance(node, dict):
            return
        children = [c for c in node.get("components") or [] if isinstance(c, dict) and c.get("type") != "textnode"]
        own, source = columns(node)
        count = len(children)
        if parent_columns >= 2 and own > count >= 1:
            if source:
                name = f"{source}--fit-{count}"
                if name not in added:
                    styles.extend(_fit_rules(source, name, count, styles))
                    added.add(name)
                _add_class(node, name)
            else:
                node["style"]["grid-template-columns"] = f"repeat({count}, minmax(0, 1fr))"
            own = count
            fitted += 1
        for child in children:
            walk(child, own)

    for page in pages:
        for frame in page.get("frames") or []:
            if isinstance(frame, dict):
                walk(frame.get("component"), 0)
    return fitted


def _default_wrapper_component(tokens: dict[str, Any] | None = None) -> dict[str, Any]:
    # The page canvas takes its ground from the THEME, not from constants —
    # a teal app must not sit on a foreign gray/Inter base.
    palette = (tokens or {}).get("palette", {})
    return {
        "type": "wrapper",
        "style": {
            "background-color": palette.get("background", "#f8fafc"),
            "font-family": (tokens or {}).get("font", "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"),
            "color": palette.get("text", "#1e293b"),
            "min-height": "100vh",
        },
        "stylable": [
            "background",
            "background-color",
            "background-image",
            "background-repeat",
            "background-attachment",
            "background-position",
            "background-size",
        ],
        "components": [],
        "head": {"type": "head"},
        "docEl": {"tagName": "html"},
    }


def _default_gui_model() -> dict[str, Any]:
    return {
        "pages": [
            {
                "name": "Home",
                "frames": [
                    {
                        "component": _default_wrapper_component(),
                    }
                ],
            }
        ],
        "styles": [],
        "assets": [],
        "symbols": [],
        "version": DEFAULT_GUI_VERSION,
    }


def _normalize_gui_model(candidate: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(candidate, dict):
        return _default_gui_model()

    model = copy.deepcopy(candidate)
    pages = model.get("pages")
    if not isinstance(pages, list):
        pages = []
    model["pages"] = pages
    model["styles"] = model.get("styles") if isinstance(model.get("styles"), list) else []
    model["assets"] = model.get("assets") if isinstance(model.get("assets"), list) else []
    model["symbols"] = model.get("symbols") if isinstance(model.get("symbols"), list) else []
    model["version"] = model.get("version") if isinstance(model.get("version"), str) else DEFAULT_GUI_VERSION

    if not pages:
        model["pages"] = _default_gui_model()["pages"]

    return model


def _ensure_page_wrapper(page: dict[str, Any]) -> dict[str, Any]:
    frames = page.get("frames")
    if not isinstance(frames, list) or not frames:
        frames = [{"component": _default_wrapper_component()}]
        page["frames"] = frames

    first_frame = frames[0]
    if not isinstance(first_frame, dict):
        first_frame = {"component": _default_wrapper_component()}
        frames[0] = first_frame

    component = first_frame.get("component")
    if not isinstance(component, dict):
        component = _default_wrapper_component()
        first_frame["component"] = component

    components = component.get("components")
    if not isinstance(components, list):
        component["components"] = []

    return component


# ----------------------------------------------------------------------
# Page / section lookup + edit helpers (used by generate_modification)
# ----------------------------------------------------------------------

# Common CSS color names → hex, so requests like "make it red" map to a
# concrete value. Anything already looking like a CSS color is passed through.
_NAMED_COLORS = {
    "red": "#e74c3c",
    "blue": "#2563eb",
    "green": "#2ecc71",
    "yellow": "#f1c40f",
    "orange": "#e67e22",
    "purple": "#9b59b6",
    "pink": "#ff69b4",
    "teal": "#1abc9c",
    "cyan": "#00bcd4",
    "black": "#111827",
    "white": "#ffffff",
    "gray": "#6b7280",
    "grey": "#6b7280",
    "navy": "#1e3a5f",
    "indigo": "#4f46e5",
    "violet": "#8b5cf6",
    "brown": "#92400e",
    "gold": "#d4af37",
    "silver": "#c0c0c0",
    "maroon": "#800000",
    "lime": "#84cc16",
    "magenta": "#d946ef",
}


def _resolve_color(value: Any) -> str | None:
    """Resolve a color name or CSS color to a concrete CSS color string."""
    text = _clean_text(value)
    if not text:
        return None
    lowered = text.lower()
    # A palette name resolves; hex, rgb, hsl and CSS color names pass through.
    return _NAMED_COLORS.get(lowered, text)


def _classes_of(node: dict[str, Any]) -> list[str]:
    """A component's classes: ``attributes.class`` as the agent writes it, and
    ``classes`` (names or ``{"name": ...}``) as the editor saves it."""
    attrs = node.get("attributes")
    cls = attrs.get("class") if isinstance(attrs, dict) else None
    names = cls.split() if isinstance(cls, str) else []
    for item in node.get("classes") or []:
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name not in names:
            names.append(name)
    return names


def _iter_section_components(wrapper: dict[str, Any]):
    """Yield ``(parent_list, index, component)`` for every top-level section.

    Sections live either directly under the page wrapper or one level deep
    inside an ``assistant-main`` container. This flattens both so callers can
    edit, remove, or reorder a section regardless of nesting.
    """
    top = wrapper.get("components")
    if not isinstance(top, list):
        return
    shell = _page_shell(wrapper)

    def _each(items: list[Any]):
        for comp in list(items):
            if not isinstance(comp, dict):
                continue
            if _is_main(comp) or comp is shell:
                inner = comp.get("components")
                if isinstance(inner, list):
                    yield from _each(inner)
            else:
                yield items, items.index(comp), comp

    yield from _each(top)


def _page_shell(wrapper: dict[str, Any]) -> dict[str, Any] | None:
    """The app shell of a Basic CRUD page: the top-level element that holds
    the page's ``<nav>`` next to its ``<main>``; else None."""
    for comp in wrapper.get("components") or []:
        kids = comp.get("components") if isinstance(comp, dict) and not _is_main(comp) else None
        if (
            isinstance(kids, list)
            and any(_is_main(k) for k in kids)
            and any(isinstance(k, dict) and k.get("tagName") == "nav" for k in kids)
        ):
            return comp
    return None


def _heading_text(node: Any) -> str:
    """Text of the first h1-h3 that *node* is or holds, else ``""``. A heading
    typed in the editor keeps its text in text nodes, not in ``content``."""
    if not isinstance(node, dict):
        return ""
    if node.get("tagName") in ("h1", "h2", "h3"):
        return _node_text(node)
    for child in node.get("components") or []:
        text = _heading_text(child)
        if text:
            return text
    return ""


def _section_label(comp: dict[str, Any]) -> str:
    """Human label for a section: its first heading, else its widget title,
    its type class, or the start of its text."""
    attrs = comp.get("attributes") if isinstance(comp.get("attributes"), dict) else {}
    return (
        _heading_text(comp)
        or _clean_text(attrs.get("chart-title") or attrs.get("metric-title"))
        or _section_type(comp).replace("-", " ").strip()
        or _node_text(comp)[:40].strip()
        or "section"
    )


def _section_type(comp: dict[str, Any]) -> str:
    return " ".join(_classes_of(comp)).replace("assistant-", "")


def _set_section_heading(comp: dict[str, Any], new_title: str) -> bool:
    """Replace the first heading's text in a section. Returns True if changed."""
    if not isinstance(comp, dict):
        return False
    if comp.get("tagName") in ("h1", "h2", "h3"):
        if comp.get("components"):
            # Typed in the editor: the title is in text nodes.
            comp.pop("content", None)
            comp["components"] = [{"type": "textnode", "content": new_title}]
        else:
            comp["content"] = new_title
        return True
    return any(_set_section_heading(child, new_title) for child in comp.get("components") or [])


def _match_section(comp: dict[str, Any], query: str) -> bool:
    """Does *comp* match the user's section reference (by heading or type)?"""
    q = _clean_text(query).lower()
    if not q:
        return False
    label = _section_label(comp).lower()
    if q in label:
        return True
    # A label taken from the classes is no name the query can contain:
    # 'the FAQ section' must not match a heading-less 'section'.
    if _section_has_heading(comp) and label in q:
        return True
    section_type = _section_type(comp)
    return bool(section_type) and q in section_type


def _hero_component(title: str, body: str, cta_label: str) -> dict[str, Any]:
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-hero"},
        "style": {
            "padding": "64px 48px",
            "background": "linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%)",
            "color": "#ffffff",
            "border-radius": "16px",
            "margin": "24px",
            "text-align": "center",
        },
        "components": [
            {
                "tagName": "h1",
                "content": title,
                "style": {
                    "margin": "0 0 16px 0",
                    "font-size": "2.25rem",
                    "font-weight": "800",
                    "letter-spacing": "-0.02em",
                    "line-height": "1.2",
                },
            },
            {
                "tagName": "p",
                "content": body,
                "style": {
                    "margin": "0 auto 28px auto",
                    "font-size": "1.1rem",
                    "line-height": "1.6",
                    "max-width": "600px",
                    "opacity": "0.9",
                },
            },
            {
                "tagName": "button",
                "content": cta_label,
                "attributes": {"class": "assistant-cta"},
                "style": {
                    "padding": "12px 28px",
                    "border": "none",
                    "border-radius": "10px",
                    "font-weight": "600",
                    "font-size": "1rem",
                    "background-color": "#ffffff",
                    "color": "#2563eb",
                    "cursor": "pointer",
                    "box-shadow": "0 2px 8px rgba(0,0,0,0.15)",
                },
            },
        ],
    }


def _feature_list_component(title: str, items: list[str]) -> dict[str, Any]:
    cleaned_items = [item for item in (item.strip() for item in items if isinstance(item, str)) if item]
    if not cleaned_items:
        cleaned_items = ["Feature 1", "Feature 2", "Feature 3"]

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-features"},
        "style": {
            "padding": "32px",
            "background-color": "#ffffff",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid #f1f5f9",
        },
        "components": [
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "margin": "0 0 18px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                },
            },
            {
                "tagName": "ul",
                "style": {"padding-left": "20px", "margin": "0"},
                "components": [
                    {
                        "tagName": "li",
                        "content": item,
                        "style": {
                            "margin": "10px 0",
                            "color": "#334155",
                            "line-height": "1.5",
                        },
                    }
                    for item in cleaned_items
                ],
            },
        ],
    }


def _content_component(title: str, body: str) -> dict[str, Any]:
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-content"},
        "style": {
            "padding": "32px",
            "background-color": "#ffffff",
            "border": "1px solid #f1f5f9",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
        },
        "components": [
            {
                "tagName": "h2",
                "content": title,
                "style": {
                    "margin": "0 0 12px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "#0f172a",
                },
            },
            {
                "tagName": "p",
                "content": body,
                "style": {
                    "margin": "0",
                    "line-height": "1.6",
                    "color": "#475569",
                },
            },
        ],
    }


_AGGREGATIONS = {
    "count": "count",
    "sum": "sum",
    "total": "sum",
    "avg": "avg",
    "average": "avg",
    "mean": "avg",
    "min": "min",
    "minimum": "min",
    "max": "max",
    "maximum": "max",
}


def _aggregation(value: Any) -> str | None:
    """The aggregation *value* names (count/sum/avg/min/max), else ``None``."""
    return _AGGREGATIONS.get(_clean_text(value).lower())


def _page_route(name: Any) -> str:
    """The route BESSER derives from a page name: ``/`` and the name in lower
    case, each run of characters that are not letters, digits or ``_`` as one
    ``-`` (``Q&A / Help`` -> ``/q-a-help``). Any other spelling of a route is
    redirected to the start page."""
    return "/" + re.sub(r"[^\w]+", "-", _clean_text(name).lower()).strip("-")


# A stored route BESSER keeps as is: letters, digits, "_" and "-" in each segment.
_STORED_ROUTE_RE = re.compile(r"(?:/[\w-]+)+")


def _model_page_routes(pages: list[dict[str, Any]]) -> list[str]:
    """The route of each page, in page order, as BESSER assigns them: the
    page's stored ``route_path`` when it is URL-safe and not taken, else the
    route of its name (``Page_<n>`` without a name, ``Screen_<n>`` with a
    blank one); ``/page-<n>`` when that leaves no route, and ``-2``, ``-3``,
    ... for a route already taken. Pages are taken in id order."""
    routes: dict[int, str] = {}
    for position in sorted(range(len(pages)), key=lambda i: (str(pages[i].get("id") or ""), i)):
        page = pages[position]
        stored = str(page.get("route_path") or "")
        route = stored if _STORED_ROUTE_RE.fullmatch(stored) and stored not in routes.values() else ""
        route = route or _page_route(page.get("name", f"Page_{position + 1}") or f"Screen_{position + 1}")
        if route == "/":
            route = f"/page-{position + 1}"
        base, suffix = route, 1
        while route in routes.values():
            suffix += 1
            route = f"{base}-{suffix}"
        routes[position] = route
    return [routes[i] for i in range(len(pages))]


def _page_routes(names: list[Any]) -> list[str]:
    """The route of each page of a new design, in page order."""
    return _model_page_routes([{"name": name} for name in names])


def _slug(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")


def _navs(node: Any) -> list[dict[str, Any]]:
    """Outermost ``<nav>`` elements under *node*."""
    if not isinstance(node, dict):
        return []
    if node.get("tagName") == "nav":
        return [node]
    return [n for child in node.get("components") or [] for n in _navs(child)]


def _walk_nodes(node: Any):
    """*node* and every component under it."""
    if isinstance(node, dict):
        yield node
        for child in node.get("components") or []:
            yield from _walk_nodes(child)


def _node_text(node: Any) -> str:
    """All visible text under *node*, whitespace-collapsed."""
    parts: list[str] = []

    def _walk(n: Any) -> None:
        if not isinstance(n, dict):
            return
        if isinstance(n.get("content"), str):
            parts.append(n["content"])
        for child in n.get("components") or []:
            _walk(child)

    _walk(node)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _section_has_heading(node: dict[str, Any]) -> bool:
    """True if *node* is or holds an h1/h2/h3 with text: the heading
    ``_section_label`` reads and the edit-ops match on."""
    return bool(_heading_text(node))
