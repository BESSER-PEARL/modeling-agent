"""
GUI No-Code Diagram Handler
Handles generation of GUINoCodeDiagram models for GrapesJS-based editor.
"""

from __future__ import annotations

import copy
import itertools
import json
import re
import logging
import unicodedata
from datetime import datetime
from decimal import Decimal
from html import escape as _html_escape
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple

from ..core.base_handler import BaseDiagramHandler, ModelRefusal
from .gui_html_converter import (
    TEXT_FLATTENED_TAGS,
    addresses_in,
    components_to_html,
    html_to_components,
    is_unsafe_css_value,
    restore_kept,
    lift_actions_from_text,
    lift_controls_from_labels,
    splice_widget,
    text_fields,
)
from .gui_design_system import (
    stylesheet_rules_from_tokens,
    merge_theme_overrides,
    theme_tokens,
    block_exemplars,
    pick_domain,
    _hex_to_rgba,
)
from .gui_form_wording import is_search_name, label_words, says_nothing, search_wording, signs_in
from .gui_sign_in import (
    LOGIN_TYPE, SIGN_IN_TITLE, change_login, login_component, login_problems, moves_login, names_login, restate_login,
    ways_in_words, ways_of,
)
from .gui_theme_edit import change_theme, readable_text, reads_on, resolve_color, resolve_theme, rule_key
from llm.model_config import (
    MODEL_GENERATION_GUI,
    MODEL_GENERATION_SMALL,
    MODEL_REASONING,
)
from prompts import gui as gui_prompts
from schemas import (
    AuthoredSystemGUISpec,
    GUIModificationBatchSpec,
)
from utilities.class_metadata import format_class_metadata_for_prompt, is_password_field
from protocol.actions import Action, assistant_message, model_reply

logger = logging.getLogger(__name__)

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
    "#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6",
    "#1abc9c", "#e67e22", "#34495e", "#16a085", "#d35400",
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


def _main_container(children: List[Dict[str, Any]]) -> Dict[str, Any]:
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
    "assistant-hero", "assistant-footer", "assistant-nav-header",
    "ds-hero", "ds-footer", "ds-nav",
}


def _is_full_width(comp: Dict[str, Any]) -> bool:
    """Hero, nav and footer bands span the page; other sections sit in <main>."""
    return bool(set(_classes_of(comp)) & _FULL_WIDTH_CLASSES) or comp.get("tagName") in ("nav", "footer")


def _is_main(comp: Any) -> bool:
    return isinstance(comp, dict) and (comp.get("tagName") == "main" or "assistant-main" in _classes_of(comp))


def _is_footer(comp: Any) -> bool:
    return isinstance(comp, dict) and (
        comp.get("tagName") == "footer"
        or bool({"assistant-footer", "ds-footer"} & set(_classes_of(comp)))
    )


def _band_kind(comp: Any) -> Optional[str]:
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


def _page_band(wrapper: Dict[str, Any], kind: str) -> Optional[Tuple[List[Any], Dict[str, Any]]]:
    """``(parent_list, band)`` for the page's first nav or footer band, else None.

    Only a top-level band counts: a nav inside <main> (breadcrumbs, tabs) is
    content. The menu inside a top-level hero <header> is the nav band, and
    so is the nav beside <main> in a Basic CRUD app shell."""
    top = wrapper.get("components")
    if not isinstance(top, list):
        return None
    shell = _page_shell(wrapper)
    band = next(
        ((parent, comp) for parent in [top] + ([shell["components"]] if shell else [])
         for comp in parent if comp is not shell and _band_kind(comp) == kind),
        None,
    )
    if band or kind != "nav":
        return band
    for comp in top:
        if isinstance(comp, dict) and comp.get("tagName") == "header" and _navs(comp):
            menu = _navs(comp)[0]
            return next(
                (node["components"], menu) for node in _walk_nodes(comp)
                if any(child is menu for child in node.get("components") or [])
            )
    return None


def _new_page_wrapper(model: Dict[str, Any]) -> Dict[str, Any]:
    """An empty page canvas with the style of the model's first page, so a new
    page wears the app's theme."""
    wrapper = _default_wrapper_component()
    for page in model.get("pages") or []:
        frames = page.get("frames") if isinstance(page, dict) else None
        component = frames[0].get("component") if isinstance(frames, list) and frames and isinstance(frames[0], dict) else None
        if isinstance(component, dict) and isinstance(component.get("style"), dict):
            wrapper["style"] = copy.deepcopy(component["style"])
            break
    return wrapper


# Characters of section markup the modify prompt may carry (about 10k tokens).
_SECTION_SOURCE_BUDGET = 40_000

_CSS_BLOCK_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")
# One top-level block: a single-level @media block, an animation, or a plain rule.
_CSS_TOP_LEVEL_RE = re.compile(
    r"@media(?P<media>[^{]+)\{(?P<rules>(?:[^{}]*\{[^{}]*\})*)\s*\}"
    r"|@(?:-webkit-)?keyframes\s+(?P<frames>[-\w]+)\s*\{(?P<steps>(?:[^{}]*\{[^{}]*\})*)\s*\}"
    r"|(?P<selector>[^{}]+)\{(?P<body>[^{}]*)\}",
    re.DOTALL,
)
_SAFE_SELECTOR_RE = re.compile(
    r"^(?:[.#a-zA-Z][-\w\s.,:#>()\[\]='\"*+~^$|]*|:root|\*(?:\s*,\s*\*?::?(?:before|after))*)$"
)
_KEYFRAME_STEP_RE = re.compile(r"^(?:from|to|[\d.]+%)(?:\s*,\s*(?:from|to|[\d.]+%))*$", re.IGNORECASE)
# What may hold a '{', '}' or ';' that is not one of the stylesheet's own.
_CSS_OPAQUE_RE = re.compile(
    r"/\*.*?(?:\*/|$)|url\(\s*(?:\"[^\"]*\"|'[^']*'|[^\"')]*)\s*\)|\"[^\"\n]*\"|'[^'\n]*'",
    re.DOTALL | re.IGNORECASE,
)
_CSS_STATEMENT_RE = re.compile(r"@(?:import|charset|namespace)\b[^;{}]*;?", re.IGNORECASE)
_MAX_LLM_CSS_RULES = 160


def _parse_llm_css(css: Any) -> List[Dict[str, Any]]:
    """Parse an LLM-authored stylesheet into GrapesJS style-rule dicts.

    Supports plain rules, single-level @media blocks and @keyframes. The
    stylesheet is the LLM's creative escape hatch beyond the ds-* kit; safety
    comes first — a declaration that loads or runs something (an external
    url(), expression(), javascript:) and @import are left out, and malformed
    pieces are silently dropped, never raised.
    """
    rules: List[Dict[str, Any]] = []
    blocks = over_cap = 0
    if not isinstance(css, str) or not css.strip():
        return rules
    opaque: List[str] = []
    refused: List[str] = []

    def hide(match: "re.Match[str]") -> str:
        if match.group(0).startswith("/*"):
            return ""
        opaque.append(match.group(0))
        return f"\x00{len(opaque) - 1}\x00"

    def shown(part: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: opaque[int(m.group(1))], part)

    text = _CSS_STATEMENT_RE.sub("", _CSS_OPAQUE_RE.sub(hide, css.replace("\x00", "")))

    def parse_decls(body: str) -> Dict[str, str]:
        style: Dict[str, str] = {}
        for decl in body.split(";"):
            if ":" not in decl:
                continue
            prop, _, value = decl.partition(":")
            prop = prop.strip()
            # An escape outside a string could spell a word this looks for
            escaped = "\\" in value
            value = shown(value).strip()
            if escaped or is_unsafe_css_value(value):
                refused.append(prop)
            elif value and re.match(r"^-{0,2}[a-zA-Z][-\w]*$", prop):
                style[prop] = value
        return style

    def add_rule(selector: str, body: str, media: Optional[str] = None) -> None:
        nonlocal blocks, over_cap
        selector = shown(selector).strip()
        if not selector or not _SAFE_SELECTOR_RE.match(selector) or "</" in (media or ""):
            return
        style = parse_decls(body)
        if not style:
            return
        if blocks >= _MAX_LLM_CSS_RULES:
            over_cap += 1
            return
        blocks += 1
        rule: Dict[str, Any] = {"selectors": [], "selectorsAdd": selector, "style": style}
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
        elif match.group("frames") is not None:
            steps = [
                (sel.strip().lower(), parse_decls(body)) for sel, body in _CSS_BLOCK_RE.findall(match.group("steps"))
            ]
            if blocks >= _MAX_LLM_CSS_RULES:
                over_cap += 1
                continue
            blocks += 1  # an animation is kept or cut whole
            rules += [
                {"selectors": [], "selectorsAdd": sel, "style": style,
                 "atRuleType": "keyframes", "mediaText": match.group("frames")}
                for sel, style in steps if style and _KEYFRAME_STEP_RE.match(sel)
            ]
        elif not match.group("selector").strip().startswith("@"):
            add_rule(match.group("selector"), match.group("body"))
    if refused:
        logger.warning("[GUINoCode] LLM stylesheet: %d unsafe declaration(s) left out", len(refused))
    if over_cap:
        logger.warning(
            "[GUINoCode] LLM stylesheet cut at %d rules: the last %d rule(s) are not applied",
            _MAX_LLM_CSS_RULES, over_cap,
        )
    return rules


def _move_theme_values(authored: List[Dict[str, Any]], styles: List[Dict[str, Any]]) -> None:
    """Move ``--ds-*`` values an authored ``:root`` sets into the one that holds the theme."""
    theme = next((r["style"] for r in styles if r.get("selectorsAdd") == ":root"), None)
    for rule in authored if theme is not None else []:
        if rule["selectorsAdd"] == ":root" and not rule.get("atRuleType"):
            for name in [n for n in rule["style"] if n.startswith("--ds-")]:
                theme[name] = rule["style"].pop(name)
    authored[:] = [r for r in authored if r["style"]]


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


def _rule_class_names(rule: Dict[str, Any]) -> List[str]:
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


def _grid_columns_by_class(styles: List[Dict[str, Any]]) -> Dict[str, int]:
    """Columns of each class a plain (non-media) rule makes a grid, in source
    order: a later rule overrides an earlier one."""
    display: Dict[str, str] = {}
    columns: Dict[str, int] = {}
    for rule in styles:
        if not isinstance(rule, dict) or rule.get("atRuleType") or rule.get("mediaText"):
            continue
        style = rule.get("style") if isinstance(rule.get("style"), dict) else {}
        for name in _rule_class_names(rule):
            if "display" in style:
                display[name] = str(style["display"]).strip()
            if "grid-template-columns" in style:
                columns[name] = _grid_column_count(style["grid-template-columns"])
    return {
        name: count for name, count in columns.items()
        if count and display.get(name) in ("grid", "inline-grid")
    }


def _fit_rules(source: str, name: str, count: int, styles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rules of class *name*: *count* columns, then a copy of every media rule
    that sets the columns of class *source*, in source order and capped at
    *count*, so the narrow-screen layout of *source* still applies."""
    fit = f"repeat({count}, minmax(0, 1fr))"
    rules: List[Dict[str, Any]] = [
        {"selectors": [{"name": name}], "style": {"grid-template-columns": fit}}]
    for rule in styles:
        style = rule.get("style") if isinstance(rule, dict) else None
        if (not isinstance(style, dict) or not rule.get("mediaText")
                or "grid-template-columns" not in style or source not in _rule_class_names(rule)):
            continue
        value = style["grid-template-columns"]
        rules.append({
            "selectors": [{"name": name}],
            "atRuleType": rule.get("atRuleType") or "media",
            "mediaText": rule["mediaText"],
            "style": {"grid-template-columns": fit if _grid_column_count(value) > count else value},
        })
    return rules


def _add_class(node: Dict[str, Any], name: str) -> None:
    attrs = node.get("attributes")
    if isinstance(attrs, dict) and isinstance(attrs.get("class"), str):
        attrs["class"] = f"{attrs['class']} {name}".strip()
    elif isinstance(node.get("classes"), list):
        node["classes"].append(name)
    else:
        node["attributes"] = {**(attrs if isinstance(attrs, dict) else {}), "class": name}


def _fit_nested_grids(pages: List[Dict[str, Any]], styles: List[Dict[str, Any]]) -> int:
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
    added: set = set()
    fitted = 0

    def columns(node: Dict[str, Any]) -> tuple:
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


def _default_wrapper_component(tokens: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # The page canvas takes its ground from the THEME, not from constants —
    # a teal app must not sit on a foreign gray/Inter base.
    palette = (tokens or {}).get("palette", {})
    return {
        "type": "wrapper",
        "style": {
            "background-color": f"var(--ds-background, {palette.get('background', '#f8fafc')})",
            "font-family": (tokens or {}).get(
                "font", "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"
            ),
            "color": f"var(--ds-text, {palette.get('text', '#1e293b')})",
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


def _default_gui_model() -> Dict[str, Any]:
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


def _normalize_gui_model(candidate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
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


def _ensure_page_wrapper(page: Dict[str, Any]) -> Dict[str, Any]:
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

def _class_name(item: Any) -> Any:
    """The name of an entry of ``classes``: a string, or ``{"name": ...}`` as the editor saves it."""
    return item.get("name") if isinstance(item, dict) else item


def _classes_of(node: Dict[str, Any]) -> List[str]:
    """A component's classes: ``attributes.class`` as the agent writes it, and
    ``classes`` (names or ``{"name": ...}``) as the editor saves it."""
    attrs = node.get("attributes")
    cls = attrs.get("class") if isinstance(attrs, dict) else None
    names = cls.split() if isinstance(cls, str) else []
    for item in node.get("classes") or []:
        name = _class_name(item)
        if isinstance(name, str) and name not in names:
            names.append(name)
    return names


def _iter_section_components(wrapper: Dict[str, Any]):
    """Yield ``(parent_list, index, component)`` for every top-level section.

    Sections live either directly under the page wrapper or one level deep
    inside an ``assistant-main`` container, and two of them may share a row.
    This flattens them so callers can edit, remove, or reorder a section
    regardless of nesting.
    """
    top = wrapper.get("components")
    if not isinstance(top, list):
        return
    shell = _page_shell(wrapper)

    def _each(items: List[Any]):
        for comp in list(items):
            if not isinstance(comp, dict):
                continue
            if _is_main(comp) or comp is shell or _is_row(comp):
                inner = comp.get("components")
                if isinstance(inner, list):
                    yield from _each(inner)
            else:
                yield items, items.index(comp), comp

    yield from _each(top)


def _is_row(comp: Dict[str, Any]) -> bool:
    """Whether *comp* only lays sections or widgets out side by side ("beside")."""
    kids = comp.get("components") or []
    return (
        comp.get("tagName") in (None, "div")
        and bool({"ds-grid-2", "ds-grid-3"} & set(_classes_of(comp)))
        and bool(kids)
        and all(isinstance(k, dict) and (k.get("tagName") == "section" or _widget_kind(k)) for k in kids)
    )


def _is_form(node: Dict[str, Any]) -> bool:
    """The editor stores a form by its type, without a tag."""
    return node.get("tagName") == "form" or node.get("type") in ("form", "gui-form")


def _widget_kind(node: Any) -> str:
    """The component type of a data widget (a bound ``<form>`` is "form"), else ``""``."""
    if not isinstance(node, dict):
        return ""
    kind = node.get("type") or ""
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    if kind in _WIDGET_TYPES:
        return kind if kind != "table" or attrs.get("data-source") else ""
    return "form" if _is_form(node) and attrs.get("data-source") else ""


_CHART_TYPES = {"bar-chart", "pie-chart", "line-chart", "radar-chart", "radial-bar-chart"}
_SLICED_CHARTS = {"pie-chart", "radial-bar-chart"}  # one colour per label, not per series
_WIDGET_TYPES = _CHART_TYPES | {"table", "metric-card", "card-list", "record-details", "map", LOGIN_TYPE}


def _widget_title(node: Dict[str, Any]) -> str:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    if node.get("type") == LOGIN_TYPE:
        return _clean_text(attrs.get("data-title"))
    return _clean_text(attrs.get("chart-title") or attrs.get("metric-title") or attrs.get("map-title"))


def _title_setting(node: Dict[str, Any]) -> str:
    """The setting that holds the title a widget shows."""
    return {"metric-card": "metric-title", "map": "map-title", LOGIN_TYPE: "data-title"}.get(
        _widget_kind(node), "chart-title")


def _page_shell(wrapper: Dict[str, Any]) -> Optional[Dict[str, Any]]:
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


def _section_label(comp: Dict[str, Any]) -> str:
    """Human label for a section: its first heading, else the titles of the
    widgets in it, its type class, or the start of its text."""
    return (
        _heading_text(comp)
        or ", ".join(title for title in map(_widget_title, _walk_nodes(comp)) if title)
        or ("Login" if any(_widget_kind(node) == LOGIN_TYPE for node in _walk_nodes(comp)) else "")
        or _section_type(comp).replace("-", " ").strip()
        or _node_text(comp)[:40].strip()
        or "section"
    )


def _named_sections(page: Dict[str, Any]) -> List[Tuple[str, List[Any], Dict[str, Any]]]:
    """``(name, parent list, section)`` for each section of a page: its label,
    numbered when several share it, so every name finds one section."""
    wrapper = _ensure_page_wrapper(page)
    bands = {id(band[1]): kind for kind in ("nav", "footer") for band in [_page_band(wrapper, kind)] if band}
    found = [(bands.get(id(c)) or _section_label(c), parent, c) for parent, _i, c in _iter_section_components(wrapper)]
    labels = [name.lower() for name, _, _ in found]
    return [
        (f"{name} ({labels[:i + 1].count(name.lower())})" if labels.count(name.lower()) > 1 else name, parent, comp)
        for i, (name, parent, comp) in enumerate(found)
    ]


def _section_type(comp: Dict[str, Any]) -> str:
    return " ".join(_classes_of(comp)).replace("assistant-", "")


def _set_section_heading(comp: Dict[str, Any], new_title: str) -> bool:
    """Replace a section's title: the text of its first heading (in a menu: the
    app name), else the title of the first widget in it. Returns True if changed."""
    names = [
        next(iter(n.get("components") or []), {}) for n in _walk_nodes(comp) if "assistant-nav-header" in _classes_of(n)
    ]
    heading = next((
        n for n in names + list(_walk_nodes(comp))
        if (n in names or n.get("tagName") in ("h1", "h2", "h3")) and _node_text(n)
    ), None)
    if heading is not None:
        _set_text(heading, new_title)
        return True
    # A login without a title shows one of its own
    widget = next((n for n in _walk_nodes(comp) if _widget_title(n)), None) or next(
        (n for n in _walk_nodes(comp) if _widget_kind(n) == LOGIN_TYPE), None)
    if widget is None:
        return False
    _set_widget_attribute(widget, _title_setting(widget), new_title)
    return True


def _section_words(query: str) -> str:
    """The section *query* names, as the reply calls it."""
    return {"nav": "the menu", "footer": "the footer"}.get(query.lower(), f"the **{query}** section")


def _write_content(node: Dict[str, Any], text: str) -> None:
    """Replace the ``content`` of a text node or an element by *text*, shown as it is."""
    if node.get("type") == "textnode":
        node["content"] = text
    else:
        node.pop("content", None)
        node.update(text_fields(text))


def _set_text(node: Dict[str, Any], text: str) -> None:
    if node.get("components"):
        # Typed in the editor: the text is in text nodes.
        node.pop("content", None)
        node["components"] = [{"type": "textnode", "content": text}]
    else:
        _write_content(node, text)


def _match_section(comp: Dict[str, Any], query: str) -> bool:
    """Does *comp* match the user's section reference (by heading or type)?"""
    q = _clean_text(query).lower()
    if not q:
        return False
    kinds = [_section_type(comp)] + [_widget_kind(n) for n in _walk_nodes(comp)]
    return q in _section_label(comp).lower() or any(q in kind for kind in kinds)


def _hero_component(title: str, body: str, cta_label: str) -> Dict[str, Any]:
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-hero"},
        "style": {
            "padding": "64px 48px",
            "background": "var(--ds-primary, linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%))",
            "color": "var(--ds-on-primary, #ffffff)",
            "border-radius": "16px",
            "margin": "24px",
            "text-align": "center",
        },
        "components": [
            {
                "tagName": "h1",
                **text_fields(title),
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
                **text_fields(body),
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
                **text_fields(cta_label),
                "attributes": {"class": "assistant-cta"},
                "style": {
                    "padding": "12px 28px",
                    "border": "none",
                    "border-radius": "10px",
                    "font-weight": "600",
                    "font-size": "1rem",
                    "background-color": "var(--ds-on-primary, #ffffff)",
                    "color": "var(--ds-primary, #2563eb)",
                    "cursor": "pointer",
                    "box-shadow": "0 2px 8px rgba(0,0,0,0.15)",
                },
            },
        ],
    }


def _feature_list_component(title: str, items: List[str]) -> Dict[str, Any]:
    cleaned_items = [item for item in (item.strip() for item in items if isinstance(item, str)) if item]
    if not cleaned_items:
        cleaned_items = ["Feature 1", "Feature 2", "Feature 3"]

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-features"},
        "style": {
            "padding": "32px",
            "background-color": "var(--ds-surface, #ffffff)",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid var(--ds-border, #f1f5f9)",
        },
        "components": [
            {
                "tagName": "h2",
                **text_fields(title),
                "style": {
                    "margin": "0 0 18px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "var(--ds-text, #0f172a)",
                },
            },
            {
                "tagName": "ul",
                "style": {"padding-left": "20px", "margin": "0"},
                "components": [
                    {
                        "tagName": "li",
                        **text_fields(item),
                        "style": {
                            "margin": "10px 0",
                            "color": "var(--ds-text, #334155)",
                            "line-height": "1.5",
                        },
                    }
                    for item in cleaned_items
                ],
            },
        ],
    }


def _content_component(title: str, body: str) -> Dict[str, Any]:
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-content"},
        "style": {
            "padding": "32px",
            "background-color": "var(--ds-surface, #ffffff)",
            "border": "1px solid var(--ds-border, #f1f5f9)",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
        },
        "components": [
            {
                "tagName": "h2",
                **text_fields(title),
                "style": {
                    "margin": "0 0 12px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "var(--ds-text, #0f172a)",
                },
            },
            {
                "tagName": "p",
                **text_fields(body),
                "style": {
                    "margin": "0",
                    "line-height": "1.6",
                    "color": "var(--ds-muted, #475569)",
                },
            },
        ],
    }


def _search_kind(label: Any, own: Optional[Dict[str, Any]], classes: List[Dict[str, Any]]) -> str:
    """What *label* says about looking something up: ``"search"`` when it means nothing else, or records of the class
    *own* (without one: of any class); ``"other"`` when it searches something else, ``"unsure"`` when it may also ask
    somebody to find it; empty when it does not search."""
    named = [own] if own else classes
    said = search_wording(label, [c["name"] for c in named])
    if said is None:
        return ""
    phrases = [label_words(c["name"]) for c in named]
    if said.by:
        phrases += [label_words(a["name"]) for c in named for a in _all_attributes(c, classes)]
    left = list(said.wants)
    for phrase in phrases:
        for i in range(len(left) - len(phrase) + 1):
            if phrase and all(map(_names_match, left[i:i + len(phrase)], phrase)):
                left[i:i + len(phrase)] = []
                break
    return "search" if not left else "other" if said.sure else "unsure"


def _is_search_form(title: str, button: str, cls: Optional[Dict[str, Any]], classes: List[Dict[str, Any]]) -> bool:
    """Whether a stated form is a search box. Its button says so; its title only when it states no button."""
    kind = _search_kind(button or title, cls, classes)
    return kind == "search" or bool(kind == "other" and button and not cls)


def _form_component(
    title: str,
    fields: List[str],
    cta_label: str,
    cls: Optional[Dict[str, Any]] = None,
    classes: Optional[List[Dict[str, Any]]] = None,
    heading: bool = True,
    default_cta: str = "Submit",
) -> Dict[str, Any]:
    """A styled form; with *cls*, a create form bound to that class. Without
    *heading* the section around it shows the title. A form without a *cta_label*
    gets *default_cta*, or "Search" when its title says that it searches.

    A bound form carries ``data-source`` = the class id and one labelled
    input per attribute, named after it: *fields* that name attributes, then
    every other attribute a new record needs. BESSER generates it as a form
    that POSTs the record. A form that searches is never bound: it would add a
    record on every search.
    """
    searches = _is_search_form(title, cta_label, cls, classes or [])
    cta_label = cta_label or ("Search" if searches else default_cta)
    if searches and cls:
        fields, cls = fields or [a["name"] for a in _create_form_attributes(cls, [], classes or [cls])], None
    input_style = {
        "padding": "12px 14px",
        "border": "1px solid var(--ds-border, #e2e8f0)",
        "border-radius": "10px",
        "font-size": "0.95rem",
        "background-color": "var(--ds-background, #f8fafc)",
        "outline": "none",
    }
    if cls:
        attrs = _create_form_attributes(cls, fields, classes or [cls])
        form_key = f"form-{_slug(cls['name'])}"
        controls = [_labelled_input(attr, form_key, input_style) for attr in attrs]
    else:
        cleaned_fields = [field for field in (field.strip() for field in fields if isinstance(field, str)) if field]
        if not cleaned_fields:
            cleaned_fields = ["Name", "Email"]
        controls = [
            {
                "tagName": "input",
                "attributes": {
                    "type": "text",
                    "name": re.sub(r"[^a-z0-9_]+", "_", field.lower()),
                    "placeholder": field,
                },
                "style": dict(input_style),
            }
            for field in cleaned_fields
        ]

    form: Dict[str, Any] = {
        "tagName": "form",
        "components": [
            {
                "tagName": "div",
                "style": {"display": "grid", "gap": "14px"},
                "components": controls,
            },
            {
                "tagName": "button",
                **text_fields(cta_label),
                # A bound form's button submits it; the action pass leaves it be
                "attributes": {"type": "submit" if cls else "button"},
                "style": {
                    "margin-top": "16px",
                    "padding": "12px 24px",
                    "border": "none",
                    "border-radius": "10px",
                    "background-color": "var(--ds-primary, #2563eb)",
                    "color": "var(--ds-on-primary, #ffffff)",
                    "font-weight": "600",
                    "font-size": "0.95rem",
                    "cursor": "pointer",
                },
            },
        ],
    }
    if cls:
        form["attributes"] = {"data-source": cls["id"]}
    elif searches:
        form["attributes"] = {"role": "search"}

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-form"},
        "style": {
            "padding": "32px",
            "border": "1px solid var(--ds-border, #f1f5f9)",
            "border-radius": "14px",
            "margin": "12px 24px",
            "background-color": "var(--ds-surface, #ffffff)",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
        },
        "components": ([
            {
                "tagName": "h2",
                **text_fields(title),
                "style": {
                    "margin": "0 0 20px 0",
                    "font-size": "1.35rem",
                    "font-weight": "700",
                    "color": "var(--ds-text, #0f172a)",
                },
            },
        ] if heading else []) + [form],
    }


# Input type per attribute type; anything else is a text input.
_INPUT_TYPES = {
    "int": "number", "integer": "number", "float": "number", "double": "number",
    "decimal": "number", "date": "date", "datetime": "datetime-local", "time": "time",
    "bool": "checkbox", "boolean": "checkbox",
}


def _is_server_owned(attr: Dict[str, Any]) -> bool:
    """BESSER's ``is_server_owned_attribute``: the surrogate ``id``, audit
    timestamps and derived attributes are never sent on create."""
    if attr.get("isId"):
        return False
    name = str(attr.get("name", ""))
    return (
        name == "id"
        or name.lower().replace("_", "") in {"createdat", "updatedat"}
        or bool(attr.get("isDerived"))
    )


def _is_required(attr: Dict[str, Any]) -> bool:
    """Whether a new record must be given this attribute."""
    return not (_is_server_owned(attr) or attr.get("isOptional") or attr.get("hasDefault"))


def _all_attributes(cls: Dict[str, Any], classes: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Own attributes of *cls*, then those it inherits."""
    by_name = {c["name"]: c for c in classes}
    out = list(cls.get("attributes", []))
    seen, parents = {cls["name"]}, list(cls.get("inheritsFrom") or [])
    while parents:
        parent = by_name.get(parents.pop(0))
        if parent and parent["name"] not in seen:
            seen.add(parent["name"])
            out.extend(parent.get("attributes", []))
            parents.extend(parent.get("inheritsFrom") or [])
    return out


def _all_ends(cls: Dict[str, Any], classes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The association ends of *cls*, then those it inherits."""
    by_name = {c["name"]: c for c in classes}
    out, seen, queue = [], set(), [cls["name"]]
    while queue:
        name = queue.pop(0)
        source = cls if name == cls["name"] else by_name.get(name)
        if source and name not in seen:
            seen.add(name)
            out.extend(source.get("associationEnds") or [])
            queue.extend(source.get("inheritsFrom") or [])
    return out


def _end_name(end: Dict[str, Any]) -> str:
    """What a column calls an association end: its role, else the class it leads to."""
    return end.get("role") or end.get("targetClassName") or ""


def _create_form_attributes(
    cls: Dict[str, Any], fields: List[str], classes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """The attributes a create form of *cls* asks for: those *fields* name,
    then every other one a new record needs (all of them if *fields* name none
    and none is required)."""
    creatable = [a for a in _all_attributes(cls, classes) if not _is_server_owned(a)]
    chosen: List[Dict[str, Any]] = []
    for field in fields or []:
        attr = next((a for a in creatable if _names_match(a["name"], field)), None)
        if attr and attr not in chosen:
            chosen.append(attr)
    chosen += [a for a in creatable if _is_required(a) and a not in chosen]
    return chosen or creatable


def _make_enum_select(node: Dict[str, Any], attr: Dict[str, Any]) -> None:
    """Turn a form control into a ``<select>`` of *attr*'s enumeration literals, in place.

    BESSER's form converter reads the choices from ``data-options``; the
    ``<option>`` children show them in the editor. A field a new record may
    leave out starts with an empty choice, as the generated app's dropdown does.
    """
    literals = attr["enumLiterals"]
    attrs = node.setdefault("attributes", {})
    for key in ("type", "placeholder", "list", "value"):
        attrs.pop(key, None)
    attrs["data-options"] = ",".join(literals)
    node["tagName"] = "select"
    node.pop("type", None)
    node.pop("content", None)
    node["components"] = [
        {"tagName": "option", "attributes": {"value": literal}, "content": literal}
        for literal in ([] if _is_required(attr) else [""]) + literals
    ]


def _labelled_input(attr: Dict[str, Any], form_key: str, input_style: Dict[str, str]) -> Dict[str, Any]:
    """A ``<label>`` + ``<input name=attribute>`` pair for a create form."""
    input_id = f"{form_key}-{_slug(attr['name'])}"
    label = _human_label(attr["name"])
    input_type = "password" if is_password_field(attr["name"], attr.get("type")) else _INPUT_TYPES.get(
        str(attr.get("type", "")).lower(), "text")
    input_attrs = {"type": input_type, "name": attr["name"], "id": input_id}
    if input_type != "checkbox":
        input_attrs["placeholder"] = label
        if _is_required(attr):
            input_attrs["required"] = "required"
    control = {
        "tagName": "input",
        "attributes": input_attrs,
        "style": dict(input_style) if input_type != "checkbox" else {},
    }
    if attr.get("enumLiterals"):
        _make_enum_select(control, attr)
    return {
        "tagName": "div",
        "style": {"display": "grid", "gap": "6px"},
        "components": [
            {
                "tagName": "label",
                "attributes": {"for": input_id},
                "content": label,
                "style": {"font-size": "0.85rem", "font-weight": "600", "color": "var(--ds-text, #334155)"},
            },
            control,
        ],
    }


# ---------------------------------------------------------------------------
# Data-bound component builders (charts, tables, dashboards)
# ---------------------------------------------------------------------------

def _resolve_class_binding(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Resolve which class from the metadata the section should bind to.

    The LLM may provide a ``className`` or ``classId`` in the section spec.
    A name matches case- and plural-insensitively ("books" -> Book). An
    unmatched name returns ``None`` so the caller renders static content: a
    widget bound to an unrelated class shows the wrong data. With no name at
    all, only a single-class diagram is unambiguous enough to bind.
    """
    if not class_metadata:
        return None
    class_name = _clean_text(section_spec.get("className"))
    class_id = _clean_text(section_spec.get("classId"))

    # Try matching by ID first
    if class_id:
        for cls in class_metadata:
            if cls["id"] == class_id:
                return cls
    if class_name:
        for cls in class_metadata:
            if cls["name"].lower() == class_name.lower():
                return cls
        for cls in class_metadata:
            if _names_match(cls["name"], class_name):
                return cls
        logger.warning(
            "[GUINoCode] no class matches %r; rendering static content instead of binding",
            class_name,
        )
        return None
    if len(class_metadata) == 1:
        return class_metadata[0]
    return None


def _name_words(text: Any, kinds: str = "LMN") -> List[str]:
    """The words of *text* in lowercase: its letters of any script with their marks, and its digits."""
    # An emoji can end with a sign that nobody sees, and the lowercase of the Turkish "İ" is an "i" with a second dot
    name = unicodedata.normalize("NFC", str(text or "")).lower().replace("\ufe0f", "").replace("\u0307", "")
    return "".join(c if unicodedata.category(c)[0] in kinds else " " for c in name).split()


def _name_forms(text: Any) -> set:
    """Comparable forms of a name: lowercase letters and digits, plus singulars."""
    key = "".join(_name_words(text))
    if not any(c.isalpha() for c in key):
        key = "".join(_name_words(text, "LMNS"))  # only the signs tell "📦 2026" from "📊 2026"
    forms = {key}
    if key.endswith("ies") and len(key) > 4:
        forms.add(key[:-3] + "y")
    if key.endswith("es") and len(key) > 3:
        forms.add(key[:-2])
    if key.endswith("s") and len(key) > 3:
        forms.add(key[:-1])
    forms.discard("")
    return forms


def _names_match(a: Any, b: Any) -> bool:
    """Case/separator/plural-insensitive name equality (Books == book)."""
    return bool(_name_forms(a) & _name_forms(b))


def _find_attribute(cls: Optional[Dict[str, Any]], name: Any, classes: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The attribute of *cls* named *name* (fuzzy), its own or an inherited one, or ``None``."""
    if not cls or not _clean_text(name):
        return None
    for attr in _all_attributes(cls, classes):
        if _names_match(attr.get("name"), name):
            return attr
    return None


def _value_attribute(cls: Optional[Dict[str, Any]], name: Any, classes: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The NUMERIC attribute of *cls* named *name*, or ``None``."""
    attr = _find_attribute(cls, name, classes)
    return attr if attr and attr.get("isNumeric") else None


def _is_date(attr: Optional[Dict[str, Any]]) -> bool:
    return str((attr or {}).get("type")).lower() in ("date", "datetime")


def _chart_label(cls: Dict[str, Any], spec: Dict[str, Any], classes: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The attribute a new chart takes its labels from: the one named, else a date to group by, else a text."""
    named = _find_attribute(cls, spec.get("labelField"), classes)
    dates = [a for a in _all_attributes(cls, classes) if spec.get("groupBy") and _is_date(a)]
    return named or next(iter(dates), None) or _pick_label_field(cls, classes)


def _period_of(spec: Dict[str, Any], label: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """What a series says about the dates it puts together; nothing for other labels."""
    return {"group-by": spec["groupBy"]} if spec.get("groupBy") and _is_date(label) else {}


def _palette(colors: Any) -> Tuple[List[str], List[str]]:
    """The hex colours of a palette and the names that are none."""
    read = {str(c): resolve_color(c) or "" for c in colors or []}
    return [c for c in read.values() if c.startswith("#")], [name for name, c in read.items() if not c.startswith("#")]


def _palette_problems(slices: List[str], unread: List[str], label: Optional[Dict[str, Any]], title: str) -> List[str]:
    """What the reply says about the colours of a pie: the unknown names, and the values they are too few for."""
    problems = []
    if unread:
        problems.append("I couldn't use " + ", ".join(f"**{name}**" for name in unread) + " as a color.")
    values = len((label or {}).get("enumLiterals") or [])
    if 0 < len(slices) < values:
        problems.append(
            f"**{title}** has {values} possible values and {len(slices)} "
            f"color{'s' if len(slices) > 1 else ''} from you: the other slices get a color of their own."
        )
    return problems


def _is_id_like(attr: Dict[str, Any]) -> bool:
    name = str(attr.get("name", "")).lower()
    return name == "id" or name.endswith("_id")


def _pick_label_field(cls: Dict[str, Any], classes: Iterable[Dict[str, Any]] = ()) -> Optional[Dict[str, Any]]:
    """Pick the best string attribute for chart label-field.

    Prefers meaningful string attributes (skipping 'id') so that chart
    labels show human-readable values like 'Nike' instead of 'S001'.
    """
    attrs = _all_attributes(cls, classes)
    # First pass: skip attributes named 'id'
    for a in attrs:
        if a.get("isString") and a.get("name", "").lower() != "id":
            return a
    # Second pass: accept 'id' if it's the only string attribute
    for a in attrs:
        if a.get("isString"):
            return a
    return attrs[0] if attrs else None


def _pick_data_field(cls: Dict[str, Any], classes: Iterable[Dict[str, Any]] = ()) -> Optional[Dict[str, Any]]:
    """Pick the best numeric attribute for chart data-field (an id last)."""
    attrs = _all_attributes(cls, classes)
    numeric = [a for a in attrs if a.get("isNumeric")]
    for a in numeric:
        if not _is_id_like(a):
            return a
    if numeric:
        return numeric[0]
    return attrs[0] if attrs else None


def _dummy_chart_data(chart_type: str) -> List[Dict[str, Any]]:
    """Return sample preview data appropriate for *chart_type*.

    This data is shown inside the GrapesJS editor so that LLM-generated
    charts are not empty placeholders.  At runtime the data is replaced
    by real values fetched from the data source.
    """
    if chart_type == "radar-chart":
        return [
            {"subject": "Category A", "value": 85, "fullMark": 100},
            {"subject": "Category B", "value": 75, "fullMark": 100},
            {"subject": "Category C", "value": 90, "fullMark": 100},
            {"subject": "Category D", "value": 80, "fullMark": 100},
            {"subject": "Category E", "value": 70, "fullMark": 100},
        ]
    # bar-chart, line-chart, and general fallback
    return [
        {"name": "Category A", "value": 40},
        {"name": "Category B", "value": 65},
        {"name": "Category C", "value": 85},
        {"name": "Category D", "value": 55},
        {"name": "Category E", "value": 75},
    ]


def _dummy_pie_data() -> List[Dict[str, Any]]:
    """Return sample preview data for pie / radial-bar charts."""
    return [
        {"name": "Desktop", "value": 45, "color": "#0088FE"},
        {"name": "Mobile", "value": 35, "color": "#00C49F"},
        {"name": "Tablet", "value": 15, "color": "#FFBB28"},
        {"name": "Other", "value": 5, "color": "#FF8042"},
    ]


def _convert_table_rows_to_chart_data(
    rows: List[Dict[str, Any]],
    chart_type: str,
    cls: Optional[Dict[str, Any]] = None,
    value_attr_name: Optional[str] = None,
    classes: Iterable[Dict[str, Any]] = (),
) -> Optional[List[Dict[str, Any]]]:
    """Convert table-format rows to chart-format data points.

    When the LLM provides ``sampleData`` in table format (keyed by column
    names, e.g. ``{"brand": "Nike", "size": 42}``), this function picks
    the best string column as label and the best numeric column as value
    to produce ``{"name": "Nike", "value": 42}``.

    If *value_attr_name* is given, that specific column is used as the
    value source instead of auto-detecting the first numeric column.
    This allows extracting per-series data (e.g. "size" for the Size
    series and "price" for the Price series).
    """
    if not rows:
        return None

    first = rows[0]

    # --- Determine label key (first string-valued column) ---
    label_key: Optional[str] = None
    # If we have class metadata, prefer the label-field attribute
    if cls:
        lf = _pick_label_field(cls, classes)
        if lf and lf["name"] in first:
            label_key = lf["name"]
    if not label_key:
        for k, v in first.items():
            if isinstance(v, str) and k.lower() not in ("id", "imageurl", "image_url", "url", "description"):
                label_key = k
                break
    if not label_key:
        # Fallback: any string at all
        for k, v in first.items():
            if isinstance(v, str):
                label_key = k
                break

    # --- Determine value key ---
    value_key: Optional[str] = None
    # If a specific attribute name was requested, find it (case-insensitive)
    if value_attr_name:
        for k in first:
            if k.lower() == value_attr_name.lower():
                value_key = k
                break
    # Auto-detect from class metadata
    if not value_key and cls:
        df = _pick_data_field(cls, classes)
        if df and df["name"] in first:
            value_key = df["name"]
    # Auto-detect first numeric column
    if not value_key:
        for k, v in first.items():
            if isinstance(v, (int, float)) and k != label_key:
                value_key = k
                break

    if not label_key or not value_key:
        return None

    converted: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        label = row.get(label_key, f"Item {idx + 1}")
        value = row.get(value_key, 0)
        if chart_type == "radar-chart":
            converted.append({"subject": str(label), "value": value, "fullMark": 100})
        elif chart_type == "pie-chart":
            converted.append({"name": str(label), "value": value,
                              "color": _PIE_COLORS[idx % len(_PIE_COLORS)]})
        else:
            converted.append({"name": str(label), "value": value})
    return converted if converted else None


def _extract_sample_data(
    section_spec: Dict[str, Any],
    chart_type: str,
    cls: Optional[Dict[str, Any]] = None,
    classes: Iterable[Dict[str, Any]] = (),
) -> Optional[List[Dict[str, Any]]]:
    """Extract LLM-provided sample data from the section spec.

    The LLM is instructed to include a ``sampleData`` array with
    realistic preview rows.  Returns ``None`` if nothing usable was
    provided, so callers can fall back to generic dummy data.

    Handles two formats:
    1. **Chart format** — ``{"name": "...", "value": 42}`` (used directly)
    2. **Table format** — ``{"brand": "Nike", "size": 42, ...}`` (converted
       automatically by picking the best label/numeric columns)
    """
    raw = section_spec.get("sampleData")
    if not isinstance(raw, list) or not raw:
        return None

    # --- Try chart-native format first ---
    cleaned: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if chart_type == "radar-chart":
            if "subject" in item and "value" in item:
                cleaned.append({**item, "value": _coerce_numeric(item.get("value"))})
            elif "name" in item and "value" in item:
                cleaned.append({"subject": item["name"],
                                "value": _coerce_numeric(item.get("value")),
                                "fullMark": item.get("fullMark", 100)})
        elif chart_type == "pie-chart":
            if "name" in item and "value" in item:
                cleaned.append({**item, "value": _coerce_numeric(item.get("value"))})
        else:
            if "name" in item and "value" in item:
                cleaned.append({**item, "value": _coerce_numeric(item.get("value"))})
    if cleaned:
        return cleaned

    # --- Fallback: convert table-format rows to chart format ---
    table_rows = [item for item in raw if isinstance(item, dict)]
    return _convert_table_rows_to_chart_data(table_rows, chart_type, cls, classes=classes)


def _build_series(
    chart_type: str,
    cls: Dict[str, Any],
    section_spec: Dict[str, Any],
    filter_expression: str = "",
    classes: Iterable[Dict[str, Any]] = (),
) -> str:
    """Build the JSON-serialized series array for a chart component."""
    label_attr = _chart_label(cls, section_spec, classes)
    value_attr = _value_attribute(cls, section_spec.get("valueField"), classes)

    # Try to use LLM-provided contextual sample data, else generic fallback
    llm_data = _extract_sample_data(section_spec, chart_type, cls, classes)
    fallback_data = llm_data or _dummy_chart_data(chart_type)

    # BESSER reads a chart's filter and period off each series
    filtered = {"filter": filter_expression} if filter_expression else {}
    filtered.update(_period_of(section_spec, label_attr))

    if _aggregation(section_spec.get("aggregation")) == "count":
        # Records per label: one series, no value field to plot
        series: Dict[str, Any] = {
            **filtered,
            "name": _clean_text(section_spec.get("title")) or cls["name"],
            "data-source": cls["id"],
            "color": _CHART_COLORS[0],
            "data": fallback_data,
        }
        if label_attr:
            series["label-field"] = label_attr["id"]
        return json.dumps([series])

    series_list: List[Dict[str, Any]] = []
    # Auto-generate one series per numeric attribute (up to 3).
    # Each series gets its OWN data extracted from the LLM sample rows
    # so that e.g. the "Size" series shows size values and the "Price"
    # series shows price values (instead of all sharing one column).
    numeric_attrs = [a for a in _all_attributes(cls, classes) if a.get("isNumeric")]
    numeric_attrs = [a for a in numeric_attrs if not _is_id_like(a)] or numeric_attrs
    if value_attr:
        numeric_attrs = [value_attr]
    if not numeric_attrs:
        numeric_attrs = _all_attributes(cls, classes)[:1]

    # Grab raw table-format sampleData once for per-attribute extraction
    raw_sample = section_spec.get("sampleData")
    table_rows: Optional[List[Dict[str, Any]]] = None
    if isinstance(raw_sample, list) and raw_sample:
        candidate = [r for r in raw_sample if isinstance(r, dict)]
        # Only treat as table rows if NOT already in chart-native format
        if candidate and "name" not in candidate[0] and "subject" not in candidate[0]:
            table_rows = candidate

    for idx, num_attr in enumerate(numeric_attrs[:3]):
        # Try per-attribute extraction from table rows
        per_attr_data = None
        if table_rows:
            per_attr_data = _convert_table_rows_to_chart_data(
                table_rows, chart_type, cls, value_attr_name=num_attr["name"], classes=classes,
            )
        s = {
            "name": _human_label(num_attr["name"]),
            "data-source": cls["id"],
            **filtered,
            "color": _CHART_COLORS[idx % len(_CHART_COLORS)],
            "data": per_attr_data or fallback_data,
        }
        if label_attr:
            s["label-field"] = label_attr["id"]
        s["data-field"] = num_attr["id"]
        series_list.append(s)

    if not series_list:
        series_list = [{
            "name": "Series 1",
            "data-source": cls["id"],
            "color": _CHART_COLORS[0],
            "data": fallback_data,
        }]

    return json.dumps(series_list)


def _chart_component(
    chart_type: str,
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a GrapesJS chart component (bar-chart, pie-chart, line-chart, etc.)
    bound to class diagram data.
    """
    title = _clean_text(section_spec.get("title"), fallback=chart_type.replace("-", " ").title())
    cls = _resolve_class_binding(section_spec, class_metadata)

    # Chart attributes that GrapesJS chart components expect
    chart_attrs: Dict[str, Any] = {
        "class": f"{chart_type}-component",
        "chart-title": title,
        "show-grid": "true",
        "show-legend": "true",
    }

    if cls:
        label_attr = _chart_label(cls, section_spec, class_metadata)
        data_attr = (
            _value_attribute(cls, section_spec.get("valueField"), class_metadata) or _pick_data_field(cls, class_metadata))
        filter_expression = _filter_of(section_spec, cls, class_metadata)
        # Records are grouped by label: counted, or their value field reduced
        aggregation = _aggregation(section_spec.get("aggregation"))
        if aggregation:
            chart_attrs["aggregation"] = aggregation

        # For pie-chart: data-source, label-field, data-field go directly on attrs
        if chart_type == "pie-chart":
            chart_attrs["data-source"] = cls["id"]
            if label_attr:
                chart_attrs["label-field"] = label_attr["id"]
            if data_attr and aggregation != "count":
                chart_attrs["data-field"] = data_attr["id"]
            # Use LLM-provided sample data for pie if available
            llm_pie = _extract_sample_data(section_spec, "pie-chart", cls, class_metadata)
            pie_series: Dict[str, Any] = {
                "name": cls["name"],
                "data-source": cls["id"],
                "color": _PIE_COLORS[0],
                "data": llm_pie or _dummy_pie_data(),
            }
            if filter_expression:
                pie_series["filter"] = filter_expression
            pie_series.update(_period_of(section_spec, label_attr))
            slices = _palette(section_spec.get("palette"))[0]
            if slices:
                pie_series.update({"palette": slices, "color": slices[0]})
            # BESSER binds a pie through its series, not the chart attributes
            for key in ("label-field", "data-field"):
                if key in chart_attrs:
                    pie_series[key] = chart_attrs[key]
            chart_attrs["series"] = json.dumps([pie_series])
        else:
            # For line/bar/radar charts: binding goes inside the series
            chart_attrs["series"] = _build_series(chart_type, cls, section_spec, filter_expression, class_metadata)
    else:
        # No class binding — use LLM sample data or generic fallback
        llm_data = _extract_sample_data(section_spec, chart_type, None)
        if chart_type == "pie-chart":
            chart_attrs["series"] = json.dumps([{
                "name": "Series 1",
                "color": _PIE_COLORS[0],
                "data": llm_data or _dummy_pie_data(),
            }])
        else:
            chart_attrs["series"] = json.dumps([{
                "name": "Series 1",
                "color": _CHART_COLORS[0],
                "data": llm_data or _dummy_chart_data(chart_type),
            }])

    # Chart-type specific defaults
    if chart_type == "bar-chart":
        chart_attrs.setdefault("bar-width", "30")
        chart_attrs.setdefault("orientation", "vertical")
        chart_attrs.setdefault("stacked", "false")
    elif chart_type == "line-chart":
        chart_attrs.setdefault("line-width", "2")
        chart_attrs.setdefault("curve-type", "monotone")
        chart_attrs.setdefault("show-tooltip", "true")
        chart_attrs.setdefault("animate", "true")
    elif chart_type == "pie-chart":
        chart_attrs.setdefault("legend-position", "bottom")
        chart_attrs.setdefault("show-labels", "true")
        chart_attrs.setdefault("label-position", "inside")
        chart_attrs.setdefault("padding-angle", "0")
    elif chart_type == "radar-chart":
        chart_attrs.setdefault("show-tooltip", "true")
        chart_attrs.setdefault("show-radius-axis", "true")

    return {
        "type": chart_type,
        "attributes": chart_attrs,
        "style": {
            "width": "100%",
            "min-height": "400px",
            "margin": "12px 0",
            "border-radius": "12px",
        },
    }


def _coerce_table_rows(
    src: Dict[str, Any], columns: List[str], sample: List[Any]
) -> "tuple[List[str], List[List[str]]]":
    """Best-effort REAL rows for a standalone (class-less) data table.

    Priority: explicit ``rows`` (each a ``{cells:[...]}`` aligned to columns) →
    chart-style ``sampleData`` (name/value → 2 columns) → a couple of synthesized
    rows from the column names. NEVER returns an empty body — the whole point is
    that a class-less table stops rendering as one blank cell.
    """
    rows: List[List[str]] = []
    for r in (src.get("rows") or []):
        cells = r.get("cells") if isinstance(r, dict) else (r if isinstance(r, list) else None)
        if isinstance(cells, list):
            vals = [_clean_text(str(c)) for c in cells if c is not None]
            if any(vals):
                rows.append(vals)
    if rows:
        return columns, rows

    sv: List[List[str]] = []
    for d in (sample or []):
        if isinstance(d, dict) and _clean_text(str(d.get("name", ""))):
            val = d.get("value")
            sv.append([_clean_text(str(d.get("name"))), "" if val is None else _clean_text(str(val))])
    if sv:
        cols = columns if len(columns) == 2 else ["Item", "Value"]
        return cols, sv

    if columns:
        # A few neutral rows so the table has structure even with no data.
        rows = [["—" for _ in columns] for _ in range(3)]
    return columns, rows


def _html_data_table_node(columns: List[str], rows: List[List[str]]) -> Dict[str, Any]:
    """A themed, ALWAYS-populated ``<table class='ds-table'>`` component node.

    Used for standalone GUIs (no ClassDiagram) where the data-bound table widget
    would render empty — a plain HTML table with real rows renders directly.
    """
    cols = [str(c) for c in (columns or []) if _clean_text(str(c))] or ["Item", "Value"]
    head = "".join(f"<th>{_html_escape(str(c))}</th>" for c in cols)
    body = ""
    for r in (rows or []):
        cells = [str(x) for x in r][: len(cols)]
        cells += [""] * (len(cols) - len(cells))
        body += "<tr>" + "".join(f"<td>{_html_escape(c)}</td>" for c in cells) + "</tr>"
    markup = f"<table class='ds-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    nodes = html_to_components(markup)
    return nodes[0] if nodes else {"tagName": "table", "attributes": {"class": "ds-table"}}


def _display_attribute(cls: Dict[str, Any], classes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The attribute that names a record of *cls* to a reader, its own or an
    inherited one: ``name`` / ``title`` / ``label``, else its first text attribute,
    else its natural key. The surrogate id only when the class has nothing else."""
    attrs = _all_attributes(cls, classes)
    for wanted in ("name", "title", "label"):
        named = next((a for a in attrs if str(a.get("name", "")).lower() == wanted), None)
        if named:
            return named
    candidates = [a for a in attrs if not _is_server_owned(a)]
    return (
        next((a for a in candidates if a.get("isString")), None)
        or next((a for a in candidates if a.get("isId") or a.get("isExternalId")), None)
        or _pick_label_field(cls, classes)
    )


def _field_column(attr: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "field": attr["name"],
        "fieldId": attr["id"],
        "label": _human_label(attr["name"]),
        "columnType": "field",
        "_expanded": False,
    }


def _lookup_column(
    end: Dict[str, Any], classes: List[Dict[str, Any]], shown: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """A column showing the records at *end* by their attribute *shown*, else by the one that names them."""
    target = next((c for c in classes if c["id"] == end.get("targetClassId")), None)
    label = _human_label(_end_name(end) or "Related")
    if shown:
        label = f"{label} {_human_label(shown['name']).lower()}"
    shown = shown or (_display_attribute(target, classes) if target else None) or {
        "id": end.get("displayAttributeId"), "name": end.get("displayAttributeName"),
    }
    column = {
        "field": _end_name(end),
        "label": label,
        "columnType": "lookup",
        "lookupEntity": end.get("targetClassId", ""),
        "lookupField": shown.get("name") or "",
        "_expanded": False,
    }
    if shown.get("id"):
        column["lookupFieldId"] = shown["id"]
    return column


def _column_for(name: Any, cls: Dict[str, Any], classes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The column *name* asks for: an attribute, a related record by its role
    or its class, or one attribute of it ("author.email", "Author email")."""
    attr = next((a for a in _all_attributes(cls, classes) if _names_match(a["name"], name)), None)
    if attr:
        return _field_column(attr)
    ends = _all_ends(cls, classes)
    end = next((e for e in ends if _names_match(_end_name(e), name)), None) or next(
        (e for e in ends if _names_match(e.get("targetClassName"), name)), None
    )
    if end:
        return _lookup_column(end, classes)
    for end in ends:
        target = next((c for c in classes if c["id"] == end.get("targetClassId")), None)
        for shown in _all_attributes(target, classes) if target else []:
            if any(_names_match(f"{owner} {shown['name']}", name) for owner in (_end_name(end), target["name"])):
                return _lookup_column(end, classes, shown)
    return None


def _match_columns(
    designed: List[Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The columns the *designed* names ask for, in order, and the names that match nothing."""
    columns: List[Dict[str, Any]] = []
    unknown: List[str] = []
    for name in designed:
        column = _column_for(name, cls, classes)
        if column is None:
            unknown.append(str(name))
        elif column not in columns:
            columns.append(column)
    return columns, unknown


def _table_columns(
    cls: Dict[str, Any], designed: List[Any], classes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """The columns of a table bound to *cls*.

    The *designed* columns that name an attribute or a related record, in the
    designed order, when at least half of them do; otherwise (headers written
    as free labels) every attribute, inherited ones included, and each single
    related record. The surrogate ``id`` and a password are columns only when the design asks for them.
    """
    columns, unknown = _match_columns(designed, cls, classes)
    kept = columns and len(unknown) <= len(designed) / 2
    if unknown:
        logger.info(
            "[GUINoCode] table of %s: %d of %d designed columns name an attribute, %s (no match: %s)",
            cls["name"], len(designed) - len(unknown), len(designed),
            "showing those" if kept else "showing all", unknown,
        )
    if kept:
        return columns
    attrs = [a for a in _all_attributes(cls, classes) if not is_password_field(a.get("name"), a.get("type"))]
    shown_attrs = [a for a in attrs if a.get("isId") or a.get("name") != "id"] or attrs
    return [_field_column(a) for a in shown_attrs] + [
        _lookup_column(e, classes) for e in _all_ends(cls, classes) if not e.get("isMany")
    ]


def _table_component(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a data table for a section.

    With a resolved ClassDiagram binding → the recognizer-compatible data-bound
    ``type:'table'`` widget (columns from the class, rows from its data-source).
    WITHOUT a class (the common standalone-GUI case) → a themed HTML table
    populated from the LLM's ``fields`` + ``rows``/``sampleData`` so it renders
    with real content instead of a single empty cell.
    """
    title = _clean_text(section_spec.get("title"), fallback="Data Table")
    cls = _resolve_class_binding(section_spec, class_metadata)

    if not cls:
        columns = [c for c in (section_spec.get("fields") or []) if isinstance(c, str) and c.strip()]
        cols, rows = _coerce_table_rows(section_spec, columns, section_spec.get("sampleData") or [])
        return _html_data_table_node(cols, rows)

    table_attrs: Dict[str, Any] = {
        "class": "table-component",
        "chart-title": title,
        "show-header": "true",
        "striped-rows": "false",
        "show-pagination": "true",
        # Add/edit/delete unless the design marks the table read-only
        "action-buttons": "false" if section_spec.get("editable") is False else "true",
        "rows-per-page": "5",
    }

    classes = class_metadata or [cls]
    table_attrs["data-source"] = cls["id"]
    columns = _table_columns(cls, section_spec.get("fields") or [], classes)
    _apply_column_settings(columns, section_spec.get("columnSettings"))
    if columns:
        table_attrs["columns"] = json.dumps(columns)
    if section_spec.get("rowsPerPage"):
        table_attrs["rows-per-page"] = _rows_per_page(section_spec["rowsPerPage"])
    if section_spec.get("searchable") is False:
        table_attrs["searchable"] = "false"
    _set_list_options(table_attrs, section_spec, cls, classes)

    return {
        "type": "table",
        "attributes": table_attrs,
        "style": {
            "width": "100%",
            "min-height": "300px",
            "margin": "12px 0",
            "border-radius": "12px",
        },
    }


def _rows_per_page(value: Any) -> str:
    return str(max(1, min(int(value), 100)))


def _find_column(columns: List[Dict[str, Any]], name: Any) -> Optional[Dict[str, Any]]:
    """The column whose header, attribute or relationship is *name*."""
    return next(
        (c for c in columns for key in ("label", "field", "lookupEntity") if _names_match(c.get(key), name)), None
    )


def _apply_column_settings(columns: List[Dict[str, Any]], settings: Any) -> List[str]:
    """Set the header text and format of *columns*; returns the names no column has."""
    missing = []
    for setting in settings or []:
        column = _find_column(columns, setting.get("column"))
        if column is None:
            missing.append(_clean_text(setting.get("column")))
            continue
        if _clean_text(setting.get("label")):
            column["label"] = _clean_text(setting["label"])
        if setting.get("format") == "auto":
            column.pop("format", None)
        elif setting.get("format"):
            column["format"] = setting["format"]
    return missing


def _set_list_options(
    attrs: Dict[str, Any], spec: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> None:
    """The filter, first sort order and links to other pages of a table or card list."""
    expression = _filter_of(spec, cls, classes)
    if expression:
        attrs["filter"] = expression
    sort = next((a for a in _all_attributes(cls, classes) if _names_match(a["name"], spec.get("sortField"))), None)
    if sort:
        attrs["sort-field"] = sort["id"]
        if spec.get("sortDirection") == "desc":
            attrs["sort-direction"] = "desc"
    # Resolved by the page pass, which knows the pages
    if _clean_text(spec.get("rowPage")):
        attrs[_ROW_PAGE] = _clean_text(spec["rowPage"])
    attrs[_RELATIONSHIP] = _clean_text(spec.get("relationship"))


# What the builders note on a new widget for the page pass, which replaces it
# by the editor's attribute once it knows the pages.
_ROW_PAGE = "data-new-row-page"
_SUCCESS_PAGE = "data-new-success-page"
_RELATIONSHIP = "data-new-relationship"


def _card_list_component(
    spec: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """The records of *cls* as cards, or as rows with ``layout`` "list"."""
    attrs: Dict[str, Any] = {
        "class": "card-list-component",
        "data-source": cls["id"],
        "layout": spec.get("layout") or "cards",
    }
    _set_card_fields(attrs, spec, cls, classes)
    _set_list_options(attrs, spec, cls, classes)
    return {"type": "card-list", "attributes": attrs}


def _set_card_fields(
    attrs: Dict[str, Any], spec: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> None:
    for part in ("title", "subtitle", "badge", "image"):
        attr = next(
            (a for a in _all_attributes(cls, classes) if _names_match(a["name"], spec.get(f"{part}Field"))), None
        )
        if attr:
            attrs[f"{part}-field"] = attr["id"]


def _record_details_component(
    columns: List[str], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """The fields of the record a record page has open: *columns*, else every attribute."""
    attrs: Dict[str, Any] = {"class": "record-details-component", "data-source": cls["id"]}
    fields = [
        {k: c[k] for k in ("field", "fieldId") if k in c} for c in _match_columns(columns, cls, classes)[0]
    ]
    if fields:
        attrs["fields"] = json.dumps(fields)
    return {"type": "record-details", "attributes": attrs}


def _has_read_only_table(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    if node.get("type") == "table" and attrs.get("action-buttons") == "false":
        return True
    return any(_has_read_only_table(child) for child in node.get("components") or [])


def _dashboard_component(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a dashboard section with a table + charts for the bound class."""
    title = _clean_text(section_spec.get("title"), fallback="Dashboard")
    cls = _resolve_class_binding(section_spec, class_metadata)

    # Build sub-components: a table + up to 2 charts
    components: List[Dict[str, Any]] = [
        {
            "tagName": "h2",
            **text_fields(title),
            "style": {
                "margin": "0 0 20px 0",
                "font-size": "1.35rem",
                "font-weight": "700",
                "color": "var(--ds-text, #0f172a)",
            },
        },
    ]

    # Table
    table_spec = dict(section_spec)
    table_spec["type"] = "table"
    table_spec["title"] = f"{cls['name']} Data" if cls else "Data Table"
    components.append(_table_component(table_spec, class_metadata))

    if cls:
        numeric_attrs = [a for a in _all_attributes(cls, class_metadata) if a.get("isNumeric")]
        if numeric_attrs:
            # Bar chart
            chart_spec = dict(section_spec)
            chart_spec["type"] = "bar_chart"
            chart_spec["title"] = f"{cls['name']} Overview"
            components.append(_chart_component("bar-chart", chart_spec, class_metadata))

            if len(numeric_attrs) >= 2:
                # Pie chart for the second numeric attribute
                pie_spec = dict(section_spec)
                pie_spec["type"] = "pie_chart"
                pie_spec["title"] = f"{cls['name']} Distribution"
                components.append(_chart_component("pie-chart", pie_spec, class_metadata))

    # Charts grid container
    chart_grid: Dict[str, Any] = {
        "tagName": "div",
        "style": {
            "display": "grid",
            "grid-template-columns": "1fr 1fr",
            "gap": "20px",
            "margin-top": "20px",
        },
        "components": components[2:],  # Charts only (skip h2 + table)
    }

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-dashboard"},
        "style": {
            "padding": "32px",
            "background-color": "var(--ds-surface, #ffffff)",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid var(--ds-border, #f1f5f9)",
        },
        "components": [components[0], components[1], chart_grid] if len(components) > 2 else components,
    }


# ---------------------------------------------------------------------------
# Card wrapper — wraps bare data components (table, chart) inside a styled card
# ---------------------------------------------------------------------------

def _card_wrap(title: str, inner: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap a bare data component (table, chart) inside a styled card with a title."""
    components: List[Dict[str, Any]] = []
    if title:
        components.append({
            "tagName": "h2",
            **text_fields(title),
            "style": {
                "margin": "0 0 16px 0",
                "font-size": "1.25rem",
                "font-weight": "700",
                "color": "var(--ds-text, #0f172a)",
            },
        })
    components.append(inner)
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-card"},
        "style": {
            "padding": "28px",
            "background-color": "var(--ds-surface, #ffffff)",
            "border-radius": "14px",
            "margin": "12px 24px",
            "box-shadow": "0 1px 4px rgba(0,0,0,0.06)",
            "border": "1px solid var(--ds-border, #f1f5f9)",
        },
        "components": components,
    }


# ---------------------------------------------------------------------------
# Metric card component
# ---------------------------------------------------------------------------

_AGGREGATIONS = {
    "count": "count", "sum": "sum", "total": "sum", "avg": "avg", "average": "avg",
    "mean": "avg", "min": "min", "minimum": "min", "max": "max", "maximum": "max",
}


def _aggregation(value: Any) -> Optional[str]:
    """The aggregation *value* names (count/sum/avg/min/max), else ``None``."""
    return _AGGREGATIONS.get(_clean_text(value).lower())


def _metric_binding(
    cls: Dict[str, Any], value_field: Any, aggregation: Any, classes: Iterable[Dict[str, Any]],
) -> tuple:
    """``(data attribute or None, aggregation)`` of a metric card on *cls*.

    With no value field (or a count) the card counts records; otherwise it
    aggregates the numeric field, a sum unless another aggregation is asked.
    A non-numeric field would show the last row's text/id as the "metric".
    """
    agg = _aggregation(aggregation)
    if agg == "count" or (not _clean_text(value_field) and agg is None):
        return None, "count"
    attr = _value_attribute(cls, value_field, classes) or _pick_data_field(cls, classes)
    if attr and attr.get("isNumeric"):
        return attr, agg or "sum"
    return None, "count"


# Spellings of a comparison -> the operator the generated app's filter reads.
_FILTER_OPERATORS = {
    "==": "==", "=": "==", "eq": "==", "equals": "==", "is": "==",
    "!=": "!=", "<>": "!=", "ne": "!=", "neq": "!=", "not": "!=",
    ">": ">", "gt": ">", ">=": ">=", "gte": ">=", "ge": ">=",
    "<": "<", "lt": "<", "<=": "<=", "lte": "<=", "le": "<=",
}
_FILTER_TRUTH = {
    "true": "true", "yes": "true", "1": "true", "false": "false", "no": "false", "0": "false",
}
_ISO_DATE_START_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# A number with a "." decimal point and no grouping: "1,5" or "1.000,50" is refused.
_FILTER_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
# What the generated app's filter parser reads as syntax in a value: a
# separator anywhere, or the word 'in' / 'contains' followed by more text.
_FILTER_SYNTAX_RE = re.compile(r"&&|[;,]|\band\b|(?:^|\s)(?:in|contains)\s+\S", re.IGNORECASE)


def _bind_filter(bind: Any) -> Optional[Dict[str, Any]]:
    """The filter a bind states, or ``None`` (a blank one states nothing)."""
    spec = bind.get("filter") if isinstance(bind, dict) else None
    if not isinstance(spec, dict):
        return None
    value = spec.get("value")
    stated = _clean_text(spec.get("field")) or (value is not None and str(value).strip())
    return spec if stated else None


def _filter_value(attr: Dict[str, Any], raw: Any, equality: bool) -> Optional[str]:
    """*raw* as a value of *attr*'s type for the generated app's filter: a
    literal of its enumeration, true / false, a plain decimal number, an ISO
    date or text. ``None`` when it is no such value, or the comparison is an
    ordering the type does not have."""
    if isinstance(raw, bool):
        text = "true" if raw else "false"
    elif isinstance(raw, (int, float)):
        text = str(raw)
    else:
        text = _clean_text(raw)
        if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
            text = text[1:-1].strip()
    if not text:
        return None
    attr_type = str(attr.get("type", "")).lower()
    if attr.get("enumLiterals"):
        def key(name: str) -> str:
            return "".join(_name_words(name))

        literals = attr["enumLiterals"]
        hits = [lit for lit in literals if lit.lower() == text.lower()] or [
            lit for lit in literals if key(lit) == key(text)
        ]
        return hits[0] if equality and len(hits) == 1 else None
    if attr_type in ("bool", "boolean"):
        return _FILTER_TRUTH.get(text.lower()) if equality else None
    if attr.get("isNumeric"):
        # Written out in full: the app reads neither an exponent nor a rounded value as meant.
        return format(Decimal(text), "f") if _FILTER_NUMBER_RE.fullmatch(text) else None
    if attr_type in ("date", "datetime"):
        stamp = text.replace(" ", "T")
        try:
            datetime.fromisoformat(stamp)
        except ValueError:
            return None
        return stamp if _ISO_DATE_START_RE.match(stamp) else None
    if attr.get("isString"):
        return text if equality and "\n" not in text else None
    return None


def _filter_expression(
    cls: Dict[str, Any], spec: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Optional[str]:
    """The filter BESSER reads off a widget (``status == active``), or
    ``None`` when *spec* is not a condition the class model can evaluate:
    one attribute of *cls* compared with a fixed value of its type.
    """
    attr = next(
        (a for a in _all_attributes(cls, classes) if _names_match(a["name"], spec.get("field"))),
        None,
    )
    operator = _FILTER_OPERATORS.get(_clean_text(spec.get("operator"), fallback="==").lower())
    if not attr or not operator:
        return None
    value = _filter_value(attr, spec.get("value"), operator in ("==", "!="))
    if value is None:
        return None
    if _FILTER_SYNTAX_RE.search(value):
        # The app would split the text form there; it reads the JSON form as one condition.
        return json.dumps({"field": attr["name"], "op": operator, "value": value}, ensure_ascii=False)
    if attr.get("isString") and not attr.get("enumLiterals"):
        value = f"'{value}'"
    return f"{attr['name']} {operator} {value}"


def _filter_of(
    spec: Dict[str, Any], cls: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]],
) -> str:
    """The filter expression of a widget on *cls*, ``""`` without a usable one."""
    stated = _bind_filter(spec)
    return (_filter_expression(cls, stated, class_metadata or [cls]) or "") if stated else ""


def _has_unusable_filter(bind: Any, class_metadata: Optional[List[Dict[str, Any]]]) -> bool:
    """Whether *bind* is a class-bound widget stating a filter the class model
    cannot evaluate: built without it, the widget shows the wrong records."""
    if not _bind_filter(bind) or _clean_text(bind.get("kind")).lower() == "form":
        return False
    cls = _resolve_class_binding({"className": bind.get("className")}, class_metadata)
    return bool(cls) and not _filter_of(bind, cls, class_metadata)


def _unusable_filter_message(bind: Dict[str, Any]) -> str:
    kind = _clean_text(bind.get("kind"), fallback="widget").replace("_", " ")
    return (
        f"I couldn't filter the {kind}: the condition does not compare an attribute of the "
        "class diagram with a fixed value, so it would show the wrong records."
    )


def _metric_card_component(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a GrapesJS metric-card component bound to a class attribute."""
    title = _clean_text(section_spec.get("title"), fallback="Metric")
    cls = _resolve_class_binding(section_spec, class_metadata)

    card_attrs: Dict[str, Any] = {
        "class": "metric-card-component",
        "metric-title": title,
        "value-color": "#2c3e50",
        "value-size": "32",
        "show-trend": "false",
        "positive-color": "#27ae60",
        "negative-color": "#e74c3c",
        "format": "number",
    }

    if cls:
        card_attrs["data-source"] = cls["id"]
        data_attr, aggregation = _metric_binding(
            cls, section_spec.get("valueField"), section_spec.get("aggregation"), class_metadata,
        )
        if data_attr:
            card_attrs["data-field"] = data_attr["id"]
        card_attrs["aggregation"] = aggregation
        expression = _filter_of(section_spec, cls, class_metadata)
        if expression:
            card_attrs["filter"] = expression

    return {
        "type": "metric-card",
        "attributes": card_attrs,
        "style": {
            "width": "100%",
            "min-height": "140px",
            "margin": "8px 0",
        },
    }


# ---------------------------------------------------------------------------
# Stats grid — multiple metric cards in a responsive grid
# ---------------------------------------------------------------------------

def _stats_grid_component(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a grid of metric cards from a list of stat items.

    Reads the typed ``stats`` list (``{label, value}`` pairs) first, then
    falls back to ``items`` — which on the free-text complete-system path
    arrives as ``{label, value}`` dicts (or plain label strings). The
    LLM-provided ``value`` is preserved on the card. For the class-bound case each card binds to a
    DISTINCT numeric attribute instead of all cards sharing the first field.
    """
    title = _clean_text(section_spec.get("title"), fallback="Key Metrics")
    raw_stats = section_spec.get("stats") if isinstance(section_spec.get("stats"), list) else []
    if not raw_stats:
        raw_stats = section_spec.get("items") if isinstance(section_spec.get("items"), list) else []

    # Resolve class metadata for data binding
    cls = _resolve_class_binding(section_spec, class_metadata)

    # Distinct numeric fields so each card binds to its OWN attribute rather
    # than every card showing the same first numeric field.
    numeric_attrs: List[Dict[str, Any]] = []
    if cls:
        numeric_attrs = [a for a in _all_attributes(cls, class_metadata) if a.get("isNumeric")]
        if not numeric_attrs:
            fallback_attr = _pick_data_field(cls, class_metadata)
            numeric_attrs = [fallback_attr] if fallback_attr else []

    cards: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_stats):
        if isinstance(item, dict):
            label = _clean_text(item.get("label") or item.get("name"), fallback="Metric")
            value = _clean_text(item.get("value"))
            fmt = _clean_text(item.get("format"), fallback="number")
        elif isinstance(item, str):
            label = item
            value = ""
            fmt = "number"
        else:
            continue

        card_attrs: Dict[str, Any] = {
            "class": "metric-card-component",
            "metric-title": label,
            "value-color": "#2c3e50",
            "value-size": "32",
            "show-trend": "false",
            "positive-color": "#27ae60",
            "negative-color": "#e74c3c",
            "format": fmt,
        }
        # Preserve the LLM-provided figure so it renders instead of being
        # discarded and recomputed to nothing.
        if value:
            card_attrs["metric-value"] = value
        if cls:
            card_attrs["data-source"] = cls["id"]
            if numeric_attrs:
                data_attr = numeric_attrs[idx % len(numeric_attrs)]
                if data_attr:
                    card_attrs["data-field"] = data_attr["id"]

        cards.append({
            "type": "metric-card",
            "attributes": card_attrs,
            "style": {
                "width": "100%",
                "min-height": "140px",
            },
        })

    if not cards:
        cards = [
            _stat_placeholder("Total", cls, class_metadata),
            _stat_placeholder("Active", cls, class_metadata),
            _stat_placeholder("Growth", cls, class_metadata),
        ]

    col_count = min(len(cards), 4)
    return {
        "tagName": "section",
        "attributes": {"class": "assistant-stats-grid"},
        "style": {
            "display": "grid",
            "grid-template-columns": f"repeat({col_count}, 1fr)",
            "gap": "16px",
            "margin": "12px 24px",
        },
        "components": [
            *([
                {
                    "tagName": "h2",
                    **text_fields(title),
                    "style": {
                        "grid-column": "1 / -1",
                        "font-size": "1.25rem",
                        "font-weight": "700",
                        "color": "var(--ds-text, #0f172a)",
                        "margin": "0 0 4px 0",
                    },
                }
            ] if title else []),
            *cards,
        ],
    }


def _stat_placeholder(
    label: str, cls: Optional[Dict[str, Any]] = None, classes: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Return a real metric-card component as a placeholder stat card."""
    card_attrs: Dict[str, Any] = {
        "class": "metric-card-component",
        "metric-title": label,
        "value-color": "#2c3e50",
        "value-size": "32",
        "show-trend": "false",
        "positive-color": "#27ae60",
        "negative-color": "#e74c3c",
        "format": "number",
    }
    if cls:
        card_attrs["data-source"] = cls["id"]
        data_attr = _pick_data_field(cls, classes)
        if data_attr:
            card_attrs["data-field"] = data_attr["id"]
    return {
        "type": "metric-card",
        "attributes": card_attrs,
        "style": {
            "width": "100%",
            "min-height": "140px",
        },
    }


# ---------------------------------------------------------------------------
# Footer component
# ---------------------------------------------------------------------------

def _footer_component(title: str, body: str, items: List[str]) -> Dict[str, Any]:
    """Build a page footer with project name and optional link labels."""
    link_components = []
    for item in items:
        if isinstance(item, str) and item.strip():
            link_components.append({
                "tagName": "a",
                "attributes": {"href": "#"},
                **text_fields(item.strip()),
                "style": {
                    "color": "#94a3b8",
                    "text-decoration": "none",
                    "font-size": "0.85rem",
                    "transition": "color 0.2s",
                },
            })

    return {
        "tagName": "footer",
        "attributes": {"class": "assistant-footer"},
        "style": {
            "padding": "32px 48px",
            "background-color": "#0f172a",
            "color": "#94a3b8",
            "display": "flex",
            "justify-content": "space-between",
            "align-items": "center",
            "margin-top": "24px",
            "font-family": "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif",
        },
        "components": [
            {
                "tagName": "div",
                "components": [
                    {
                        "tagName": "div",
                        **text_fields(title or "Project"),
                        "style": {
                            "font-weight": "700",
                            "font-size": "1.1rem",
                            "color": "#ffffff",
                            "margin-bottom": "4px",
                        },
                    },
                    {
                        "tagName": "div",
                        **text_fields(body or "\u00a9 2026 All rights reserved."),
                        "style": {"font-size": "0.8rem"},
                    },
                ],
            },
            *([
                {
                    "tagName": "div",
                    "style": {"display": "flex", "gap": "20px"},
                    "components": link_components,
                }
            ] if link_components else []),
        ],
    }


# ---------------------------------------------------------------------------
# Two-column layout
# ---------------------------------------------------------------------------

def _two_column_component(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build a two-column layout.  The LLM provides left/right sub-sections."""
    title = _clean_text(section_spec.get("title"), fallback="")
    left_spec = section_spec.get("left") if isinstance(section_spec.get("left"), dict) else {}
    right_spec = section_spec.get("right") if isinstance(section_spec.get("right"), dict) else {}

    left_child = _build_section_component(left_spec, class_metadata) if left_spec else _content_component("Left", "Content")
    right_child = _build_section_component(right_spec, class_metadata) if right_spec else _content_component("Right", "Content")

    # Remove outer margins from children since the grid handles spacing
    for child in (left_child, right_child):
        if isinstance(child, dict) and "style" in child:
            child["style"]["margin"] = "0"

    components: List[Dict[str, Any]] = []
    if title:
        components.append({
            "tagName": "h2",
            **text_fields(title),
            "style": {
                "grid-column": "1 / -1",
                "font-size": "1.35rem",
                "font-weight": "700",
                "color": "var(--ds-text, #0f172a)",
                "margin": "0 0 8px 0",
            },
        })
    components.extend([left_child, right_child])

    return {
        "tagName": "section",
        "attributes": {"class": "assistant-two-column"},
        "style": {
            "display": "grid",
            "grid-template-columns": "1fr 1fr",
            "gap": "20px",
            "margin": "12px 24px",
        },
        "components": components,
    }


# ---------------------------------------------------------------------------
# Action button component (method execution)
# ---------------------------------------------------------------------------

def _action_button_component(
    method: Dict[str, Any],
    cls: Dict[str, Any],
    table_id: str = "",
) -> Dict[str, Any]:
    """Build a GrapesJS action-button component for a class method."""
    label = _human_label(method["name"])
    return {
        "type": "action-button",
        "content": label,
        "attributes": {
            "class": "action-button-component",
            "type": "button",
            "data-button-label": label,
            "data-action-type": "run-method",
            "data-method-class": cls["id"],
            "data-method": method["id"],
            "data-instance-source": table_id,
            "instance-method": "true" if method.get("isInstanceMethod") else "false",
        },
        "button-label": label,
        "action-type": "run-method",
        "method-class": cls["id"],
        "method": method["id"],
        "instance-source": table_id,
        "confirmation-required": False,
        "style": {
            "display": "inline-flex",
            "align-items": "center",
            "padding": "6px 14px",
            "background-color": "var(--ds-primary, #2563eb)",
            "color": "var(--ds-on-primary, #ffffff)",
            "border-radius": "4px",
            "font-size": "13px",
            "font-weight": "600",
            "cursor": "pointer",
            "border": "none",
            "margin": "4px",
        },
    }


def _method_buttons_row(cls: Dict[str, Any], table_id: str = "") -> Optional[Dict[str, Any]]:
    """Build a row of action buttons for all methods in *cls*.

    Returns ``None`` when the class has no methods.
    """
    methods = cls.get("methods", [])
    if not methods:
        return None

    buttons = [_action_button_component(m, cls, table_id) for m in methods]
    return {
        "tagName": "div",
        "attributes": {"class": "assistant-method-buttons"},
        "style": {
            "display": "flex",
            "flex-wrap": "wrap",
            "gap": "8px",
            "margin": "16px 0",
        },
        "components": buttons,
    }


# ---------------------------------------------------------------------------
# Navigation sidebar
# ---------------------------------------------------------------------------

def _nav_header_component(
    page_names: List[str],
    active_page: str = "",
    project_name: str = "BESSER",
) -> Dict[str, Any]:
    """Build a horizontal navigation header bar with links to all pages.

    This is injected at the top of every LLM-generated page so users can
    navigate between pages.  The active page link is visually highlighted.
    Its look is in the class rules of ``_nav_rules``, so the authored CSS and
    the style panel can change it.
    """
    nav_links: List[Dict[str, Any]] = []
    for name, route in zip(page_names, _page_routes(page_names)):
        is_active = name.lower() == active_page.lower()
        nav_links.append({
            "type": "link",
            "attributes": {
                "class": "assistant-nav-link" + (" assistant-nav-link-active" if is_active else ""),
                "href": route,
                "data-navigate-to": route.strip("/"),
                **({"aria-current": "page"} if is_active else {}),
            },
            "components": [{"type": "textnode", "content": name}],
        })

    return {
        "tagName": "nav",
        "attributes": {"class": "assistant-nav-header"},
        "components": [
            {
                "type": "text",
                "attributes": {"class": "assistant-nav-brand"},
                "components": [{"type": "textnode", "content": project_name}],
            },
            {
                "attributes": {"class": "assistant-nav-links"},
                "components": nav_links,
            },
        ],
    }


def _nav_rules(tokens: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The look of the navigation header, in the app's theme."""
    palette = tokens["palette"]

    def theme(name: str) -> str:
        return f"var(--ds-{name}, {palette[name]})"

    # A light main color does not read as text on the bar
    active = theme("primary" if reads_on(palette["primary"], palette["surface"]) else "text")
    rules = {
        "assistant-nav-header": {
            "background-color": theme("surface"),
            "padding": "8px 32px",
            "min-height": "64px",
            "display": "flex",
            "flex-wrap": "wrap",
            "justify-content": "space-between",
            "align-items": "center",
            "font-family": tokens.get("font", "'Segoe UI', system-ui, sans-serif"),
            "box-shadow": "0 1px 3px rgba(0,0,0,0.06)",
            "border-bottom": f"1px solid {theme('border')}",
            "position": "sticky",
            "top": "0",
            "z-index": "50",
        },
        "assistant-nav-brand": {
            "font-size": "1.25rem", "font-weight": "700", "color": theme("text"), "letter-spacing": "-0.01em",
        },
        "assistant-nav-links": {"display": "flex", "flex-wrap": "wrap", "gap": "4px", "align-items": "center"},
        "assistant-nav-link": {
            "color": theme("muted"),
            "text-decoration": "none",
            "font-weight": "500",
            "font-size": "0.9rem",
            "padding": "8px 16px",
            "border-radius": f"var(--ds-radius, {tokens.get('radius', '8px')})",
            "transition": "all 0.2s",
        },
        "assistant-nav-link-active": {
            "color": active, "font-weight": "600", "box-shadow": f"inset 0 -2px 0 {active}", "border-radius": "0",
        },
    }
    return [{"selectors": [{"name": name}], "style": style} for name, style in rules.items()] + [{
        # Starts where the sections in ``_main_container`` start: the band has the padding of
        # a section, the container the 16px of the page
        "selectors": [], "selectorsAdd": ".ds-hero > .ds-container, .ds-footer > .ds-container",
        "style": {
            "max-width": f"calc(1200px - 2 * {tokens['spacing']['md']})",
            "padding-left": "16px", "padding-right": "16px",
        },
    }]


def _legacy_section_component(section_spec: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    section_type = _clean_text(section_spec.get("type"), fallback="content").lower()
    title = _clean_text(section_spec.get("title"), fallback="New Section")
    body = _clean_text(section_spec.get("body"), fallback="Section content")
    cta_label = _clean_text(section_spec.get("ctaLabel"), fallback="Continue")
    items = section_spec.get("items") if isinstance(section_spec.get("items"), list) else []
    fields = section_spec.get("fields") if isinstance(section_spec.get("fields"), list) else []

    if section_type in {"hero", "landing"}:
        return _hero_component(title, body, cta_label)
    if section_type in {"feature_list", "features", "list"}:
        return _feature_list_component(title, [str(item) for item in items])
    if section_type in {"form", "contact_form", "signup_form"}:
        # Only a form naming its class creates records: a contact or search
        # form in a one-class app must not post to that class.
        form_cls = (
            _resolve_class_binding(section_spec, class_metadata)
            if _clean_text(section_spec.get("className")) else None
        )
        return _form_component(
            title, [str(field) for field in fields], _clean_text(section_spec.get("ctaLabel")), form_cls, class_metadata,
            default_cta=cta_label,
        )
    if section_type in {"footer"}:
        return _footer_component(title, body, [str(i) for i in items])
    if section_type in {"stats_grid", "stats-grid", "stats", "metrics_grid", "metrics"}:
        return _stats_grid_component(section_spec, class_metadata)
    if section_type in {"two_column", "two-column", "split", "columns"}:
        return _two_column_component(section_spec, class_metadata)

    # ── Data-bound components (charts, tables, dashboards) ──────────
    if section_type in {"table", "data_table"}:
        return _card_wrap(title, _table_component(section_spec, class_metadata))
    if section_type in {"bar_chart", "bar-chart", "barchart"}:
        return _card_wrap(title, _chart_component("bar-chart", section_spec, class_metadata))
    if section_type in {"pie_chart", "pie-chart", "piechart"}:
        return _card_wrap(title, _chart_component("pie-chart", section_spec, class_metadata))
    if section_type in {"line_chart", "line-chart", "linechart"}:
        return _card_wrap(title, _chart_component("line-chart", section_spec, class_metadata))
    if section_type in {"radar_chart", "radar-chart", "radarchart"}:
        return _card_wrap(title, _chart_component("radar-chart", section_spec, class_metadata))
    if section_type in {"chart"}:
        return _card_wrap(title, _chart_component("bar-chart", section_spec, class_metadata))
    if section_type in {"dashboard"}:
        return _dashboard_component(section_spec, class_metadata)
    if section_type in {"metric_card", "metric-card", "metric_cards", "kpi", "metric"}:
        return _metric_card_component(section_spec, class_metadata)

    return _content_component(title, body)


# ---------------------------------------------------------------------------
# LLM-authored HTML sections + structured widget binding
# ---------------------------------------------------------------------------
#
# A section may now be authored three ways (checked in this order):
#   1. ``bind``  — a structured data binding; the server builds the typed,
#                  recognizer-compatible widget and splices it into optional
#                  LLM-authored HTML *chrome* at a ``<!--WIDGET:slot-->`` marker.
#   2. ``html``  — rich themed markup the LLM wrote using the .ds-* classes;
#                  converted to a component tree and normalized to a single
#                  section carrying a stable class + leading heading.
#   3. legacy    — today's typed ``type``/``fields`` builders (full back-compat).
# Every branch degrades gracefully: a failure falls back to the typed builder
# for the declared kind or a themed content box — a section NEVER crashes the
# whole page.

_HEADING_TAGS = ("h1", "h2", "h3")

# Chart ``bind.kind`` -> the chart-type token the typed builder expects.
_BIND_CHART_KINDS = {
    "bar_chart": "bar-chart",
    "pie_chart": "pie-chart",
    "line_chart": "line-chart",
    "radar_chart": "radar-chart",
}


def _section_has_heading(node: Dict[str, Any]) -> bool:
    """True if *node* is or holds an h1/h2/h3 with text: the heading
    ``_section_label`` reads and the edit-ops match on."""
    return bool(_heading_text(node))


def _ensure_section_class(node: Dict[str, Any], fallback: str = "ds-section") -> None:
    """Guarantee *node* carries a non-empty ``class`` so edit-ops can locate it."""
    attrs = node.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}
        node["attributes"] = attrs
    if not _clean_text(attrs.get("class")):
        attrs["class"] = fallback


def _is_chrome_section(node: Dict[str, Any]) -> bool:
    """True for full-width chrome (footer / nav) that locates by class, not a
    heading — so we don't inject a spurious filler heading into it."""
    tag = node.get("tagName", "")
    if tag in ("footer", "nav"):
        return True
    attrs = node.get("attributes")
    cls = attrs.get("class", "") if isinstance(attrs, dict) else ""
    classes = set(cls.split()) if isinstance(cls, str) else set()
    return bool(classes & {"ds-footer", "ds-nav", "assistant-footer", "assistant-nav-header"})


def _prepend_heading(node: Dict[str, Any], title: str) -> None:
    """Insert a leading ``<h2 class="ds-heading">`` so the section has a title."""
    heading = {
        "tagName": "h2",
        "attributes": {"class": "ds-heading"},
        **text_fields(_clean_text(title, fallback="Section")),
    }
    # A section whose only child was text is stored via ``content`` — convert it
    # back to a textnode child so we can prepend the heading before it.
    if "content" in node and not isinstance(node.get("components"), list):
        node["components"] = [{"type": "textnode", "content": node.pop("content")}]
    comps = node.get("components")
    if not isinstance(comps, list):
        comps = []
        node["components"] = comps
    comps.insert(0, heading)


def _normalize_html_section(
    nodes: List[Dict[str, Any]],
    title: str = "Section",
    class_hint: str = "ds-section",
    kept: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Collapse a converted-HTML node list into ONE stable section node.

    Guarantees exactly one top-level node with a class + a leading heading so
    downstream edit-ops (which treat one section == one node) keep matching.
    Returns ``None`` when there is nothing renderable (caller then falls back).
    *kept* is set when edit_section rebuilds a section from its own source:
    that markup is taken as written, with no heading or class added.
    """
    real = [n for n in nodes if isinstance(n, dict)]
    if not real:
        return None
    if len(real) == 1 and real[0] in (kept or []):
        return real[0]  # a lone widget restored from its keep marker (a copy) is the section
    if len(real) == 1 and _clean_text(real[0].get("tagName")):
        section = real[0]
    else:
        section = {"tagName": "section", "attributes": {"class": class_hint}, "components": real}
    if kept is not None:
        return section
    _ensure_section_class(section, class_hint)
    # Only inject a heading when we have a REAL title. Prepending a generic
    # "Section" (the old fallback) leaked ugly placeholder headings onto every
    # heading-less band (stats rows, CTA bands, image strips). Edit-op matching
    # relies on the stable class, not a forced heading, so skipping is safe.
    clean_title = _clean_text(title)
    if (
        clean_title
        and clean_title.lower() != "section"
        and not _is_chrome_section(section)
        and not _section_has_heading(section)
    ):
        _prepend_heading(section, clean_title)
    return section


def _ds_card_section(
    title: str, widget_node: Dict[str, Any], heading: bool = True
) -> Dict[str, Any]:
    """Wrap a bare widget in a themed ``.ds-section``, in a ``.ds-card`` unless it
    draws its own, with a heading unless *heading* is False."""
    card_children: List[Dict[str, Any]] = [widget_node]
    if heading:
        card_children.insert(0, {
            "tagName": "h3",
            "attributes": {"class": "ds-heading"},
            **text_fields(_clean_text(title, fallback="Section")),
        })
    return {
        "tagName": "section",
        "attributes": {"class": "ds-section"},
        "components": card_children if _draws_own_card(widget_node) else [
            {"tagName": "div", "attributes": {"class": "ds-card"}, "components": card_children}
        ],
    }


def _bind_default_title(bind: Dict[str, Any]) -> str:
    return _clean_text(bind.get("kind"), fallback="Data").replace("_", " ").title()


def _first_heading_text(nodes: Any) -> str:
    """Text of the first h1-h4 in a converted node tree, or ``""``."""
    for node in nodes if isinstance(nodes, list) else []:
        if not isinstance(node, dict):
            continue
        if node.get("tagName") in ("h1", "h2", "h3", "h4"):
            text = _node_text(node)
            if text:
                return text
        found = _first_heading_text(node.get("components"))
        if found:
            return found
    return ""


def _remove_heading(nodes: Any, text: str) -> bool:
    """Remove the first h1-h4 whose text is *text* (case-insensitive); True if one was removed."""
    wanted = text.casefold()
    for i, node in enumerate(nodes if isinstance(nodes, list) else []):
        if not isinstance(node, dict):
            continue
        if node.get("tagName") in ("h1", "h2", "h3", "h4") and _node_text(node).casefold() == wanted:
            del nodes[i]
            return True
        if _remove_heading(node.get("components"), text):
            return True
    return False


def _node_text(node: Any) -> str:
    """All visible text under *node*, whitespace-collapsed."""
    parts: List[str] = []

    def _walk(n: Any) -> None:
        if not isinstance(n, dict):
            return
        if isinstance(n.get("content"), str):
            parts.append(n["content"])
        for child in n.get("components") or []:
            _walk(child)

    _walk(node)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _widget_fallback_title(
    kind: str, cls: Optional[Dict[str, Any]], value_field: str, aggregation: Any, classes: Iterable[Dict[str, Any]],
) -> str:
    """A specific widget title from the bound class when the LLM gave none."""
    if not cls:
        return ""
    name = cls["name"]
    if kind == "table":
        return f"{name} List"
    if kind == "metric_card":
        attr, _ = _metric_binding(cls, value_field, aggregation, classes)
        if attr:
            return _human_label(f"{name} {attr['name']}")
        return f"{name} Count"
    return f"{name} Overview"


# Settings of a bind the widget builders read under the same name.
_WIDGET_OPTIONS = (
    "filter", "editable", "columnSettings", "searchable", "sortField", "sortDirection", "rowsPerPage",
    "rowPage", "relationship", "layout", "titleField", "subtitleField", "badgeField", "imageField",
    "groupBy", "palette",
)


def _set_form_options(attrs: Dict[str, Any], options: Dict[str, Any]) -> None:
    """Whether a bound form edits the open record, and what follows once it is saved."""
    if options.get("formMode"):
        attrs["data-mode"] = options["formMode"]
    if _clean_text(options.get("successMessage")):
        attrs["data-success-message"] = _clean_text(options["successMessage"])
    if _clean_text(options.get("successPage")):
        attrs[_SUCCESS_PAGE] = _clean_text(options["successPage"])


# Widgets that draw a card of their own; charts do not.
_OWN_CARD_TYPES = {"table", "metric-card", "card-list", "record-details", LOGIN_TYPE}


def _draws_own_card(node: Dict[str, Any]) -> bool:
    return node.get("type") in _OWN_CARD_TYPES or "assistant-form" in _classes_of(node)


def _drop_outer_card(nodes: Any, widget: Dict[str, Any]) -> None:
    """Take ``ds-card`` off an element that holds *widget*, which has a card of its own,
    and nothing else but a heading or buttons."""
    def small(node: Any) -> bool:
        if not isinstance(node, dict) or not _node_text(node):
            return isinstance(node, dict) and node.get("type") == "textnode"
        if node.get("tagName") in ("h1", "h2", "h3", "h4", "h5", "h6", "button") or _is_link(node):
            return True
        kids = node.get("components")
        return not node.get("content") and bool(kids) and node.get("type") != "textnode" and all(map(small, kids))

    for node in nodes if isinstance(nodes, list) else []:
        kids = node.get("components") if isinstance(node, dict) else None
        if not isinstance(kids, list):
            continue
        if widget in kids and all(k == widget or small(k) for k in kids) and isinstance(node.get("attributes"), dict):
            names = str(node["attributes"].get("class") or "").split()
            if "ds-card" in names:
                node["attributes"]["class"] = " ".join(n for n in names if n != "ds-card")
        _drop_outer_card(kids, widget)


def _build_bind_widget(
    bind: Dict[str, Any],
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build the typed, recognizer-compatible widget node for ``bind.kind``.

    Synthesizes a legacy-style section spec (className / sampleData / fields)
    the existing typed builders understand, so the widget keeps its exact
    recognizer contract (type:'table'+data-source+columns, type:'<chart>'+series,
    type:'metric-card', ...) while the surrounding skin is LLM-authored.
    """
    kind = _clean_text(bind.get("kind")).lower()
    cta = _clean_text(section_spec.get("ctaLabel"), fallback="Submit")
    class_name = _clean_text(bind.get("className")) or _clean_text(section_spec.get("className"))
    columns = [c for c in (bind.get("columns") or []) if isinstance(c, str) and c.strip()]
    sample = bind.get("sampleData") or section_spec.get("sampleData") or []
    value_field = _clean_text(bind.get("valueField"))
    title = (
        _clean_text(bind.get("title"))
        or _clean_text(section_spec.get("title"))
        or _clean_text(section_spec.get("_chromeHeading"))
        or _widget_fallback_title(
            kind, _resolve_class_binding({"className": class_name}, class_metadata)
            if class_name else None, value_field, bind.get("aggregation"), class_metadata or [],
        )
    )

    widget_spec: Dict[str, Any] = {
        "title": title,
        "className": class_name,
        "sampleData": sample,
        "fields": columns,
        "rows": bind.get("rows") or [],
        "labelField": _clean_text(bind.get("labelField")),
        "valueField": value_field,
        "aggregation": _clean_text(bind.get("aggregation")),
        **{key: bind.get(key) for key in _WIDGET_OPTIONS},
    }

    if kind in _BIND_CHART_KINDS:
        return _chart_component(_BIND_CHART_KINDS[kind], widget_spec, class_metadata)
    if kind == "table":
        return _table_component(widget_spec, class_metadata)
    if kind == "metric_card":
        return _metric_card_component(widget_spec, class_metadata)
    if kind == "form":
        form_cls = (
            _resolve_class_binding({"className": class_name}, class_metadata) if class_name else None
        )
        stated = _clean_text(section_spec.get("ctaLabel"))
        if form_cls and bind.get("formMode") == "edit":
            stated = stated or "Save changes"
        section = _form_component(
            title or "Form", columns, stated, form_cls, class_metadata, heading=False,
            default_cta=f"Add {form_cls['name'].lower()}" if form_cls else "Submit")
        form = section["components"][-1]
        if (form.get("attributes") or {}).get("data-source"):
            _set_form_options(form["attributes"], bind)
        return section
    if kind in ("card_list", "record_details"):
        cls = _resolve_class_binding({"className": class_name}, class_metadata)
        if cls and kind == "card_list":
            return _card_list_component(widget_spec, cls, class_metadata or [cls])
        if cls:
            return _record_details_component(columns, cls, class_metadata or [cls])
    if kind == "dashboard":
        return _dashboard_component(widget_spec, class_metadata)
    if kind == LOGIN_TYPE:
        # It has a title of its own: none beside a heading of the section.
        heading = _clean_text(section_spec.get("_chromeHeading"))
        stated = _clean_text(bind.get("title")) or None
        return login_component(bind.get("providers"), bind.get("password"), "" if heading else stated)
    # Unknown kind — a data table is the safest generic widget.
    return _table_component(widget_spec, class_metadata)


def _build_bound_section(
    section_spec: Dict[str, Any],
    bind: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
    kept: Optional[List[Dict[str, Any]]] = None,
    known: FrozenSet[str] = frozenset(),
) -> Dict[str, Any]:
    """Splice a typed widget into optional LLM chrome, or card-wrap it."""
    chrome = section_spec.get("html")
    nodes = restore_kept(html_to_components(chrome, known), kept or []) if _clean_text(chrome) else []
    widget_node = _build_bind_widget(
        bind, {**section_spec, "_chromeHeading": _first_heading_text(nodes)}, class_metadata
    )
    widget_attrs = widget_node.get("attributes") or {}
    title = (
        _clean_text(section_spec.get("title"))
        or _clean_text(bind.get("title"))
        or _clean_text(widget_attrs.get("chart-title") or widget_attrs.get("metric-title"))
        or _bind_default_title(bind)
    )
    # Tables, charts and metric cards draw their own title, in the editor and
    # in the generated app, so the section must not repeat it.
    widget_title = _clean_text(widget_attrs.get("chart-title") or widget_attrs.get("metric-title"))
    if widget_node.get("type") == LOGIN_TYPE:
        title = ""

    if _clean_text(chrome):
        if widget_title:
            _remove_heading(nodes, widget_title)
            title = ""
        nodes, placed = splice_widget(nodes, widget_node)
        if not placed:
            # Chrome without a marker: keep the authored skin AND append the
            # widget in a card so its data still renders (nothing lost).
            nodes = list(nodes) + [
                {"tagName": "div", "attributes": {"class": "ds-card"}, "components": [widget_node]}
            ]
        if _draws_own_card(widget_node):
            _drop_outer_card(nodes, widget_node)
        section = _normalize_html_section(nodes, title=title, kept=kept)
        if section is not None:
            return section

    # No chrome (or empty conversion): wrap the widget in a themed card section.
    return _ds_card_section(title, widget_node, heading=bool(title) and not widget_title)


def _kpi_rows(built: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """The section nodes of a page, with each run of two or more metric-card
    sections laid side by side in one grid section: a section holds one
    widget, so a KPI row arrives as one full-width section per figure."""
    out: List[Dict[str, Any]] = []
    run: List[Dict[str, Any]] = []

    def flush() -> None:
        if len(run) < 2:
            out.extend(run)
        else:
            items = []
            for node in run:
                classes = [c for c in _classes_of(node) if c != "ds-section"]
                attrs = {k: v for k, v in (node.get("attributes") or {}).items() if k != "class"}
                if classes:
                    attrs["class"] = " ".join(classes)
                items.append({**node, "tagName": "div", "attributes": attrs})
            out.append({
                "tagName": "section", "attributes": {"class": "ds-section"},
                "components": [{
                    "tagName": "div",
                    "attributes": {"class": "ds-grid-2" if len(run) in (2, 4) else "ds-grid-3"},
                    "components": items,
                }],
            })
        run.clear()

    for spec, node in built:
        bind = spec.get("bind") if isinstance(spec, dict) else None
        if isinstance(bind, dict) and _clean_text(bind.get("kind")).lower() == "metric_card":
            run.append(node)
            continue
        flush()
        out.append(node)
    flush()
    return out


def _build_section_component(
    section_spec: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]] = None,
    kept: Optional[List[Dict[str, Any]]] = None,
    known: FrozenSet[str] = frozenset(),
) -> Dict[str, Any]:
    """Turn one section spec into ONE GrapesJS section node.

    *kept* holds the live widgets of the section an edit replaces: each goes
    back at its ``<!--WIDGET:keep-N-->`` marker. *known* are the addresses
    outside the app of that section: they stay.

    Branches: ``bind`` -> typed widget in LLM chrome; ``html`` -> authored
    themed markup; else -> legacy typed builder. Each branch is guarded so any
    failure degrades to the typed builder for the declared kind or a themed
    content box — a section is NEVER allowed to crash the page.
    """
    if not isinstance(section_spec, dict):
        return _content_component("New Section", "Section content")

    bind = section_spec.get("bind")
    html = section_spec.get("html")

    # -- (1) DATA section: structured binding (+ optional LLM chrome) --------
    if isinstance(bind, dict) and _clean_text(bind.get("kind")):
        try:
            return _build_bound_section(section_spec, bind, class_metadata, kept, known)
        except Exception:
            logger.warning(
                "[GUINoCode] bind section failed; falling back to typed builder",
                exc_info=True,
            )
            fallback_spec = dict(section_spec)
            fallback_spec["type"] = _clean_text(bind.get("kind")) or "content"
            if not _clean_text(fallback_spec.get("className")):
                fallback_spec["className"] = _clean_text(bind.get("className"))
            try:
                return _legacy_section_component(fallback_spec, class_metadata)
            except Exception:
                return _content_component(
                    _clean_text(section_spec.get("title"), fallback="Section"), ""
                )

    # -- (2) HTML section: LLM-authored themed markup -----------------------
    if _clean_text(html):
        try:
            nodes, _ = splice_widget(restore_kept(html_to_components(html, known), kept or []))
            section = _normalize_html_section(
                nodes, title=_clean_text(section_spec.get("title"), fallback="Section"), kept=kept,
            )
            if section is not None:
                return section
        except Exception:
            logger.warning(
                "[GUINoCode] html section failed; falling back to content box",
                exc_info=True,
            )
        # Empty / unparseable html → themed content box (never crash).
        return _content_component(
            _clean_text(section_spec.get("title"), fallback="Section"),
            _clean_text(section_spec.get("body"), fallback="Section content"),
        )

    # -- (3) Legacy typed section (full back-compat) ------------------------
    try:
        return _legacy_section_component(section_spec, class_metadata)
    except Exception:
        logger.warning(
            "[GUINoCode] legacy section build failed; content fallback",
            exc_info=True,
        )
        return _content_component(
            _clean_text(section_spec.get("title"), fallback="Section"),
            _clean_text(section_spec.get("body"), fallback="Section content"),
        )


# ---------------------------------------------------------------------------
# Page actions: links, navigation buttons, method buttons
# ---------------------------------------------------------------------------
#
# Authored markup states intent in a friendly vocabulary — ``<a href="/route">``,
# ``<button data-page="Tasks">``, ``<button data-method="complete"
# data-class="Task">`` — and this pass rewrites it into the encodings the BESSER
# GUI processor and web-app generator already turn into behaviour:
#   * link      -> ``href`` = the exact route the processor gives the page;
#   * navigate  -> action-button, ``data-action-type=navigate`` +
#                  ``data-target-screen=<page id>`` (the editor's own encoding);
#   * method    -> action-button exactly as Basic CRUD builds it, with
#                  ``data-instance-source`` = the page's table for that class.
# Every bound table whose class has methods is followed by the missing method
# buttons, like a Basic CRUD page.

def _page_route(name: Any) -> str:
    """The route BESSER derives from a page name: ``/`` and the name in lower
    case, each run of characters that are not letters, digits or ``_`` as one
    ``-`` (``Q&A / Help`` -> ``/q-a-help``). Any other spelling of a route is
    redirected to the start page."""
    return "/" + re.sub(r"[^\w]+", "-", _clean_text(name).lower()).strip("-")


# A stored route BESSER keeps as is: letters, digits, "_" and "-" in each segment.
_STORED_ROUTE_RE = re.compile(r"(?:/[\w-]+)+")


def _model_page_routes(pages: List[Dict[str, Any]]) -> List[str]:
    """The route of each page, in page order, as BESSER assigns them: the
    page's stored ``route_path`` when it is URL-safe and not taken, else the
    route of its name (``Page_<n>`` without a name, ``Screen_<n>`` with a
    blank one); ``/page-<n>`` when that leaves no route, and ``-2``, ``-3``,
    ... for a route already taken. Pages are taken in id order."""
    routes: Dict[int, str] = {}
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


def _page_routes(names: List[Any]) -> List[str]:
    """The route of each page of a new design, in page order."""
    return _model_page_routes([{"name": name} for name in names])


def _route_table(model: Dict[str, Any]) -> List[Tuple[Dict[str, Any], str]]:
    """``(page, route)`` for each page of *model*."""
    pages = [p for p in model.get("pages") or [] if isinstance(p, dict)]
    return list(zip(pages, _model_page_routes(pages)))


def _new_route(model: Dict[str, Any], name: str) -> str:
    """The route of a new page called *name*: the one BESSER derives, numbered when a page has it, also one that was
    renamed and kept its address."""
    taken = {route for _page, route in _route_table(model)}
    base = _page_route(name)
    base = "/page" if base == "/" else base
    return next(route for n in itertools.count(1) for route in [base if n == 1 else f"{base}-{n}"] if route not in taken)


def _typed_addresses(model: Dict[str, Any]) -> frozenset:
    """The in-app addresses of links that no page of *model* has."""
    routes = {route for _page, route in _route_table(model)}
    return frozenset(
        address for page, _route in _route_table(model) for node in _walk_nodes(_ensure_page_wrapper(page))
        if _is_link(node) and not (node.get("attributes") or {}).get("data-navigate-to")
        for address in [_clean_text((node.get("attributes") or {}).get("href"))]
        if address.startswith("/") and address not in routes
    )


def _links_without_target(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The links of *model* that open nothing: ``#`` or no address, and no page chosen in the editor."""
    return [
        node for page in _pages_named(model, "") for node in _walk_nodes(_ensure_page_wrapper(page))
        if _is_link(node) and not (node.get("attributes") or {}).get("data-navigate-to")
        and _clean_text((node.get("attributes") or {}).get("href")) in ("", "#")
    ]


def _pages_by_route(table: List[Tuple[Dict[str, Any], str]]) -> Dict[str, Dict[str, str]]:
    """What a link can open: route -> name, id, record class and route of each page of a route *table*."""
    return {
        route: {"name": _clean_text(page.get("name")), "id": page.get("id"), "record_class": page.get("record_class"),
                "route": route}
        for page, route in table
    }


def _slug(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")


def _build_page_index(page_names: List[str]) -> List[Dict[str, str]]:
    """Stable ``{name, id, route}`` per page; ids are unique and name-derived."""
    index: List[Dict[str, str]] = []
    used: set = set()
    for name, route in zip(page_names, _page_routes(page_names)):
        base = f"page-{_slug(name) or 'page'}"
        page_id, n = base, 2
        while page_id in used:
            page_id, n = f"{base}-{n}", n + 1
        used.add(page_id)
        index.append({"name": name, "id": page_id, "route": route})
    return index


def _words(text: Any) -> List[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    return _name_words(spaced)


def _contains_phrase(words: List[str], phrase: List[str], exact: bool = False) -> bool:
    n = len(phrase)
    return n > 0 and any(
        all(words[i + j] == phrase[j] or not exact and _names_match(words[i + j], phrase[j]) for j in range(n))
        for i in range(len(words) - n + 1)
    )


def _is_named(page: Dict[str, str], name: str) -> bool:
    """Whether *name* names *page*, almost or, for the page of one record, exactly: "products" is not "Product"."""
    if page.get("record_class"):
        return "".join(_name_words(name)) == "".join(_name_words(page["name"]))
    return _names_match(name, page["name"])


def _find_page(
    ref: Any,
    page_index: List[Dict[str, str]],
    class_pages: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, str]]:
    """Resolve a route / page name / class name to a page entry."""
    ref = _clean_text(ref)
    if not ref:
        return None
    for page in page_index:
        if ref in (page["route"], page["id"]) or ref.lower() == page["name"].lower():
            return page
    path = ref.split("?")[0].strip("/#")
    candidates = [path] + [seg for seg in path.split("/") if seg]
    for cand in candidates:
        for page in page_index:
            if _is_named(page, cand):
                return page
        for class_name, page in class_pages.items():
            if not page.get("record_class") and _names_match(cand, class_name):
                return page
    return None


def _page_from_label(
    label: str,
    page_index: List[Dict[str, str]],
    class_pages: Dict[str, Dict[str, str]],
    current: Dict[str, str],
) -> Optional[Dict[str, str]]:
    """Infer a navigation target from visible text ("View all tasks" -> Tasks).

    Never returns the current page: a control that "navigates" to where the
    user already is does nothing.
    """
    words = _words(label)
    best, best_len = None, 0
    for page in page_index:
        phrase = _words(page["name"])
        if page is not current and len(phrase) > best_len and _contains_phrase(words, phrase, bool(page.get("record_class"))):
            best, best_len = page, len(phrase)
    if best:
        return best
    for class_name, page in class_pages.items():
        if page is not current and not page.get("record_class") and any(_names_match(w, class_name) for w in words):
            return page
    return None


def _find_method(
    ref: Any,
    classes: List[Dict[str, Any]],
) -> Optional[tuple]:
    """``(class, method)`` whose method name matches *ref*, if unique."""
    key = _words(ref)
    hits = [
        (cls, m) for cls in classes for m in cls.get("methods", [])
        if key and _words(m.get("name")) == key
    ]
    return hits[0] if len(hits) == 1 else None


def _method_from_label(label: str, classes: List[Dict[str, Any]]) -> Optional[tuple]:
    """``(class, method)`` whose name words all appear in *label*, if unique."""
    words = _words(label)
    hits = []
    for cls in classes:
        for m in cls.get("methods", []):
            mw = _words(m.get("name"))
            if mw and all(any(_names_match(w, x) for x in words) for w in mw):
                hits.append((cls, m))
    return hits[0] if len(hits) == 1 else None


def _make_method_button(node: Dict[str, Any], cls: Dict[str, Any], method: Dict[str, Any], table_id: str) -> None:
    """Turn an authored button into a run-method action-button, in place.

    Same props as ``_action_button_component`` (the Basic CRUD encoding); the
    authored classes, content and style are kept so the design survives.
    """
    label = _node_text(node) or _human_label(method["name"])
    attrs = node.setdefault("attributes", {})
    attrs.update({
        "type": "button",
        "data-button-label": label,
        "data-action-type": "run-method",
        "data-method-class": cls["id"],
        "data-method": method["id"],
        "data-instance-source": table_id,
        "instance-method": "true" if method.get("isInstanceMethod") else "false",
    })
    node.update({
        "type": "action-button",
        "button-label": label,
        "action-type": "run-method",
        "method-class": cls["id"],
        "method": method["id"],
        "instance-source": table_id,
        "confirmation-required": False,
    })
    # An explicit style keeps the editor's action-button default look off it.
    node.setdefault("style", {})


def _make_navigate_button(node: Dict[str, Any], page: Dict[str, str]) -> None:
    """Turn an authored button into a navigate action-button, in place."""
    label = _node_text(node) or page["name"]
    attrs = node.setdefault("attributes", {})
    attrs.update({
        "type": "button",
        "data-button-label": label,
        "data-action-type": "navigate",
        "data-target-screen": page["id"],
    })
    node.update({
        "type": "action-button",
        "button-label": label,
        "action-type": "navigate",
        "target-screen": f"page:{page['id']}",
    })
    node.setdefault("style", {})


# Label verbs of a record button, and words that may stand in for the class
# ("Delete selected" next to the page's only table).
_CRUD_VERBS = {
    "add": "create", "new": "create", "create": "create",
    "edit": "update", "update": "update", "modify": "update",
    "delete": "delete", "remove": "delete",
}
_CRUD_FILLER = {"new", "selected", "record", "item", "entry", "row", "this", "the", "a", "an"}
# "Add to cart" / "Remove from list" link records; they do not create or delete one.
_CRUD_RELATION_WORDS = {"to", "from", "into", "onto"}


def _crud_intent(
    label: str,
    class_ref: Any,
    classes: List[Dict[str, Any]],
    page_classes: List[Dict[str, Any]],
) -> Optional[tuple]:
    """``(action, class)`` for an "Add book" / "Edit" / "Delete loan" label.

    The class is the explicit ``data-class``, else the longest class name in
    the label, else - for a bare "Edit" / "Delete selected" - the page's only
    bound class.
    """
    words = _words(label)
    action = next((_CRUD_VERBS[w] for w in words if w in _CRUD_VERBS), None)
    if not action or _CRUD_RELATION_WORDS & set(words):
        return None
    cls = _resolve_class_binding({"className": class_ref}, classes) if _clean_text(class_ref) else None
    if cls is None:
        best = 0
        for candidate in classes:
            phrase = _words(candidate["name"])
            if len(phrase) > best and _contains_phrase(words, phrase):
                cls, best = candidate, len(phrase)
    if cls is None and len(page_classes) == 1 and all(
        w in _CRUD_VERBS or w in _CRUD_FILLER for w in words
    ):
        cls = page_classes[0]
    return (action, cls) if cls else None


def _make_crud_button(node: Dict[str, Any], action: str, cls: Dict[str, Any], table_id: str) -> None:
    """Turn an authored button into a create/update/delete action-button, in place.

    The editor's own encoding: ``data-entity-class`` = the class id and, when
    the class's table is on this page, ``data-instance-source`` = its id. The
    generated app runs the action through that table (its add dialog, or the
    selected row); a create with no table here navigates to the table's page.
    """
    label = _node_text(node) or f"{action.title()} {cls['name']}"
    attrs = node.setdefault("attributes", {})
    attrs.update({
        "type": "button",
        "data-button-label": label,
        "data-action-type": action,
        "data-entity-class": cls["id"],
    })
    node.update({
        "type": "action-button",
        "button-label": label,
        "action-type": action,
        "entity-class": cls["id"],
    })
    if table_id:
        attrs["data-instance-source"] = table_id
        node["instance-source"] = table_id
    if action == "delete":
        # A string: the processor lowercases the flag
        node["confirmation-required"] = "true"
        node["confirmation-message"] = f"Delete the selected {cls['name'].lower()}?"
    node.setdefault("style", {})


# Form controls a create form posts (not its buttons or a search box).
_FORM_CONTROL_TAGS = ("input", "select", "textarea")
_NON_FIELD_INPUT_TYPES = {"submit", "button", "reset", "image", "hidden", "search"}


def _form_controls(form: Dict[str, Any]) -> List[tuple]:
    """``(control node, names it goes by)`` for each field of *form*, in order.

    The names: its ``name``, ``id``, the text of its ``<label>`` (by ``for``,
    else the label right before it) and its placeholder.
    """
    label_for: Dict[str, str] = {}
    nodes: List[Dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        nodes.append(node)
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("tagName") == "label" and attrs.get("for"):
            label_for[str(attrs["for"])] = _node_text(node)
        for child in node.get("components") or []:
            _walk(child)

    for child in form.get("components") or []:
        _walk(child)

    controls: List[tuple] = []
    pending = ""
    for node in nodes:
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        tag = node.get("tagName")
        if tag == "label":
            pending = "" if attrs.get("for") else _node_text(node)
        elif tag in _FORM_CONTROL_TAGS:
            if tag == "input" and str(attrs.get("type", "text")).lower() in _NON_FIELD_INPUT_TYPES:
                continue
            ref = str(attrs.get("id") or attrs.get("name") or "")
            label = label_for.get(ref) or pending
            names = [attrs.get("name"), attrs.get("id"), label, attrs.get("placeholder")]
            controls.append((node, [n for n in names if _clean_text(n)]))
            pending = ""
    return controls


def _control_attribute(names: List[str], attrs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for name in names:
        attr = next((a for a in attrs if _names_match(a["name"], name)), None)
        if attr:
            return attr
    return None


def _form_class(form: Dict[str, Any], classes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The class an authored ``<form>`` is for: its ``data-class`` (as a bare name while the class diagram has no
    such class), else the one class whose own (then also inherited) attributes name every field."""
    stated = _clean_text((form.get("attributes") or {}).get("data-class"))
    if stated:
        return _resolve_class_binding({"className": stated}, classes) or {"name": stated}
    controls = _form_controls(form)
    for scope in (lambda c: c.get("attributes", []), lambda c: _all_attributes(c, classes)) if controls else ():
        matches = [c for c in classes if all(_control_attribute(names, scope(c)) for _, names in controls)]
        if matches:
            return matches[0] if len(matches) == 1 else None
    return None


def _send_buttons(form: Dict[str, Any]) -> List[str]:
    """The labels of the buttons that send *form*, or of all its buttons when none does."""
    found = [
        (str(attrs.get("type") or "submit").lower(),
         _node_text(node) or _clean_text(attrs.get("aria-label") or attrs.get("title") or attrs.get("value")))
        for node in _walk_nodes(form) for attrs in [node.get("attributes") if isinstance(node.get("attributes"), dict) else {}]
        if node.get("tagName") == "button" or attrs.get("type") in ("submit", "image")
    ]
    return [text for kind, text in found if kind not in ("button", "reset")] or [text for _kind, text in found]


def _looks_up(form: Dict[str, Any], classes: List[Dict[str, Any]], saves: Optional[Dict[str, Any]] = None) -> bool:
    """Whether an authored ``<form>`` finds records or signs somebody in, so that sending it must not add a record.

    What the form states counts first: ``role="search"``, or its ``data-class`` (*saves*: the class it saves
    already). Then its button: a form with a class searches only when the button means nothing else or names that
    class. A button without a word for it leaves it to the markup: a search input, a placeholder, a class name."""
    attrs = form.get("attributes") if isinstance(form.get("attributes"), dict) else {}
    if attrs.get("role") == "search":
        return True
    held = [n.get("attributes") if isinstance(n.get("attributes"), dict) else {} for n in _walk_nodes(form)]
    controls = _form_controls(form)
    has_search_input = any(a.get("type") == "search" for a in held)
    if has_search_input and not controls:
        return True
    buttons = _send_buttons(form)
    button = buttons[0] if buttons else ""
    has_password = any(a.get("type") == "password" or is_password_field(a.get("name"), "str") for a in held)
    if has_password and signs_in(button):
        return True
    stated = saves or bool(_clean_text(attrs.get("data-class")))
    own = saves or _form_class(form, classes)
    kind = _search_kind(button, own, classes)
    if kind == "search" or kind == "other" and not stated:
        # Beside a search there may be a button that saves
        return not any(set(label_words(b)) & _SAVE_WORDS for b in buttons[1:])
    if stated or has_password or not says_nothing(button):
        return False
    first = (controls[0][0].get("attributes") or {}) if controls else {}
    return has_search_input or _search_kind(
        first.get("placeholder") or first.get("aria-label"), own, classes) in ("search", "other") or any(
        is_search_name(name) and not any(_names_match(a["name"], name) for c in classes for a in c.get("attributes") or [])
        for name in str(attrs.get("class") or "").split() + [attrs.get("id"), attrs.get("name")]
        + [first.get(k) for k in ("class", "id", "name")])


_SAVE_WORDS = {"add", "new", "create", "save", "register"}


def _hide_passwords(form: Dict[str, Any]) -> None:
    """What people type into a password field is not shown, whatever the form does with it."""
    for node, names in _form_controls(form):
        kind = str((node.get("attributes") or {}).get("type") or "text").lower()
        if node.get("tagName") == "input" and kind == "text" and any(is_password_field(name, "str") for name in names):
            node.setdefault("attributes", {})["type"] = "password"


_UNBOUND = "input-"


def _keep_unbound(form: Dict[str, Any], classes: List[Dict[str, Any]]) -> None:
    """Rename the fields of a form that must not add a record: BESSER connects every form whose fields
    are named like the attributes of a class."""
    renamed = {}
    attributes = [a for c in classes for a in c.get("attributes") or []]
    for node in _walk_nodes(form):
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        for key in ("name", "id") if node.get("tagName") in _FORM_CONTROL_TAGS else ():
            value = _clean_text(attrs.get(key))
            if value and any(_names_match(a["name"], value) for a in attributes):
                attrs[key] = renamed[value] = f"{_UNBOUND}{value}"
    for node in _walk_nodes(form):
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("tagName") == "label" and attrs.get("for") in renamed:
            attrs["for"] = renamed[attrs["for"]]


def _bind_form(form: Dict[str, Any], classes: List[Dict[str, Any]]) -> None:
    """Bind an authored ``<form>`` to the class it creates records of, in place.

    The class is the form's ``data-class``, else the one class whose own (then
    also inherited) attributes name every field. It is bound only when its
    fields cover every attribute a new record needs, so a search, login or
    lookup form stays a plain form. Binding sets ``data-source`` = the class
    id and renames each field after its attribute. A form that cannot be bound
    yet keeps its ``data-class``: it is bound once the class diagram has it.
    """
    attrs = form.get("attributes") if isinstance(form.get("attributes"), dict) else {}
    if attrs.get("data-source"):
        return  # already bound
    _hide_passwords(form)
    if _looks_up(form, classes):
        attrs.pop("data-class", None)
        _keep_unbound(form, classes)
        return
    controls = _form_controls(form)
    cls = _form_class(form, classes)
    if not controls or cls is None or "id" not in cls:
        return
    class_attrs = _all_attributes(cls, classes)
    fields = [(node, _control_attribute(names, class_attrs)) for node, names in controls]
    covered = {attr["name"] for _, attr in fields if attr}
    if attrs.get("data-mode") != "edit" and any(_is_required(a) and a["name"] not in covered for a in class_attrs):
        logger.info("[GUINoCode] form fields do not cover %s; left unbound", cls["name"])
        return
    attrs["data-source"] = cls["id"]
    attrs.pop("data-class", None)
    form["attributes"] = attrs
    required_groups = set()
    for node, attr in fields:
        if attr:
            control_attrs = node.setdefault("attributes", {})
            control_attrs["name"] = attr["name"]
            # A radio group already offers its choices; a checkbox sends false unticked
            control_type = str(control_attrs.get("type", "")).lower()
            choice = control_type in ("radio", "checkbox")
            if attr.get("enumLiterals") and node.get("tagName") in ("input", "select") and not choice:
                _make_enum_select(node, attr)
            # One required radio makes HTML require a choice from its whole group
            radio_group = control_type == "radio" and attr["name"] not in required_groups
            if _is_required(attr) and (not choice or radio_group):
                control_attrs["required"] = "required"
                required_groups.add(attr["name"])


def _wire_page_actions(
    components: List[Dict[str, Any]],
    current: Dict[str, str],
    page_index: List[Dict[str, str]],
    class_pages: Dict[str, Dict[str, str]],
    class_metadata: Optional[List[Dict[str, Any]]],
    notes: Optional[List[str]] = None,
    typed: frozenset = frozenset(),
    idle: Tuple[Dict[str, Any], ...] = (),
) -> None:
    """Wire links, buttons and method rows on one page's component tree, in place.

    What a new widget asked for and cannot get is added to *notes* for the reply.
    What links had before an edit stays: *typed* are the addresses of no page, and
    *idle* the links that open nothing."""
    classes_by_id = {c["id"]: c for c in (class_metadata or [])}
    all_classes = list(classes_by_id.values())

    entries: List[tuple] = []  # (node, parent list, the <form> it is in or None)

    def _collect(items: List[Any], form: Optional[Dict[str, Any]]) -> None:
        for node in items:
            if not isinstance(node, dict):
                continue
            entries.append((node, items, form))
            children = node.get("components")
            if isinstance(children, list):
                _collect(children, node if _is_form(node) else form)

    _collect(components, None)

    # 1. Give each bound table a stable id so method buttons can target it.
    first_table: Dict[str, tuple] = {}
    new_tables: set = set()  # class ids whose table had no id: built in this pass
    page_slug = _slug(current["name"]) or "page"
    used_ids: set = set()
    for node, parent, _ in entries:
        if node.get("type") != "table":
            continue
        attrs = node.setdefault("attributes", {})
        class_id = attrs.get("data-source")
        if class_id not in classes_by_id:
            continue
        base = attrs.get("id") or f"table-{_slug(classes_by_id[class_id]['name'])}-{page_slug}"
        table_id, n = base, 2
        while table_id in used_ids:
            table_id, n = f"{base}-{n}", n + 1
        used_ids.add(table_id)
        if class_id not in first_table and not attrs.get("id"):
            new_tables.add(class_id)
        attrs["id"] = table_id
        known = first_table.get(class_id)
        # The buttons of a class act on its editable table when the page has both kinds
        if known is None or (_is_read_only(known[1]) and not _is_read_only(node)):
            first_table[class_id] = (table_id, node, parent)
    page_classes = [classes_by_id[cid] for cid in first_table]

    _resolve_widget_pages(
        [node for node, _, _ in entries], current, page_index, class_pages, all_classes,
        notes if notes is not None else [],
    )

    # 2. Forms that create a record of a class post it.
    for node, _, _ in entries:
        if node.get("tagName") == "form" and all_classes:
            _bind_form(node, all_classes)
        elif node.get("tagName") == "form":
            _hide_passwords(node)

    # 3. Authored buttons and links.
    anchors = {
        _slug(node_id): node_id for node, _, _ in entries
        for node_id in [(node.get("attributes") or {}).get("id")] if node_id and _slug(str(node_id))
    }
    routes = {page["route"]: page for page in page_index}
    wired: set = set()
    for node, _, form in entries:
        in_form = form is not None
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("type") == "action-button":
            # The editor also keeps these as data-* attributes.
            method_class = node.get("method-class") or attrs.get("data-method-class")
            method_id = node.get("method") or attrs.get("data-method") or attrs.get("data-method-name")
            if method_class and method_id:
                wired.add((method_class, method_id))
            # A table replaced by an edit had another id: its buttons act on the one there now
            source = node.get("instance-source") or attrs.get("data-instance-source")
            table = first_table.get(method_class or node.get("entity-class") or attrs.get("data-entity-class"))
            if source and table and source not in used_ids:
                node["instance-source"] = attrs["data-instance-source"] = table[0]
            continue
        tag = node.get("tagName")
        if tag == "button":
            method_ref = attrs.pop("data-method", None)
            class_ref = attrs.pop("data-class", None)
            page_ref = attrs.pop("data-page", None) or attrs.pop("data-target", None)
            action_ref = _CRUD_VERBS.get(_clean_text(attrs.pop("data-action", None)).lower())
            label = _node_text(node)
            is_submit = str(attrs.get("type", "submit")).lower() == "submit"
            form_bound = in_form and bool((form.get("attributes") or {}).get("data-source"))
            if in_form and is_submit and not method_ref and (form_bound or not page_ref):
                continue  # the form's own submit
            hit = target = None
            if method_ref:
                scope = all_classes
                if class_ref:
                    cls = _resolve_class_binding({"className": class_ref}, all_classes)
                    scope = [cls] if cls else []
                hit = _find_method(method_ref, scope) or _find_method(method_ref, page_classes)
                if not hit:
                    logger.warning("[GUINoCode] button method %r not in the class diagram", method_ref)
                    if notes is not None:
                        notes.append(f"The class diagram has no method **{method_ref}** for the button **{label}**.")
            crud = None
            if not method_ref:
                acted = _resolve_class_binding({"className": class_ref}, all_classes) if action_ref else None
                crud = (action_ref, acted) if acted else _crud_intent(label, class_ref, all_classes, page_classes)
                # Without an explicit page, a label naming a method runs it
                if crud and not acted and not page_ref and _method_from_label(label, page_classes):
                    crud = None
            if crud:
                action, cls = crud
                table_id = first_table.get(cls["id"], ("",))[0]
                # Update/delete act on the selected row of a table on this page;
                # create opens the add dialog of the class's table, here or on its page.
                if table_id or (action == "create" and cls["name"] in class_pages):
                    _make_crud_button(node, action, cls, table_id)
                    continue
            if not hit and page_ref:
                target = _find_page(page_ref, page_index, class_pages)
            if not hit and not target:
                hit = _method_from_label(label, page_classes)
                if not hit:
                    target = _page_from_label(label, page_index, class_pages, current)
            if hit:
                cls, method = hit
                table_id = first_table.get(cls["id"], ("",))[0]
                if table_id:
                    _make_method_button(node, cls, method, table_id)
                    wired.add((cls["id"], method["id"]))
                    continue
                # The generated app calls every method as '/x/{x_id}/methods/..'
                # on the row selected in the class's table; with no table here
                # the id is never filled in. Send the user to that table's page.
                target = class_pages.get(cls["name"])
                if target is current:
                    target = None
            if target:
                _make_navigate_button(node, target)
            elif page_ref and _slug(page_ref) in anchors:
                # A one-page site: the button jumps to a section of this page
                node["tagName"] = "a"
                node.pop("type", None)
                attrs.pop("type", None)
                attrs["href"] = f"#{anchors[_slug(page_ref)]}"
                node["attributes"] = attrs
        elif tag == "a" or node.get("type") == "link":
            if any(node is link for link in idle):
                continue
            href = _clean_text(attrs.get("href"))
            page_ref = attrs.pop("data-page", None)
            if href.startswith("#") and len(href) > 1 and not _find_page(href, page_index, {}):
                continue  # an in-page anchor
            if not page_ref and (_EXTERNAL_ADDRESS.match(href) or href in typed):
                continue  # set by the user: the converter lets no outside address through from a reply
            chosen = _link_route({"attributes": {"data-navigate-to": attrs.get("data-navigate-to")}}, routes)
            if chosen and not page_ref:
                attrs["href"] = chosen  # the page picked in the editor wins over the address
                continue
            target = (
                _find_page(page_ref, page_index, class_pages)
                or (_find_page(href, page_index, class_pages) if href not in ("", "#") else None)
                or _page_from_label(_node_text(node), page_index, class_pages, current)
            )
            section = next((anchors[_slug(r)] for r in (page_ref, href) if r and _slug(r) in anchors), None)
            if target:
                attrs["href"] = target["route"]
            else:
                # Any other address would open the start page; "#" opens nothing and shows as open in the editor.
                attrs["href"] = f"#{section}" if section else "#"
                attrs.pop("data-navigate-to", None)
            node["attributes"] = attrs

    # 4. Basic CRUD parity: every method of a bound class gets a button.
    # The table records the methods it gave one, so a button the user removed
    # stays removed and a method added to the class later gets one.
    for class_id, (table_id, node, parent) in first_table.items():
        if _is_read_only(node):
            continue  # its records are not managed here
        cls = classes_by_id[class_id]
        methods = cls.get("methods", [])
        record = node["attributes"].get("data-method-buttons")
        if record is None and class_id not in new_tables:
            given = {m["id"] for m in methods}  # a table from before the record: left as it is
        else:
            given = set(str(record or "").split())
        node["attributes"]["data-method-buttons"] = " ".join(m["id"] for m in methods)
        missing = [m for m in methods if (class_id, m["id"]) not in wired and m["id"] not in given]
        row = _method_buttons_row({**cls, "methods": missing}, table_id=table_id) if missing else None
        if row:
            pos = next(i for i, item in enumerate(parent) if item is node)
            parent.insert(pos + 1, row)


def _is_read_only(table: Dict[str, Any]) -> bool:
    return (table.get("attributes") or {}).get("action-buttons") == "false"


def _set_widget_attribute(node: Dict[str, Any], name: str, value: Any) -> None:
    """Set (or with ``None`` remove) a setting of a widget. The editor saves
    each one twice: among the attributes and as a property of the component."""
    attrs = node.setdefault("attributes", {})
    if value is None:
        attrs.pop(name, None)
        node.pop(name, None)
        return
    attrs[name] = value
    if name in node:
        node[name] = value


def _resolve_widget_pages(
    nodes: List[Dict[str, Any]],
    current: Dict[str, str],
    page_index: List[Dict[str, str]],
    class_pages: Dict[str, Dict[str, str]],
    classes: List[Dict[str, Any]],
    notes: List[str],
) -> None:
    """Give new widgets the pages and the relationship they asked for by name."""
    by_id = {c["id"]: c for c in classes}
    record_cls = _resolve_class_binding({"className": current.get("record_class")}, classes) if (
        current.get("record_class")) else None
    for node in nodes:
        attrs = node.get("attributes")
        if not isinstance(attrs, dict):
            continue
        for note_key, name in ((_ROW_PAGE, "row-screen"), (_SUCCESS_PAGE, "data-success-screen")):
            wanted = attrs.pop(note_key, None)
            page = _find_page(wanted, page_index, class_pages) if wanted else None
            shown = by_id.get(attrs.get("data-source"))
            if page and note_key == _ROW_PAGE and shown and not _shows_one(page.get("record_class"), shown, classes):
                notes.append(_no_record_page(page["name"], shown))
            elif page:
                _set_widget_attribute(node, name, f"page:{page['id']}")
            elif wanted:
                notes.append(f"There is no page named **{wanted}** to open.")
        relationship = attrs.pop(_RELATIONSHIP, None)
        cls = by_id.get(attrs.get("data-source"))
        if relationship is None or not record_cls or not cls or relationship.lower() == "all":
            continue
        ends = _ends_between(record_cls, cls, classes)
        chosen = [e for e in ends if _names_match(_end_name(e), relationship)] if relationship else ends
        if len(ends) == 1:
            chosen = ends  # one way is the way meant, also when named by its other role
        if len(chosen) == 1 or (relationship and chosen):
            _set_widget_attribute(node, "context-end", _end_name(chosen[0]))
        elif ends:
            names = ", ".join(f"**{_end_name(e)}**" for e in ends)
            notes.append(
                f"{record_cls['name']} leads to {cls['name']} in several ways ({names}): "
                f"the list on **{current['name']}** shows every {cls['name'].lower()} until you name one."
            )


def _shows_one(record_class: Any, cls: Dict[str, Any], classes: List[Dict[str, Any]]) -> bool:
    """Whether a page showing one *record_class* can show a record of *cls*: that class or one it inherits from."""
    names, queue = set(), [cls["name"]]
    while queue:
        name = queue.pop()
        if name not in names:
            names.add(name)
            queue += next((c.get("inheritsFrom") or [] for c in classes if c["name"] == name), [])
    return record_class in names


def _no_record_page(page_name: str, cls: Dict[str, Any]) -> str:
    name = _human_label(cls["name"])
    return (f"**{page_name}** does not show one {name}, so a click cannot open it: "
            f"ask me to add a page for one {name.lower()}.")


def _ends_between(
    source: Dict[str, Any], target: Dict[str, Any], classes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """The association ends that lead from *source* to *target* or to a class it inherits from."""
    return [e for e in _all_ends(source, classes) if _shows_one(e.get("targetClassName"), target, classes)]


def _dead_controls(page: Dict[str, Any], route: str) -> List[str]:
    """The labels of the buttons and links on a wired page that do nothing."""
    dead: List[str] = []

    def walk(node: Any, in_nav: bool, form: Optional[Dict[str, Any]]) -> None:
        if not isinstance(node, dict):
            return
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        tag = node.get("tagName")
        text = _node_text(node)
        if tag == "button" and node.get("type") != "action-button":
            submits = form is not None and str(attrs.get("type", "submit")).lower() == "submit"
            if not submits and text:
                dead.append(text)
        elif _is_link(node) and not in_nav and text and (
            _clean_text(attrs.get("href")) in ("", "#")
            # Until now a link without a target got the address of its own page
            or (attrs.get("href") == route and not _names_match(text, page.get("name")))
        ):
            dead.append(text)
        for child in node.get("components") or []:
            walk(child, in_nav or tag == "nav" or _band_kind(node) == "nav", node if _is_form(node) else form)

    walk(_ensure_page_wrapper(page), False, None)
    return dead


def _form_button(form: Dict[str, Any]) -> str:
    return next((
        text for node in _walk_nodes(form) if node.get("tagName") == "button" or "button" in str(node.get("type"))
        for text in [_node_text(node)] if text
    ), "The form")


def _unclear_form(form: Dict[str, Any], button: str, classes: List[Dict[str, Any]]) -> str:
    """What to say about a form whose *button* speaks of finding something that is not what the form keeps."""
    attrs = form.get("attributes") if isinstance(form.get("attributes"), dict) else {}
    cls = next((c for c in classes if attrs.get("data-source") == c["id"]), None)
    if cls and attrs.get("data-mode") != "edit" and _search_kind(button, cls, classes) in ("other", "unsure"):
        return (f"adds a record of **{cls['name']}** each time it is sent. "
                "If it should only search, ask me to make it a search form.")
    if attrs.get("data-source") or attrs.get("role") == "search" or not _looks_up(form, classes):
        return ""
    # The fields of a form that only looks something up were renamed
    was = copy.deepcopy(form)
    for node in _walk_nodes(was):
        held = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        for key in ("name", "id"):
            if str(held.get(key) or "").startswith(_UNBOUND):
                held[key] = held[key][len(_UNBOUND):]
    cls = _form_class(was, classes)
    if cls and _search_kind(button, cls, classes) == "other":
        return f"only searches, so it saves nothing. If it should add a record of **{cls['name']}**, ask me to connect it."
    return ""


def _open_forms(model: Dict[str, Any], classes: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Tuple[str, Optional[Dict[str, str]]]]:
    """The forms of the app that save nothing, and those whose button leaves it open whether they save:
    ``(page id, button)`` -> what to say, and the class to offer."""
    found = {}
    for page in _pages_named(model, ""):
        where = _clean_text(page.get("name"))
        for form in filter(_is_form, _walk_nodes(_ensure_page_wrapper(page))):
            attrs = form.get("attributes") if isinstance(form.get("attributes"), dict) else {}
            controls = _form_controls(form)
            fields = {str((n.get("attributes") or {}).get(k)).lower() for n in _walk_nodes(form) for k in ("type", "name")}
            button = _form_button(form)
            unclear = _unclear_form(form, button, classes)
            if unclear:
                found[(page.get("id"), button)] = (f"**{button}** on **{where}** {unclear}", None)
                continue
            if (
                attrs.get("data-source") or not controls or signs_in(button) or _looks_up(form, classes)
                or not attrs.get("data-class") and _search_kind(button, None, classes)
                or fields & {"q", "query", "search", "password"}
            ):
                continue
            name = _clean_text(attrs.get("data-class"))
            cls = _resolve_class_binding({"className": name}, classes) if name else None
            offer = None
            if cls:
                given = [_control_attribute(names, _all_attributes(cls, classes)) for _node, names in controls]
                needed = [a["name"] for a in _all_attributes(cls, classes) if _is_required(a) and a not in given]
                why = f"a new {_human_label(cls['name'])} also needs " + ", ".join(f"**{n}**" for n in needed)
            elif name:
                why = f"the class diagram has no **{name}** class. I can add it"
                offer = _class_offer(name, f", and connect the form on the {where} page to it")
            else:
                why = "no class keeps what people enter. I can add one"
                asked = ", ".join(_human_label(names[0]) for _node, names in controls if names)
                offer = {"label": "Add a class for this form", "prompt": (
                    f"Add a class to the class diagram for what the form on the {where} page asks ({asked}), "
                    "and connect the form to it")}
            found[(page.get("id"), button)] = (f"**{button}** on **{where}** saves nothing yet: {why}.", offer)
    return found


def _connect_open_forms(
    model: Dict[str, Any], classes: List[Dict[str, Any]], waiting: Dict[Tuple[str, str], Any],
) -> List[str]:
    """Bind the *waiting* forms whose class is there by now; what to say about each."""
    said = []
    for page in _pages_named(model, "") if classes else []:
        for form in filter(_is_form, _walk_nodes(_ensure_page_wrapper(page))):
            button = _form_button(form)
            if (page.get("id"), button) not in waiting or (form.get("attributes") or {}).get("data-source"):
                continue
            _bind_form(form, classes)
            cls = next((c for c in classes if c["id"] == (form.get("attributes") or {}).get("data-source")), None)
            if cls:
                said.append(f"**{button}** on **{_clean_text(page.get('name'))}** now saves records of **{cls['name']}**.")
    return said


def _class_host_pages(
    pages_spec: List[Dict[str, Any]],
    page_index: List[Dict[str, str]],
    class_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, Dict[str, str]]:
    """Class name -> the first page with an editable table of it (where its
    records are created and edited), else with any table of it, so "Add book"
    can navigate there."""
    hosts: Dict[str, Dict[str, str]] = {}
    read_only: Dict[str, Dict[str, str]] = {}
    for page, entry in zip(pages_spec, page_index):
        for section in page.get("sections") or []:
            bind = section.get("bind") if isinstance(section, dict) else None
            if not isinstance(bind, dict) or bind.get("kind") not in ("table", "dashboard"):
                continue
            cls = _resolve_class_binding({"className": bind.get("className")}, class_metadata)
            if cls and bind.get("className"):
                other = bind.get("editable") is False or entry.get("record_class")
                (read_only if other else hosts).setdefault(cls["name"], entry)
    return {**read_only, **hosts}


def _open_record_pages(
    wrappers: List[Dict[str, Any]],
    page_index: List[Dict[str, str]],
    new_ids: set,
    classes: List[Dict[str, Any]],
    notes: Optional[List[str]],
) -> None:
    """Make a click on a record open its new record page, when no widget opens it yet."""
    nodes = [(node, entry) for wrapper, entry in zip(wrappers, page_index) for node in _walk_nodes(wrapper)]
    for target in page_index:
        cls = next((c for c in classes if c["name"] == target.get("record_class")), None)
        if target["id"] not in new_ids or cls is None:
            continue
        ref = f"page:{target['id']}"
        wanted = {(n.get("attributes") or {}).get(_ROW_PAGE) for n, _ in nodes}
        if any(_read_setting(n, "row-screen") == ref for n, _ in nodes) or any(
            w and _find_page(w, page_index, {}) is target for w in wanted
        ):
            continue
        lists = [
            (n, entry) for n, entry in nodes
            if n.get("type") in ("table", "card-list") and not _read_setting(n, "row-screen")
            and _read_setting(n, "data-source") == cls["id"] and entry is not target
        ]
        for node, _entry in lists:
            _set_widget_attribute(node, "row-screen", ref)
        name = _human_label(cls["name"]).lower()
        if notes is None:
            continue
        if lists:
            pages = ", ".join(f"**{n}**" for n in dict.fromkeys(entry["name"] for _, entry in lists))
            notes.append(f"A click on a {name} in {pages} opens it on **{target['name']}**.")
        else:
            notes.append(f"No page lists a {name} yet, so nothing opens **{target['name']}**: ask me to add a table.")


def _wire_model_actions(
    model: Dict[str, Any],
    class_metadata: Optional[List[Dict[str, Any]]],
    notes: Optional[List[str]] = None,
    typed: frozenset = frozenset(),
    idle: Tuple[Dict[str, Any], ...] = (),
) -> None:
    """Run the page action pass over every page of a whole GUI model, in place.

    Used after a modification, so links and buttons resolve against all pages,
    old and new. Existing page and table ids are kept and wired buttons are
    skipped, so a model that is already wired comes out unchanged.
    """
    pages = [p for p in model.get("pages") or [] if isinstance(p, dict)]
    used = {p["id"] for p in pages if isinstance(p.get("id"), str) and p["id"]}
    page_index: List[Dict[str, str]] = []
    new_ids: set = set()  # a page a modification added has no id yet
    for page in pages:
        name = _clean_text(page.get("name"), fallback="Page")
        if not (isinstance(page.get("id"), str) and page["id"]):
            base = f"page-{_slug(name) or 'page'}"
            page_id, n = base, 2
            while page_id in used:
                page_id, n = f"{base}-{n}", n + 1
            used.add(page_id)
            new_ids.add(page_id)
            page["id"] = page_id
        page_index.append({"name": name, "id": page["id"], "record_class": _record_class_name(page, class_metadata)})
    for entry, route in zip(page_index, _model_page_routes(pages)):
        entry["route"] = route

    classes_by_id = {c["id"]: c for c in (class_metadata or [])}
    wrappers = [_ensure_page_wrapper(p) for p in pages]
    class_pages: Dict[str, Dict[str, str]] = {}

    def _find_tables(node: Any, entry: Dict[str, str]) -> None:
        if not isinstance(node, dict):
            return
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        if node.get("type") == "table" and attrs.get("data-source") in classes_by_id:
            pages = read_only_pages if _is_read_only(node) or entry["record_class"] else class_pages
            pages.setdefault(classes_by_id[attrs["data-source"]]["name"], entry)
        for child in node.get("components") or []:
            _find_tables(child, entry)

    read_only_pages: Dict[str, Dict[str, str]] = {}
    for wrapper, entry in zip(wrappers, page_index):
        _find_tables(wrapper, entry)
    # A read-only table's page hosts its class only when no table of it is editable
    for name, entry in read_only_pages.items():
        class_pages.setdefault(name, entry)
    if new_ids and len(new_ids) < len(page_index):
        _add_new_pages_to_navs(wrappers, page_index, new_ids, model)
    _open_record_pages(wrappers, page_index, new_ids, class_metadata or [], notes)
    for wrapper, entry in zip(wrappers, page_index):
        # Designs saved before these fixes still carry surplus widget markers
        # and links in text tags, and both survive the editor round-trip.
        wrapper["components"], _ = splice_widget(wrapper["components"])
        lift_actions_from_text(wrapper["components"])
        lift_controls_from_labels(wrapper["components"])
        _wire_page_actions(
            wrapper["components"], entry, page_index, class_pages, class_metadata, notes, typed, idle,
        )


def _record_class_name(page: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]]) -> str:
    """The name of the class a record page shows, whether the page keeps its id or its name; else ``""``."""
    ref = page.get("record_class")
    return next((c["name"] for c in class_metadata or [] if ref and ref in (c["id"], c["name"])), "")


def _record_class_of_spec(page: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]]) -> str:
    """The name of the class an authored page shows one record of, else ``""``."""
    ref = _clean_text(page.get("recordClass")) or next((
        _clean_text(s["bind"].get("className")) for s in page.get("sections") or []
        if isinstance(s.get("bind"), dict) and s["bind"].get("kind") == "record_details"
    ), "")
    cls = _resolve_class_binding({"className": ref}, class_metadata) if ref else None
    return cls["name"] if cls else ""


# https://..., mailto:..., tel:... or //host
_EXTERNAL_ADDRESS = re.compile(r"(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)


def _is_link(node: Any) -> bool:
    return isinstance(node, dict) and (node.get("tagName") == "a" or node.get("type") == "link")


def _link_route(link: Dict[str, Any], routes: Dict[str, Dict[str, str]]) -> str:
    """The route of the page *link* opens, else ``""``. The editor names that page
    in ``data-navigate-to``, as ``page:<id>``, which wins over the address."""
    attrs = link.get("attributes") if isinstance(link.get("attributes"), dict) else {}
    ref = _clean_text(attrs.get("data-navigate-to")).removeprefix("page:").strip("/")
    named = next((route for route, page in routes.items() if ref and ref in (page.get("id"), route.strip("/"))), "")
    return named or (attrs["href"] if attrs.get("href") in routes else "")


def _point_link(link: Dict[str, Any], page: Dict[str, str], relabel: bool = True) -> None:
    """Aim *link* at *page*; with *relabel*, its first text becomes the page name."""
    attrs = link.setdefault("attributes", {})
    attrs["href"] = page["route"]
    if "data-navigate-to" in attrs:
        attrs["data-navigate-to"] = f"page:{page['id']}" if page.get("id") else page["route"].strip("/")
    if not relabel:
        return

    def _first_text(node: Dict[str, Any]) -> bool:
        if isinstance(node.get("content"), str) and node["content"].strip():
            _write_content(node, page["name"])
            return True
        return any(
            isinstance(c, dict) and _first_text(c) for c in node.get("components") or []
        )

    if not _first_text(link):
        _write_content(link, page["name"])


def _single_link(node: Any) -> Optional[Dict[str, Any]]:
    """The link that *node* is, or wraps as its only element (``li > a``)."""
    while isinstance(node, dict):
        if _is_link(node):
            return node
        kids = [
            k for k in node.get("components") or []
            if isinstance(k, dict) and k.get("type") != "textnode"
        ]
        if len(kids) != 1:
            return None
        node = kids[0]
    return None


def _nav_entries(nav: Dict[str, Any], routes: Dict[str, Any]) -> List[tuple]:
    """``(entry, parent list, link, route)`` for each page link in *nav*; the
    entry is the link or its single-child wrapper. Around a single link, only a
    list item belongs to it: anything else is the list, or holds it."""
    found: List[tuple] = []

    def _walk(items: Any) -> None:
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            link = _single_link(item)
            route = _link_route(link, routes) if link is not None else ""
            if route:
                found.append((item, items, link, route))
            elif not _is_link(item):
                _walk(item.get("components"))

    _walk(nav.get("components"))
    if len(found) == 1:
        item, items, link, route = found[0]
        while item is not link and item.get("tagName") != "li":
            items = item["components"]
            item = next(k for k in items if isinstance(k, dict) and k.get("type") != "textnode")
        found = [(item, items, link, route)]
    return found


def _navs(node: Any) -> List[Dict[str, Any]]:
    """Outermost ``<nav>`` elements under *node*."""
    if not isinstance(node, dict):
        return []
    if node.get("tagName") == "nav":
        return [node]
    return [n for child in node.get("components") or [] for n in _navs(child)]


# The page menus of the assistant and of the editor's default screens
_MENU_CLASSES = {"assistant-nav-links", "screen-links"}


def _page_list_entries(nav: Dict[str, Any], routes: Dict[str, Dict[str, str]]) -> List[tuple]:
    """The nav's page entries when it lists pages, else ``[]``.

    A page list is a menu made by the assistant or the editor (an older one names
    its pages, but has no class on the list), names 2+ pages by their names, or
    (its labels may be translated) links to every page. A nav of
    task links ("Manage booking", "Staff sign in") that happen to open pages is not one.
    """
    entries = _nav_entries(nav, routes)
    named = {route for _, _, link, route in entries if _node_text(link).lower() == routes[route]["name"].lower()}
    pages = {route for route, page in routes.items() if not page.get("record_class")}
    listed = (
        len(named) >= 2 or (len(pages) >= 2 and pages <= {route for *_, route in entries})
        or any(_MENU_CLASSES & set(_classes_of(node)) for node in _walk_nodes(nav))
        or (named and "assistant-nav-header" in _classes_of(nav))
    )
    return entries if listed else []


# The entry of the open page in the menus of the editor's default screens and of the assistant
_CURRENT_CLASSES = {"screen-link-current", "assistant-nav-link-active"}
# Until its menu had class rules, the assistant gave each entry a look of its own; this is the one of the others
_OLD_PLAIN_LOOK = {"color": "var(--ds-muted, #64748b)", "font-weight": "500", "background-color": "transparent"}


def _is_marked(link: Dict[str, Any]) -> bool:
    """Whether a menu shows *link* as the open page."""
    return bool(_CURRENT_CLASSES & set(_classes_of(link)) or (link.get("attributes") or {}).get("aria-current"))


def _move_current_look(a: Dict[str, Any], b: Dict[str, Any], entries: List[Dict[str, Any]]) -> None:
    """Give *b* the look the menu entry *a* has as the open page, and *a* that of the others.

    Of the classes of *a* only those that mark the open page move: the known
    ones, else those no other entry has, in exchange for those every other
    entry has. The rest (an entry set in under another one) stays where it is.
    """
    if a is b:
        return
    others = [set(_classes_of(entry)) for entry in entries if entry is not a]
    mine = set(_classes_of(a))
    marks, plain = mine & _CURRENT_CLASSES, set()
    if not marks:
        marks, plain = mine - set().union(*others), set.intersection(*others) - mine
    attrs_a, attrs_b = a.setdefault("attributes", {}), b.setdefault("attributes", {})
    # ``attributes.class`` as the agent writes it, ``classes`` as the editor saves it
    for holder_a, holder_b, key in ((attrs_a, attrs_b, "class"), (a, b, "classes")):
        old_a, old_b = (v.split() if isinstance(v, str) else v or [] for v in (holder_a.get(key), holder_b.get(key)))
        new_a = [c for c in old_a if _class_name(c) not in marks] + [c for c in old_b if _class_name(c) in plain]
        new_b = [c for c in old_b if _class_name(c) not in plain] + [c for c in old_a if _class_name(c) in marks]
        if {_class_name(c) for c in new_b} == {_class_name(c) for c in old_a}:
            new_a, new_b = old_b, old_a  # all of it moves: in the order it was written
        for holder, new in ((holder_a, new_a), (holder_b, new_b)):
            if new:
                holder[key] = " ".join(new) if key == "class" else new
            else:
                holder.pop(key, None)
    for holder_a, holder_b, key in ((a, b, "style"), (attrs_a, attrs_b, "aria-current")):
        look_a, look_b = holder_a.pop(key, None), holder_b.pop(key, None)
        if look_b is not None:
            holder_a[key] = look_b
        if look_a is not None:
            holder_b[key] = look_a


def _drop_classes(node: Dict[str, Any], keep: Callable[[str], bool]) -> None:
    """Keep only the classes of *node* whose name *keep* says yes to."""
    attrs = node.get("attributes")
    if isinstance(attrs, dict) and isinstance(attrs.get("class"), str):
        attrs["class"] = " ".join(name for name in attrs["class"].split() if keep(name))
    if node.get("classes"):
        node["classes"] = [c for c in node["classes"] if keep(_class_name(c))]


def _unmark(link: Dict[str, Any], nav: Dict[str, Any], model: Dict[str, Any]) -> None:
    """Take the look of the open page off *link*, an entry of *nav* that has no other entry to copy a look from."""
    attrs = link["attributes"]
    attrs.pop("aria-current", None)
    _drop_classes(link, lambda name: name not in _CURRENT_CLASSES)
    if "assistant-nav-header" in _classes_of(nav):
        for own in _own_styles(link, model):
            if str(own.get("font-weight")) == "600":
                own.update(_OLD_PLAIN_LOOK)


def _list_pages(
    nav: Dict[str, Any], routes: Dict[str, Any], current_route: str, new_pages: List[Dict[str, str]],
    model: Optional[Dict[str, Any]] = None,
) -> None:
    """Add an entry for each of *new_pages* (``{name, route}``) to *nav*, the
    nav of the page at *current_route*, when it lists pages and lacks it. With
    *model*, the nav is in the model and the entry gets its own ids."""
    added = {page["route"] for page in new_pages}
    entries = _page_list_entries(nav, {route: page for route, page in routes.items() if route not in added})
    if not entries:
        return
    listed = {route for *_, route in _nav_entries(nav, routes)}
    # Copy an entry for another page so the active look stays put. A page for one record marks the list it belongs to.
    item, parent, _, copied = next(
        (e for e in reversed(entries) if e[3] != current_route and not _is_marked(e[2])), entries[-1])
    pos = max(i for i, x in enumerate(parent) if any(x is e[0] for e in entries))
    # What only some entries have (one set in under another, a button at the end) says something about those pages.
    shared = [set.intersection(*(set(_classes_of(e[part])) for e in entries)) for part in (0, 2)]
    for page in new_pages:
        if page["route"] in listed:
            continue
        clone = copy.deepcopy(item)
        _point_link(_single_link(clone), page)
        if model is not None:
            _fresh_ids(clone, model)
        link = _single_link(clone)
        if copied == current_route or _is_marked(link):
            _unmark(link, nav, model or {})
        for node, names in zip((clone, link), shared):
            if names:
                _drop_classes(node, names.__contains__)
        pos += 1
        parent.insert(pos, clone)


def _add_new_pages_to_navs(
    wrappers: List[Dict[str, Any]],
    page_index: List[Dict[str, str]],
    new_ids: set,
    model: Dict[str, Any],
) -> None:
    """List pages a modification added in every nav that lists pages, and give
    a new page without a nav or footer a copy of a sibling's."""
    routes = {p["route"]: p for p in page_index}
    new_pages = [p for p in page_index if p["id"] in new_ids and not p.get("record_class")]
    for wrapper, current in zip(wrappers, page_index):
        for nav in _navs(wrapper):
            _list_pages(nav, routes, current["route"], new_pages, model)

    for kind in ("nav", "footer"):
        sibling = next(
            (
                (band[1], entry, _shell_holding(wrapper, band[1]))
                for wrapper, entry in zip(wrappers, page_index)
                if entry["id"] not in new_ids
                for band in [_page_band(wrapper, kind)] if band
            ),
            None,
        )
        if sibling is None:
            continue
        band_src, sibling_page, src_shell = sibling
        for wrapper, entry in zip(wrappers, page_index):
            if (
                entry["id"] not in new_ids or _page_band(wrapper, kind)
                or (kind == "nav" and _navs(wrapper))
            ):
                continue
            band = _band_copy(band_src, routes, sibling_page["route"], entry["route"])
            _fresh_ids(band, model)
            _place_band(model, wrapper, band, kind, src_shell)


def _band_copy(src: Dict[str, Any], routes: Dict[str, Any], src_route: str, dst_route: str) -> Dict[str, Any]:
    """A copy of *src* for another page: the look of the entry of its own page
    (the active one) moves to the entry of the page it goes to. On a page the
    menu does not list, no entry is the active one."""
    twin = copy.deepcopy(src)
    links = {route: link for _, _, link, route in _nav_entries(twin, routes)}
    if src_route not in links:  # a page for one record marks the list it belongs to
        src_route = next((route for route, link in links.items() if _is_marked(link)), src_route)
    if src_route in links and dst_route in links:
        a, b = links[src_route], links[dst_route]
        _move_current_look(a, b, list(links.values()))
        # A look kept in ``#id`` style rules moves with the id.
        if a["attributes"].get("id") and b["attributes"].get("id"):
            a["attributes"]["id"], b["attributes"]["id"] = b["attributes"]["id"], a["attributes"]["id"]
    elif src_route in links and len(links) > 1:
        plain = next(link for route, link in links.items() if route != src_route)
        twin_look = copy.deepcopy(plain)
        _move_current_look(links[src_route], twin_look, list(links.values()))
        if twin_look["attributes"].get("id"):
            # Two entries of one id until they get their own, each with these rules
            links[src_route]["attributes"]["id"] = twin_look["attributes"]["id"]
    return twin


def _shell_holding(wrapper: Dict[str, Any], comp: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The app shell of the page when *comp* is one of its children, else None."""
    shell = _page_shell(wrapper)
    return shell if shell and any(kid is comp for kid in shell["components"]) else None


def _place_band(
    model: Dict[str, Any], wrapper: Dict[str, Any], band: Dict[str, Any], kind: str,
    src_shell: Optional[Dict[str, Any]],
) -> None:
    """Put the new *band* on a page: a nav at the top, a footer at the bottom.
    A nav taken from the app shell *src_shell* of its page brings a copy of
    that shell, with the page's content in its ``<main>``."""
    shell = _page_shell(wrapper)
    if kind == "footer":
        wrapper["components"].append(band)
    elif shell:
        shell["components"].insert(0, band)
    elif src_shell:
        def bare(node: Dict[str, Any]) -> Dict[str, Any]:
            return {k: copy.deepcopy(v) for k, v in node.items() if k != "components"}

        kids = [k for k in src_shell["components"] if isinstance(k, dict)]
        main = bare(next(k for k in kids if _is_main(k)))
        frame = {**bare(src_shell), "components": [main]}
        _fresh_ids(frame, model)
        main["components"] = wrapper["components"]
        nav_first = next(k for k in kids if k.get("tagName") == "nav" or _is_main(k)).get("tagName") == "nav"
        frame["components"] = [band, main] if nav_first else [main, band]
        wrapper["components"] = [frame]
    else:
        wrapper["components"].insert(0, band)


def _walk_nodes(node: Any):
    """*node* and every component under it."""
    if isinstance(node, dict):
        yield node
        for child in node.get("components") or []:
            yield from _walk_nodes(child)


def _reid(node: Dict[str, Any], new_id) -> List[Tuple[str, str]]:
    """Rename each ``attributes.id`` under *node* to ``new_id(old)``, with the
    references to it inside *node*. Returns ``(old, new)`` per component."""
    nodes = list(_walk_nodes(node))
    pairs: List[Tuple[str, str]] = []
    for item in nodes:
        attrs = item.get("attributes")
        if isinstance(attrs, dict) and isinstance(attrs.get("id"), str) and attrs["id"]:
            pairs.append((attrs["id"], new_id(attrs["id"])))
            attrs["id"] = pairs[-1][1]
    renamed = dict(reversed(pairs))  # a reference follows the first component of an id
    for item in nodes:
        attrs = item.get("attributes")
        for holder, key in ((attrs, "for"), (attrs, "data-instance-source"), (item, "instance-source")):
            if isinstance(holder, dict) and isinstance(holder.get(key), str) and holder[key] in renamed:
                holder[key] = renamed[holder[key]]
    return pairs


# Elements that hold other parts; anything else (a line, a heading, a button) is one element.
_CONTAINER_TAGS = {"section", "div", "header", "footer", "nav", "main", "article", "aside", "form", "ul", "ol", "table"}


def _keep_element(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """An edit of one element (a line, a heading) returns that element: a lone
    bare section or div the model put around it is dropped, and it keeps its
    id, which its ``#id`` style rule selects. A styled box or a link around it
    is the user's and stays."""
    tag = old.get("tagName")
    if not tag or tag in _CONTAINER_TAGS:
        return new
    kids = [c for c in new.get("components") or [] if isinstance(c, dict)]
    bare = (
        new.get("tagName") in ("section", "div") and set(_classes_of(new)) <= {"ds-section"}
        and not new.get("style") and set(new.get("attributes") or {}) <= {"class"}
    )
    if bare and len(kids) == 1 and kids[0].get("tagName") == tag:
        new = kids[0]
    old_id = (old.get("attributes") or {}).get("id")
    if old_id and new.get("tagName") == tag:
        attrs = new.get("attributes") if isinstance(new.get("attributes"), dict) else {}
        attrs.setdefault("id", old_id)
        new["attributes"] = attrs
    return new


def _id_of_rule(rule: Any) -> Optional[str]:
    """The id a style rule selects alone, else None: ``selectors: ["#id"]``,
    a selector object ``{"name": id, "type": 2}``, or ``selectorsAdd: "#id"``
    (as _parse_llm_css writes it)."""
    if not isinstance(rule, dict):
        return None
    selectors = rule.get("selectors") or []
    if isinstance(selectors, list) and len(selectors) == 1:
        sel = selectors[0]
        if isinstance(sel, str) and sel.startswith("#"):
            return sel[1:]
        if isinstance(sel, dict) and sel.get("type") == 2 and isinstance(sel.get("name"), str):
            return sel["name"]
        return None
    add = rule.get("selectorsAdd")
    if not selectors and isinstance(add, str) and re.fullmatch(r"#[-\w]+", add.strip()):
        return add.strip()[1:]
    return None


def _rule_for_id(rule: Dict[str, Any], new: str) -> Dict[str, Any]:
    """A copy of the ``#id`` rule *rule* that selects the id *new*, in the same form."""
    twin = copy.deepcopy(rule)
    if twin.get("selectors"):
        sel = twin["selectors"][0]
        twin["selectors"] = [{**sel, "name": new} if isinstance(sel, dict) else f"#{new}"]
    else:
        twin["selectorsAdd"] = f"#{new}"
    return twin


def _model_ids(model: Dict[str, Any]) -> set:
    """Every ``attributes.id`` on the model's pages."""
    return {
        item["attributes"]["id"]
        for page in model.get("pages") or [] if isinstance(page, dict)
        for item in _walk_nodes(_ensure_page_wrapper(page))
        if isinstance(item.get("attributes"), dict) and "id" in item["attributes"]
    }


def _fresh_ids(node: Dict[str, Any], model: Dict[str, Any]) -> None:
    """Give each id in the copy *node* a new one, with a copy of its ``#id``
    style rules: the editor keeps one component per id and drops the rest."""
    used = _model_ids(model)

    def new_id(old: str) -> str:
        n = 2
        while f"{old}-{n}" in used:
            n += 1
        used.add(f"{old}-{n}")
        return f"{old}-{n}"

    pairs = _reid(node, new_id)
    styles: List[Any] = []
    for rule in model.get("styles") or []:
        styles.append(rule)
        styles += [
            _rule_for_id(rule, new)
            for old, new in pairs if old == _id_of_rule(rule)
        ]
    model["styles"] = styles


def _drop_id_rules(node: Dict[str, Any], model: Dict[str, Any]) -> None:
    """Remove the ``#id`` style rules of the ids in *node*, a component that
    left the model, unless a component still in the model carries that id."""
    ids = {old for old, _new in _reid(copy.deepcopy(node), lambda old: old)} - _model_ids(model)
    model["styles"] = [rule for rule in model.get("styles") or [] if _id_of_rule(rule) not in ids]


def _without_ids(node: Dict[str, Any], model: Dict[str, Any]) -> tuple:
    """*node* with each id replaced by its position, and the style of those
    ids: equal for two copies of one component."""
    twin = copy.deepcopy(node)
    seen: List[str] = []
    _reid(twin, lambda old: seen.append(old) or f"#{len(seen)}")
    rules = [
        [{k: v for k, v in rule.items() if k not in ("selectors", "selectorsAdd")}
         for rule in model.get("styles") or [] if _id_of_rule(rule) == old]
        for old in seen
    ]
    return twin, rules


def _drop_nav_entries(
    model: Dict[str, Any], before: List[Tuple[Dict[str, Any], str]], gone: Dict[str, Any],
) -> None:
    """Remove the entries of the deleted page *gone* from every nav that lists
    pages; *before* is the route table of the model before the deletion."""
    routes = _pages_by_route(before)
    route = next(route for page, route in before if page is gone)
    for page in model.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for nav in _navs(_ensure_page_wrapper(page)):
            for item, parent, _link, opened in _page_list_entries(nav, routes):
                if opened == route:
                    parent.remove(item)


def _retarget_links(
    model: Dict[str, Any],
    before: List[Tuple[Dict[str, Any], str]],
    renamed: Optional[Dict[str, Any]] = None,
    old_name: str = "",
) -> None:
    """Point the links of each page whose route changed since *before* (the
    route table of the model before the change) at its new route. A link to
    the *renamed* page labelled with its *old_name*, like a nav entry, takes
    the new name."""
    after = {id(page): route for page, route in _route_table(model)}
    routes = _pages_by_route(before)
    moved = {
        route: page for page, route in before
        if id(page) in after and (after[id(page)] != route or page is renamed)
    }

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        page = moved.get(_link_route(node, routes)) if _is_link(node) else None
        if page:
            _point_link(node, {"name": _clean_text(page.get("name")), "id": page.get("id"), "route": after[id(page)]},
                        relabel=page is renamed and _node_text(node) == old_name)
            for card in _walk_nodes(node) if page is renamed else ():
                # The start page of the default screens opens each list from a card with its name
                if card.get("type") == "metric-card" and _widget_title(card) == old_name:
                    _set_widget_attribute(card, "metric-title", _clean_text(page.get("name")))
            return
        for child in node.get("components") or []:
            _walk(child)

    for page in model.get("pages") or []:
        if isinstance(page, dict):
            _walk(_ensure_page_wrapper(page))


def _collect_data_uri_assets(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect any embedded ``data:`` image sources as GrapesJS asset entries.

    LLM markup may embed inline images as data-URIs (external URLs are stripped
    by the converter). Surfacing them in ``model['assets']`` lets the editor's
    asset manager list them. Returns ``[]`` when there is no inline imagery.
    """
    found: List[Dict[str, Any]] = []
    seen: set = set()

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return
        if node.get("tagName") == "img":
            attrs = node.get("attributes")
            src = attrs.get("src", "") if isinstance(attrs, dict) else ""
            if isinstance(src, str) and src.startswith("data:") and src not in seen:
                seen.add(src)
                found.append({"type": "image", "src": src})
        _walk(node.get("components"))
        _walk(node.get("frames"))
        comp = node.get("component")
        if isinstance(comp, dict):
            _walk(comp)

    _walk(pages)
    return found


# ---------------------------------------------------------------------------
# Changing a widget in place
# ---------------------------------------------------------------------------

def _read_setting(node: Dict[str, Any], name: str) -> Any:
    """A setting of a widget: among its attributes, or only as a property of the component."""
    value = (node.get("attributes") or {}).get(name)
    return node.get(name) if value is None else value


def _read_list(node: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    """The ``columns`` or ``series`` of a widget, a list or its JSON text."""
    raw = _read_setting(node, name)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    return [dict(item) for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _write_list(node: Dict[str, Any], name: str, items: List[Dict[str, Any]]) -> None:
    """Store *items* in the form, list or JSON text, each place has now."""
    attrs = node.setdefault("attributes", {})
    attrs[name] = items if isinstance(attrs.get(name), list) else json.dumps(items)
    if name in node:
        node[name] = items if isinstance(node[name], list) else json.dumps(items)


def _widget_class(
    node: Dict[str, Any], classes: List[Dict[str, Any]], fields: Iterable[Any] = (),
) -> Optional[Dict[str, Any]]:
    """The class a widget shows; a chart may name it on its series only, and more than one: then the first that
    has all *fields*, else the first."""
    refs = [_read_setting(node, "data-source")] + [s.get("data-source") for s in _read_list(node, "series")]
    shown = [c for ref in refs if ref for c in classes if ref in (c["id"], c["name"])]
    return next((c for c in shown if all(_find_attribute(c, f, classes) for f in fields)), next(iter(shown), None))


def _series_of(
    node: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """``(all series, the ones that show *cls*, what to say about the others)``; a series that names no class is
    one of *cls*."""
    series = _read_list(node, "series")
    names = {ref: c["name"] for c in classes for ref in (c["name"], c["id"])}
    others = [s for s in series if (s.get("data-source") or cls["id"]) not in (cls["id"], cls["name"])]
    said = [
        f"**{_clean_text(s.get('name'), fallback='Another series')}** shows "
        f"{names.get(s['data-source'], 'another class')}, so I left it as it was." for s in others
    ]
    return series, [s for s in series if not any(s is other for other in others)], said


# Which kinds of widget have a setting; the ones not listed are for every kind.
_SETTING_KINDS = {
    **dict.fromkeys(
        ("columnSettings", "rowsPerPage", "editable", "stripedRows", "searchable"), {"table"}),
    **dict.fromkeys(("columns", "addColumns", "removeColumns"), {"table", "record-details"}),
    **dict.fromkeys(("sortField", "sortDirection", "rowPage", "relationship"), {"table", "card-list"}),
    **dict.fromkeys(("layout", "titleField", "subtitleField", "badgeField", "imageField"), {"card-list"}),
    **dict.fromkeys(("formMode", "successPage", "successMessage", "fields", "addFields", "removeFields"), {"form"}),
    **dict.fromkeys(("labelField", "groupBy"), _CHART_TYPES),
    "palette": _SLICED_CHARTS,
    "fitToData": {"map"},
    **dict.fromkeys(("valueField", "aggregation"), _CHART_TYPES | {"metric-card"}),
    "filter": _CHART_TYPES | {"table", "card-list", "metric-card"},
    "color": _CHART_TYPES | {"table", "metric-card"},
    **dict.fromkeys(("addProviders", "removeProviders", "password"), {LOGIN_TYPE}),
}
_SETTING_WORDS = {
    "columns": "columns", "addColumns": "columns", "removeColumns": "columns", "columnSettings": "columns",
    "rowsPerPage": "rows per page", "editable": "add and edit buttons", "stripedRows": "striped rows",
    "searchable": "search box", "sortField": "sort order", "sortDirection": "sort order",
    "rowPage": "page to open from a record", "relationship": "relationship", "layout": "layout",
    "titleField": "card title", "subtitleField": "card subtitle", "badgeField": "badge", "imageField": "picture",
    "fields": "fields", "addFields": "fields", "removeFields": "fields", "formMode": "form mode", "successPage": "page to open after saving", "successMessage": "message after saving",
    "labelField": "label field", "valueField": "value field", "aggregation": "calculation", "filter": "filter",
    "color": "color", "groupBy": "period", "palette": "colors of the slices", "fitToData": "zoom",
    **dict.fromkeys(("addProviders", "removeProviders", "password"), "ways to sign in"),
}


def _stated(settings: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in (settings or {}).items() if v not in (None, "", [], {})}


def _widget_word(node: Dict[str, Any]) -> str:
    return _widget_kind(node).replace("-", " ")


def _widget_label(node: Dict[str, Any], comp: Dict[str, Any], classes: List[Dict[str, Any]]) -> str:
    """How a reply names the widget *node* of the section *comp*: its title or heading, else what it shows."""
    cls = _widget_class(node, classes)
    shows = f"{_widget_word(node)} of {cls['name']}" if cls else ""
    return _widget_title(node) or _heading_text(comp) or shows or _section_label(comp)


def _update_columns(
    node: Dict[str, Any], settings: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Change the columns of a table, or the fields of a record's details; the ones that stay keep their header,
    format and lookup. Without a list a widget shows every attribute and each single related record."""
    done: List[str] = []
    problems: List[str] = []
    is_record = _widget_kind(node) == "record-details"
    word = "field" if is_record else "column"
    if is_record:
        chosen_before = [f.get("field") for f in _read_list(node, "fields")]
        columns = _table_columns(cls, chosen_before, classes)
        if not chosen_before:
            # The generated page puts the name or title in its heading, not among the fields
            heading = next((c for c in columns if c["field"].lower() in ("name", "title")), None)
            columns = [c for c in columns if c is not heading] or columns
    else:
        columns = _read_list(node, "columns") or _table_columns(cls, [], classes)

    def missing(names: List[str]) -> None:
        if names:
            problems.append(
                f"{cls['name']} has no " + ", ".join(f"**{n}**" for n in names) + f" to show as a {word}."
            )

    def wanted(names: Any) -> List[Dict[str, Any]]:
        found, unknown = [], []
        for name in names or []:
            column = _find_column(columns, name) or _column_for(name, cls, classes)
            if column is None:
                unknown.append(_clean_text(name))
            elif column not in found:
                found.append(column)
        missing(unknown)
        return found

    if settings.get("columns"):
        chosen = wanted(settings["columns"])
        if chosen:
            columns = chosen
            done.append(f"{word}s " + ", ".join(str(c.get("label")) for c in columns))
    removed, absent = [], []
    for name in settings.get("removeColumns") or []:
        column = _find_column(columns, name)
        if column is None:
            absent.append(_clean_text(name))
        elif len(columns) == 1:
            problems.append(f"**{column.get('label')}** is the last {word}, so I kept it.")
        else:
            columns = [c for c in columns if c is not column]
            removed.append(str(column.get("label")))
    if absent:
        problems.append(f"The {_widget_word(node)} has no {word} " + ", ".join(f"**{n}**" for n in absent) + ".")
    if removed:
        done.append("without " + ", ".join(removed))
    asked = wanted(settings.get("addColumns"))
    added = [c for c in asked if c not in columns]
    if added:
        columns = columns + added
        done.append("with " + ", ".join(str(c["label"]) for c in added))
    elif asked:
        problems.append(f"This {_widget_word(node)} already shows " + ", ".join(f"**{c['label']}**" for c in asked) + ".")
    if settings.get("columnSettings"):
        before = json.dumps(columns)
        missing(_apply_column_settings(columns, settings["columnSettings"]))
        if json.dumps(columns) != before:
            done.append("new column headers or formats")
    if done:
        shown = [{k: c[k] for k in ("field", "fieldId") if k in c} for c in columns] if is_record else columns
        _write_list(node, "fields" if is_record else "columns", shown)
    return done, problems


# ---------------------------------------------------------------------------
# The fields of a form
# ---------------------------------------------------------------------------

_EDITOR_INPUT = "gui-input-"  # the type of a field put in with the editor: one component, its label included
_EDITOR_INPUTS = {
    "text": "text", "password": "password", "number": "number", "date": "date", "time": "time",
    "datetime-local": "datetime", "checkbox": "checkbox",
}
_EDITOR_INPUT_NAMES = {
    "datetime": "datetime-local", "checkbox": "Checkbox", "dropdown": "Dropdown", "multi-select": "MultiSelect",
}


def _is_editor_input(node: Dict[str, Any]) -> bool:
    return str(node.get("type") or "").startswith(_EDITOR_INPUT)


def _form_options(cls: Dict[str, Any], classes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """What a form of *cls* can ask for: its attributes, then the records it links to."""
    fields = [{"name": a["name"], "attr": a, "required": _is_required(a)} for a in _all_attributes(cls, classes)]
    return fields + [
        {"name": _end_name(e), "end": e, "required": bool(e.get("isRequired"))}
        for e in _all_ends(cls, classes) if _end_name(e)
    ]


def _find_option(options: List[Dict[str, Any]], names: Iterable[Any]) -> Optional[Dict[str, Any]]:
    for name in names:
        exact = next((o for o in options if o["name"] == name), None)
        option = exact or next((o for o in options if _names_match(o["name"], name)), None) or next(
            (o for o in options if "end" in o and _names_match(o["end"].get("targetClassName"), name)), None)
        if option:
            return option
    return None


def _form_fields(form: Dict[str, Any], options: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The fields of *form* in order: ``{"name", "option", "parts"}``. *option* is what the field saves (None: an
    input that names nothing of the class), *parts* its ``(parent, nodes)`` in the form: the box around
    it when it has one of its own, else its label and its control."""
    nodes = list(_walk_nodes(form))
    parent_of = {id(child): node for node in nodes for child in node.get("components") or [] if isinstance(child, dict)}
    editor_inputs = [n for n in nodes if _is_editor_input(n)]
    drawn = {id(n) for box in editor_inputs for n in _walk_nodes(box) if n is not box}
    found = [
        (n, [_read_setting(n, "data-field-name"), n.get("field-name"), _read_setting(n, "data-label"), n.get("input-label")])
        for n in editor_inputs
    ] + [(n, names) for n, names in _form_controls(form) if id(n) not in drawn]
    order = {id(n): i for i, n in enumerate(nodes)}
    fields: List[Dict[str, Any]] = []
    owner: Dict[int, Dict[str, Any]] = {}
    for node, names in sorted(found, key=lambda item: order[id(item[0])]):
        names = [_clean_text(n) for n in names if _clean_text(n)]
        option = _find_option(options, names)
        field = next((f for f in fields if option and f["option"] is option), None)  # the buttons of one choice
        if field is None:
            field = {"name": _human_label(option["name"] if option else next(iter(names), "field")), "option": option,
                     "controls": [], "parts": []}
            fields.append(field)
        field["controls"].append(node)
        owner[id(node)] = field

    def is_own(node: Dict[str, Any], field: Dict[str, Any]) -> bool:
        """Whether *node* is there for *field* only: it holds its control, or it is a word about it."""
        held = [owner[id(n)] for n in _walk_nodes(node) if id(n) in owner]
        if held:
            return all(f is field for f in held)
        return node.get("tagName") in ("label", "small", "span") or (node.get("type") == "textnode" and not _node_text(node))

    for field in fields:
        for node in field["controls"]:
            if any(node is n for _, own in field["parts"] for part in own for n in _walk_nodes(part)):
                continue
            box = node
            while (parent := parent_of.get(id(box))) is not form and parent is not None and all(
                is_own(child, field) or (parent.get("tagName") == "label" and child.get("type") == "textnode")
                for child in parent.get("components") or [] if isinstance(child, dict)
            ):
                box = parent
            parent = parent_of[id(box)]
            siblings = parent["components"]
            at = next(i for i, n in enumerate(siblings) if n is box)
            attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
            refs = {attrs.get("id"), attrs.get("name")} - {None, ""}
            labels = [
                n for i, n in enumerate(siblings) if isinstance(n, dict) and n.get("tagName") == "label" and n is not box
                and ((n.get("attributes") or {}).get("for") in refs or (i == at - 1 and not (n.get("attributes") or {}).get("for")))
            ]
            field["parts"].append((parent, [n for n in siblings if any(n is x for x in labels + [box])]))
    return fields


def _editor_input(option: Dict[str, Any]) -> Dict[str, Any]:
    """A field as the editor's own form builder adds it: the only one that offers the records of a link."""
    attr, end = option.get("attr"), option.get("end")
    if end:
        block = "multi-select" if end.get("isMany") else "dropdown"
    elif attr.get("enumLiterals"):
        block = "dropdown"
    else:
        block = _EDITOR_INPUTS[_labelled_input(attr, "", {})["components"][-1]["attributes"]["type"]]
    label, kind = _human_label(option["name"]), f"{_EDITOR_INPUT}{block}"
    required = option["required"] and block != "checkbox"
    return {
        "type": kind, "tagName": "div", "field-name": option["name"], "input-label": label, "required": required,
        "attributes": {
            "class": "gui-input-field ds-field", "data-gui-type": _EDITOR_INPUT_NAMES.get(block, block),
            "data-gui-component": kind, "data-field-name": option["name"], "data-label": label,
            "data-required": "true" if required else "false",
        },
    }


def _new_form_field(
    option: Dict[str, Any], fields: List[Dict[str, Any]], cls: Dict[str, Any], model: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """The components of a new field for *option*, which look like the last field of the form."""
    controls = [f["controls"][0] for f in fields]
    if option.get("end") or (controls and _is_editor_input(controls[-1])):
        return [_editor_input(option)]
    made = _labelled_input(option["attr"], f"form-{_slug(cls['name'])}", {
        "padding": "12px 14px", "border": "1px solid var(--ds-border, #e2e8f0)", "border-radius": "10px",
        "font-size": "0.95rem", "background-color": "var(--ds-background, #f8fafc)",
    })
    label, control = made["components"]
    ids = _model_ids(model)
    number, wanted = 2, control["attributes"]["id"]
    while control["attributes"]["id"] in ids:
        control["attributes"]["id"] = label["attributes"]["for"] = f"{wanted}-{number}"
        number += 1

    def is_box(node: Dict[str, Any]) -> bool:
        return (node.get("attributes") or {}).get("type") in ("checkbox", "radio")

    for field in reversed(fields):
        if len(field["parts"]) != 1 or len(field["controls"]) != 1:
            continue
        twin = {"components": copy.deepcopy(field["parts"][0][1])}
        labels = [n for n in _walk_nodes(twin) if n.get("tagName") == "label"]
        inputs = [n for n in _walk_nodes(twin) if n.get("tagName") in ("input", "select")]
        if len(labels) != 1 or len(inputs) != 1 or is_box(inputs[0]) != is_box(control) or inputs[0] in _walk_nodes(labels[0]):
            continue
        _fresh_ids(twin, model)
        old, look = inputs[0], inputs[0].get("attributes") or {}
        attrs = {**control["attributes"], **{k: look[k] for k in ("id", "class") if look.get(k)}}
        if old.get("tagName") == "input" and not look.get("placeholder"):
            attrs.pop("placeholder", None)
        kept = {k: old[k] for k in ("style", "classes") if k in old}
        old.clear()
        old.update({**control, "attributes": attrs, **kept})
        _set_text(labels[0], _node_text(label))
        labels[0]["attributes"] = {**(labels[0].get("attributes") or {}), "for": attrs["id"]}
        return twin["components"]
    return [made]


def _submit_button(form: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    buttons = [n for n in _walk_nodes(form) if n.get("tagName") == "button" or n.get("type") == "action-button"]
    return next((n for n in buttons if (n.get("attributes") or {}).get("type") == "submit"), next(iter(buttons), None))


def _put_in_form(form: Dict[str, Any], fields: List[Dict[str, Any]], nodes: List[Dict[str, Any]]) -> None:
    """Put *nodes* after the last field of the form, or before its button when it has none."""
    if fields:
        parent, last = fields[-1]["parts"][-1]
        at = next(i for i, n in enumerate(parent["components"]) if n is last[-1]) + 1
    else:
        parent, button = form, _submit_button(form)
        kids = form.setdefault("components", [])
        at = next((i for i, n in enumerate(kids) if button is not None and any(x is button for x in _walk_nodes(n))), len(kids))
    parent["components"][at:at] = nodes


def _order_fields(fields: List[Dict[str, Any]], wanted: List[Dict[str, Any]]) -> None:
    """Put the fields in the *wanted* order, each in a place where a field is now."""
    places = []
    for field in fields:
        for number, (parent, nodes) in enumerate(field["parts"]):
            kids = parent["components"]
            at = next(i for i, n in enumerate(kids) if n is nodes[0])
            place: Dict[str, Any] = {}
            kids[:] = [n for i, n in enumerate(kids) if i == at or not any(n is x for x in nodes)]
            kids[next(i for i, n in enumerate(kids) if n is nodes[0])] = place
            if number == 0:
                places.append((parent, place))
            else:
                kids[:] = [n for n in kids if n is not place]
    for (parent, place), field in zip(places, wanted):
        at = next(i for i, n in enumerate(parent["components"]) if n is place)
        parent["components"][at:at + 1] = [n for _, nodes in field["parts"] for n in nodes]


def _update_form_fields(
    form: Dict[str, Any], settings: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
    model: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Add, take away or order the fields of a bound form; the form itself, and every field that stays, is left
    as it is. A form that creates records keeps what a new record needs, one that edits may ask for less."""
    done: List[str] = []
    problems: List[str] = []
    options = _form_options(cls, classes)
    creates = str(_read_setting(form, "data-mode") or "create").lower() != "edit"
    a_new = f"a new {cls['name']} needs it"

    def fields() -> List[Dict[str, Any]]:
        return _form_fields(form, options)

    def words(names: Iterable[str]) -> str:
        return ", ".join(f"**{name}**" for name in names)

    def asked(names: Any) -> List[Dict[str, Any]]:
        found, unknown, own = [], [], []
        for name in names or []:
            option = _find_option(options, [name])
            if option is None:
                unknown.append(_clean_text(name))
            elif option.get("attr") and _is_server_owned(option["attr"]):
                own.append(_human_label(option["name"]))
            elif option not in found:
                found.append(option)
        if unknown:
            problems.append(f"{cls['name']} has no {words(unknown)} to fill in.")
        if own:
            problems.append(f"The app fills in {words(own)} by itself.")
        return found

    def add(wanted: List[Dict[str, Any]]) -> List[str]:
        added = []
        for option in wanted:
            now = fields()
            if not any(f["option"] is option for f in now):
                _put_in_form(form, now, _new_form_field(option, now, cls, model))
                added.append(_human_label(option["name"]))
        return added

    def remove(gone: List[Dict[str, Any]]) -> List[str]:
        removed, needed = [], []
        for field in gone:
            if creates and field["option"] and field["option"]["required"]:
                needed.append(field["name"])
            elif len(fields()) == 1:
                problems.append(f"**{field['name']}** is the last field, so I kept it.")
            else:
                for parent, nodes in field["parts"]:
                    parent["components"] = [n for n in parent["components"] if not any(n is x for x in nodes)]
                    for node in nodes:
                        _drop_id_rules(node, model)
                removed.append(field["name"])
        if needed:
            problems.append(f"I kept {words(needed)}: {a_new}.")
        return removed

    if settings.get("fields"):
        wanted = asked(settings["fields"])
        before = [f["name"] for f in fields()]
        if wanted:
            add(wanted)
            # An input that names nothing of the class is not one the list could name
            remove([f for f in fields() if f["option"] and f["option"] not in wanted])
            now = fields()
            place = {id(option): i for i, option in enumerate(wanted)}
            _order_fields(now, sorted(now, key=lambda f: place.get(id(f["option"]), len(place))))
            after = [f["name"] for f in fields()]
            if after != before:
                done.append("fields " + ", ".join(after))
            elif not problems:
                problems.append(f"This form already asks for {words(after)}.")
    absent, gone = [], []
    for name in settings.get("removeFields") or []:
        option = _find_option(options, [name])
        field = next((f for f in fields() if (option and f["option"] is option) or _names_match(f["name"], name)), None)
        if field is None:
            absent.append(_clean_text(name))
        else:
            gone.append(field)
    if absent:
        problems.append(f"The form has no field {words(absent)}.")
    removed = [name for field in gone for name in remove([next(f for f in fields() if f["name"] == field["name"])])]
    if removed:
        done.append("without " + ", ".join(removed))
    wanted = asked(settings.get("addFields"))
    added = add(wanted)
    if added:
        done.append("with " + ", ".join(added))
    elif wanted:
        problems.append(f"This form already asks for {words(_human_label(o['name']) for o in wanted)}.")
    if creates:
        # A form that edited until now may have left out what a new record needs
        needed = add([o for o in options if o["required"] and o.get("attr")])
        if needed:
            done.append(f"with {', '.join(needed)} ({a_new})")
    return done, problems


def _keep_form(
    old: Dict[str, Any], new: Dict[str, Any], section: Dict[str, Any], classes: List[Dict[str, Any]], model: Dict[str, Any],
) -> List[str]:
    """The form of a section an edit rebuilt goes on doing what it did: it edits or creates, and shows its message
    and opens its page after saving, unless the edit states another. Returns what to say about its fields."""
    before = [n for n in _walk_nodes(old) if _widget_kind(n) == "form"]
    after = [n for n in _walk_nodes(new) if _is_form(n)]
    if len(before) != 1 or len(after) != 1 or after[0] == before[0]:
        return []
    was, form = before[0], after[0]
    cls = _widget_class(was, classes)
    attrs = form.setdefault("attributes", {})
    if cls is None:
        return []
    if not attrs.get("data-source") and _looks_up(form, classes, saves=cls):
        return [f"The form only searches now: it no longer saves records of **{cls['name']}**."]
    if attrs.get("data-source"):
        # Built from its settings, not written: the form that is there, with those settings
        if _widget_class(form, classes) is not cls:
            return []
        kept, bind = copy.deepcopy(was), section.get("bind") or {}
        done, problems = _update_widget(
            kept, {k: v for k, v in bind.items() if k in _WIDGET_FIELDS and k != "title"}, classes, model)
        button, text = _submit_button(kept), _clean_text(section.get("ctaLabel"))
        if button is not None and text:
            if button.get("type") == "action-button":
                _set_widget_attribute(button, "data-button-label", text)
                button["button-label"] = text
            else:
                _set_text(button, text)
        form.clear()
        form.update(kept)
        asks = next((what.removeprefix("fields ") for what in done if what.startswith("fields ")), "")
        return ([f"The form now asks for {asks}."] if asks else []) + problems
    stated = _clean_text(attrs.get("data-class"))
    options = _form_options(cls, classes)
    controls = _form_controls(form)
    if stated:
        same = _resolve_class_binding({"className": stated}, classes) is cls
    else:
        same = bool(controls) and all(_find_option(options, names) for _, names in controls)
    if same:
        attrs["data-class"] = cls["name"]
        for name in ("data-mode", "data-success-screen", "data-success-message"):
            if _read_setting(was, name) not in (None, "") and not attrs.get(name) and not (
                name == "data-success-screen" and attrs.get(_SUCCESS_PAGE)
            ):
                attrs[name] = _read_setting(was, name)
    return []


# What a series shows, without its name, colour and sample numbers
_SERIES_BINDING = ("label-field", "data-field", "filter", "group-by", "aggregation")


def _update_chart_binding(
    node: Dict[str, Any], settings: Dict[str, Any], cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Change what a chart or metric card computes, on its attributes and on each series that shows *cls*."""
    done: List[str] = []
    problems: List[str] = []
    changes: Dict[str, Optional[str]] = {}
    label = _find_attribute(cls, settings.get("labelField"), classes)
    series, mine, others = _series_of(node, cls, classes)
    value = _value_attribute(cls, settings.get("valueField"), classes)
    for key, attr, name in (("labelField", label, "label-field"), ("valueField", value, "data-field")):
        if attr:
            changes[name] = attr["id"]
            done.append(f"{_SETTING_WORDS[key]} {_human_label(attr['name'])}")
        elif settings.get(key):
            what = "attribute" if key == "labelField" else "number"
            problems.append(f"{cls['name']} has no {what} **{settings[key]}**.")
    aggregation = _aggregation(settings.get("aggregation"))
    if aggregation:
        changes["aggregation"] = aggregation
        done.append(f"calculation {aggregation}")
        if aggregation == "count":
            changes["data-field"] = None
    shown = label or next((a for a in _all_attributes(cls, classes) for s in mine if a["id"] == s.get("label-field")), None)
    if settings.get("groupBy") and _is_date(shown):
        changes["group-by"] = settings["groupBy"]
        done.append(f"one point per {settings['groupBy']}")
    elif settings.get("groupBy"):
        problems.append(f"{_human_label(shown['name']) if shown else 'The label'} is no date, "
                        f"so it cannot be grouped by {settings['groupBy']}.")
    elif "groupBy" in (settings.get("clear") or []) or (label and not _is_date(label)):
        changes["group-by"] = None
        if not label:
            done.append("one point per date")
    had_value = any(item.get("data-field") for item in mine)
    for name, new in changes.items():
        # The calculation of a chart is for all its series: beside another class it goes on the series
        if not others and (name == "aggregation" or not series or name in (node.get("attributes") or {})):
            _set_widget_attribute(node, name, new)
        for item in mine:
            if new is None or (name == "aggregation" and not others):
                item.pop(name, None)
            else:
                item[name] = new
    if mine and changes:
        # Series of several attributes that now show the same become one
        shows = [tuple(item.get(k) for k in _SERIES_BINDING) for item in mine]
        doubled = {id(item) for i, item in enumerate(mine) if "data-field" in changes and shows[i] in shows[:i]}
        if len(mine) - len(doubled) == 1:
            if changes.get("data-field"):
                mine[0]["name"] = _human_label(value["name"])
            elif had_value and "data-field" in changes:
                mine[0]["name"] = cls["name"]
        _write_list(node, "series", [item for item in series if id(item) not in doubled])
        problems += others
    return done, problems


def _update_filter(
    node: Dict[str, Any], stated: Any, clear: bool, cls: Dict[str, Any], classes: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    expression = _filter_of({"filter": stated}, cls, classes) if not clear else None
    if not clear and not expression:
        return [], [_unusable_filter_message({"kind": _widget_kind(node)})]
    series, mine, others = _series_of(node, cls, classes)
    if series:
        for item in mine:
            item.pop("filter", None)
            if expression:
                item["filter"] = expression
        _write_list(node, "series", series)
    if not series or _read_setting(node, "filter"):
        _set_widget_attribute(node, "filter", expression)
    return ["no filter" if clear else f"filter {_words_of_filter(stated)}"], others


def _words_of_filter(stated: Dict[str, Any]) -> str:
    return f"{_human_label(_clean_text(stated.get('field')))} {_clean_text(stated.get('operator'), fallback='==')} {stated.get('value')}"


def _update_widget(
    node: Dict[str, Any], settings: Dict[str, Any], classes: List[Dict[str, Any]], model: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Change only the given *settings* of a widget, in place: ``(what changed, what could not)``."""
    settings = _stated(settings)
    kind = _widget_kind(node)
    done: List[str] = []
    problems: List[str] = []
    # A form has fields where a table has columns
    for key, other in (("columns", "fields"), ("addColumns", "addFields"), ("removeColumns", "removeFields")):
        if kind == "form" and key in settings:
            settings.setdefault(other, settings.pop(key))
    unfit = [k for k in settings if kind not in _SETTING_KINDS.get(k, {kind})]
    if unfit:
        words = ", ".join(dict.fromkeys(_SETTING_WORDS[k] for k in unfit))
        problems.append(f"A {_widget_word(node)} has no {words} to change.")
        settings = {k: v for k, v in settings.items() if k not in unfit}
    cls = _widget_class(node, classes, [f for f in (
        settings.get("labelField"), settings.get("valueField"), (settings.get("filter") or {}).get("field")) if f])
    bound = {"columns", "addColumns", "removeColumns", "columnSettings", "fields", "addFields", "removeFields", "filter", "labelField", "valueField",
             "aggregation", "groupBy", "sortField", "titleField", "subtitleField", "badgeField", "imageField"} & set(settings)
    if bound and cls is None:
        return done, problems + [f"This {_widget_word(node)} shows no class of the class diagram."]

    def take(result: Tuple[List[str], List[str]]) -> None:
        done.extend(result[0])
        problems.extend(result[1])

    def switch(key: str, name: str, on: str, off: str, default: str = "false") -> None:
        now = _read_setting(node, name)
        if key in settings and settings[key] == (str(default if now in (None, "") else now).lower() == "true"):
            problems.append(f"This {_widget_word(node)} already has {on if settings[key] else off}.")
        elif key in settings:
            _set_widget_attribute(node, name, "true" if settings[key] else "false")
            done.append(on if settings[key] else off)

    if "title" in settings:
        if _widget_title(node) or kind == LOGIN_TYPE:
            _set_widget_attribute(node, _title_setting(node), _clean_text(settings["title"]))
            done.append(f"title **{_clean_text(settings['title'])}**")
    if {"addProviders", "removeProviders", "password"} & set(settings):
        take(change_login(node, settings.get("addProviders"), settings.get("removeProviders"), settings.get("password")))
    if {"columns", "addColumns", "removeColumns", "columnSettings"} & set(settings):
        take(_update_columns(node, settings, cls, classes))
    clear = settings.get("clear") or []
    ungroup = "groupBy" in clear and cls and kind in _CHART_TYPES
    if ungroup or {"labelField", "valueField", "aggregation", "groupBy"} & set(settings):
        take(_update_chart_binding(node, settings, cls, classes))
    if "filter" in settings or "filter" in clear:
        take(_update_filter(node, settings.get("filter"), "filter" not in settings, cls, classes))
    if "color" in settings:
        color = resolve_color(settings["color"], model)
        if color:
            _set_widget_attribute(node, "value-color" if kind == "metric-card" else "chart-color", color)
            series = _read_list(node, "series")
            what = "a new color"
            if series:
                first = series[0]
                # Some colours equal those a new chart used to get, which the theme replaces
                first.update({"color": color, "color-chosen": True})
                if kind in _SLICED_CHARTS and first.get("palette"):
                    first["palette"] = [color] + [c for c in first["palette"] if c != color]
                _write_list(node, "series", series)
                if len(series) > 1:
                    what += f" for **{_clean_text(first.get('name'), fallback='Series 1')}**, the first of its {len(series)} series"
            done.append(what)
        else:
            problems.append(f"**{settings['color']}** is no color I know.")
    if "palette" in settings:
        slices, unread = _palette(settings["palette"])
        series = _read_list(node, "series")
        if slices and series:
            _write_list(node, "series", [{**s, "palette": slices, "color": slices[0]} for s in series])
            if "color" not in settings:
                done.append("new colors for the slices")
        if "color" not in settings:
            label_id = next((s["label-field"] for s in series if s.get("label-field")), None)
            label = next((a for a in _all_attributes(cls, classes) if a["id"] == label_id), None) if cls else None
            problems += _palette_problems(slices, unread, label, _widget_title(node) or "This chart")
    if "fitToData" in settings:
        _set_widget_attribute(node, "fit-to-data", settings["fitToData"])
        done.append("zoomed to its data" if settings["fitToData"] else "shown at its own center and zoom")
    if "rowsPerPage" in settings:
        _set_widget_attribute(node, "rows-per-page", _rows_per_page(settings["rowsPerPage"]))
        done.append(f"{_rows_per_page(settings['rowsPerPage'])} rows per page")
    switch("editable", "action-buttons", "add, edit and delete buttons", "no add, edit and delete buttons")
    switch("stripedRows", "striped-rows", "striped rows", "no striped rows")
    switch("searchable", "searchable", "a search box above its rows", "no search box", default="true")
    if "sort" in clear:
        for name in ("sort-field", "sort-direction"):
            _set_widget_attribute(node, name, None)
        done.append("no fixed sort order")
    if "sortField" in settings:
        sort = next((a for a in _all_attributes(cls, classes) if _names_match(a["name"], settings["sortField"])), None)
        if sort:
            _set_widget_attribute(node, "sort-field", sort["id"])
            done.append(f"sorted by {_human_label(sort['name'])}")
        else:
            problems.append(f"{cls['name']} has no attribute **{settings['sortField']}** to sort by.")
    if "sortDirection" in settings:
        _set_widget_attribute(node, "sort-direction", settings["sortDirection"])
        done.append("largest or newest first" if settings["sortDirection"] == "desc" else "smallest or oldest first")
    if "rowPage" in clear:
        _set_widget_attribute(node, "row-screen", None)
        done.append("no page to open from a record")
    attrs = node.setdefault("attributes", {})
    if "rowPage" in settings:
        name = _clean_text(settings["rowPage"])
        page = next(iter(_pages_named(model, name)), None)
        if page is None:
            problems.append(f"There is no page named **{name}** to open: ask me to add a page for one "
                            f"{_human_label((cls or {}).get('name') or 'record').lower()}.")
        elif cls and not _shows_one(_record_class_name(page, classes), cls, classes):
            problems.append(_no_record_page(name, cls))
        else:
            attrs[_ROW_PAGE] = name
            done.append(f"a click on a record opens **{name}**")
    if "relationship" in settings:
        _set_widget_attribute(node, "context-end", None)
        attrs[_RELATIONSHIP] = _clean_text(settings["relationship"])
        done.append("the records it shows")
    if "layout" in settings:
        _set_widget_attribute(node, "layout", settings["layout"])
        done.append(f"shown as {settings['layout']}")
    for part in ("title", "subtitle", "badge", "image"):
        name = settings.get(f"{part}Field")
        if name:
            attr = next((a for a in _all_attributes(cls, classes) if _names_match(a["name"], name)), None)
            if attr:
                _set_widget_attribute(node, f"{part}-field", attr["id"])
                done.append(f"{_SETTING_WORDS[f'{part}Field']} {_human_label(attr['name'])}")
            else:
                problems.append(f"{cls['name']} has no attribute **{name}**.")
    if settings.get("successPage") and not _pages_named(model, _clean_text(settings["successPage"])):
        problems.append(f"There is no page named **{settings['successPage']}** to open.")
        settings = {k: v for k, v in settings.items() if k != "successPage"}
    if kind == "form" and {"formMode", "successPage", "successMessage"} & set(settings):
        _set_form_options(attrs, settings)
        done.append("what the form does when it is saved")
    if {"fields", "addFields", "removeFields"} & set(settings) or (settings.get("formMode") == "create" and cls):
        take(_update_form_fields(node, settings, cls, classes, model))
    return done, problems


def _widget_state(node: Dict[str, Any], classes: List[Dict[str, Any]]) -> str:
    """The settings of a widget in a few words, for the edit prompt."""
    if _widget_kind(node) == LOGIN_TYPE:
        return f"sign in with {ways_in_words(node)}"
    cls = _widget_class(node, classes)
    if cls is None:
        fit = _read_setting(node, "fit-to-data")
        return f"fit-to-data: {fit}" if fit not in (None, "") else ""
    names = {a["id"]: a["name"] for c in classes for a in c.get("attributes") or []}
    series = _read_list(node, "series")

    def read(name: str) -> str:
        value = next((v for v in [s.get(name) for s in series] + [_read_setting(node, name)] if v not in (None, "")), "")
        return str(names.get(value, value))

    others = [c["name"] for c in classes for s in series if s.get("data-source") in (c["id"], c["name"]) and c is not cls]
    parts = [cls["name"]] + [f"also series of {name}" for name in dict.fromkeys(others)]
    if _widget_kind(node) == "form":
        parts.append("fields: " + ", ".join(f["name"] for f in _form_fields(node, _form_options(cls, classes))))
        parts.append(f"formMode: {read('data-mode') or 'create'}")
        if read("data-success-message"):
            parts.append(f"successMessage: {read('data-success-message')}")
        return "; ".join(parts)
    is_record = _widget_kind(node) == "record-details"
    columns = [str(c.get("label") or c.get("field")) for c in _read_list(node, "fields" if is_record else "columns")]
    if columns or is_record:
        parts.append("columns: " + (", ".join(columns) or "every attribute"))
    for name in ("label-field", "group-by", "data-field", "aggregation", "filter", "rows-per-page", "sort-field", "sort-direction",
                 "title-field", "subtitle-field", "badge-field", "image-field"):
        # Every saved table has its rows per page; only another number says something
        if read(name) and not (name == "rows-per-page" and read(name) in ("5", "10")):
            parts.append(f"{name}: {read(name)}")
    if read("action-buttons") == "true":
        parts.append("editable")
    if _widget_kind(node) == "table":
        parts.append("no search box" if read("searchable").lower() == "false" else "search box above its rows")
    return "; ".join(parts)


def _keep_login(old: Dict[str, Any], new: Dict[str, Any], bind: Dict[str, Any]) -> Optional[List[str]]:
    """The login of a section an edit rebuilt is the old one with what the edit states changed. What of it could
    not be done, or None when the section had no login or has none now."""
    logins = [[n for n in _walk_nodes(comp) if _widget_kind(n) == LOGIN_TYPE] for comp in (old, new)]
    if [len(found) for found in logins] != [1, 1] or bind.get("kind") != LOGIN_TYPE:
        return None
    login, title = logins[1][0], logins[1][0]["attributes"].get("data-title")
    kept = copy.deepcopy(logins[0][0])
    login.clear()
    login.update(kept)
    attrs = login.setdefault("attributes", {})
    if title is not None:
        _set_widget_attribute(login, "data-title", title)
    elif attrs.get("data-title") == "" and not _section_has_heading(new):
        _set_widget_attribute(login, "data-title", None)  # the heading that stood for it is gone
    return restate_login(login, bind.get("providers"), bind.get("password"))


def _login_of(model: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """``(page, component)`` of the login of the app."""
    return next((
        (page, node) for page in _pages_named(model, "") for node in _walk_nodes(_ensure_page_wrapper(page))
        if _widget_kind(node) == LOGIN_TYPE
    ), None)


def _adds_login(op: Dict[str, Any]) -> bool:
    section = op.get("section") if isinstance(op.get("section"), dict) else {}
    return op.get("operation") in ("add_page", "append_section") and _clean_text(
        (section.get("bind") or {}).get("kind")).lower() == LOGIN_TYPE


def _state_login(bind: Dict[str, Any], login: Dict[str, Any]) -> None:
    """Have the login *bind* asks for keep what the one it replaces offers and is called."""
    kept = copy.deepcopy(login)
    change_login(kept, bind.get("providers"), None, bind.get("password"))
    names, password = ways_of(kept)
    unknown = [p for p in bind.get("providers") or [] if p not in names]
    bind.update(providers=names + unknown, password=password, title=bind.get("title") or _widget_title(login) or None)


def _title_logins_once(components: List[Dict[str, Any]], page_name: str) -> None:
    """Take the title off a login when a heading of its page already says it, or names the page."""
    nodes = [n for comp in components for n in _walk_nodes(comp)]
    headings = {_node_text(n).casefold() for n in nodes if n.get("tagName") in ("h1", "h2", "h3")}
    for login in (n for n in nodes if _widget_kind(n) == LOGIN_TYPE):
        shown = login["attributes"].get("data-title", SIGN_IN_TITLE)
        if headings & {shown.casefold(), page_name.casefold()}:
            login["attributes"]["data-title"] = ""


def _unlinked_login(model: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, str]]]:
    """What to say, and the link to offer, when no other page opens the page people sign in on."""
    table = _route_table(model)
    routes = _pages_by_route(table)
    start = _start_page(_pages_named(model, ""))
    nodes = [(page, list(_walk_nodes(_ensure_page_wrapper(page)))) for page, _route in table]
    login, route = next((
        (page, route) for (page, found), (_page, route) in zip(nodes, table)
        if any(_widget_kind(n) == LOGIN_TYPE for n in found)
    ), (None, ""))
    if login is None or login is start or any(
        page is not login and any(
            (_is_link(n) and _link_route(n, routes) == route)
            or any(_clean_text(_read_setting(n, key)).removeprefix("page:") == login.get("id")
                   for key in ("data-target-screen", "target-screen"))
            for n in found)
        for page, found in nodes
    ):
        return None
    name, first = _clean_text(login.get("name")), _clean_text(start.get("name"))
    ask = f"Add a button on the {first} page that opens the {name} page"
    return (f"No page links to **{name}** yet: ask me to \"{ask[0].lower() + ask[1:]}\".",
            {"label": f"Add a button to {name}", "prompt": ask})


def _keep_widget_settings(
    old: Dict[str, Any], new: Dict[str, Any], bind: Dict[str, Any], classes: List[Dict[str, Any]], model: Dict[str, Any],
) -> None:
    """A widget an edit rebuilt is the old one with what the edit states changed:
    it keeps its id, and every setting the user made, that the edit does not name."""
    if not classes:
        return
    def key(node: Dict[str, Any]) -> Tuple[str, str]:
        return _widget_kind(node), (_widget_class(node, classes) or {}).get("id", "")

    before = [n for n in _walk_nodes(old) if _widget_kind(n) and _widget_kind(n) != "form"]
    after = [n for n in _walk_nodes(new) if _widget_kind(n) and _widget_kind(n) != "form"]
    for node in after:
        twins = [n for n in before if key(n) == key(node)]
        fresh = not any(n == node for n in before)  # not one put back at its keep marker
        if not fresh or len(twins) != 1 or not key(node)[1] or sum(key(n) == key(node) for n in after) != 1:
            continue
        kept = copy.deepcopy(twins[0])
        given = kept.get("attributes", {}).get("data-method-buttons")
        if given:
            # The table was rebuilt, not its buttons taken away: the ones that went with it come back
            gone = {n.get("method") for n in _walk_nodes(old)} - {n.get("method") for n in _walk_nodes(new)}
            kept["attributes"]["data-method-buttons"] = " ".join(m for m in given.split() if m not in gone)
        _update_widget(kept, {k: v for k, v in bind.items() if k in _WIDGET_FIELDS}, classes, model)
        node.clear()
        node.update(kept)


# Operations that change what is on a page: none of them may end up on another one
_SECTION_OPERATIONS = {
    "edit_section", "remove_section", "rename_section", "recolor_section", "reorder_section", "update_widget",
}
_WIDGET_FIELDS = set(_SETTING_KINDS) | {"title"}


# ---------------------------------------------------------------------------
# Colours, texts and page order
# ---------------------------------------------------------------------------

# Elements with a ground of their own: text on them does not sit on the section's colour.
_OWN_GROUND = {
    "ds-card", "ds-btn", "ds-btn-primary", "ds-badge", "ds-notice", "ds-kpi", "ds-table-wrap", "ds-table",
    "ds-input", "assistant-form", "assistant-card", "assistant-dashboard", "assistant-content", "assistant-features",
}
_BACKGROUNDS = ("background", "background-color", "background-image")


def _own_styles(node: Dict[str, Any], model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Where the look of this one element is kept: its style, and its ``#id`` rules."""
    node_id = (node.get("attributes") or {}).get("id")
    return [s for s in [node.get("style")] + [
        r.get("style") for r in model.get("styles") or [] if node_id and _id_of_rule(r) == node_id
    ] if isinstance(s, dict)]


def _set_style(node: Dict[str, Any], model: Dict[str, Any], style: Dict[str, str], drop: Tuple[str, ...] = ()) -> None:
    for own in _own_styles(node, model):
        for prop in (*style, *drop):
            own.pop(prop, None)
    if not isinstance(node.get("style"), dict):
        node["style"] = {}
    node["style"].update(style)


def _color_ground(node: Dict[str, Any], model: Dict[str, Any], color: str) -> None:
    """Give *node* the background *color*, and the text on it a colour that reads there."""
    ink = readable_text(color)
    _set_style(
        node, model,
        {"background-color": color, "background-image": "none", **({"color": ink} if ink else {})}, _BACKGROUNDS,
    )
    if ink:
        _color_text(node, model, color, ink)


def _color_text(node: Dict[str, Any], model: Dict[str, Any], ground: str, ink: str) -> None:
    """Give the text on *node* the colour *ink*, but for what reads on *ground* as it is (without *ground*, all of it)."""
    for child in node.get("components") or []:
        if not isinstance(child, dict) or child.get("type") == "textnode":
            continue
        own = _own_styles(child, model)
        if (
            _OWN_GROUND & set(_classes_of(child)) or _widget_kind(child)
            or child.get("type") == "action-button" or child.get("tagName") in ("button", "input", "select", "textarea", "svg")
            or any(s.get(p) not in (None, "", "none", "transparent") for s in own for p in _BACKGROUNDS)
        ):
            continue
        has_text = bool(_clean_text(child.get("content"))) or any(
            isinstance(c, dict) and c.get("type") == "textnode" for c in child.get("components") or []
        )
        chosen = next((s["color"] for s in own if s.get("color")), "")
        # A colour the user gave this text stays while it can be read
        if has_text and not (ground and reads_on(chosen, ground)):
            _set_style(child, model, {"color": ink})
        _color_text(child, model, ground, ink)


def _own_look(node: Dict[str, Any], model: Dict[str, Any], props: Tuple[str, ...], within: Iterable[str] = ()) -> bool:
    """Whether *node* has one of *props* of its own, from its style or a class rule of the design, so that the rules of the
    design system do not reach it. *within*: the classes of the section it is in."""
    if any(s.get(p) not in (None, "") for s in _own_styles(node, model) for p in props):
        return True
    classes = set(_classes_of(node))
    for rule in model.get("styles") or []:
        style = rule.get("style") if isinstance(rule, dict) else None
        if not isinstance(style, dict) or not any(p in style for p in props) or rule_key(rule)[1]:
            continue
        for selector in rule_key(rule)[0].split(","):
            *_around, last = re.split(r"[\s>+~]+", selector.strip())
            names = re.findall(r"\.([\w-]+)", last)
            if ":" in last or not set(names) <= classes:
                continue
            if any(not n.startswith("ds-") for n in names) or (
                not names and last == node.get("tagName") and set(within) & set(re.findall(r"\.([\w-]+)", selector))
            ):
                return True
    return False


def _color_heroes(model: Dict[str, Any], theme: Dict[str, str]) -> bool:
    """Give the hero colours of *theme* to the heroes that have colours of their own, over which the
    stylesheet has no say. False when the app has no hero."""
    ground, text = theme.get("heroBackground", ""), theme.get("heroText", "")
    heroes = [
        node for page in _pages_named(model, "") for node in _walk_nodes(_ensure_page_wrapper(page))
        if {"ds-hero", "assistant-hero"} & set(_classes_of(node))
    ]
    for hero in heroes:
        if ground and _own_look(hero, model, _BACKGROUNDS):
            solid = "gradient" not in ground
            _set_style(hero, model, {"background-color": ground, "background-image": "none"} if solid else {
                "background": ground}, _BACKGROUNDS)
        ink = text or readable_text(ground)
        own_text = _own_look(hero, model, ("color",)) or any(
            _own_look(n, model, ("color",), _classes_of(hero)) for n in _walk_nodes(hero)
            if n is not hero and not (_OWN_GROUND & set(_classes_of(n)))
        )
        if ink and own_text:
            _set_style(hero, model, {"color": ink})
            _color_text(hero, model, "" if text else ground, ink)
    return bool(heroes)


def _page_ground(wrapper: Dict[str, Any]) -> Dict[str, Any]:
    """The element whose background is the page's: the main area beside a side menu, else the canvas."""
    shell = _page_shell(wrapper)
    return next(k for k in shell["components"] if _is_main(k)) if shell else wrapper


_TEXT_ATTRS = (
    "chart-title", "metric-title", "map-title", "data-button-label", "button-label", "placeholder", "alt", "title", "aria-label",
    "data-success-message", "confirmation-message", "data-confirmation-message",
)


def _replace_texts(
    model: Dict[str, Any], page_name: str, changes: List[Dict[str, Any]],
) -> Tuple[List[str], List[str], bool]:
    """Replace whole texts on one page, or on every page: ``(replaced, not found, whether
    a menu or footer changed on every page)``. A menu or footer is the same on every page,
    so a text of one page is looked for in its content first."""
    wanted = {
        re.sub(r"\s+", " ", _clean_text(c.get("current"))).casefold(): (_clean_text(c.get("current")), _clean_text(c.get("new")))
        for c in changes if isinstance(c, dict) and _clean_text(c.get("current")) and _clean_text(c.get("new"))
    }
    hit: set = set()
    skip: set = set()
    bands: List[Dict[str, Any]] = []

    def new_text(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        key = re.sub(r"\s+", " ", value).strip().casefold()
        if key not in wanted or key in skip:
            return None
        hit.add(key)
        return wanted[key][1]

    def walk(node: Dict[str, Any]) -> None:
        for holder in (node, node.get("attributes")):
            for name in _TEXT_ATTRS if isinstance(holder, dict) else ():
                text = new_text(holder.get(name))
                if text:
                    holder[name] = text
        for name, key in (("columns", "label"), ("series", "name")):
            items = _read_list(node, name) if _widget_kind(node) else []
            texts = [new_text(item.get(key)) for item in items]
            if any(texts):
                for item, text in zip(items, texts):
                    if text:
                        item[key] = text
                _write_list(node, name, items)
        # An element with children shows those and not its own content
        content = None if node.get("components") else node.get("content")
        text = new_text(content)
        if text:
            # The space before or after a run of text separates it from its neighbour
            _write_content(node, content[:len(content) - len(content.lstrip())] + text + content[len(content.rstrip()):])
            return
        elif node.get("tagName") in TEXT_FLATTENED_TAGS | {"a", "li", "button"} and len(node.get("components") or []) > 1:
            text = new_text(_node_text(node))
            if text:
                _set_text(node, text)
        for child in node.get("components") or []:
            if isinstance(child, dict) and not any(child is band for band in bands):
                walk(child)

    if page_name:
        bands = [
            band[1] for page in _pages_named(model, "") for kind in ("nav", "footer")
            for band in [_page_band(_ensure_page_wrapper(page), kind)] if band
        ]
    for page in _pages_named(model, page_name):
        walk(_ensure_page_wrapper(page))
    skip = set(hit)
    for band in bands:
        walk(band)
    return (
        [wanted[k][0] for k in wanted if k in hit], [wanted[k][0] for k in wanted if k not in hit],
        len(hit) > len(skip),
    )


def _pages_named(model: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    """The page called *name*; every page when *name* is empty."""
    return [
        p for p in model.get("pages") or []
        if isinstance(p, dict) and (not name or _clean_text(p.get("name")).lower() == name.lower())
    ]


def _known_page(names: List[str], asked: Any) -> str:
    """The page of *names* that *asked* is, else ``""``. A new page has the first 40 characters of the name asked for."""
    wanted = [" ".join(_clean_text(asked).split()).lower(), _sanitize_page_name(asked, fallback="").lower()]
    return next((name for want in wanted if want for name in names if " ".join(name.split()).lower() == want), "")


def _start_page(pages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The page the app opens with, as BESSER picks it: the marked one, else the first that shows no record."""
    plain = [p for p in pages if not p.get("record_class")] or pages
    return next((p for p in plain if str(p.get("is_main_page")).lower() == "true"), plain[0] if plain else None)


def _mark_start_page(pages: List[Dict[str, Any]], start: Dict[str, Any]) -> None:
    for page in pages:
        page.pop("is_main_page", None)
    start["is_main_page"] = True


def _move_page(model: Dict[str, Any], page: Dict[str, Any], position: str, anchor: Optional[Dict[str, Any]]) -> None:
    """Move *page* in the page order and in every menu that lists pages."""
    pages = [p for p in model["pages"] if isinstance(p, dict)]
    start = _start_page(pages)
    routes = _pages_by_route(_route_table(model))
    route_of = {id(p): route for p, route in _route_table(model)}

    def moved(items: List[Any], item: Any, first: int, last: int, at: Optional[int]) -> None:
        """Move *item* within items[first:last + 1]; *at* is the anchor's index."""
        here = next(i for i, x in enumerate(items) if x is item)
        target = {"first": first, "last": last + 1}.get(position)
        if target is None:
            target = last + 1 if at is None else at + (position == "after")
        items.pop(here)
        items.insert(target - (here < target), item)

    moved(pages, page, 0, len(pages) - 1, next((i for i, p in enumerate(pages) if p is anchor), None))
    model["pages"] = pages
    # Only a page put first takes over as the page the app opens with
    if start is not _start_page(pages) and position != "first":
        _mark_start_page(pages, start)
    for other in pages:
        for nav in _navs(_ensure_page_wrapper(other)):
            entries = _page_list_entries(nav, routes)
            mine = next((e for e in entries if e[3] == route_of[id(page)]), None)
            if mine is None:
                continue
            item, parent, *_ = mine
            spots = [i for i, x in enumerate(parent) if any(x is e[0] for e in entries)]
            beside = next((
                i for i, x in enumerate(parent) for e in entries
                if anchor is not None and x is e[0] and e[3] == route_of[id(anchor)]
            ), None)
            moved(parent, item, spots[0], spots[-1], beside)


# ---------------------------------------------------------------------------
# What a request names that the class diagram does not have
# ---------------------------------------------------------------------------

def _bind_problems(bind: Any, class_metadata: Optional[List[Dict[str, Any]]]) -> List[str]:
    """What a new widget asked for and does not show, for the reply."""
    if isinstance(bind, dict) and _clean_text(bind.get("kind")).lower() == LOGIN_TYPE:
        return login_problems(bind.get("providers"), bind.get("password"))
    if not isinstance(bind, dict) or not class_metadata:
        return []
    kind = _clean_text(bind.get("kind")).lower()
    name = _clean_text(bind.get("className"))
    cls = _resolve_class_binding({"className": name}, class_metadata) if name else None
    title = _clean_text(bind.get("title"), fallback=kind.replace("_", " "))
    if kind in _BIND_CHART_KINDS and not name:
        return [f"**{title}** shows sample numbers here and none in the app: no class holds them."]
    if name and cls is None:
        return [f"There is no **{name}** class, so **{title}** shows sample text, not records."]
    if cls is None:
        return []
    problems = []
    if kind in ("table", "record_details"):
        unknown = _match_columns(bind.get("columns") or [], cls, class_metadata)[1]
        if unknown:
            problems.append(f"{cls['name']} has no " + ", ".join(f"**{u}**" for u in unknown) + f", left out of **{title}**.")
    label = _chart_label(cls, bind, class_metadata) if kind in _BIND_CHART_KINDS else None
    if label and bind.get("groupBy") and not _is_date(label):
        problems.append(f"**{title}** cannot be grouped by {bind['groupBy']}: {label['name']} is no date.")
    if kind == "pie_chart" and bind.get("palette"):
        problems += _palette_problems(*_palette(bind["palette"]), label, title)
    for key in ("labelField", "sortField", "titleField", "subtitleField", "badgeField", "imageField"):
        wanted = _clean_text(bind.get(key))
        if wanted and not any(_names_match(a["name"], wanted) for a in _all_attributes(cls, class_metadata)):
            problems.append(f"{cls['name']} has no **{wanted}** for the {_SETTING_WORDS[key]} of **{title}**.")
    wanted = _clean_text(bind.get("valueField"))
    if wanted and (kind in _BIND_CHART_KINDS or kind == "metric_card") and _aggregation(bind.get("aggregation")) != "count":
        value = _find_attribute(cls, wanted, class_metadata)
        if value is None:
            problems.append(f"{cls['name']} has no **{wanted}** for the {_SETTING_WORDS['valueField']} of **{title}**.")
        elif not value.get("isNumeric"):
            problems.append(f"**{value['name']}** of {cls['name']} is not a number, so **{title}** cannot calculate with it.")
    return problems


def _missing_class(op: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]]) -> str:
    """The class an edit binds to that the class diagram does not have, else ``""``."""
    if not class_metadata:
        return ""  # a GUI on its own: its tables hold written rows
    section = op.get("section") if isinstance(op.get("section"), dict) else {}
    bind = section.get("bind") if isinstance(section.get("bind"), dict) else {}
    for name in (_clean_text(op.get("recordClass")), _clean_text(bind.get("className"))):
        if name and _resolve_class_binding({"className": name}, class_metadata) is None:
            return name
    return ""


def _class_offer(name: str, then: str) -> Dict[str, str]:
    label = f"Add {_article(name)} {name} class"
    return {"label": label, "prompt": f"{label} to the class diagram{then}"}


def _bind_offers(item: Dict[str, Any], page: str, class_metadata: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """The class to offer for a section or page that asks for records the class diagram does not have."""
    section = item.get("section") if isinstance(item.get("section"), dict) else {}
    bind = section.get("bind") if isinstance(section.get("bind"), dict) else {}
    kind, title = _clean_text(bind.get("kind")).lower(), _clean_text(bind.get("title"))
    missing = _missing_class(item, class_metadata)
    if missing:
        return [_class_offer(missing, f", and show its records on the {page} page" if page else " and a page for it")]
    if class_metadata and kind in _BIND_CHART_KINDS and not _clean_text(bind.get("className")):
        what = title or kind.replace("_", " ")
        return [{"label": f"Add a class for {what}", "prompt": (
            f"Add a class to the class diagram that holds the numbers of the chart {what}, and bind the chart to it")}]
    return []


def _unshown_class_offers(model: Dict[str, Any], classes: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """A page to offer for each class of the class diagram that no table, list,
    form, chart or card of the app shows yet, in the order of the diagram. Read
    from the model after the edit, never from the request."""
    classes = classes or []
    shown = {
        cls["name"]
        for page in _pages_named(model, "") for node in _walk_nodes(_ensure_page_wrapper(page))
        for cls in [_widget_class(node, classes)] if cls
    } | {_record_class_name(page, classes) for page in _pages_named(model, "")}
    return [
        {"label": f"Add a page for {cls['name']}", "prompt": f"Add a page that lists and edits {cls['name']}"}
        for cls in classes if cls.get("name") and cls["name"] not in shown and not cls.get("isAbstract")
    ]


def _with_offers(reply: Dict[str, Any], offers: List[Optional[Dict[str, str]]]) -> Dict[str, Any]:
    """*reply* with up to three different *offers* as buttons."""
    chosen = list({offer["label"]: offer for offer in offers if offer}.values())[:3]
    return {**reply, "suggestedActions": chosen} if chosen else reply


def _joined(notes: List[str], most: int = 4) -> str:
    """Up to *most* different notes as one line, ``""`` without any."""
    notes = list(dict.fromkeys(n for n in notes if n))
    more = [f"And {len(notes) - most} more."] if len(notes) > most else []
    return " ".join(notes[:most] + more)


def _dead_control_note(labels: List[str], request: str = "") -> str:
    """What the reply says about buttons and links that open nothing. An address outside the app that the *request*
    names is one an edit leaves out."""
    labels = list(dict.fromkeys(labels))
    if not labels:
        return ""
    shown = ", ".join(f"**{label}**" for label in labels[:4]) + (" and others" if len(labels) > 4 else "")
    then = (
        "I can't set an address outside the app, so select the link and enter it under **Goes to**."
        if re.search(r"https?://|mailto:|www\.", request, re.IGNORECASE) else "tell me what should happen on a click."
    )
    return f"{shown} {'does' if len(labels) == 1 else 'do'} nothing yet: {then}"


_UNCHANGED = " Your GUI is unchanged."
_THEME_WORDS = {
    "primary": "main color", "secondary": "second color", "accent": "accent color", "surface": "cards",
    "background": "background", "text": "text", "muted": "secondary text", "border": "borders",
    "radius": "corners", "heroBackground": "banner", "heroText": "banner text",
}
# Rows that hold nothing but buttons
_MOSTLY_BUTTONS = {"screen-actions", "assistant-method-buttons"}


def _snapshot(model: Dict[str, Any]) -> Tuple[List[Tuple[int, str]], str]:
    """The pages, in order, and the styles of *model* in a comparable form.
    How the editor or the assistant writes the same page makes no difference."""
    def plain(node: Any) -> Any:
        if isinstance(node, list):
            return [plain(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {k: plain(v) for k, v in node.items() if k not in ("classes", "attributes")}
        attrs = node.get("attributes")
        if isinstance(attrs, dict):
            rest = {k: plain(v) for k, v in attrs.items() if k not in ("class", "data-method-buttons")}
            if rest:
                out["attributes"] = rest
        if _classes_of(node):
            out["classes"] = _classes_of(node)
        return out

    pages = [(id(p), json.dumps(plain(p), sort_keys=True, default=str)) for p in _pages_named(model, "")]
    return pages, json.dumps(model.get("styles") or [], sort_keys=True, default=str)


def _article(noun: str) -> str:
    return "an" if noun[:1].lower() in "aeiou" else "a"


def _focus_text(model: Dict[str, Any], focus: Dict[str, Any]) -> str:
    """Where the user is in the editor: the open page and the selected element,
    which the editor gives as its place in the component tree."""
    page = next(iter(_pages_named(model, _clean_text(focus.get("pageName")) or "?")), None)
    if page is None:
        return ""
    text = f"The user has the page \"{page['name']}\" open"
    node = _ensure_page_wrapper(page)
    for step in focus.get("path") or []:
        kids = node.get("components")
        if not isinstance(step, int) or not isinstance(kids, list) or not 0 <= step < len(kids) or (
            not isinstance(kids[step], dict)
        ):
            return text + "."
        node = kids[step]
    section = next((name for name, _p, comp in _named_sections(page) if any(n is node for n in _walk_nodes(comp))), "")
    if not focus.get("path") or not section:
        return text + "."
    title = _widget_title(node) or _node_text(node)[:60]
    what = _widget_word(node) or {"a": "link", "img": "picture"}.get(node.get("tagName"), node.get("tagName") or "element")
    if any(n is node for name, _p, n in _named_sections(page)):
        return f"{text} and selected its section \"{section}\"."
    return f"{text} and selected the {what}" + (f" \"{title}\"" if title else "") + f" in its section \"{section}\"."


def _dead_labels(model: Dict[str, Any]) -> List[str]:
    """The labels of the buttons and links of the app that do nothing."""
    return [label for page, route in _route_table(model) for label in _dead_controls(page, route)]


def _class_lists(node: Any) -> None:
    """Write every class as the editor saves it, in ``classes``: a class left in
    ``attributes`` cannot be seen or edited in its style panel."""
    for item in _walk_nodes(node):
        attrs = item.get("attributes")
        if isinstance(attrs, dict) and "class" in attrs:
            names = _classes_of(item)
            del attrs["class"]
            if names:
                item["classes"] = names


class GUINoCodeDiagramHandler(BaseDiagramHandler):
    """Handler for GUI no-code diagram generation."""

    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that GUI. Please try again or rephrase your request."

    def get_diagram_type(self) -> str:
        return "GUINoCodeDiagram"

    def get_system_prompt(self, class_info: str = "") -> str:
        class_block = f"\n\n{class_info}" if class_info else ""
        return gui_prompts.system_prompt(class_block)

    def _parse_page_spec(
        self,
        spec: Dict[str, Any],
        class_metadata: Optional[List[Dict[str, Any]]] = None,
        all_page_names: Optional[List[str]] = None,
        project_name: str = "BESSER",
        tokens: Optional[Dict[str, Any]] = None,
        page_index: Optional[List[Dict[str, str]]] = None,
        page_entry: Optional[Dict[str, str]] = None,
        class_pages: Optional[Dict[str, Dict[str, str]]] = None,
        notes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        page_name = (page_entry or {}).get("name") or _sanitize_page_name(spec.get("name"), fallback="Page")
        page_index = page_index or _build_page_index(all_page_names or [page_name])
        page_entry = page_entry or next(
            (p for p in page_index if p["name"] == page_name), None
        ) or _build_page_index([page_name])[0]
        raw_sections = spec.get("sections") if isinstance(spec.get("sections"), list) else []
        sections = [item for item in raw_sections if isinstance(item, dict)]

        wrapper = _default_wrapper_component(tokens)

        # Inject a navigation header bar at the top of every page
        page_components: List[Dict[str, Any]] = []
        if all_page_names and len(all_page_names) > 1:
            page_components.append(
                _nav_header_component(
                    page_names=all_page_names,
                    active_page=page_name,
                    project_name=project_name,
                )
            )

        page_components.extend(_kpi_rows([
            (section, _build_section_component(section, class_metadata))
            for section in sections
        ]))
        _title_logins_once(page_components, page_name)
        _wire_page_actions(
            page_components, page_entry, page_index, class_pages or {}, class_metadata, notes
        )

        # Separate full-width components (hero, footer, nav) from card sections.
        # Card sections are wrapped in a <main> container with max-width for
        # a clean centered layout. Covers both the legacy ``assistant-*`` skin
        # and the ``ds-*`` design-system classes; the class attribute
        # may carry several classes, so match on any token.
        final_components: List[Dict[str, Any]] = []
        main_children: List[Dict[str, Any]] = []
        for comp in page_components:
            if _is_full_width(comp):
                # Flush accumulated main children first
                if main_children:
                    final_components.append(_main_container(main_children))
                    main_children = []
                final_components.append(comp)
            else:
                main_children.append(comp)

        if main_children:
            final_components.append(_main_container(main_children))

        wrapper["components"] = final_components

        page = {
            "id": page_entry["id"],
            "name": page_name,
            "route_path": page_entry["route"],
            "frames": [{"component": wrapper}],
        }
        record_cls = _resolve_class_binding(
            {"className": page_entry.get("record_class")}, class_metadata) if page_entry.get("record_class") else None
        if record_cls:
            page["record_class"] = record_cls["id"]
        return page

    def _append_section(self, model: Dict[str, Any], page_name: str, section_component: Dict[str, Any]) -> Dict[str, Any]:
        pages = model.get("pages") if isinstance(model.get("pages"), list) else []
        if not pages:
            pages = _default_gui_model()["pages"]
            model["pages"] = pages

        target_page = None
        normalized_target = page_name.lower().strip()
        for page in pages:
            if not isinstance(page, dict):
                continue
            if _clean_text(page.get("name")).lower() == normalized_target:
                target_page = page
                break

        if target_page is None:
            target_page = {
                "name": _sanitize_page_name(page_name, fallback="Page"),
                "route_path": _new_route(model, page_name),
                "frames": [{"component": _new_page_wrapper(model)}],
            }
            pages.append(target_page)

        wrapper = _ensure_page_wrapper(target_page)
        components = wrapper["components"]
        # A second nav (breadcrumbs, tabs) does not go above the page's menu.
        if _band_kind(section_component) == "nav" and _page_band(wrapper, "nav") is None:
            components.insert(0, section_component)
            return model
        shell = _page_shell(_ensure_page_wrapper(target_page))
        mains = [c for c in (shell["components"] if shell else components) if _is_main(c)]
        if mains and (shell or not _is_full_width(section_component)):
            mains[-1].setdefault("components", []).append(section_component)
            return model
        if not _is_full_width(section_component):
            section_component = _main_container([section_component])
        # Before a trailing footer, not below it.
        at = len(components) - 1 if components and _is_footer(components[-1]) else len(components)
        components.insert(at, section_component)
        return model

    # ------------------------------------------------------------------
    # Message Builders
    # ------------------------------------------------------------------

    def _build_gui_system_message(self, pages: list, left_out: Optional[List[str]] = None, notes: str = "") -> str:
        """Build a descriptive message for a complete GUI model.

        *left_out* names the widgets that were not built, *notes* says what
        was asked for and is not there.
        """
        page_names = [p.get("name", "Page") for p in pages[:5] if isinstance(p, dict)]
        msg = f"I built **{len(pages)}** screen{'s' if len(pages) != 1 else ''} for your app"
        if page_names:
            msg += f": {', '.join(f'**{n}**' for n in page_names)}"
            if len(pages) > 5:
                msg += f" (+{len(pages) - 5} more)"
        msg += "."
        if left_out:
            names = ", ".join(f"**{title}**" for title in left_out)
            msg += (
                f" I left out {names}: "
                "the condition cannot be computed from the class diagram."
            )
        if notes:
            msg += f" {notes}"
        msg += " Want me to add more screens or change the layout?"
        return msg

    def _structured_max_tokens(self, response_schema) -> int:
        # Multi-page authored GUIs (and batches carrying authored HTML) need
        # the same extended budget the free-text path used — the shared LARGE
        # tier truncates real multi-page apps.
        if response_schema.__name__ in ("AuthoredSystemGUISpec", "GUIModificationBatchSpec"):
            return GUI_COMPLETE_SYSTEM_MAX_TOKENS
        return super()._structured_max_tokens(response_schema)

    def _prepare_system(self, user_request: str, existing_model: Dict[str, Any] = None, **kwargs) -> Tuple[str, str]:
        """``(domain, system_prompt)``."""
        class_metadata: Optional[List[Dict[str, Any]]] = kwargs.get("class_metadata")
        class_block = ""
        if class_metadata:
            class_block = (
                "\n\n" + format_class_metadata_for_prompt(class_metadata)
                + "\n\n" + gui_prompts.STATIC_COPY_RULES
            )
        # Screenshots / mockups to reproduce, as data URLs (#643).
        images = kwargs.get("images") or ()
        mockup_block = f"\n\n{gui_prompts.mockup_block(len(images))}" if images else ""

        # Pick the design domain up front (deterministic keyword heuristic). It
        # drives BOTH the exemplars injected into the authoring prompt below and
        # the final stylesheet at assembly; the LLM may override it via a
        # top-level "domain" field in its output.
        domain = pick_domain(user_request)
        exemplars = block_exemplars(domain)
        exemplars_block = "\n\n".join(
            f"<!-- {name} -->\n{markup}" for name, markup in exemplars.items()
        )

        interactions_block = gui_prompts.interactions_block(bool(class_metadata))

        return domain, gui_prompts.complete_system_prompt(
            domain, exemplars_block, interactions_block, class_block, mockup_block,
        )

    def _build_system(
        self,
        user_request: str,
        existing_model: Dict[str, Any] = None,
        *,
        prepared=None,
        **kwargs,
    ) -> Dict[str, Any]:
        class_metadata: Optional[List[Dict[str, Any]]] = kwargs.get("class_metadata")
        images = kwargs.get("images") or ()
        domain, system_prompt = prepared

        # --- Two-pass generation for richer UI design ---
        if class_metadata:
            data_model_step = gui_prompts.data_model_step_for_classes(format_class_metadata_for_prompt(class_metadata))
            chart_rule = gui_prompts.CHART_RULE_FOR_CLASSES
        else:
            data_model_step = gui_prompts.DATA_MODEL_STEP
            chart_rule = gui_prompts.CHART_RULE
        # With class metadata, the reasoning pass reads the class model from
        # data_model_step, not from the workspace block's summaries.
        reasoning_request = kwargs.get("reasoning_request") if class_metadata else None
        reasoning_prompt = gui_prompts.reasoning_prompt(
            reasoning_request or user_request, data_model_step, chart_rule, domain,
        )
        if images:
            reasoning_prompt += gui_prompts.MOCKUP_REASONING_ADDENDUM

        # Complete-system generation → LARGE tier; reasoning pass on
        # the REASONING tier (see model_config).
        parsed = self.predict_two_pass_structured(
            user_request=user_request,
            system_prompt=system_prompt,
            reasoning_prompt=reasoning_prompt,
            response_schema=AuthoredSystemGUISpec,
            # The fast-path check reads the user's own words; a mockup keeps
            # the reasoning pass, which reads the screens.
            raw_request=None if images else kwargs.get("raw_request"),
            model=MODEL_GENERATION_GUI,
            reasoning_model=MODEL_REASONING,
            images=images,
        )
        spec = parsed.model_dump()
        # Drop any section carrying neither authored html nor a binding, and
        # a widget whose filter the class model cannot evaluate.
        left_out: List[str] = []
        for page in spec.get("pages", []):
            sections = [
                sc for sc in page.get("sections", [])
                if isinstance(sc, dict)
                and (
                    _clean_text(sc.get("html"))
                    or (
                        isinstance(sc.get("bind"), dict)
                        and _clean_text((sc.get("bind") or {}).get("kind"))
                    )
                )
            ]
            page["sections"] = [
                sc for sc in sections if not _has_unusable_filter(sc.get("bind"), class_metadata)
            ]
            dropped = [sc for sc in sections if sc not in page["sections"]]
            if dropped:
                left_out += [
                    _clean_text(sc["bind"].get("title"), fallback="untitled") for sc in dropped
                ]
                logger.warning(
                    "[GUINoCode] %d widget(s) left out of page %r: filter not on the class diagram",
                    len(dropped), page.get("name"),
                )

        pages_spec = spec.get("pages") if isinstance(spec.get("pages"), list) else []
        project_name = spec.get("projectName", "App")
        pages_spec = [p for p in pages_spec if isinstance(p, dict)]
        all_page_names = [
            _sanitize_page_name(p.get("name"), fallback=f"Page{i}")
            for i, p in enumerate(pages_spec, 1)
        ]
        page_index = _build_page_index(all_page_names)
        for page, entry in zip(pages_spec, page_index):
            entry["record_class"] = _record_class_of_spec(page, class_metadata)
        # A record page is opened from a record, not from the menu
        menu_names = [entry["name"] for entry in page_index if not entry["record_class"]]
        class_pages = _class_host_pages(pages_spec, page_index, class_metadata)

        # Resolve the theme FIRST — the nav header and page wrapper are
        # assembled from these tokens, so the whole page (not just the
        # ds-* sections) wears the app's actual identity.
        spec_domain = _clean_text(spec.get("domain")) or domain
        theme_overrides, _unread = resolve_theme(spec.get("theme") or {})
        try:
            if theme_overrides:
                tokens = merge_theme_overrides(spec_domain, theme_overrides)
            else:
                tokens = theme_tokens(spec_domain)
            styles = stylesheet_rules_from_tokens(tokens) + _nav_rules(tokens)
        except Exception:
            logger.warning(
                "[GUINoCode] stylesheet_rules failed; falling back to empty styles",
                exc_info=True,
            )
            tokens = None
            styles = []

        # The LLM's own stylesheet (custom app-* classes) layers on top of
        # the design-system baseline — its creative freedom beyond the kit.
        try:
            llm_rules = _parse_llm_css(spec.get("css"))
            if llm_rules:
                _move_theme_values(llm_rules, styles)
                styles = styles + llm_rules
                logger.info(
                    "[GUINoCode] LLM stylesheet accepted (%d rules)", len(llm_rules)
                )
        except Exception:
            logger.warning("[GUINoCode] LLM stylesheet parse failed", exc_info=True)

        notes = [
            note for page in pages_spec for section in page.get("sections") or []
            for note in _bind_problems(section.get("bind"), class_metadata)
        ]
        pages = [
            self._parse_page_spec(
                page,
                class_metadata,
                all_page_names=menu_names,
                project_name=project_name,
                tokens=tokens,
                page_index=page_index,
                page_entry=entry,
                class_pages=class_pages,
                notes=notes,
            )
            for page, entry in zip(pages_spec, page_index)
        ]
        if not pages:
            return self._error_response(
                "I couldn't produce any pages for that request — your "
                "current screens are untouched. Try describing the app "
                "again with a bit more detail."
            )
        opened: List[str] = []
        _open_record_pages(
            [_ensure_page_wrapper(page) for page in pages], page_index, {e["id"] for e in page_index},
            class_metadata or [], opened,
        )
        notes += [note for note in opened if note.startswith("No page")]
        fitted = _fit_nested_grids(pages, styles)
        if fitted:
            logger.info("[GUINoCode] %d nested grid(s) fitted to their children", fitted)

        dead = [
            label for page, route in zip(pages, _page_routes(all_page_names)) for label in _dead_controls(page, route)
        ]
        open_forms = _open_forms({"pages": pages}, class_metadata or [])
        notes += [note for note, _offer in open_forms.values()] + [_dead_control_note(dead)]
        offers = [
            offer for page, entry in zip(pages_spec, page_index)
            for item in [{"recordClass": page.get("recordClass")}] + [{"section": sc} for sc in page.get("sections") or []]
            for offer in _bind_offers(item, entry["name"], class_metadata)
        ] + [offer for _note, offer in open_forms.values()]
        for page in pages:
            _class_lists(_ensure_page_wrapper(page))

        model = {
            "pages": pages,
            "styles": styles,
            "assets": _collect_data_uri_assets(pages),
            "symbols": [],
            "version": DEFAULT_GUI_VERSION,
        }

        return _with_offers(model_reply(
            Action.INJECT_COMPLETE_SYSTEM,
            self.get_diagram_type(),
            model,
            self._build_gui_system_message(pages, left_out, _joined(notes)),
        ), offers)

    def _system_failure_reply(self, exc, user_request, existing_model, **kwargs) -> Dict[str, Any]:
        if kwargs.get("images"):
            return self._error_response(
                "I couldn't build a GUI from that image. Reading images needs a "
                "model with vision (OpenAI or Anthropic); with your own key, check "
                "that its model accepts images. Please try again, or describe the "
                "page instead."
            )
        return super()._system_failure_reply(exc, user_request, existing_model, **kwargs)

    def _system_crash_reply(self, exc, user_request, existing_model, **kwargs) -> Dict[str, Any]:
        return self._error_response(
            "Something went wrong while assembling that GUI — your current "
            "screens are untouched. Please try again."
        )

    def _prepare_modification(self, user_request: str, current_model: Dict[str, Any] = None, **kwargs) -> Any:
        """``(model, page_names, user_prompt, system_prompt)``.

        ``model`` is edited in place, so every reply after the LLM call
        carries the model as far as the edit got.
        """
        class_metadata: Optional[List[Dict[str, Any]]] = kwargs.get("class_metadata")
        class_block = ""
        if class_metadata:
            class_block = (
                "\n\n" + format_class_metadata_for_prompt(class_metadata)
                + "\n\n" + gui_prompts.STATIC_COPY_RULES
            )

        model = _normalize_gui_model(current_model)
        page_names = [
            _clean_text(page.get("name"))
            for page in model.get("pages", [])
            if isinstance(page, dict) and _clean_text(page.get("name"))
        ]

        raw_request = _clean_text(kwargs.get("raw_request")) or user_request
        focus = kwargs.get("gui_focus") or {}
        user_prompt = gui_prompts.modification_request(
            kwargs.get("conversation_context") or "", self._page_outline(model),
            self._section_sources(model, class_metadata, focus.get("pageName")), raw_request,
            _focus_text(model, focus),
        )
        prompt = gui_prompts.modification_prompt(class_metadata, class_block)
        return model, page_names, user_prompt, prompt

    def _build_modification(
        self, user_request: str, current_model: Dict[str, Any] = None, *, prepared=None, **kwargs,
    ) -> Dict[str, Any]:
        class_metadata: Optional[List[Dict[str, Any]]] = kwargs.get("class_metadata")
        model, _, user_prompt, prompt = prepared
        # Modification → SMALL generation tier (latency-sensitive); the
        # batch schema rides the LARGE token budget for authored HTML.
        parsed = self.predict_structured(
            user_prompt, GUIModificationBatchSpec, system_prompt=prompt,
            model=MODEL_GENERATION_SMALL,
        )
        batch = parsed.model_dump()
        operations = [op for op in batch.get("operations") or [] if isinstance(op, dict)]
        answer = _clean_text(batch.get("answer"))
        if not operations:
            if answer:
                return assistant_message(answer)
            raise ValueError("empty modification batch")
        # A widget is told to open a page once the page is there
        added = {_clean_text(op.get("newPageName")).lower() for op in operations if op.get("operation") == "add_page"}
        operations.sort(key=lambda op: _clean_text((op.get("widget") or {}).get("rowPage")).lower() in added - {""})
        pages_before = {id(page): page.get("id") for page in _pages_named(model, "")}
        before, looks = _snapshot(model)
        dead_before = _dead_labels(model)
        typed, idle = _typed_addresses(model), tuple(_links_without_target(model))
        forms_before = _open_forms(model, class_metadata or [])
        login_before = _login_of(model)
        if login_before:
            operations = self._login_leaves_first(model, operations, login_before[1])
        waiting: Optional[Tuple[int, Dict[str, Any]]] = None  # a place for the login, asked for while it was elsewhere
        messages: List[str] = []
        for op in operations[:5]:
            if login_before and _adds_login(op):
                if _login_of(model):
                    waiting = (len(messages), op)
                else:
                    _state_login(op["section"]["bind"], login_before[1])
            # Recompute page names between ops — an earlier add/rename
            # must be visible to the next op in the same batch.
            page_names = [_clean_text(page.get("name")) for page in _pages_named(model, "")]
            model, message = self._apply_modification_spec(
                model, op, page_names, class_metadata,
            )
            messages.append(message)
            if waiting and not _login_of(model):
                at, asked = waiting
                _state_login(asked["section"]["bind"], login_before[1])
                page_names = [_clean_text(page.get("name")) for page in _pages_named(model, "")]
                model, messages[at] = self._apply_modification_spec(model, asked, page_names, class_metadata)
                waiting = None
        no_login = self._keep_the_login(
            model, operations[:5], login_before, pages_before, _clean_text(kwargs.get("raw_request")) or user_request,
        ) if login_before else ""
        connected = _connect_open_forms(model, class_metadata or [], forms_before)
        offers = [
            offer for op in operations[:5] for offer in _bind_offers(op, "", class_metadata)
        ]
        changed = _snapshot(model) != (before, looks)
        if len(messages) > 1 or changed:
            messages = [m.removesuffix(_UNCHANGED) for m in messages]
        combined = messages[0] if len(messages) == 1 else "\n".join(f"- {m}" for m in messages)
        if not changed:
            # No model in the reply: loading the one the request came with would
            # undo what the user did in the editor meanwhile.
            if not combined.endswith(_UNCHANGED):
                combined += "\n" + _UNCHANGED.strip()
            return _with_offers(assistant_message("\n\n".join(filter(None, [combined, answer]))), offers)
        notes = connected + ([no_login] if no_login else [])
        self._wire_model_safely(model, class_metadata, notes, typed, idle)
        open_forms = [found for key, found in _open_forms(model, class_metadata or []).items() if key not in forms_before]
        notes += [note for note, _offer in open_forms]
        offers += [offer for _note, offer in open_forms]
        stays = login_before and (_login_of(model) or (None,))[0] is login_before[0]
        unlinked = None if stays else _unlinked_login(model)
        if unlinked:
            notes.append(unlinked[0])
            offers.append(unlinked[1])
        dead = [label for label in _dead_labels(model) if label not in dead_before]
        extra = _joined(notes + [_dead_control_note(dead, _clean_text(kwargs.get("raw_request")) or user_request)])
        if extra:
            combined += ("\n- " if len(messages) > 1 else " ") + extra
        combined = "\n\n".join(filter(None, [combined, answer]))
        after, _ = _snapshot(model)
        was = dict(before)
        for page in _pages_named(model, ""):
            _class_lists(_ensure_page_wrapper(page))
        kept = {id(page) for page in _pages_named(model, "")}
        # After what this edit needs, what the app does not show yet.
        offers += _unshown_class_offers(model, class_metadata)[:1]
        return _with_offers({
            **model_reply(Action.MODIFY_MODEL, self.get_diagram_type(), model, combined),
            # The editor takes over these pages only, so work on the others survives
            "changedPages": [
                page.get("id") for page, (key, content) in zip(_pages_named(model, ""), after) if was.get(key) != content
            ],
            "removedPages": [page_id for key, page_id in pages_before.items() if key not in kept],
        }, offers)

    def _modification_failure_reply(self, exc, user_request, current_model, *, prepared=None, **kwargs) -> Dict[str, Any]:
        if isinstance(exc, ModelRefusal):
            logger.warning("[GUINoCode] generate_modification declined: %s", exc)
            return assistant_message(exc.user_message())
        # SAFETY: never destroy the existing GUI on failure. The model gave no
        # usable answer (an outage, a malformed reply), so other wording would not help.
        return assistant_message(
            "I couldn't get an answer from the AI model, so I've left your GUI "
            "unchanged. Please try again in a moment."
        )

    def _modification_crash_reply(self, exc, user_request, current_model, *, prepared=None, **kwargs) -> Dict[str, Any]:
        return assistant_message(
            "I couldn't parse that GUI modification, but your existing model is "
            "safe and unchanged. Could you rephrase what you'd like to change?"
        )

    # ------------------------------------------------------------------
    # Modification helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wire_model_safely(
        model: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]],
        notes: Optional[List[str]] = None, typed: frozenset = frozenset(), idle: Tuple[Dict[str, Any], ...] = (),
    ) -> None:
        """Wire links and buttons like generation does; never fails the edit."""
        try:
            _wire_model_actions(model, class_metadata, notes, typed, idle)
        except Exception:
            logger.warning("[GUINoCode] action pass on the GUI model failed", exc_info=True)

    @staticmethod
    def _find_sections(
        model: Dict[str, Any], page_name: str, query: str, every: bool = False, loose: bool = True,
    ) -> List[Tuple[List[Any], Dict[str, Any]]]:
        """``(parent_list, section)`` for the sections *query* names on the page
        *page_name*, on every page when it is empty.

        An exact heading wins; otherwise a contained match, taken only when it
        is the one match unless *every* asks for all of them, and never without *loose*.
        """
        pages = _pages_named(model, page_name)
        candidates = [found for page in pages for found in _named_sections(page)]
        q = _clean_text(query).lower()
        # 'nav' / 'footer' name the page band, as the outline lists it.
        exact = (
            [band for page in pages for band in [_page_band(_ensure_page_wrapper(page), q)] if band]
            if q in ("nav", "footer") else []
        ) or [
            (parent, comp) for _name, parent, comp in candidates if _section_label(comp).lower() == q
        ] or [(parent, comp) for name, parent, comp in candidates if name.lower() == q]
        if exact or not loose:
            return exact
        near = [(parent, comp) for _name, parent, comp in candidates if _match_section(comp, query)]
        return near if every or len(near) == 1 else []

    @staticmethod
    def _find_part(model: Dict[str, Any], page_name: str, query: str) -> List[Tuple[List[Any], Dict[str, Any]]]:
        """``(parent_list, element)`` for each widget titled *query* that shares its
        section with others: the largest element that holds nothing else."""
        q = _clean_text(query).lower()
        found = []

        def walk(items: List[Any]) -> None:
            for node in items:
                if not isinstance(node, dict):
                    continue
                titles = [t for t in map(_widget_title, _walk_nodes(node)) if t]
                if q and [t.lower() for t in titles] == [q]:
                    found.append((items, node))
                elif titles:
                    walk(node.get("components") or [])

        for page in _pages_named(model, page_name):
            for _name, _parent, comp in _named_sections(page):
                walk(comp.get("components") or [])
        return found

    def _locate(
        self, model: Dict[str, Any], page_name: str, query: str, verb: str,
    ) -> Tuple[Optional[Tuple[List[Any], Dict[str, Any]]], str]:
        """The one section *query* names, or ``None`` and what to tell the user:
        an edit of the wrong section is worse than a question."""
        found = self._find_sections(model, page_name, query, loose=False) if query else []
        if query and not found:
            parts = self._find_part(model, page_name, query)
            found = parts if len(parts) == 1 else self._find_sections(model, page_name, query, every=True)
        if len(found) == 1:
            return found[0], ""
        pages = _pages_named(model, page_name)
        names = [
            (_clean_text(page.get("name")), name, comp) for page in pages for name, _parent, comp in _named_sections(page)
        ]
        if found:
            which = ", ".join(
                f"**{name}** on **{page}**" for page, name, comp in names if any(comp is c for _p, c in found)
            )
            return None, f"Several sections match **{query}**: {which}. Which one should I {verb}?"
        listed = ", ".join(name for _page, name, _comp in names)
        there = f" **{names[0][0]}** has: {listed}." if names and len(pages) == 1 and page_name else ""
        return None, f"I couldn't find a section matching **{query or 'that'}** to {verb}.{there}"

    def _recolor_section(self, model: Dict[str, Any], page_name: str, query: str, color: str) -> List[str]:
        """Recolour the sections *query* names; the names of the pages they are on.

        A menu bar or footer is one thing to the user, with a copy per page: it
        changes on every page unless *page_name* names one."""
        matches = [comp for _parent, comp in self._find_sections(model, page_name, query, every=True)]
        for comp in matches:
            _color_ground(comp, model, color)
        return [
            _clean_text(page.get("name")) for page in _pages_named(model, "")
            if any(node is comp for node in _walk_nodes(_ensure_page_wrapper(page)) for comp in matches)
        ]

    def _place_beside(self, parent: List[Any], anchor: Dict[str, Any], comp: Dict[str, Any], position: str) -> None:
        """Put *comp* before, after or beside the section *anchor* of the list *parent*."""
        at = next(i for i, c in enumerate(parent) if c is anchor)
        if position == "beside":
            parent[at] = {"tagName": "div", "attributes": {"class": "ds-grid-2"}, "components": [anchor, comp]}
        else:
            parent.insert(at + (position != "before"), comp)

    def _reorder_section(self, model: Dict[str, Any], page_name: str, spec: Dict[str, Any]) -> str:
        """Move a section: to the top or bottom of its page, one step up or
        down, next to another section, or to another page."""
        query = _clean_text(spec.get("sectionTitle"))
        position = _clean_text(spec.get("position"), fallback="top")
        found, problem = self._locate(model, page_name, query, "move")
        if not found:
            return problem
        parent, comp = found
        target = next((t for t in map(_clean_text, spec.get("targetPages") or []) if t), "")
        if target and not _pages_named(model, target):
            return f"There is no page named **{target}** to move the **{query}** section to."
        anchor = None
        if _clean_text(spec.get("anchor")):
            anchor, problem = self._locate(model, target or page_name, _clean_text(spec["anchor"]), "place it next to")
            if not anchor:
                return problem
            if anchor[1] is comp or any(n is comp for n in _walk_nodes(anchor[1])):
                return f"The **{query}** section cannot be placed next to itself."
        elif position in ("before", "after", "beside"):
            return f"Tell me which section to put **{query}** {position}."
        idx = next(i for i, c in enumerate(parent) if c is comp)
        parent.pop(idx)
        if anchor:
            self._place_beside(anchor[0], anchor[1], comp, position if position in ("before", "beside") else "after")
            where = {"before": "before", "beside": "beside"}.get(position, "after")
            message = f"Moved the **{query}** section {where} **{_clean_text(spec['anchor'])}**."
        elif target:
            self._append_section(model, target, comp)
            message = f"Moved the **{query}** section to the **{target}** page."
        else:
            to = {"top": 0, "up": max(idx - 1, 0), "down": idx + 1}.get(position, len(parent))
            parent.insert(to, comp)
            message = f"Moved the **{query}** section " + (
                f"to the **{position}** of the page." if position in ("top", "bottom") else f"**{position}**."
            )
        self._tidy_rows(model)
        return message

    @staticmethod
    def _tidy_rows(model: Dict[str, Any]) -> None:
        """A row left with one section or none is no row any more."""
        def walk(items: List[Any]) -> None:
            for i in range(len(items) - 1, -1, -1):
                node = items[i]
                kids = node.get("components") if isinstance(node, dict) else None
                if not isinstance(kids, list):
                    continue
                walk(kids)
                if node.get("attributes") == {"class": "ds-grid-2"} or node.get("classes") == ["ds-grid-2"]:
                    if not kids or (len(kids) == 1 and _is_row(node)):
                        items[i:i + 1] = kids

        for page in _pages_named(model, ""):
            walk(_ensure_page_wrapper(page)["components"])

    def _page_outline(self, model: Dict[str, Any]) -> str:
        """Human-readable page/section outline for the modify prompt.

        Gives the LLM exact targets ('Home: Hero | Recent records | Footer')
        so edits land on the right section instead of a guessed one.
        """
        lines: List[str] = []
        for page in model.get("pages", []):
            if not isinstance(page, dict):
                continue
            name = _clean_text(page.get("name")) or "Page"
            try:
                labels = [label for label, _parent, _comp in _named_sections(page)]
            except Exception:
                labels = []
            record = f" (record page of {page['record_class']})" if page.get("record_class") else ""
            lines.append(f"- {name}{record}: " + (" | ".join(labels) if labels else "(empty)"))
        return "\n".join(lines) if lines else "- Home: (empty)"

    def _section_sources(
        self, model: Dict[str, Any], class_metadata: Optional[List[Dict[str, Any]]] = None, first_page: Any = None,
    ) -> str:
        """The markup of each section, for the modify prompt: what an
        edit_section starts from. A nav or footer already shown on another
        page is named, not repeated. Over the budget, the last pages are left
        out; *first_page*, the one the user looks at, never is."""
        blocks: List[str] = []
        shown: Dict[str, str] = {}
        used = 0
        class_names = {c["id"]: c["name"] for c in class_metadata or []}
        for page in sorted(_pages_named(model, ""), key=lambda p: p.get("name") != first_page):
            name = _clean_text(page.get("name")) or "Page"
            page_blocks: List[str] = []
            try:
                for label, _parent, comp in _named_sections(page):
                    where = f"{name} / {_band_kind(comp) or label}"
                    markup = components_to_html(comp, [], class_names, lambda node: _widget_state(node, class_metadata or []))
                    if _band_kind(comp):
                        first = shown.setdefault(markup, where)
                        if first != where:
                            markup = f"(the same markup as {first})"
                    page_blocks.append(f"## {where}\n{markup}")
            except Exception:
                continue
            for block in page_blocks:
                used += len(block)
                if used > _SECTION_SOURCE_BUDGET:
                    return "\n\n".join(blocks + ["(the source of the remaining sections is not shown)"])
                blocks.append(block)
        return "\n\n".join(blocks)

    def _apply_modification_spec(
        self,
        model: Dict[str, Any],
        spec: Dict[str, Any],
        page_names: List[str],
        class_metadata: Optional[List[Dict[str, Any]]],
    ) -> tuple:
        """Apply a parsed ``GUIModificationSpec`` dict to *model* in place.

        Returns ``(model, message)``; the message of an edit that changed
        nothing says so. Never deletes the last remaining page.
        """
        before = _snapshot(model)
        done, message = self._apply_operation(model, spec, page_names, class_metadata)
        if _snapshot(model) == before:
            if done:
                message = "The app already is the way you asked for."
            message = message.removesuffix(_UNCHANGED) + _UNCHANGED
        return model, message

    def _apply_operation(
        self,
        model: Dict[str, Any],
        spec: Dict[str, Any],
        page_names: List[str],
        class_metadata: Optional[List[Dict[str, Any]]],
    ) -> Tuple[bool, str]:
        """Apply one edit to *model*: ``(whether it was done, what to say)``."""
        operation = _clean_text(spec.get("operation"), fallback="append_section")
        asked_page = _clean_text(spec.get("pageName"))
        if asked_page and operation != "add_page":
            near = [name for name in page_names if _names_match(name, asked_page)]
            known = _known_page(page_names, asked_page) or (near[0] if len(near) == 1 else "")
            if not known and operation in _SECTION_OPERATIONS:
                return False, f"There is no page named **{asked_page}**. The app has " + ", ".join(
                    f"**{name}**" for name in page_names) + "."
            asked_page = known or _sanitize_page_name(asked_page)
        page_name = asked_page or (page_names[0] if len(page_names) == 1 else "")
        classes = class_metadata or []
        query = _clean_text(spec.get("sectionTitle"))
        shared: List[str] = []
        if operation in ("edit_section", "rename_section") and query.lower() in ("nav", "footer"):
            # One band to the user, with a copy per page: the change is made once and copied
            shared = [
                _clean_text(page.get("name")) for page in _pages_named(model, asked_page)
                if _page_band(_ensure_page_wrapper(page), query.lower())
            ]
            page_name = shared[0] if shared else page_name
        where = "" if not shared else " on every page" if not asked_page else f" on **{asked_page}** only"
        section = spec.get("section") if isinstance(spec.get("section"), dict) else {}
        bind = section.get("bind") if isinstance(section.get("bind"), dict) else {}
        if _has_unusable_filter(bind, class_metadata):
            return False, _unusable_filter_message(bind)
        missing = _missing_class(spec, class_metadata)
        if missing:
            return False, (
                f"Your class diagram has no **{missing}** class, so there would be no records to show. "
                "I can add the class first."
            )

        if operation in ("add_page", "append_section") and _clean_text(bind.get("kind")).lower() == LOGIN_TYPE:
            there = self._change_the_login(model, bind)
            if there:
                return there

        if operation == "rename_page":
            new_page_name = _sanitize_page_name(spec.get("newPageName"), fallback=page_name)
            # Two pages of one name: every later edit would reach only the first.
            same = _known_page(page_names, spec.get("newPageName"))
            if same and same.lower() != page_name.lower():
                return False, f"There is already a page named **{same}**."
            for page in _pages_named(model, page_name)[:1] if page_name else []:
                old_name, before = _clean_text(page.get("name")), _route_table(model)
                page["name"] = new_page_name
                page["route_path"] = next(route for known, route in before if known is page)  # links from elsewhere stay valid
                _retarget_links(model, before, page, old_name)
                title = next((
                    n for _name, _parent, comp in _named_sections(page) if _band_kind(comp) is None
                    for n in _walk_nodes(comp) if n.get("tagName") == "h1" and _node_text(n) == old_name
                ), None)
                if title:
                    _set_text(title, new_page_name)
                return True, f"Renamed the **{page_name}** page to **{new_page_name}**."
            # Don't claim success when no page matched (a real source of
            # "it said it renamed but nothing changed" reports).
            return False, f"I couldn't find a page named **{page_name or 'that'}** to rename."

        if operation == "add_page":
            return self._add_page(model, spec, page_name, section, page_names, classes)

        if operation == "remove_page":
            pages = _pages_named(model, "")
            filtered = [p for p in pages if _clean_text(p.get("name")).lower() != page_name.lower()]
            # SAFETY: never remove the last page — leave at least one.
            if page_name and filtered and len(filtered) < len(pages):
                before = _route_table(model)
                model["pages"] = filtered
                for gone in pages:
                    if not any(gone is kept for kept in filtered):
                        _drop_nav_entries(model, before, gone)
                _retarget_links(model, before)
                return True, f"Removed the **{page_name}** page from the GUI."
            return False, (
                f"I couldn't remove the **{page_name or 'that'}** page (it either doesn't exist or "
                "it's the only page)."
            )

        if operation in ("reorder_page", "set_start_page"):
            return self._place_page(model, operation, page_name, spec)

        if operation == "copy_section":
            message = self._copy_section(model, page_name, query, spec.get("targetPages"))
            return message.startswith("Copied"), message

        if operation == "reorder_section":
            message = self._reorder_section(model, page_name, spec)
            return message.startswith("Moved"), message

        if operation == "rename_section":
            new_title = _clean_text(spec.get("newSectionTitle"))
            found, problem = self._locate(model, page_name, query, "rename")
            if not found:
                return False, problem
            if not new_title or not _set_section_heading(found[1], new_title):
                return False, f"I found no title to change in {_section_words(query)}."
            if len(shared) > 1:
                self._copy_section(model, page_name, query, shared[1:])
            if shared:
                return True, f"Changed the title in {_section_words(query)} to **{new_title}**{where}."
            return True, f"Renamed the **{query}** section to **{new_title}**."

        if operation == "recolor_section":
            color = resolve_color(spec.get("color"), model)
            if not color:
                return False, "I couldn't determine the requested color."
            # A menu or footer is one band to the user, with a copy on every page
            band = query.lower() in ("nav", "footer")
            pages = self._recolor_section(model, asked_page if band else page_name, query, color) if query else []
            if not pages:
                return False, self._locate(model, page_name, query, "recolor")[1]
            on = f" on {', '.join(f'**{p}**' for p in pages)}" if len(pages) > 1 or band else ""
            if band and len(pages) == len(_pages_named(model, "")) > 1:
                on = " on every page"
            return True, f"Changed the color of {_section_words(query)}{on}."

        if operation == "recolor_page":
            color = resolve_color(spec.get("color"), model)
            if not color:
                return False, "I couldn't determine the requested color."
            pages = _pages_named(model, asked_page)
            if not pages:
                return False, f"There is no page named **{asked_page}** to recolor."
            for page in pages:
                _color_ground(_page_ground(_ensure_page_wrapper(page)), model, color)
            where = f"**{asked_page}**" if asked_page else "every page"
            return True, f"Changed the background color of {where}."

        if operation == "set_theme":
            asked = spec.get("theme") or {}
            theme, unread = resolve_theme(asked, model)
            if not theme:
                return False, "I couldn't read a new color or corner radius from that."
            no_banner = {"heroBackground", "heroText"} & set(theme) and not _color_heroes(model, theme)
            if no_banner:
                theme = {k: v for k, v in theme.items() if k not in ("heroBackground", "heroText")}
                no_banner = "No page has a banner of the theme: name the section whose color you want to change."
                if not theme:
                    return False, no_banner
            changed = change_theme(model, theme)
            words = ", ".join(_THEME_WORDS.get(k, k) for k in changed or theme)
            left = ", ".join(f"**{asked[k]}** for the {_THEME_WORDS.get(k, k)}" for k in unread)
            return True, (
                f"Changed the theme of the whole app: {words}. Colors you set on single elements stay."
                + (f" I couldn't use {left}." if left else "") + (f" {no_banner}" if no_banner else "")
            )

        if operation == "set_texts":
            if asked_page and not _pages_named(model, asked_page):
                return False, f"There is no page named **{asked_page}**."
            replaced, absent, everywhere = _replace_texts(model, asked_page, spec.get("texts") or [])
            left = "I couldn't find " + ", ".join(f"**{t}**" for t in absent[:4]) + "." if absent else ""
            if not replaced:
                return False, left or "Tell me which text to change, and to what."
            count = f"**{replaced[0]}**" if len(replaced) == 1 else f"{len(replaced)} texts"
            where = f"on **{asked_page}**" if asked_page else "in the app"
            band = "What is in the menu or footer changed on every page. " if everywhere else ""
            return True, f"Changed {count} {where}. {band}{left}".strip()

        if operation == "update_widget":
            return self._change_widget(model, page_name, query, spec.get("widget") or {}, classes)

        if operation == "edit_section":
            if not section:
                return False, "Tell me what the section should show."
            found, problem = self._locate(model, page_name, query, "edit")
            if not found:
                return False, problem
            parent, comp = found
            idx = next(i for i, c in enumerate(parent) if c is comp)
            kept: List[Dict[str, Any]] = []
            components_to_html(comp, kept)
            new = _keep_element(comp, _build_section_component(section, class_metadata, kept, addresses_in(comp)))
            if shared:
                # The markup may come from the menu of another page, with that page's entry marked
                table = _route_table(model)
                routes = _pages_by_route(table)
                here = next(route for page, route in table if _clean_text(page.get("name")) == page_name)
                marked = next((r for nav in _navs(new) for *_, link, r in _nav_entries(nav, routes) if _is_marked(link)), here)
                if marked != here:
                    new = _band_copy(new, routes, marked, here)
            _keep_widget_settings(comp, new, bind, classes, model)
            kept_form = _keep_form(comp, new, section, classes, model) if classes else []
            problems = _keep_login(comp, new, bind)
            if problems is None:
                problems = _bind_problems(bind, class_metadata) + kept_form
            before = _snapshot(model) if problems else None
            parent[idx] = new
            if problems and _snapshot(model) == before:
                return False, _joined(problems)
            if len(shared) > 1:
                self._copy_section(model, page_name, query, shared[1:])
            return True, _joined([f"Updated {_section_words(query)}{where}."] + problems)

        if operation == "remove_section":
            if query.lower() in ("nav", "footer") and not asked_page:
                bands = self._find_sections(model, "", query)
            else:
                found, problem = self._locate(model, page_name, query, "remove")
                if not found:
                    return False, problem
                bands = [found]
            for parent, comp in bands:
                parent.pop(next(i for i, c in enumerate(parent) if c is comp))
            if not bands:
                return False, f"I couldn't find a {query} to remove."
            self._tidy_rows(model)
            orphans = self._drop_orphan_buttons(model, [comp for _parent, comp in bands])
            for _parent, comp in bands:
                _drop_id_rules(comp, model)
            also = (
                " Its buttons went with it: " + ", ".join(f"**{label}**" for label in orphans) + "." if orphans else ""
            )
            everywhere = " from every page" if len(bands) > 1 else ""
            return True, f"Removed {_section_words(query)}{everywhere}.{also}"

        # Default: append_section
        page_name = page_name or (page_names[0] if page_names else "Home")
        component = _build_section_component(section, class_metadata)
        notes = _bind_problems(bind, class_metadata)
        anchor_name = _clean_text(spec.get("anchor"))
        if anchor_name:
            anchor, problem = self._locate(model, page_name, anchor_name, "place it next to")
            if anchor:
                position = _clean_text(spec.get("position"))
                self._place_beside(*anchor, component, position)
                word = position if position in ("before", "beside") else "after"
                return True, _joined([f"Added a new section {word} **{anchor_name}** on **{page_name}**."] + notes)
            notes.insert(0, f"I put it at the end: {problem[0].lower() + problem[1:]}" if not problem.startswith("I ") else problem)
        known = _pages_named(model, page_name)
        self._append_section(model, page_name, component)
        if spec.get("position") == "top" and not anchor_name:
            self._move_to_top(model, page_name, component)
        said = (f"Added a new section to the **{page_name}** page." if known
                else f"There was no page named **{page_name}**, so I added it with the new section.")
        return True, _joined([said] + notes)

    @staticmethod
    def _move_to_top(model: Dict[str, Any], page_name: str, comp: Dict[str, Any]) -> None:
        for page in _pages_named(model, page_name):
            for _name, parent, found in _named_sections(page):
                if found is comp:
                    parent.pop(next(i for i, c in enumerate(parent) if c is comp))
                    parent.insert(0, comp)

    def _add_page(
        self, model: Dict[str, Any], spec: Dict[str, Any], page_name: str, section: Dict[str, Any],
        page_names: List[str], classes: List[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        known = _known_page(page_names, spec.get("newPageName") or page_name)
        name = known or _sanitize_page_name(spec.get("newPageName") or page_name, fallback="Page")
        bind = section.get("bind") if isinstance(section.get("bind"), dict) else {}
        notes = _bind_problems(bind, classes)
        if known:
            if not section:
                return False, f"There is already a page named **{name}**."
            self._append_section(model, name, _build_section_component(section, classes))
            return True, _joined(
                [f"There is already a page named **{name}**, so I added the new section to it."] + notes)
        page = {
            "name": name,
            "route_path": _new_route(model, name),
            "frames": [{"component": _new_page_wrapper(model)}],
        }
        shown = _clean_text(spec.get("recordClass")) or (
            _clean_text(bind.get("className")) if bind.get("kind") == "record_details" else "")
        record_cls = _resolve_class_binding({"className": shown}, classes) if shown else None
        if record_cls:
            page["record_class"] = record_cls["id"]
            if not section:
                section = {"title": f"{_human_label(record_cls['name'])} details",
                           "bind": {"kind": "record_details", "className": record_cls["name"]}}
        model.setdefault("pages", []).append(page)
        if section:
            self._append_section(model, name, _build_section_component(section, classes))
        kind = f" for one {_human_label(record_cls['name']).lower()} at a time" if record_cls else ""
        login = next((n for n in _walk_nodes(_ensure_page_wrapper(page)) if _widget_kind(n) == LOGIN_TYPE), None)
        if login:
            kind = f": people sign in there with {ways_in_words(login)}"
        return True, _joined([f"Added a new page named **{name}**{kind}."] + notes)

    @staticmethod
    def _place_page(
        model: Dict[str, Any], operation: str, page_name: str, spec: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Move a page in the menu, or make it the one the app opens with."""
        page = next(iter(_pages_named(model, page_name)), None) if page_name else None
        if page is None:
            return False, f"There is no page named **{page_name or 'that'}**."
        if operation == "set_start_page":
            if page.get("record_class"):
                return False, f"**{page_name}** shows one record, so the app cannot open with it."
            _mark_start_page(_pages_named(model, ""), page)
            return True, f"The app now opens with **{page_name}**."
        position = {"top": "first", "bottom": "last"}.get(spec.get("position"), spec.get("position"))
        anchor_name = _clean_text(spec.get("anchor"))
        anchor = next(iter(_pages_named(model, anchor_name)), None) if anchor_name else None
        if anchor_name and anchor is None:
            return False, f"There is no page named **{anchor_name}** to place it next to."
        if anchor is page or (anchor is None and position not in ("first", "last")):
            return False, f"Tell me where to put **{page_name}**: first, last, or before or after another page."
        if anchor is not None:
            position = "before" if position == "before" else "after"
        _move_page(model, page, position, anchor)
        where = f"{position} **{anchor_name}**" if anchor is not None else position
        start = _clean_text((_start_page(_pages_named(model, "")) or {}).get("name"))
        return True, f"Moved **{page_name}** {where} in the page order. The app opens with **{start}**."

    def _login_leaves_first(
        self, model: Dict[str, Any], operations: List[Dict[str, Any]], login: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """*operations* with an edit that takes the login off its section before the one that puts it elsewhere:
        an app has one login, so the new place is refused while the old one is there."""
        at = next((i for i, op in enumerate(operations) if _adds_login(op)), None)
        if at is None:
            return operations
        names = [_clean_text(page.get("name")) for page in _pages_named(model, "")]
        leaves = []
        for op in operations[at + 1:]:
            if op.get("operation") in ("remove_section", "edit_section"):
                page = _known_page(names, op.get("pageName")) or _clean_text(op.get("pageName"))
                found, _problem = self._locate(model, page, _clean_text(op.get("sectionTitle")), "move")
                if found and any(n is login for n in _walk_nodes(found[1])):
                    leaves.append(op)
        rest = [op for op in operations if not any(op is leaving for leaving in leaves)]
        return rest[:at] + leaves + rest[at:]

    def _keep_the_login(
        self, model: Dict[str, Any], operations: List[Dict[str, Any]], before: Tuple[Dict[str, Any], Dict[str, Any]],
        pages_before: Dict[int, Any], request: str = "",
    ) -> str:
        """What to say when the edits took the login away. A page they added for it gets it: one called like it,
        or one without content when *request* moves the login."""
        if _login_of(model) or [op.get("operation") for op in operations] == ["remove_section"]:
            return ""
        login = before[1]
        called = {_widget_title(login).casefold()} - {""}
        added = [page for page in _pages_named(model, "") if id(page) not in pages_before]
        empty = {
            _clean_text(op.get("newPageName") or op.get("pageName")).casefold() for op in operations
            if op.get("operation") == "add_page" and not op.get("section")}
        names = {id(p): _clean_text(p.get("name")) for p in added}
        page = next((p for p in added if names[id(p)].casefold() in called or names_login(names[id(p)])), None) or next(
            (p for p in added if names[id(p)].casefold() in empty and moves_login(request, names[id(p)])), None)
        if page is None:
            return "The app has no login any more: ask me to add one if people should sign in."
        bind: Dict[str, Any] = {"kind": LOGIN_TYPE}
        _state_login(bind, login)
        name = _clean_text(page.get("name"))
        self._append_section(model, name, _build_section_component({"bind": bind}))
        return f"The login is on **{name}** now: people sign in there with {ways_in_words(login)}."

    @staticmethod
    def _change_the_login(model: Dict[str, Any], bind: Dict[str, Any]) -> Optional[Tuple[bool, str]]:
        """What a request for a login does when the app has one: that one is changed, no second is added."""
        found = _login_of(model)
        if not found:
            return None
        page, node = found
        done, problems = change_login(node, bind.get("providers"), None, bind.get("password"))
        there = f"People already sign in on **{_clean_text(page.get('name'))}**"
        if not done:
            return False, _joined([f"{there}, with {ways_in_words(node)}."] + [p for p in problems if "already" not in p])
        return True, _joined([f"{there}, so I changed it there: {done[0]}."] + problems)

    def _change_widget(
        self, model: Dict[str, Any], page_name: str, query: str, settings: Dict[str, Any],
        classes: List[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """Change settings of one table, chart, list, metric or form, in place."""
        settings = _stated(settings)
        if not settings:
            return False, "Tell me what to change on it."
        pages = _pages_named(model, page_name)
        widgets = [
            (n, comp) for page in pages for _name, _parent, comp in _named_sections(page)
            for n in _walk_nodes(comp) if _widget_kind(n)
        ]

        def fit(among: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            """The widgets that have every one of these settings."""
            return [w for w in among if all(_widget_kind(w[0]) in _SETTING_KINDS.get(k, {_widget_kind(w[0])}) for k in settings)]

        found = [w for w in widgets if query and _widget_title(w[0]).lower() == query.lower()]
        if not fit(found) and query:
            # A form has no title of its own: the section it is in may be called like a table
            sections = [comp for _parent, comp in self._find_sections(model, page_name, query, every=True)]
            in_sections = [w for w in widgets if any(w[1] is comp for comp in sections)]
            found = fit(in_sections) or found or in_sections
        elif not query:
            found = widgets
        if {"addProviders", "removeProviders", "password"} & set(settings) and not any(
            _widget_kind(n) == LOGIN_TYPE for n, _comp in found
        ):
            # An app has one login, whatever the page or the section is called
            found = [
                (n, comp) for page in _pages_named(model, "") for _name, _parent, comp in _named_sections(page)
                for n in _walk_nodes(comp) if _widget_kind(n) == LOGIN_TYPE
            ]
            if not found:
                return False, "No page has a login yet: ask me to add a login page."
        if not found:
            return False, f"I couldn't find a table, chart, list, metric or form called **{query or 'that'}**."
        if len(found) > 1:
            # Of several, the one that has these settings ("25 rows per page" is about the table)
            found = fit(found) or found
        if len(found) > 1:
            names = ", ".join(f"**{_widget_label(n, comp, classes)}** ({_widget_word(n)})" for n, comp in found)
            return False, f"Several widgets match **{query or 'that'}**: {names}. Which one should I change?"
        node, comp = found[0]
        name = _widget_label(node, comp, classes)
        done, problems = _update_widget(node, settings, classes, model)
        if "title" in settings and not _widget_title(node) and _set_section_heading(comp, _clean_text(settings["title"])):
            done.insert(0, f"title **{_clean_text(settings['title'])}**")
        if not done:
            return False, _joined(problems)
        return True, _joined([f"Changed **{name}**: {'; '.join(done)}."] + problems)

    @staticmethod
    def _drop_orphan_buttons(model: Dict[str, Any], removed: List[Dict[str, Any]]) -> List[str]:
        """Remove the buttons that acted on a removed table, unless its page has
        another table of the class; their labels."""
        tables = {
            n["attributes"]["id"]: n["attributes"].get("data-source")
            for comp in removed for n in _walk_nodes(comp)
            if n.get("type") == "table" and (n.get("attributes") or {}).get("id")
        }
        labels: List[str] = []

        def walk(items: List[Any], left: set) -> None:
            for node in list(items):
                if not isinstance(node, dict):
                    continue
                attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
                source = node.get("instance-source") or attrs.get("data-instance-source")
                if node.get("type") == "action-button" and source in tables and tables[source] not in left:
                    labels.append(_node_text(node) or _clean_text(attrs.get("data-button-label")))
                    items.remove(node)
                    _drop_id_rules(node, model)
                    continue
                kids = node.get("components")
                if isinstance(kids, list) and kids:
                    walk(kids, left)
                    if not kids and _MOSTLY_BUTTONS & set(_classes_of(node)):
                        items.remove(node)

        for page in _pages_named(model, "") if tables else []:
            wrapper = _ensure_page_wrapper(page)
            left = {(n.get("attributes") or {}).get("data-source") for n in _walk_nodes(wrapper) if n.get("type") == "table"}
            walk(wrapper["components"], left)
        return labels

    def _copy_section(
        self, model: Dict[str, Any], page_name: str, query: str, target_names: Any,
    ) -> str:
        """Copy the section *query* names from the page *page_name* (from any
        page when it is not there) to the pages *target_names*, or to every
        other page. A nav goes to the top and a footer to the bottom; a page's
        own nav, footer or section of the same heading is replaced, not doubled."""
        found = self._find_sections(model, page_name, query) or self._find_sections(model, "", query)
        if not query or not found:
            return (
                f"I couldn't find a section matching **{query or 'that'}** to copy. "
                "Your GUI is unchanged."
            )
        src = found[0][1]
        table = _route_table(model)
        src_page, src_route = next(
            (page, route) for page, route in table
            if any(node is src for node in _walk_nodes(_ensure_page_wrapper(page)))
        )
        asked = [
            _clean_text(name) for name in (target_names if isinstance(target_names, list) else [])
            if _clean_text(name)
        ]
        wanted = [name.lower() for name in asked]
        page_names = {_clean_text(page.get("name")).lower() for page, _route in table}
        missing = [name for name in asked if name.lower() not in page_names]
        note = f" There is no page named {', '.join(f'**{name}**' for name in missing)}." if missing else ""
        targets = [
            (page, route) for page, route in table
            if page is not src_page and (not wanted or _clean_text(page.get("name")).lower() in wanted)
        ]
        kind = _band_kind(src)
        label = _section_label(src).lower() if _section_has_heading(src) else None
        what = {"nav": "navigation bar", "footer": "footer"}.get(kind) or f"**{query}** section"
        source_name = _clean_text(src_page.get("name"))
        if not targets:
            if missing:
                return f"There is no page named {', '.join(f'**{name}**' for name in missing)}. Your GUI is unchanged."
            return f"I couldn't find another page to copy the {what} to. Your GUI is unchanged."
        # A full-width section above the source's <main> (a hero) goes above the target's.
        src_top = _ensure_page_wrapper(src_page)["components"]
        at = next((i for i, c in enumerate(src_top) if c is src), None)
        above_main = at is not None and any(_is_main(c) for c in src_top[at + 1:])

        routes = _pages_by_route(table)
        copied: List[str] = []
        replaced: List[str] = []
        for page, route in targets:
            wrapper = _ensure_page_wrapper(page)
            # A page the nav does not list (one of this batch, or one it left
            # out) gets an entry, so the active look has one to move to.
            # A page for one record is in no menu: it keeps the list it belongs to marked.
            seed = copy.deepcopy(src)
            shown = route
            if routes[route].get("record_class"):
                shown = next((r for nav in _navs(wrapper) for *_, link, r in _nav_entries(nav, routes) if _is_marked(link)), "")
            else:
                for nav in _navs(seed):
                    _list_pages(nav, routes, src_route, [routes[route]])
            twin = _band_copy(seed, routes, src_route, shown)
            old = _page_band(wrapper, kind) if kind else next(
                ((parent, comp) for parent, _i, comp in _iter_section_components(wrapper)
                 if label and _section_has_heading(comp) and _section_label(comp).lower() == label),
                None,
            )
            if old and _without_ids(old[1], model) == _without_ids(twin, model):
                continue
            if not kind and not label and any(
                _without_ids(comp, model) == _without_ids(twin, model)
                for _p, _i, comp in _iter_section_components(wrapper)
            ):
                # No heading to find it by: an equal section is this one.
                continue
            _fresh_ids(twin, model)
            if old:
                parent, gone = old
                parent[next(i for i, c in enumerate(parent) if c is gone)] = twin
                _drop_id_rules(gone, model)
                replaced.append(_clean_text(page.get("name")))
            elif kind:
                _place_band(model, wrapper, twin, kind, _shell_holding(_ensure_page_wrapper(src_page), src))
            else:
                top = wrapper["components"]
                main_at = next((i for i, c in enumerate(top) if _is_main(c)), None)
                if above_main and main_at is not None:
                    top.insert(main_at, twin)
                else:
                    self._append_section(model, _clean_text(page.get("name")), twin)
            copied.append(_clean_text(page.get("name")))
        if not copied:
            return (
                f"The {what} of **{source_name}** is already on "
                f"{'those pages' if wanted else 'every other page'}. Your GUI is unchanged.{note}"
            )
        return (
            f"Copied the {what} from **{source_name}** to "
            + ", ".join(f"**{name}**" for name in copied) + "."
            + (f" It replaced the one already on {', '.join(f'**{name}**' for name in replaced)}." if replaced else "")
            + note
        )
